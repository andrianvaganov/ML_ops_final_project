from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from warehouse_ml.data import DataConfig, generate_products, generate_stores
from warehouse_ml.features import build_feature_matrix
from warehouse_ml.registry import (
    DEFAULT_REGISTRY_DIR,
    ModelVersion,
    get_production_model_version,
    promote_model_to_production,
    register_model_version,
)
from warehouse_ml.training import TrainingConfig, run_training_job


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_REGISTRY_DIR / "production.json"
DEFAULT_METRICS_PATH = DEFAULT_ARTIFACTS_DIR / "metrics.json"


@dataclass(frozen=True)
class PredictionInput:
    date: str
    store_id: int
    product_id: int
    promo: int = 0
    price: float | None = None
    inventory_on_hand: int = 0


def ensure_model_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> None:
    if get_production_model_version(DEFAULT_REGISTRY_DIR) is not None:
        return

    result = run_training_job(
        training_config=TrainingConfig(artifacts_dir=DEFAULT_ARTIFACTS_DIR),
    )
    registered = register_model_version(
        model_path=Path(result["model_path"]),
        metadata_path=Path(result["metadata_path"]),
        metrics_path=Path(result["metrics_path"]),
        registry_dir=DEFAULT_REGISTRY_DIR,
    )
    promote_model_to_production(registered.version, registry_dir=DEFAULT_REGISTRY_DIR)


def load_production_model_version() -> ModelVersion:
    ensure_model_artifact(DEFAULT_MODEL_PATH)
    production = get_production_model_version(DEFAULT_REGISTRY_DIR)
    if production is None:
        raise FileNotFoundError("Production model is not available in registry")
    return production


def load_model() -> Any:
    production = load_production_model_version()
    return joblib.load(production.model_path)


def load_model_metadata() -> dict[str, Any]:
    production = load_production_model_version()
    return json.loads(production.metadata_path.read_text(encoding="utf-8"))


def load_training_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    production = get_production_model_version(DEFAULT_REGISTRY_DIR)
    if production is not None:
        return json.loads(production.metrics_path.read_text(encoding="utf-8"))

    if not metrics_path.exists():
        ensure_model_artifact(DEFAULT_MODEL_PATH)
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def build_serving_record(
    request: PredictionInput,
    data_config: DataConfig | None = None,
) -> pd.DataFrame:
    data_config = data_config or DataConfig()
    products = generate_products(data_config)
    stores = generate_stores(data_config)

    product = products[products["product_id"] == request.product_id]
    if product.empty:
        raise ValueError(f"Unknown product_id: {request.product_id}")

    store = stores[stores["store_id"] == request.store_id]
    if store.empty:
        raise ValueError(f"Unknown store_id: {request.store_id}")

    product_row = product.iloc[0].to_dict()
    store_row = store.iloc[0].to_dict()
    promo = int(request.promo)
    price = request.price
    if price is None:
        price = float(product_row["base_price"]) * (0.9 if promo else 1.0)

    record = {
        "date": request.date,
        "store_id": request.store_id,
        "product_id": request.product_id,
        "promo": promo,
        "price": float(price),
        "inventory_on_hand": int(request.inventory_on_hand),
        **product_row,
        **store_row,
    }
    return pd.DataFrame([record])


def predict_demand(request: PredictionInput) -> dict[str, Any]:
    model = load_model()
    metadata = load_model_metadata()
    production = load_production_model_version()
    feature_frame = build_feature_matrix(build_serving_record(request))

    predicted_demand = float(np.asarray(model.predict(feature_frame), dtype=float)[0])
    predicted_demand = max(0.0, predicted_demand)

    business_context = metadata.get("business_context", {})
    safety_multiplier = float(business_context.get("safety_stock_multiplier", 1.2))
    recommended_stock = int(math.ceil(predicted_demand * safety_multiplier))
    current_inventory = int(request.inventory_on_hand)
    reorder_units = max(0, recommended_stock - current_inventory)

    return {
        "date": request.date,
        "store_id": request.store_id,
        "product_id": request.product_id,
        "predicted_demand_units": round(predicted_demand, 3),
        "recommended_stock": recommended_stock,
        "current_inventory": current_inventory,
        "reorder_units": reorder_units,
        "safety_stock_multiplier": safety_multiplier,
        "model_type": metadata.get("model_type", "sklearn.pipeline.Pipeline"),
        "model_version": production.version,
    }
