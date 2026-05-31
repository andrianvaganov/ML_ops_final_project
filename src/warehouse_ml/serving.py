from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from warehouse_ml.data import DataConfig, generate_products, generate_stores
from warehouse_ml.features import build_feature_matrix
from warehouse_ml.model import RidgeDemandModel
from warehouse_ml.pipeline import PipelineConfig, run_training_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "model.json"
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
    if model_path.exists():
        return

    run_training_pipeline(
        pipeline_config=PipelineConfig(artifacts_dir=model_path.parent),
    )


def load_model_payload(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    ensure_model_artifact(model_path)
    return json.loads(model_path.read_text(encoding="utf-8"))


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> RidgeDemandModel:
    payload = load_model_payload(model_path)
    return RidgeDemandModel.from_dict(payload)


def load_training_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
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


def predict_demand(
    request: PredictionInput,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    model_payload = load_model_payload(model_path)
    model = RidgeDemandModel.from_dict(model_payload)
    feature_frame = build_feature_matrix(build_serving_record(request))
    feature_frame = feature_frame.reindex(columns=model.feature_names, fill_value=0.0)

    raw_prediction = model.predict(feature_frame)[0]
    target_transform = model_payload.get("business_context", {}).get("target_transform", "none")
    predicted_demand = float(np.expm1(raw_prediction)) if target_transform == "log1p" else float(raw_prediction)
    predicted_demand = max(0.0, predicted_demand)

    safety_multiplier = float(
        model_payload.get("business_context", {}).get("safety_stock_multiplier", 1.2)
    )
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
        "model_type": model_payload.get("model_type", "unknown"),
    }
