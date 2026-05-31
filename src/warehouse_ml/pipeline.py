from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from warehouse_ml.data import DataConfig, generate_orders, validate_orders
from warehouse_ml.features import build_features, split_by_date
from warehouse_ml.model import RidgeDemandModel


@dataclass(frozen=True)
class PipelineConfig:
    artifacts_dir: Path = Path("artifacts")
    validation_fraction: float = 0.2
    model_alpha: float = 1.0
    mape_threshold: float = 0.20
    safety_stock_multiplier: float = 1.20
    use_log_target: bool = True


def mean_absolute_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def root_mean_squared_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mean_absolute_percentage_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.maximum(np.abs(actual), 1.0)
    return float(np.mean(np.abs(actual - predicted) / denominator))


def calculate_stock_metrics(validation: pd.DataFrame, predictions: np.ndarray, safety_multiplier: float) -> dict[str, float]:
    recommended_stock = np.ceil(predictions * safety_multiplier)
    actual_demand = validation["demand_units"].to_numpy(dtype=float)
    current_inventory = validation["inventory_on_hand"].to_numpy(dtype=float)

    baseline_stockout_rate = float(np.mean(current_inventory < actual_demand))
    recommended_stockout_rate = float(np.mean(recommended_stock < actual_demand))
    overstock_units = float(np.mean(np.maximum(recommended_stock - actual_demand, 0)))
    service_level = float(np.sum(np.minimum(recommended_stock, actual_demand)) / max(np.sum(actual_demand), 1.0))

    return {
        "baseline_stockout_rate": baseline_stockout_rate,
        "recommended_stockout_rate": recommended_stockout_rate,
        "average_overstock_units": overstock_units,
        "service_level": service_level,
    }


def run_training_pipeline(
    data_config: DataConfig | None = None,
    pipeline_config: PipelineConfig | None = None,
) -> dict[str, Any]:
    data_config = data_config or DataConfig()
    pipeline_config = pipeline_config or PipelineConfig()
    artifacts_dir = pipeline_config.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    orders = generate_orders(data_config)
    validate_orders(orders)

    train_orders, validation_orders = split_by_date(
        orders,
        validation_fraction=pipeline_config.validation_fraction,
    )

    train_features, train_target = build_features(train_orders)
    validation_features, validation_target = build_features(validation_orders)
    validation_features = validation_features.reindex(columns=train_features.columns, fill_value=0.0)

    train_target_for_model = (
        pd.Series(np.log1p(train_target), index=train_target.index)
        if pipeline_config.use_log_target
        else train_target
    )

    model = RidgeDemandModel.fit(
        train_features,
        train_target_for_model,
        alpha=pipeline_config.model_alpha,
    )
    raw_predictions = model.predict(validation_features)
    predictions = np.expm1(raw_predictions) if pipeline_config.use_log_target else raw_predictions
    predictions = np.clip(predictions, a_min=0, a_max=None)
    actual = validation_target.to_numpy(dtype=float)

    metrics = {
        "mae": mean_absolute_error(actual, predictions),
        "rmse": root_mean_squared_error(actual, predictions),
        "mape": mean_absolute_percentage_error(actual, predictions),
        "mape_threshold": pipeline_config.mape_threshold,
        "model_is_publishable": bool(
            mean_absolute_percentage_error(actual, predictions) <= pipeline_config.mape_threshold
        ),
        "train_rows": int(len(train_orders)),
        "validation_rows": int(len(validation_orders)),
        "feature_count": int(len(train_features.columns)),
        "data_config": asdict(data_config),
    }
    metrics.update(
        calculate_stock_metrics(
            validation_orders,
            predictions,
            pipeline_config.safety_stock_multiplier,
        )
    )

    model_path = artifacts_dir / "model.json"
    metrics_path = artifacts_dir / "metrics.json"
    predictions_path = artifacts_dir / "validation_predictions.csv"

    model_payload = {
        **model.to_dict(),
        "business_context": {
            "task": "daily_demand_forecast",
            "recommendation_rule": "recommended_stock = ceil(prediction * safety_stock_multiplier)",
            "safety_stock_multiplier": pipeline_config.safety_stock_multiplier,
            "target_transform": "log1p" if pipeline_config.use_log_target else "none",
        },
    }

    model_path.write_text(json.dumps(model_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    prediction_frame = validation_orders[
        ["date", "store_id", "product_id", "demand_units", "units_sold", "inventory_on_hand"]
    ].copy()
    prediction_frame["predicted_demand_units"] = predictions.round(3)
    prediction_frame["recommended_stock"] = np.ceil(
        predictions * pipeline_config.safety_stock_multiplier
    ).astype(int)
    prediction_frame.to_csv(predictions_path, index=False)

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "metrics": metrics,
    }
