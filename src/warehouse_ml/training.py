from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

from warehouse_ml.data import DataConfig, generate_orders, validate_orders
from warehouse_ml.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    split_by_date,
)
from warehouse_ml.pipeline import ModelPipelineConfig, build_model_pipeline


@dataclass(frozen=True)
class TrainingConfig:
    artifacts_dir: Path = Path("artifacts")
    validation_fraction: float = 0.2
    model_alpha: float = 1.0
    mape_threshold: float = 0.20
    safety_stock_multiplier: float = 1.20
    use_log_target: bool = True


def calculate_stock_metrics(
    validation: pd.DataFrame,
    predictions: np.ndarray,
    safety_multiplier: float,
) -> dict[str, float]:
    recommended_stock = np.ceil(predictions * safety_multiplier)
    actual_demand = validation["demand_units"].to_numpy(dtype=float)
    current_inventory = validation["inventory_on_hand"].to_numpy(dtype=float)

    baseline_stockout_rate = float(np.mean(current_inventory < actual_demand))
    recommended_stockout_rate = float(np.mean(recommended_stock < actual_demand))
    overstock_units = float(np.mean(np.maximum(recommended_stock - actual_demand, 0)))
    covered_demand = np.minimum(recommended_stock, actual_demand)
    service_level = float(np.sum(covered_demand) / max(np.sum(actual_demand), 1.0))

    return {
        "baseline_stockout_rate": baseline_stockout_rate,
        "recommended_stockout_rate": recommended_stockout_rate,
        "average_overstock_units": overstock_units,
        "service_level": service_level,
    }


def run_training_job(
    data_config: DataConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> dict[str, Any]:
    data_config = data_config or DataConfig()
    training_config = training_config or TrainingConfig()
    artifacts_dir = training_config.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    orders = generate_orders(data_config)
    validate_orders(orders)

    train_orders, validation_orders = split_by_date(
        orders,
        validation_fraction=training_config.validation_fraction,
    )

    train_features, train_target = build_features(train_orders)
    validation_features, validation_target = build_features(validation_orders)

    model = build_model_pipeline(
        ModelPipelineConfig(
            model_alpha=training_config.model_alpha,
            use_log_target=training_config.use_log_target,
        )
    )
    model.fit(train_features, train_target)

    predictions = np.asarray(model.predict(validation_features), dtype=float)
    predictions = np.clip(predictions, a_min=0, a_max=None)
    actual = validation_target.to_numpy(dtype=float)
    mape = float(mean_absolute_percentage_error(actual, predictions))

    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(root_mean_squared_error(actual, predictions)),
        "mape": mape,
        "mape_threshold": training_config.mape_threshold,
        "model_is_publishable": bool(mape <= training_config.mape_threshold),
        "train_rows": int(len(train_orders)),
        "validation_rows": int(len(validation_orders)),
        "feature_count": int(len(train_features.columns)),
        "data_config": asdict(data_config),
    }
    metrics.update(
        calculate_stock_metrics(
            validation_orders,
            predictions,
            training_config.safety_stock_multiplier,
        )
    )

    model_path = artifacts_dir / "model.joblib"
    metadata_path = artifacts_dir / "model.json"
    metrics_path = artifacts_dir / "metrics.json"
    predictions_path = artifacts_dir / "validation_predictions.csv"

    model_metadata = {
        "model_type": "sklearn.pipeline.Pipeline",
        "estimator": "Ridge",
        "target": "demand_units",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "business_context": {
            "task": "daily_demand_forecast",
            "recommendation_rule": "recommended_stock = ceil(prediction * safety_stock_multiplier)",
            "safety_stock_multiplier": training_config.safety_stock_multiplier,
            "target_transform": "log1p" if training_config.use_log_target else "none",
        },
    }

    joblib.dump(model, model_path)
    metadata_path.write_text(
        json.dumps(model_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    prediction_frame = validation_orders[
        ["date", "store_id", "product_id", "demand_units", "units_sold", "inventory_on_hand"]
    ].copy()
    prediction_frame["predicted_demand_units"] = predictions.round(3)
    prediction_frame["recommended_stock"] = np.ceil(
        predictions * training_config.safety_stock_multiplier
    ).astype(int)
    prediction_frame.to_csv(predictions_path, index=False)

    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "metrics": metrics,
    }
