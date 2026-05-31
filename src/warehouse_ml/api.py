from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from warehouse_ml.serving import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    PredictionInput,
    ensure_model_artifact,
    load_training_metrics,
    predict_demand,
)


app = FastAPI(
    title="Warehouse Stock ML API",
    version="0.1.0",
    description="Demand forecast and recommended stock service for a retail warehouse ML system.",
)


class PredictionRequest(BaseModel):
    date: str = Field(..., examples=["2026-06-01"])
    store_id: int = Field(..., ge=1, examples=[1])
    product_id: int = Field(..., ge=1, examples=[1])
    promo: int = Field(0, ge=0, le=1)
    price: float | None = Field(None, gt=0)
    inventory_on_hand: int = Field(0, ge=0)


@app.on_event("startup")
def startup() -> None:
    ensure_model_artifact(DEFAULT_MODEL_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_available": Path(DEFAULT_MODEL_PATH).exists(),
        "metrics_available": Path(DEFAULT_METRICS_PATH).exists(),
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    try:
        result = predict_demand(PredictionInput(**request.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "date": result["date"],
        "store_id": result["store_id"],
        "product_id": result["product_id"],
        "predicted_demand_units": result["predicted_demand_units"],
        "model_type": result["model_type"],
    }


@app.post("/recommend-stock")
def recommend_stock(request: PredictionRequest) -> dict[str, Any]:
    try:
        return predict_demand(PredictionInput(**request.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    training_metrics = load_training_metrics()
    lines = [
        "# HELP warehouse_model_mape Mean absolute percentage error on validation data.",
        "# TYPE warehouse_model_mape gauge",
        f"warehouse_model_mape {training_metrics.get('mape', 0)}",
        "# HELP warehouse_model_publishable Whether model passed the publish threshold.",
        "# TYPE warehouse_model_publishable gauge",
        f"warehouse_model_publishable {int(bool(training_metrics.get('model_is_publishable', False)))}",
        "# HELP warehouse_recommended_stockout_rate Stockout proxy after ML recommendation.",
        "# TYPE warehouse_recommended_stockout_rate gauge",
        f"warehouse_recommended_stockout_rate {training_metrics.get('recommended_stockout_rate', 0)}",
        "# HELP warehouse_service_level Service level proxy on validation data.",
        "# TYPE warehouse_service_level gauge",
        f"warehouse_service_level {training_metrics.get('service_level', 0)}",
    ]
    return "\n".join(lines) + "\n"
