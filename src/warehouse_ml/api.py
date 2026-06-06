from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from prometheus_client import Gauge
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from warehouse_ml.serving import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    PredictionInput,
    ensure_model_artifact,
    load_training_metrics,
    predict_demand,
)


def _metric_value(name: str, default: float = 0.0) -> float:
    metrics = load_training_metrics()
    return float(metrics.get(name, default))


MODEL_MAPE = Gauge(
    "warehouse_model_mape",
    "Mean absolute percentage error on validation data.",
)
MODEL_PUBLISHABLE = Gauge(
    "warehouse_model_publishable",
    "Whether model passed the publish threshold.",
)
RECOMMENDED_STOCKOUT_RATE = Gauge(
    "warehouse_recommended_stockout_rate",
    "Stockout proxy after ML recommendation.",
)
SERVICE_LEVEL = Gauge(
    "warehouse_service_level",
    "Service level proxy on validation data.",
)

MODEL_MAPE.set_function(lambda: _metric_value("mape"))
MODEL_PUBLISHABLE.set_function(lambda: _metric_value("model_is_publishable"))
RECOMMENDED_STOCKOUT_RATE.set_function(lambda: _metric_value("recommended_stockout_rate"))
SERVICE_LEVEL.set_function(lambda: _metric_value("service_level"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    ensure_model_artifact(DEFAULT_MODEL_PATH)
    yield


app = FastAPI(
    title="Warehouse Stock ML API",
    version="0.1.0",
    description="Demand forecast and recommended stock service for a retail warehouse ML system.",
    lifespan=lifespan,
)
Instrumentator().instrument(app).expose(app)


class PredictionRequest(BaseModel):
    date: str = Field(..., examples=["2026-06-01"])
    store_id: int = Field(..., ge=1, examples=[1])
    product_id: int = Field(..., ge=1, examples=[1])
    promo: int = Field(0, ge=0, le=1)
    price: float | None = Field(None, gt=0)
    inventory_on_hand: int = Field(0, ge=0)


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
        "model_version": result["model_version"],
    }


@app.post("/recommend-stock")
def recommend_stock(request: PredictionRequest) -> dict[str, Any]:
    try:
        return predict_demand(PredictionInput(**request.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
