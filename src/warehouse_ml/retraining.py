from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"


@dataclass(frozen=True)
class RetrainingSignals:
    should_retrain: bool
    reasons: list[str]
    receipts_since_training: int
    s3_data_ready: bool
    accuracy_proxy: float | None
    model_expires_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _read_metrics(metrics_path: Path) -> dict[str, Any]:
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def collect_retraining_signals(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    now: datetime | None = None,
) -> RetrainingSignals:
    now = now or datetime.now(timezone.utc)
    metrics = _read_metrics(metrics_path)

    receipts_since_training = int(os.getenv("WAREHOUSE_RECEIPTS_SINCE_TRAINING", "0"))
    s3_data_ready = _env_bool("WAREHOUSE_S3_DATA_READY", default=False)

    env_accuracy = os.getenv("WAREHOUSE_MODEL_ACCURACY_PROXY")
    if env_accuracy is not None:
        accuracy_proxy = float(env_accuracy)
    elif "mape" in metrics:
        accuracy_proxy = max(0.0, 1.0 - float(metrics["mape"]))
    else:
        accuracy_proxy = None

    model_expires_at_value = os.getenv("WAREHOUSE_MODEL_EXPIRES_AT")
    model_expires_at = _parse_datetime(model_expires_at_value)

    reasons: list[str] = []
    if receipts_since_training > 10_000_000 and s3_data_ready:
        reasons.append("more_than_10m_receipts_uploaded_to_s3")

    if accuracy_proxy is not None and accuracy_proxy < 0.85:
        reasons.append("accuracy_proxy_below_0_85")

    if model_expires_at is not None and model_expires_at <= now + timedelta(hours=1):
        reasons.append("model_expires_within_1_hour")

    return RetrainingSignals(
        should_retrain=bool(reasons),
        reasons=reasons,
        receipts_since_training=receipts_since_training,
        s3_data_ready=s3_data_ready,
        accuracy_proxy=accuracy_proxy,
        model_expires_at=model_expires_at.isoformat() if model_expires_at else None,
    )
