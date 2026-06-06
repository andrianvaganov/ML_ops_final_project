from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_DIR = PROJECT_ROOT / "registry"


@dataclass(frozen=True)
class ModelVersion:
    version: str
    model_path: Path
    metadata_path: Path
    metrics_path: Path


def _utc_version() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def register_model_version(
    *,
    model_path: Path,
    metadata_path: Path,
    metrics_path: Path,
    registry_dir: Path = DEFAULT_REGISTRY_DIR,
    version: str | None = None,
) -> ModelVersion:
    version = version or _utc_version()
    version_dir = registry_dir / "models" / version
    version_dir.mkdir(parents=True, exist_ok=True)

    registered_model_path = version_dir / "model.joblib"
    registered_metadata_path = version_dir / "metadata.json"
    registered_metrics_path = version_dir / "metrics.json"

    shutil.copyfile(model_path, registered_model_path)
    shutil.copyfile(metadata_path, registered_metadata_path)
    shutil.copyfile(metrics_path, registered_metrics_path)

    index_path = registry_dir / "index.json"
    index = _read_json(index_path, {"versions": []})
    index["versions"] = [
        item for item in index.get("versions", []) if item.get("version") != version
    ]
    index["versions"].append(
        {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_path": str(registered_model_path),
            "metadata_path": str(registered_metadata_path),
            "metrics_path": str(registered_metrics_path),
        }
    )
    _write_json(index_path, index)

    return ModelVersion(
        version=version,
        model_path=registered_model_path,
        metadata_path=registered_metadata_path,
        metrics_path=registered_metrics_path,
    )


def promote_model_to_production(
    version: str,
    registry_dir: Path = DEFAULT_REGISTRY_DIR,
) -> dict[str, Any]:
    version_dir = registry_dir / "models" / version
    model_path = version_dir / "model.joblib"
    metadata_path = version_dir / "metadata.json"
    metrics_path = version_dir / "metrics.json"

    missing = [path for path in [model_path, metadata_path, metrics_path] if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Model version {version} is incomplete: {missing_text}")

    production = {
        "version": version,
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "metrics_path": str(metrics_path),
    }
    _write_json(registry_dir / "production.json", production)
    return production


def get_production_model_version(
    registry_dir: Path = DEFAULT_REGISTRY_DIR,
) -> ModelVersion | None:
    production_path = registry_dir / "production.json"
    if not production_path.exists():
        return None

    production = _read_json(production_path, {})
    model_path = Path(production["model_path"])
    metadata_path = Path(production["metadata_path"])
    metrics_path = Path(production["metrics_path"])

    if not model_path.exists() or not metadata_path.exists() or not metrics_path.exists():
        return None

    return ModelVersion(
        version=production["version"],
        model_path=model_path,
        metadata_path=metadata_path,
        metrics_path=metrics_path,
    )
