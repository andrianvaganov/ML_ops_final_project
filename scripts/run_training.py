from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from warehouse_ml.pipeline import PipelineConfig, run_training_pipeline  # noqa: E402


def main() -> None:
    result = run_training_pipeline(
        pipeline_config=PipelineConfig(artifacts_dir=PROJECT_ROOT / "artifacts")
    )
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
    print(f"Model saved to: {result['model_path']}")
    print(f"Metrics saved to: {result['metrics_path']}")
    print(f"Predictions saved to: {result['predictions_path']}")


if __name__ == "__main__":
    main()
