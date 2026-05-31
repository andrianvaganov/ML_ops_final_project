from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from airflow.decorators import dag, task
from airflow.exceptions import AirflowSkipException


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dag(
    dag_id="warehouse_stock_continuous_training",
    description="Continuous training loop for warehouse stock prediction.",
    start_date=datetime(2026, 5, 30),
    schedule="@hourly",
    catchup=False,
    tags=["mlops", "continuous-training", "warehouse-stock"],
)
def warehouse_stock_continuous_training() -> None:
    @task
    def read_retraining_signals() -> dict[str, Any]:
        from warehouse_ml.retraining import collect_retraining_signals

        return collect_retraining_signals().to_dict()

    @task.branch
    def choose_training_path(signals: dict[str, Any]) -> str:
        if signals["should_retrain"]:
            return "run_training"
        return "skip_training"

    @task
    def skip_training(signals: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "skipped",
            "reason": "No retraining trigger is active.",
            "signals": signals,
        }

    @task
    def run_training() -> dict[str, Any]:
        from warehouse_ml.pipeline import PipelineConfig, run_training_pipeline

        result = run_training_pipeline(
            pipeline_config=PipelineConfig(artifacts_dir=PROJECT_ROOT / "artifacts")
        )
        return {
            "status": "trained",
            "model_path": result["model_path"],
            "metrics_path": result["metrics_path"],
            "predictions_path": result["predictions_path"],
            "metrics": result["metrics"],
        }

    @task
    def evaluate_candidate(training_result: dict[str, Any]) -> dict[str, Any]:
        metrics = training_result["metrics"]
        if not metrics.get("model_is_publishable", False):
            raise AirflowSkipException(
                f"Candidate model failed quality gate: MAPE={metrics.get('mape')}"
            )
        return training_result

    @task
    def register_candidate(evaluation_result: dict[str, Any]) -> dict[str, Any]:
        registry_dir = PROJECT_ROOT / "registry"
        registry_dir.mkdir(parents=True, exist_ok=True)

        candidate_model = registry_dir / "candidate_model.json"
        candidate_metrics = registry_dir / "candidate_metrics.json"

        shutil.copyfile(evaluation_result["model_path"], candidate_model)
        candidate_metrics.write_text(
            json.dumps(evaluation_result["metrics"], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        return {
            **evaluation_result,
            "candidate_model_path": str(candidate_model),
            "candidate_metrics_path": str(candidate_metrics),
        }

    @task
    def deploy_candidate(registry_result: dict[str, Any]) -> dict[str, Any]:
        production_model = PROJECT_ROOT / "artifacts" / "production_model.json"
        shutil.copyfile(registry_result["candidate_model_path"], production_model)

        deployment_marker = PROJECT_ROOT / "artifacts" / "deployment.json"
        deployment = {
            "status": "deployed",
            "deployed_at": datetime.utcnow().isoformat() + "Z",
            "production_model_path": str(production_model),
            "metrics": registry_result["metrics"],
        }
        deployment_marker.write_text(
            json.dumps(deployment, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return deployment

    signals = read_retraining_signals()
    selected_path = choose_training_path(signals)
    skipped = skip_training(signals)
    trained = run_training()
    evaluated = evaluate_candidate(trained)
    registered = register_candidate(evaluated)
    deployed = deploy_candidate(registered)

    selected_path >> [skipped, trained]
    trained >> evaluated >> registered >> deployed


warehouse_stock_continuous_training()
