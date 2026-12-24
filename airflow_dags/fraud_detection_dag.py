"""Airflow job: check the loan files, build features, then train and test the model.

Set MICROLOAN_HOME to this repository and MICROLOAN_SOURCE to the CSV pattern.
"""

import glob
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2
    from airflow.decorators import dag, task

HOME = Path(os.environ.get("MICROLOAN_HOME", Path(__file__).resolve().parents[1]))
SOURCE = os.environ.get("MICROLOAN_SOURCE", str(HOME / "data" / "raw" / "*.csv"))
OUTPUT = HOME / "output"
sys.path.insert(0, str(HOME))


@dag(
    dag_id="microloan_risk",
    description="Find small loans that are likely to go unpaid",
    schedule="@weekly",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["loans", "xgboost"],
)
def microloan_risk():
    @task
    def check_files() -> int:
        files = glob.glob(SOURCE)
        if not files:
            raise FileNotFoundError(f"No loan files match {SOURCE}")
        return len(files)

    @task
    def build_features(file_count: int) -> dict:
        from src.features import build

        summary = build(SOURCE, OUTPUT / "small_loans.parquet")
        if summary["loans_in_range"] == 0:
            raise ValueError(f"No loans in range in {file_count} files")
        return summary

    @task
    def train_and_test(summary: dict) -> dict:
        import pandas as pd

        from src.model import evaluate, save

        model, results = evaluate(pd.read_parquet(OUTPUT / "small_loans.parquet"))
        save(model, {"data": summary, **results}, OUTPUT)
        return results["held_back_at_random"]

    @task
    def check_quality(result: dict) -> None:
        """Stop the run if the new model is much worse than expected."""
        print(json.dumps(result, indent=2))
        if result["roc_auc"] < 0.8:
            raise ValueError(f"ROC AUC fell to {result['roc_auc']}")

    check_quality(train_and_test(build_features(check_files())))


microloan_risk()
