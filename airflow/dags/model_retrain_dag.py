"""Evaluate and publish the same model bundle used by the streaming consumer."""

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="model_weekly_retrain",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    description="Evaluate, log to MLflow and publish source-specific streaming models",
    schedule="0 2 * * 0",
    catchup=False,
    max_active_runs=1,
    tags=["fraud-detection", "mlflow"],
) as dag:
    paysim = BashOperator(
        task_id="publish_paysim",
        bash_command=(
            "docker exec -w /app trainer sh -ec '"
            "python -m scripts.benchmark_fraud paysim --input data/paysim.csv "
            '--mlflow-uri "$MLFLOW_TRACKING_URI"\''
        ),
        execution_timeout=timedelta(minutes=30),
    )
    ecommerce = BashOperator(
        task_id="publish_ecommerce",
        bash_command=(
            "docker exec -w /app trainer sh -ec '"
            "python -m scripts.benchmark_fraud ecommerce --input data/Fraud_Data.csv "
            '--mlflow-uri "$MLFLOW_TRACKING_URI"\''
        ),
        execution_timeout=timedelta(minutes=20),
    )
    paysim >> ecommerce
