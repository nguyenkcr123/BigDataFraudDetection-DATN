"""Compact the Delta tables after streaming initializes the Lakehouse."""

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="delta_daily_compaction",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    description="Compact Delta tables and retain at least 168 hours of data files",
    schedule="0 3 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["fraud-detection", "delta-lake", "maintenance"],
) as dag:
    previous = None
    for table in ("transactions", "fraud_transactions"):
        task = BashOperator(
            task_id=f"maintain_{table}",
            bash_command=(
                "docker exec -w /app trainer spark-submit --master 'local[2]' "
                f"--driver-memory 768m jobs/delta_maintenance.py {table}"
            ),
            execution_timeout=timedelta(minutes=40),
        )
        if previous:
            previous >> task
        previous = task

