"""Refresh the Redis blacklist from labeled historical transactions."""

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="blacklist_daily_refresh",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    description="Add previously labeled accounts to the Redis blacklist",
    schedule="0 0 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["fraud-detection", "redis"],
) as dag:
    BashOperator(
        task_id="reload_blacklist_into_redis",
        bash_command=(
            "docker exec -w /app blacklist_loader spark-submit "
            "--master 'local[2]' --driver-memory 600m jobs/blacklist_loader.py"
        ),
        execution_timeout=timedelta(minutes=30),
    )

