"""Incrementally synchronize PostgreSQL OLTP tables into the Microsoft SQL Server Reporting Data Warehouse."""

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="mssql_reporting_sync",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    description="Incremental & idempotent watermark sync from PostgreSQL (shop) to SQL Server (FraudDetectionDW)",
    schedule="*/15 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["fraud-detection", "mssql", "reporting"],
) as dag:
    init_warehouse = BashOperator(
        task_id="init_mssql_warehouse",
        bash_command=(
            "docker exec -w /app trainer "
            "python -m scripts.mssql_reporting_sync --init-only"
        ),
        execution_timeout=timedelta(minutes=10),
    )
    sync_and_verify = BashOperator(
        task_id="sync_postgres_to_mssql",
        bash_command=(
            "docker exec -w /app trainer "
            "python -m scripts.mssql_reporting_sync --sync-postgres --verify "
            "--report-output data/experiments/mssql_reporting_verification.json"
        ),
        execution_timeout=timedelta(minutes=20),
    )
    init_warehouse >> sync_and_verify
