"""Incremental & idempotent ETL sync from PostgreSQL OLTP (schema shop) to Microsoft SQL Server Reporting Data Warehouse (FraudDetectionDW)."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INIT_SQL = ROOT_DIR / "docker" / "mssql-init.sql"
DEFAULT_DB_NAME = "FraudDetectionDW"

TRANSACTION_SYNC_COLUMNS: tuple[str, ...] = (
    "id", "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    "dataset_source", "replay_id", "replay_sequence", "published_at_ms",
    "delivery_id", "model_version", "ingested_at", "stored_at",
    "balance_diff_orig", "balance_diff_dest", "is_transfer_or_cashout",
    "amount_to_balance_ratio", "blacklist_flag", "rule_fraud_flag",
    "model_score", "autoencoder_score", "model_fraud_flag", "autoencoder_flag",
    "is_fraud_detected", "account_age_seconds", "device_previous_purchases",
    "traffic_source", "browser", "checkout_transaction_id", "transaction_time",
    "shipping_distance_km", "avs_match", "cvv_result", "three_ds_flag",
)

REVIEW_SYNC_COLUMNS: tuple[str, ...] = (
    "id", "transaction_id", "decision", "note", "reviewed_by", "recorded_at",
)

AUDIT_SYNC_COLUMNS: tuple[str, ...] = (
    "id", "timestamp", "client_ip", "method", "endpoint",
    "status_code", "user_agent", "api_key_hash",
)

TABLE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("transactions", TRANSACTION_SYNC_COLUMNS),
    ("fraud_transactions", TRANSACTION_SYNC_COLUMNS),
    ("alert_review_events", REVIEW_SYNC_COLUMNS),
    ("audit_log", AUDIT_SYNC_COLUMNS),
)


def split_tsql_batches(sql_text: str) -> list[str]:
    """Split a T-SQL script into executable batches separated by standalone GO lines."""
    raw_batches = re.split(r"(?im)^\s*GO\s*;?\s*$", sql_text)
    batches: list[str] = []
    for chunk in raw_batches:
        lines = [
            line for line in chunk.splitlines()
            if line.strip() and not line.strip().startswith("--")
        ]
        if lines and not re.match(r"(?im)^\s*USE\s+\[?[\w]+\]?\s*;?\s*$", "\n".join(lines)):
            batches.append(chunk.strip())
    return batches


def _select_odbc_driver(preferred: str | None = None) -> str:
    import pyodbc

    installed = list(pyodbc.drivers())
    if preferred and preferred in installed:
        return preferred
    for candidate in (
        "ODBC Driver 18 for SQL Server",
        "ODBC Driver 17 for SQL Server",
        "SQL Server Native Client 11.0",
        "SQL Server",
    ):
        if candidate in installed:
            return candidate
    if installed:
        for drv in installed:
            if "sql server" in drv.lower():
                return drv
    raise RuntimeError("Không tìm thấy Microsoft ODBC Driver cho SQL Server trên máy.")


def resolve_mssql_config(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Resolve SQL Server connection parameters for either Windows local instance or Docker container."""
    source = env if env is not None else os.environ
    server = source.get("MSSQL_SERVER", "").strip()
    host = source.get("MSSQL_HOST", "").strip()
    port = int(source.get("MSSQL_PORT", "1433"))
    if not server:
        if host:
            server = f"{host},{port}" if port else host
        else:
            server = r"localhost\SQLEXPRESS"
    user = source.get("MSSQL_USER", "").strip()
    password = source.get("MSSQL_PASSWORD", "").strip()
    trusted_raw = source.get("MSSQL_TRUSTED_CONNECTION", "").strip().lower()
    if trusted_raw in {"1", "true", "yes"}:
        trusted = True
    elif trusted_raw in {"0", "false", "no"}:
        trusted = False
    else:
        trusted = not bool(user)
    return {
        "server": server,
        "host": host or server.split(",")[0],
        "port": port,
        "database": source.get("MSSQL_DB", DEFAULT_DB_NAME).strip() or DEFAULT_DB_NAME,
        "user": user,
        "password": password,
        "trusted": trusted,
        "driver_pref": source.get("MSSQL_DRIVER", "auto").strip().lower(),
        "odbc_driver": source.get("MSSQL_ODBC_DRIVER", "").strip() or None,
    }


def connect_mssql(
    database: str | None = None,
    autocommit: bool = False,
    config: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    """Return (connection, driver_kind) using pyodbc or pymssql."""
    cfg = config or resolve_mssql_config()
    target_db = database or cfg["database"]
    pref = cfg["driver_pref"]

    errors: list[str] = []
    if pref in {"auto", "pyodbc"}:
        try:
            import pyodbc

            odbc_drv = _select_odbc_driver(cfg["odbc_driver"])
            parts = [
                f"DRIVER={{{odbc_drv}}}",
                f"SERVER={cfg['server']}",
                f"DATABASE={target_db}",
            ]
            if cfg["trusted"]:
                parts.append("Trusted_Connection=yes")
            else:
                parts.append(f"UID={cfg['user']}")
                parts.append(f"PWD={cfg['password']}")
            if "18" in odbc_drv or "17" in odbc_drv:
                parts.append("TrustServerCertificate=yes")
            conn = pyodbc.connect(";".join(parts) + ";", autocommit=autocommit, timeout=10)
            conn.add_output_converter(-155, lambda raw: raw.decode("utf-16-le", errors="ignore") if isinstance(raw, bytes) else str(raw))
            return conn, "pyodbc"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"pyodbc: {exc}")
            if pref == "pyodbc":
                raise

    if pref in {"auto", "pymssql"}:
        try:
            import pymssql

            conn = pymssql.connect(
                server=cfg["host"],
                port=cfg["port"],
                user=cfg["user"] or None,
                password=cfg["password"] or None,
                database=target_db,
                autocommit=autocommit,
                login_timeout=10,
            )
            return conn, "pymssql"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"pymssql: {exc}")
            if pref == "pymssql":
                raise

    raise RuntimeError("Không thể kết nối SQL Server (" + " | ".join(errors) + ")")


def connect_postgres(env: dict[str, str] | None = None):
    """Connect to PostgreSQL OLTP database (supports both Docker service name and host localhost:5433)."""
    import psycopg2

    source = env if env is not None else os.environ
    pg_url = source.get("POSTGRES_URL") or source.get("DATABASE_URL")
    if pg_url:
        clean_url = pg_url.removeprefix("jdbc:")
        return psycopg2.connect(clean_url, connect_timeout=8)

    host = source.get("POSTGRES_HOST", "localhost")
    port = int(source.get("POSTGRES_PORT", "5433"))
    user = source.get("POSTGRES_USER", "fraud_user")
    password = source.get("POSTGRES_PASSWORD", "fraud_pass_S3cur3!")
    dbname = source.get("POSTGRES_DB", "fraud_db")
    return psycopg2.connect(
        host=host, port=port, user=user, password=password, dbname=dbname, connect_timeout=8
    )


def _placeholder(driver_kind: str) -> str:
    return "?" if driver_kind == "pyodbc" else "%s"


def _clean_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if hasattr(val, "item") and callable(val.item):
        val = val.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
    return val


def initialize_mssql_warehouse(
    sql_path: Path = DEFAULT_INIT_SQL,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create FraudDetectionDW database, schema shop, tables, filtered indexes, views, and stored procedures."""
    cfg = config or resolve_mssql_config()
    db_name = cfg["database"]
    sql_text = sql_path.read_text(encoding="utf-8")
    if db_name != DEFAULT_DB_NAME:
        sql_text = sql_text.replace(DEFAULT_DB_NAME, db_name)
    batches = split_tsql_batches(sql_text)
    if not batches:
        raise ValueError(f"Tệp khởi tạo T-SQL rỗng: {sql_path}")

    master_conn, driver_kind = connect_mssql(database="master", autocommit=True, config=cfg)
    with closing(master_conn), closing(master_conn.cursor()) as cur:
        cur.execute(batches[0])

    dw_conn, driver_kind = connect_mssql(database=db_name, autocommit=True, config=cfg)
    executed = 1
    with closing(dw_conn), closing(dw_conn.cursor()) as cur:
        for batch in batches[1:]:
            cur.execute(batch)
            executed += 1

    logger.info("Đã khởi tạo kho báo cáo SQL Server [%s] (%d T-SQL batches, driver=%s)", db_name, executed, driver_kind)
    return {"database": db_name, "batches_executed": executed, "driver": driver_kind}


def get_watermark(cursor: Any, table_name: str, driver_kind: str) -> int:
    ph = _placeholder(driver_kind)
    cursor.execute(f"SELECT last_source_id FROM shop.sync_watermarks WHERE table_name = {ph}", (table_name,))
    row = cursor.fetchone()
    return int(row[0]) if row is not None else 0


def update_watermark(cursor: Any, table_name: str, last_id: int, added_rows: int, driver_kind: str) -> None:
    ph = _placeholder(driver_kind)
    sql = (
        f"MERGE shop.sync_watermarks AS tgt "
        f"USING (SELECT {ph} AS table_name, {ph} AS last_source_id, {ph} AS added_rows) AS src "
        f"ON tgt.table_name = src.table_name "
        f"WHEN MATCHED THEN UPDATE SET "
        f"  last_source_id = CASE WHEN src.last_source_id > tgt.last_source_id THEN src.last_source_id ELSE tgt.last_source_id END, "
        f"  rows_synced_total = tgt.rows_synced_total + src.added_rows, "
        f"  last_sync_at = SYSDATETIMEOFFSET() "
        f"WHEN NOT MATCHED THEN INSERT (table_name, last_source_id, rows_synced_total, last_sync_at) "
        f"  VALUES (src.table_name, src.last_source_id, src.added_rows, SYSDATETIMEOFFSET());"
    )
    cursor.execute(sql, (table_name, int(last_id), int(added_rows)))


def build_idempotent_insert_sql(table_name: str, columns: tuple[str, ...], driver_kind: str) -> str:
    """Build an idempotent T-SQL INSERT guarded against duplicate PK and filtered unique keys."""
    ph = _placeholder(driver_kind)
    quoted_cols = ", ".join(f"[{c}]" for c in columns)
    select_vals = ", ".join(f"{ph} AS [{c}]" for c in columns)

    guards = ["t.[id] = s.[id]"]
    if table_name == "transactions":
        guards.append(
            "(s.[replay_id] IS NOT NULL AND s.[replay_sequence] IS NOT NULL "
            "AND t.[replay_id] = s.[replay_id] AND t.[replay_sequence] = s.[replay_sequence])"
        )
        guards.append("(s.[delivery_id] IS NOT NULL AND t.[delivery_id] = s.[delivery_id])")
    where_clause = " OR ".join(guards)

    if table_name == "alert_review_events":
        extra_guard = " AND EXISTS (SELECT 1 FROM shop.transactions AS tx WHERE tx.[id] = s.[transaction_id])"
    else:
        extra_guard = ""

    return (
        f"INSERT INTO shop.{table_name} ({quoted_cols}) "
        f"SELECT {quoted_cols} FROM (SELECT {select_vals}) AS s "
        f"WHERE NOT EXISTS (SELECT 1 FROM shop.{table_name} AS t WHERE {where_clause}){extra_guard};"
    )


def upsert_rows(
    cursor: Any,
    table_name: str,
    columns: tuple[str, ...],
    rows: list[tuple[Any, ...]],
    driver_kind: str,
) -> int:
    """Idempotently insert a batch of rows into shop.<table_name> and return newly inserted row count."""
    if not rows:
        return 0
    sql = build_idempotent_insert_sql(table_name, columns, driver_kind)
    inserted = 0
    for raw in rows:
        cleaned = tuple(_clean_value(v) for v in raw)
        cursor.execute(sql, cleaned)
        if getattr(cursor, "rowcount", 0) and cursor.rowcount > 0:
            inserted += int(cursor.rowcount)
    return inserted


def _fetch_postgres_existing_columns(pg_cur: Any, table_name: str) -> set[str]:
    pg_cur.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'shop' AND table_name = %s",
        (table_name,),
    )
    return {r[0] for r in pg_cur.fetchall()}


def sync_postgres_to_mssql(
    batch_size: int = 500,
    config: dict[str, Any] | None = None,
    pg_conn: Any | None = None,
    ms_conn: Any | None = None,
    driver_kind: str | None = None,
) -> dict[str, Any]:
    """Incrementally sync shop tables from PostgreSQL OLTP to SQL Server FraudDetectionDW."""
    cfg = config or resolve_mssql_config()
    owns_pg = pg_conn is None
    owns_ms = ms_conn is None
    if owns_pg:
        pg_conn = connect_postgres()
    if owns_ms:
        ms_conn, driver_kind = connect_mssql(database=cfg["database"], autocommit=False, config=cfg)
    assert driver_kind is not None

    summary: dict[str, dict[str, int]] = {}
    try:
        with pg_conn.cursor() as pg_cur, closing(ms_conn.cursor()) as ms_cur:
            for table_name, columns in TABLE_SPECS:
                existing_pg_cols = _fetch_postgres_existing_columns(pg_cur, table_name)
                if not existing_pg_cols:
                    summary[table_name] = {"fetched": 0, "inserted": 0, "watermark": 0}
                    continue

                last_id = get_watermark(ms_cur, table_name, driver_kind)
                select_exprs = [
                    f'"{col}"' if col in existing_pg_cols else f'NULL AS "{col}"'
                    for col in columns
                ]
                fetched_total = 0
                inserted_total = 0
                max_seen_id = last_id

                while True:
                    pg_cur.execute(
                        f"SELECT {', '.join(select_exprs)} FROM shop.{table_name} "
                        f"WHERE id > %s ORDER BY id ASC LIMIT %s",
                        (max_seen_id, batch_size),
                    )
                    page = pg_cur.fetchall()
                    if not page:
                        break
                    added = upsert_rows(ms_cur, table_name, columns, page, driver_kind)
                    max_seen_id = int(page[-1][0])
                    fetched_total += len(page)
                    inserted_total += added
                    update_watermark(ms_cur, table_name, max_seen_id, added, driver_kind)
                    ms_conn.commit()

                summary[table_name] = {
                    "fetched": fetched_total,
                    "inserted": inserted_total,
                    "watermark": max_seen_id,
                }
                logger.info(
                    "Sync shop.%s -> SQL Server: fetched=%d, inserted=%d, watermark=%d",
                    table_name, fetched_total, inserted_total, max_seen_id,
                )
    finally:
        if owns_pg and pg_conn is not None:
            pg_conn.close()
        if owns_ms and ms_conn is not None:
            ms_conn.close()

    return {
        "mode": "postgres_to_mssql",
        "database": cfg["database"],
        "driver": driver_kind,
        "synced_at_utc": datetime.now(timezone.utc).isoformat(),
        "tables": summary,
    }


def seed_demo_dataset_to_mssql(
    csv_path: Path | None = None,
    limit: int = 1500,
    replay_id: str = "mssql-dw-demo-01",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score real PaySim demo/test transactions and load them idempotently into SQL Server FraudDetectionDW."""
    import pandas as pd
    from scripts.fraud_features import full_drain_rule, scores

    cfg = config or resolve_mssql_config()
    if csv_path is None:
        candidate_test = ROOT_DIR / "data" / "experiments" / "paysim_test.csv"
        candidate_demo = ROOT_DIR / "data" / "demo_paysim.csv"
        csv_path = candidate_test if candidate_test.exists() else candidate_demo
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu demo: {csv_path}")

    df = pd.read_csv(csv_path, nrows=limit)
    model_version = "rule-full-drain-fallback"
    bundle_path = ROOT_DIR / "data" / "experiments" / "paysim.joblib"
    rf_scores = None
    ae_scores = None
    threshold = 0.5
    ae_threshold = 1.0

    if bundle_path.exists():
        try:
            import joblib

            bundle = joblib.load(bundle_path)
            pred = scores(bundle, df)
            rf_scores = pred["random_forest"]
            ae_scores = pred["autoencoder"]
            threshold = float(bundle.get("threshold", 0.5))
            ae_threshold = float(bundle.get("autoencoder_threshold", 1.0))
            model_version = str(bundle.get("version", "paysim-rf-bundle"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dùng luật full_drain_rule để chấm demo do khác phiên bản sklearn (%s)", exc)

    rule_flags = full_drain_rule(df).astype(int).to_numpy()
    if rf_scores is not None and ae_scores is not None:
        model_flags = (rf_scores >= threshold).astype(int)
        ae_flags = (ae_scores >= ae_threshold).astype(int)
        detected_flags = model_flags
    else:
        rf_scores = rule_flags.astype(float)
        ae_scores = rule_flags.astype(float) * 0.5
        model_flags = rule_flags
        ae_flags = [0] * len(df)
        detected_flags = rule_flags

    base_time = datetime(2026, 12, 8, 8, 0, 0)
    tx_rows: list[tuple[Any, ...]] = []
    fraud_rows: list[tuple[Any, ...]] = []
    alert_ids: list[tuple[int, int]] = []

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        tx_id = 1_000_000 + idx
        amt = float(row.amount)
        old_org = float(row.oldbalanceOrg)
        new_org = float(row.newbalanceOrig)
        old_dst = float(row.oldbalanceDest)
        new_dst = float(row.newbalanceDest)
        tx_type = str(row.type)
        is_fraud = int(getattr(row, "isFraud", 0))
        is_flagged = int(getattr(row, "isFlaggedFraud", 0))
        ingested = base_time + timedelta(seconds=idx * 2)
        stored = ingested.replace(tzinfo=timezone.utc)
        is_tc = 1 if tx_type in {"TRANSFER", "CASH_OUT"} else 0
        ratio = (amt / old_org) if old_org > 0 else 0.0
        detected = int(detected_flags[idx - 1])

        record = (
            tx_id,
            int(getattr(row, "step", 1)),
            tx_type,
            amt,
            str(row.nameOrig),
            old_org,
            new_org,
            str(row.nameDest),
            old_dst,
            new_dst,
            is_fraud,
            is_flagged,
            "paysim",
            replay_id,
            idx,
            int(stored.timestamp() * 1000),
            f"{replay_id}:{idx}",
            model_version,
            ingested,
            stored,
            old_org - new_org,
            new_dst - old_dst,
            is_tc,
            ratio,
            0,
            int(rule_flags[idx - 1]),
            float(rf_scores[idx - 1]),
            float(ae_scores[idx - 1]),
            int(model_flags[idx - 1]),
            int(ae_flags[idx - 1]),
            detected,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        tx_rows.append(record)
        if detected == 1:
            fraud_rows.append(record)
            alert_ids.append((tx_id, is_fraud))

    review_rows: list[tuple[Any, ...]] = []
    for r_idx, (alert_tx_id, actual_label) in enumerate(alert_ids[:25], start=1):
        review_id = 5_000_000 + r_idx
        if r_idx % 5 == 0:
            decision = "pending"
            note = "Đang chờ xác minh thêm lịch sử tài khoản thụ hưởng trên SSMS."
        elif actual_label == 1:
            decision = "fraud"
            note = "Xác nhận gian lận rút cạn số dư (TRANSFER/CASH_OUT) qua đối chiếu kho báo cáo."
        else:
            decision = "false_positive"
            note = "Khách hàng xác nhận giao dịch chuyển khoản hợp lệ giá trị lớn."
        review_rows.append((
            review_id,
            alert_tx_id,
            decision,
            note,
            "analyst_nguyen",
            datetime.now(timezone.utc),
        ))

    ms_conn, driver_kind = connect_mssql(database=cfg["database"], autocommit=False, config=cfg)
    with closing(ms_conn), closing(ms_conn.cursor()) as cur:
        ins_tx = upsert_rows(cur, "transactions", TRANSACTION_SYNC_COLUMNS, tx_rows, driver_kind)
        if tx_rows:
            update_watermark(cur, "transactions", int(tx_rows[-1][0]), ins_tx, driver_kind)

        ins_fraud = upsert_rows(cur, "fraud_transactions", TRANSACTION_SYNC_COLUMNS, fraud_rows, driver_kind)
        if fraud_rows:
            update_watermark(cur, "fraud_transactions", int(fraud_rows[-1][0]), ins_fraud, driver_kind)

        ins_rev = upsert_rows(cur, "alert_review_events", REVIEW_SYNC_COLUMNS, review_rows, driver_kind)
        if review_rows:
            update_watermark(cur, "alert_review_events", int(review_rows[-1][0]), ins_rev, driver_kind)

        ms_conn.commit()

    logger.info(
        "Đã nạp dữ liệu kiểm chứng vào SQL Server [%s]: tx=%d (+%d mới), alerts=%d (+%d mới), reviews=%d (+%d mới)",
        cfg["database"], len(tx_rows), ins_tx, len(fraud_rows), ins_fraud, len(review_rows), ins_rev,
    )
    return {
        "mode": "seed_demo",
        "csv_source": str(csv_path.relative_to(ROOT_DIR)) if csv_path.is_relative_to(ROOT_DIR) else str(csv_path),
        "replay_id": replay_id,
        "model_version": model_version,
        "prepared_transactions": len(tx_rows),
        "inserted_transactions": ins_tx,
        "prepared_alerts": len(fraud_rows),
        "inserted_alerts": ins_fraud,
        "prepared_reviews": len(review_rows),
        "inserted_reviews": ins_rev,
    }


def verify_mssql_warehouse(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute analytical T-SQL Views and Stored Procedures to verify SQL Server Data Warehouse integrity."""
    cfg = config or resolve_mssql_config()
    ms_conn, driver_kind = connect_mssql(database=cfg["database"], autocommit=True, config=cfg)
    with closing(ms_conn), closing(ms_conn.cursor()) as cur:
        cur.execute(
            "SELECT CAST(@@SERVERNAME AS NVARCHAR(128)), "
            "CAST(SERVERPROPERTY('ProductVersion') AS NVARCHAR(64)), "
            "CAST(SERVERPROPERTY('Edition') AS NVARCHAR(128)), "
            "DB_NAME()"
        )
        srv_name, prod_ver, edition, db_name = cur.fetchone()

        counts: dict[str, int] = {}
        for tbl in ("transactions", "fraud_transactions", "alert_review_events", "audit_log", "sync_watermarks"):
            cur.execute(f"SELECT COUNT_BIG(*) FROM shop.{tbl}")
            counts[tbl] = int(cur.fetchone()[0])

        cur.execute(
            "SELECT dataset_source, transaction_type, total_transactions, detected_alerts, "
            "actual_frauds, true_positives, false_positives, false_negatives, true_negatives, "
            "CAST(precision_pct AS FLOAT), CAST(recall_pct AS FLOAT), CAST(f1_pct AS FLOAT) "
            "FROM shop.vw_fraud_summary_by_source ORDER BY dataset_source, transaction_type"
        )
        summary_by_source = [
            {
                "dataset_source": r[0],
                "transaction_type": r[1],
                "total_transactions": int(r[2]),
                "detected_alerts": int(r[3]),
                "actual_frauds": int(r[4]),
                "tp": int(r[5]),
                "fp": int(r[6]),
                "fn": int(r[7]),
                "tn": int(r[8]),
                "precision_pct": float(r[9]),
                "recall_pct": float(r[10]),
                "f1_pct": float(r[11]),
            }
            for r in cur.fetchall()
        ]

        cur.execute("SELECT review_decision, COUNT_BIG(*) FROM shop.vw_alert_review_queue GROUP BY review_decision")
        review_queue_breakdown = {str(r[0]): int(r[1]) for r in cur.fetchall()}

        cur.execute("SELECT COUNT_BIG(*) FROM shop.vw_hourly_fraud_trend")
        hourly_buckets = int(cur.fetchone()[0])

        cur.execute("EXEC shop.sp_get_executive_kpis")
        kpi_row = cur.fetchone()
        executive_kpis = {
            "scope_source": str(kpi_row[0]),
            "total_transactions": int(kpi_row[1] or 0),
            "total_alerts": int(kpi_row[2] or 0),
            "total_actual_frauds": int(kpi_row[3] or 0),
            "true_positives": int(kpi_row[4] or 0),
            "false_positives": int(kpi_row[5] or 0),
            "total_amount": float(kpi_row[6] or 0.0),
            "alerted_amount": float(kpi_row[7] or 0.0),
            "confirmed_fraud_reviews": int(kpi_row[8] or 0),
            "false_positive_reviews": int(kpi_row[9] or 0),
            "pending_reviews": int(kpi_row[10] or 0),
        }

        cur.execute("EXEC shop.sp_get_top_risky_accounts @top_n = 5")
        top_risky_accounts = [
            {
                "risk_rank": int(r[0]),
                "account_id": str(r[1]),
                "dataset_source": str(r[2]),
                "tx_count": int(r[3]),
                "alert_count": int(r[4]),
                "total_exposure": float(r[5]),
                "max_model_score": float(r[6]),
            }
            for r in cur.fetchall()
        ]

    parity_ok = counts["fraud_transactions"] == executive_kpis["total_alerts"]
    return {
        "server_name": str(srv_name),
        "product_version": str(prod_ver),
        "edition": str(edition),
        "database": str(db_name),
        "driver": driver_kind,
        "table_counts": counts,
        "alerts_table_matches_flagged_tx": parity_ok,
        "executive_kpis": executive_kpis,
        "review_queue_breakdown": review_queue_breakdown,
        "hourly_trend_buckets": hourly_buckets,
        "summary_by_source": summary_by_source,
        "top_risky_accounts": top_risky_accounts,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Khởi tạo và đồng bộ kho báo cáo Microsoft SQL Server (FraudDetectionDW)."
    )
    parser.add_argument("--init-only", action="store_true", help="Chỉ khởi tạo database, bảng, View và Stored Procedure.")
    parser.add_argument("--sync-postgres", action="store_true", help="Đồng bộ tăng trưởng từ PostgreSQL sang SQL Server.")
    parser.add_argument("--seed-demo", action="store_true", help="Nạp lô giao dịch kiểm thử từ CSV vào SQL Server.")
    parser.add_argument("--seed-limit", type=int, default=1500, help="Số dòng CSV tối đa khi chạy --seed-demo.")
    parser.add_argument("--batch-size", type=int, default=500, help="Kích thước lô đồng bộ mỗi trang.")
    parser.add_argument("--verify", action="store_true", help="Chạy kiểm chứng T-SQL Views & Stored Procedures.")
    parser.add_argument("--report-output", type=Path, default=None, help="Đường dẫn lưu báo cáo JSON kiểm chứng.")
    args = parser.parse_args(argv)

    cfg = resolve_mssql_config()
    init_info = initialize_mssql_warehouse(config=cfg)
    result: dict[str, Any] = {"initialization": init_info}

    if not args.init_only:
        if args.seed_demo:
            result["sync"] = seed_demo_dataset_to_mssql(limit=args.seed_limit, config=cfg)
        elif args.sync_postgres:
            result["sync"] = sync_postgres_to_mssql(batch_size=args.batch_size, config=cfg)
        else:
            try:
                result["sync"] = sync_postgres_to_mssql(batch_size=args.batch_size, config=cfg)
            except Exception as pg_exc:  # noqa: BLE001
                logger.warning("PostgreSQL chưa bật (%s) -> tự động nạp dữ liệu kiểm thử (--seed-demo) vào SQL Server.", pg_exc)
                result["sync"] = seed_demo_dataset_to_mssql(limit=args.seed_limit, config=cfg)

    if args.verify or args.report_output or not args.init_only:
        result["verification"] = verify_mssql_warehouse(config=cfg)

    if args.report_output:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Đã ghi báo cáo kiểm chứng SQL Server tại %s", args.report_output)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
