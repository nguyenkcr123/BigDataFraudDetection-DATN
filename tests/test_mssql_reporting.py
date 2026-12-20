"""Unit tests for Microsoft SQL Server Reporting Data Warehouse DDL & incremental sync."""

from __future__ import annotations

from pathlib import Path
import unittest

from scripts.mssql_reporting_sync import (
    DEFAULT_INIT_SQL,
    REVIEW_SYNC_COLUMNS,
    TRANSACTION_SYNC_COLUMNS,
    build_idempotent_insert_sql,
    resolve_mssql_config,
    split_tsql_batches,
    sync_postgres_to_mssql,
)


class _FakePostgresCursor:
    def __init__(self, tables: dict[str, list[tuple]]):
        self.tables = tables
        self._rows: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql: str, params: tuple = ()) -> None:
        if "information_schema.columns" in sql:
            tbl = params[0]
            if tbl in ("transactions", "fraud_transactions"):
                cols = TRANSACTION_SYNC_COLUMNS
            elif tbl == "alert_review_events":
                cols = REVIEW_SYNC_COLUMNS
            else:
                cols = ()
            self._rows = [(c,) for c in cols]
            return

        for tbl, data in self.tables.items():
            if f"FROM shop.{tbl} " in sql:
                last_id, limit = int(params[0]), int(params[1])
                filtered = [r for r in sorted(data, key=lambda x: x[0]) if int(r[0]) > last_id]
                self._rows = filtered[:limit]
                return
        self._rows = []

    def fetchall(self) -> list[tuple]:
        return list(self._rows)


class _FakePostgresConn:
    def __init__(self, tables: dict[str, list[tuple]]):
        self.tables = tables

    def cursor(self):
        return _FakePostgresCursor(self.tables)

    def close(self):
        pass


class _FakeMssqlCursor:
    def __init__(self, state: dict):
        self.state = state
        self._fetchone = None
        self.rowcount = 0

    def close(self):
        pass

    def execute(self, sql: str, params: tuple = ()) -> None:
        if sql.startswith("SELECT last_source_id FROM shop.sync_watermarks"):
            tbl = params[0]
            wm = self.state["watermarks"].get(tbl)
            self._fetchone = (wm["last_id"],) if wm else None
            self.rowcount = 0
            return

        if sql.startswith("MERGE shop.sync_watermarks"):
            tbl, last_id, added = params[0], int(params[1]), int(params[2])
            prev = self.state["watermarks"].get(tbl, {"last_id": 0, "total": 0})
            self.state["watermarks"][tbl] = {
                "last_id": max(prev["last_id"], last_id),
                "total": prev["total"] + added,
            }
            self.rowcount = 1
            return

        if sql.startswith("INSERT INTO shop."):
            tbl = sql.split("INSERT INTO shop.", 1)[1].split(" ", 1)[0]
            store = self.state["tables"].setdefault(tbl, {})
            row_id = int(params[0])
            if tbl == "alert_review_events":
                tx_id = int(params[1])
                if tx_id not in self.state["tables"].get("transactions", {}):
                    self.rowcount = 0
                    return
            if row_id in store:
                self.rowcount = 0
            else:
                store[row_id] = params
                self.rowcount = 1
            return

    def fetchone(self):
        return self._fetchone


class _FakeMssqlConn:
    def __init__(self):
        self.state = {"watermarks": {}, "tables": {}}
        self.commits = 0

    def cursor(self):
        return _FakeMssqlCursor(self.state)

    def commit(self):
        self.commits += 1

    def close(self):
        pass


def _sample_tx_row(tx_id: int, is_fraud_detected: int = 0) -> tuple:
    base = [None] * len(TRANSACTION_SYNC_COLUMNS)
    base[0] = tx_id
    base[1] = 10
    base[2] = "TRANSFER"
    base[3] = 25000.0
    base[4] = f"C{tx_id:06d}"
    base[5] = 25000.0
    base[6] = 0.0
    base[7] = f"M{tx_id:06d}"
    base[8] = 0.0
    base[9] = 25000.0
    base[10] = is_fraud_detected
    base[11] = 0
    base[12] = "paysim"
    base[13] = "replay-ut"
    base[14] = tx_id
    base[16] = f"replay-ut:{tx_id}"
    base[30] = is_fraud_detected
    return tuple(base)


class TestMssqlReportingWarehouse(unittest.TestCase):
    def test_split_tsql_batches_parses_init_script(self):
        self.assertTrue(DEFAULT_INIT_SQL.exists())
        sql_text = DEFAULT_INIT_SQL.read_text(encoding="utf-8")
        batches = split_tsql_batches(sql_text)
        self.assertGreaterEqual(len(batches), 12)
        self.assertIn("CREATE DATABASE [FraudDetectionDW]", batches[0])
        joined = "\n".join(batches)
        for expected in (
            "CREATE TABLE shop.sync_watermarks",
            "CREATE TABLE shop.transactions",
            "CREATE TABLE shop.fraud_transactions",
            "CREATE TABLE shop.alert_review_events",
            "CREATE UNIQUE INDEX ux_transactions_replay_event",
            "CREATE OR ALTER VIEW shop.vw_fraud_summary_by_source",
            "CREATE OR ALTER VIEW shop.vw_alert_review_queue",
            "OUTER APPLY",
            "CREATE OR ALTER PROCEDURE shop.sp_get_executive_kpis",
            "CREATE OR ALTER PROCEDURE shop.sp_get_top_risky_accounts",
        ):
            self.assertIn(expected, joined)

    def test_resolve_mssql_config_windows_and_docker_modes(self):
        win_cfg = resolve_mssql_config({})
        self.assertEqual(win_cfg["server"], r"localhost\SQLEXPRESS")
        self.assertEqual(win_cfg["database"], "FraudDetectionDW")
        self.assertTrue(win_cfg["trusted"])

        docker_cfg = resolve_mssql_config({
            "MSSQL_HOST": "mssql",
            "MSSQL_PORT": "1433",
            "MSSQL_USER": "sa",
            "MSSQL_PASSWORD": "Secret!123",
            "MSSQL_DB": "FraudDetectionDW",
        })
        self.assertEqual(docker_cfg["server"], "mssql,1433")
        self.assertFalse(docker_cfg["trusted"])
        self.assertEqual(docker_cfg["user"], "sa")

    def test_build_idempotent_insert_sql_guards_duplicates_and_fk(self):
        tx_sql = build_idempotent_insert_sql("transactions", TRANSACTION_SYNC_COLUMNS, "pyodbc")
        self.assertIn("WHERE NOT EXISTS", tx_sql)
        self.assertIn("t.[replay_id] = s.[replay_id]", tx_sql)
        self.assertIn("t.[delivery_id] = s.[delivery_id]", tx_sql)
        self.assertIn("?", tx_sql)

        rev_sql = build_idempotent_insert_sql("alert_review_events", REVIEW_SYNC_COLUMNS, "pymssql")
        self.assertIn("EXISTS (SELECT 1 FROM shop.transactions AS tx WHERE tx.[id] = s.[transaction_id])", rev_sql)
        self.assertIn("%s", rev_sql)

    def test_incremental_watermark_sync_is_idempotent(self):
        pg_tables = {
            "transactions": [_sample_tx_row(1, 0), _sample_tx_row(2, 1)],
            "fraud_transactions": [_sample_tx_row(2, 1)],
            "alert_review_events": [(10, 2, "fraud", "Confirmed drain pattern", "reviewer_a", "2026-12-08T08:00:00Z")],
        }
        pg_conn = _FakePostgresConn(pg_tables)
        ms_conn = _FakeMssqlConn()

        first = sync_postgres_to_mssql(batch_size=1, pg_conn=pg_conn, ms_conn=ms_conn, driver_kind="pyodbc")
        self.assertEqual(first["tables"]["transactions"]["inserted"], 2)
        self.assertEqual(first["tables"]["transactions"]["watermark"], 2)
        self.assertEqual(first["tables"]["fraud_transactions"]["inserted"], 1)
        self.assertEqual(first["tables"]["alert_review_events"]["inserted"], 1)

        second = sync_postgres_to_mssql(batch_size=10, pg_conn=pg_conn, ms_conn=ms_conn, driver_kind="pyodbc")
        self.assertEqual(second["tables"]["transactions"]["fetched"], 0)
        self.assertEqual(second["tables"]["transactions"]["inserted"], 0)

        pg_tables["transactions"].append(_sample_tx_row(5, 1))
        pg_tables["fraud_transactions"].append(_sample_tx_row(5, 1))
        third = sync_postgres_to_mssql(batch_size=10, pg_conn=pg_conn, ms_conn=ms_conn, driver_kind="pyodbc")
        self.assertEqual(third["tables"]["transactions"]["fetched"], 1)
        self.assertEqual(third["tables"]["transactions"]["inserted"], 1)
        self.assertEqual(third["tables"]["transactions"]["watermark"], 5)
        self.assertEqual(len(ms_conn.state["tables"]["transactions"]), 3)


if __name__ == "__main__":
    unittest.main()
