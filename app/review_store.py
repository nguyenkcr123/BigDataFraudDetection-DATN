"""Append-only alert review history in PostgreSQL."""

from sqlalchemy import text

DECISIONS = {"pending": "Chờ duyệt", "fraud": "Xác nhận gian lận", "false_positive": "Cảnh báo nhầm"}
LATEST_REVIEW = """
LEFT JOIN LATERAL (
    SELECT id, decision, note, recorded_at
    FROM shop.alert_review_events WHERE transaction_id = t.id ORDER BY id DESC LIMIT 1
) r ON TRUE
"""


class ReviewConflict(Exception):
    """The alert changed after it was displayed."""


def initialize_reviews(engine):
    with engine.begin() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(7102, 1)"))
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS shop.alert_review_events (
                id BIGSERIAL PRIMARY KEY,
                transaction_id BIGINT NOT NULL REFERENCES shop.transactions(id),
                decision TEXT NOT NULL CHECK (decision IN ('pending', 'fraud', 'false_positive')),
                note TEXT NOT NULL CHECK (length(note) BETWEEN 1 AND 500),
                recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
            )
        """))
        connection.execute(text("ALTER TABLE shop.alert_review_events ADD COLUMN IF NOT EXISTS reviewed_by TEXT"))
        connection.execute(text("""
            CREATE INDEX IF NOT EXISTS alert_review_transaction_latest
            ON shop.alert_review_events (transaction_id, id DESC)
        """))


def record_review(engine, transaction_id, expected_id, decision, note, reviewed_by=None):
    note = note.strip()
    if decision not in DECISIONS or not 1 <= len(note) <= 500:
        raise ValueError("Chọn kết luận và nhập ghi chú từ 1 đến 500 ký tự.")
    with engine.begin() as connection:
        alert = connection.execute(text("""
            SELECT id FROM shop.transactions WHERE id = :id AND is_fraud_detected = 1 FOR UPDATE
        """), {"id": transaction_id}).scalar_one_or_none()
        if alert is None:
            raise ReviewConflict("Giao dịch không còn trong danh sách cảnh báo.")
        latest = connection.execute(text("""
            SELECT id, decision, note FROM shop.alert_review_events
            WHERE transaction_id = :id ORDER BY id DESC LIMIT 1
        """), {"id": transaction_id}).mappings().first()
        if latest and latest["decision"] == decision and latest["note"] == note:
            return
        if (latest["id"] if latest else None) != expected_id:
            raise ReviewConflict("Cảnh báo đã được cập nhật. Xem kết luận mới trước khi lưu lại.")
        connection.execute(text("""
            INSERT INTO shop.alert_review_events (transaction_id, decision, note, reviewed_by)
            VALUES (:id, :decision, :note, :reviewed_by)
        """), {"id": transaction_id, "decision": decision, "note": note, "reviewed_by": reviewed_by})
