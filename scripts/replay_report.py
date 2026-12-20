"""Measure completed replay throughput, storage latency and alerts in PostgreSQL."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from psycopg2.extras import RealDictCursor

from jobs.transaction_consumer import postgres_connection


def summarize(cursor, replay_id, first=None, last=None):
    cursor.execute(
        """
        SELECT max(dataset_source) AS dataset_source, count(*) AS processed,
               count(*) FILTER (WHERE "isFraud" = 1) AS labeled_fraud,
               count(*) FILTER (WHERE is_fraud_detected = 1) AS alerts,
               count(*) FILTER (WHERE model_score IS NOT NULL) AS model_scored,
               count(*) FILTER (WHERE is_fraud_detected = 1 AND "isFraud" = 1) AS tp,
               count(*) FILTER (WHERE is_fraud_detected = 1 AND "isFraud" = 0) AS fp,
               count(*) FILTER (WHERE is_fraud_detected = 0 AND "isFraud" = 1) AS fn,
               count(*) FILTER (WHERE is_fraud_detected = 0 AND "isFraud" = 0) AS tn,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY
                   extract(epoch FROM stored_at) * 1000 - published_at_ms
               ) AS p95_storage_latency_ms,
               (extract(epoch FROM max(stored_at)) - min(published_at_ms) / 1000.0)::float
                   AS elapsed_seconds
        FROM shop.transactions
        WHERE replay_id = %s
          AND replay_sequence BETWEEN coalesce(%s, replay_sequence)
                                  AND coalesce(%s, replay_sequence)
        """,
        (replay_id, first, last),
    )
    result = dict(cursor.fetchone())
    duration = result["elapsed_seconds"]
    result["completed_tx_per_second"] = result["processed"] / duration if duration and duration > 0 else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_id")
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--phase-boundary", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.expected <= 0 or args.timeout < 0:
        parser.error("expected must be positive and timeout nonnegative.")
    if args.phase_boundary is not None and not 0 < args.phase_boundary < args.expected:
        parser.error("phase-boundary must be between the first and last events.")

    deadline = time.monotonic() + args.timeout
    with closing(postgres_connection()) as conn, conn.cursor(cursor_factory=RealDictCursor) as cursor:
        while True:
            cursor.execute("SELECT count(*) FROM shop.transactions WHERE replay_id = %s", (args.replay_id,))
            processed = cursor.fetchone()["count"]
            if processed >= args.expected or time.monotonic() >= deadline:
                break
            time.sleep(min(2, max(0, deadline - time.monotonic())))
        report = {"replay_id": args.replay_id, "expected": args.expected, **summarize(cursor, args.replay_id)}
        if args.phase_boundary is not None:
            report["phase_1"] = summarize(cursor, args.replay_id, last=args.phase_boundary)
            report["phase_2"] = summarize(cursor, args.replay_id, first=args.phase_boundary + 1)

    result = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
    if report["processed"] != args.expected:
        raise SystemExit("Replay transaction count did not match the expected count.")


if __name__ == "__main__":
    main()
