"""Replay PaySim, Ecommerce, checkout, or synthetic transactions into Kafka."""

import csv
from datetime import datetime
from itertools import islice
import json
import logging
import math
import os
from pathlib import Path
import time
from uuid import uuid4

from redis.exceptions import RedisError

if __package__:
    from .ecommerce_checkout import CHECKOUT_SOURCE, checkout_events
    from .ecommerce_data import ecommerce_events
    from .replay_control import ReplayGate, replay_control_from_env
else:
    from ecommerce_checkout import CHECKOUT_SOURCE, checkout_events
    from ecommerce_data import ecommerce_events
    from replay_control import ReplayGate, replay_control_from_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_PATHS = {
    "paysim": "data/paysim.csv",
    "ecommerce": "data/Fraud_Data.csv",
    CHECKOUT_SOURCE: "data/external/ecommerce_fraud_first_100k.csv",
    "synthetic": "data/synthetic_fraud.csv",
}


def financial_event(row):
    return {
        "step": int(row["step"]),
        "type": row["type"],
        "amount": float(row["amount"]),
        "nameOrig": row["nameOrig"],
        "nameDest": row["nameDest"],
        "oldbalanceOrg": float(row["oldbalanceOrg"]),
        "newbalanceOrig": float(row["newbalanceOrig"]),
        "oldbalanceDest": float(row["oldbalanceDest"]),
        "newbalanceDest": float(row["newbalanceDest"]),
        "isFraud": int(row["isFraud"]),
        "isFlaggedFraud": int(row["isFlaggedFraud"]),
    }


def events(source, path, min_step=0, min_purchase_time=None):
    if source == CHECKOUT_SOURCE:
        yield from checkout_events(path, min_purchase_time)
        return
    if source == "ecommerce":
        for event in ecommerce_events(path):
            purchase = event.pop("purchase_time")
            if min_purchase_time is None or purchase >= min_purchase_time:
                yield event
        return
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        for row in rows:
            if source == "paysim" and row["type"] not in ("TRANSFER", "CASH_OUT"):
                continue
            if int(row["step"]) >= min_step:
                yield financial_event(row)


def stream():
    from kafka import KafkaProducer

    source = os.getenv("DATASET_SOURCE", "paysim")
    if source not in DEFAULT_PATHS:
        raise ValueError(f"Invalid DATASET_SOURCE: {source}")
    legacy_path = os.getenv("PAYSIM_PATH") if source == "paysim" else None
    path = Path(os.getenv("DATASET_PATH") or legacy_path or DEFAULT_PATHS[source])
    delay = float(os.getenv("PRODUCER_DELAY", "0.01"))
    limit = int(os.getenv("REPLAY_LIMIT", "0"))
    min_step = int(os.getenv("REPLAY_MIN_STEP", "0"))
    timestamp = os.getenv("REPLAY_MIN_PURCHASE_TIME")
    min_purchase_time = datetime.fromisoformat(timestamp) if timestamp else None
    if not math.isfinite(delay) or delay < 0 or limit < 0 or min_step < 0:
        raise ValueError("Replay delay, limit, and minimum step must be nonnegative.")
    replay_id = os.getenv("REPLAY_ID") or uuid4().hex
    if len(replay_id) > 64:
        raise ValueError("REPLAY_ID is limited to 64 characters.")
    topic = os.getenv("KAFKA_TOPIC", "transactions-data")
    replay = islice(events(source, path, min_step, min_purchase_time), limit or None)
    control = replay_control_from_env()
    gate = ReplayGate(control, uuid4().hex) if control else None
    producer = KafkaProducer(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf-8"),
        key_serializer=lambda key: key.encode("utf-8"),
        acks="all", retries=3, linger_ms=5, batch_size=16384,
    )
    started = time.monotonic()
    pending = []
    sent = 0
    logger.info("Replay %s | %s | %s", replay_id, source, path)
    try:
        if gate is not None:
            gate.wait()
        for sent, event in enumerate(replay, start=1):
            if gate is not None:
                gate.wait()
            event.update(
                dataset_source=source, replay_id=replay_id, replay_sequence=sent,
                published_at_ms=time.time_ns() // 1_000_000,
            )
            pending.append(producer.send(topic, key=event["nameOrig"], value=event))
            if len(pending) == 200:
                for delivery in pending:
                    delivery.get(timeout=30)
                pending.clear()
                if sent % 2000 == 0:
                    logger.info("Replay %s confirmed %s transactions", replay_id, f"{sent:,}")
            if delay:
                time.sleep(delay)
        for delivery in pending:
            delivery.get(timeout=30)
    finally:
        try:
            producer.close(timeout=10)
        finally:
            if gate is not None:
                try:
                    gate.finish()
                except RedisError:
                    logger.warning("Replay registration will expire automatically", exc_info=True)

    duration = time.monotonic() - started
    print(json.dumps({
        "replay_id": replay_id, "dataset_source": source, "sent": sent,
        "producer_seconds": duration, "producer_tx_per_second": sent / duration,
    }), flush=True)


if __name__ == "__main__":
    stream()
