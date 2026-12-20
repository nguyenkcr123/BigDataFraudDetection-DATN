"""Generate chronological synthetic transactions for replay and load tests."""

import argparse
import csv
import math
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

HEADERS = (
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
)
TYPES = ("TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT")


def make_transaction(rng, step, fraud, later_phase):
    kind = rng.choices(TYPES, weights=(8, 34, 34, 22, 2))[0]
    amount = round(min(2_000_000, rng.lognormvariate(10.1, 1.6)), 2)
    old_balance = round(rng.lognormvariate(11, 1.7), 2)
    if fraud:
        kind = rng.choice(TYPES[:2])
        if later_phase:
            old_balance = round(amount * rng.uniform(1.05, 2.0), 2)
        else:
            old_balance = amount if rng.random() < 0.75 else round(amount * rng.uniform(1, 1.3), 2)
    direction = 1 if kind == "CASH_IN" else -1
    new_balance = round(max(0, old_balance + direction * amount), 2)
    dest_old = round(rng.lognormvariate(11, 2.0), 2)
    return (
        step, kind, amount, f"SYN{rng.randrange(20_000):05d}", old_balance, new_balance,
        f"SYN{rng.randrange(20_000, 40_000):05d}", dest_old, round(dest_old + amount, 2),
        int(fraud), 0,
    )


def generate(rows, fraud_rate, later_fraud_rate, seed, output):
    rng = random.Random(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = [0, 0]
    midpoint = rows // 2
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=output.parent, newline="", encoding="utf-8", delete=False,
        ) as temporary:
            temp_path = Path(temporary.name)
            writer = csv.writer(temporary)
            writer.writerow(HEADERS)
            for index in range(rows):
                phase = int(index >= midpoint)
                fraud = rng.random() < (later_fraud_rate if phase else fraud_rate)
                counts[phase] += int(fraud)
                writer.writerow(make_transaction(rng, 1 + index // 1000, fraud, phase))
        os.replace(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"{output}: {rows:,} rows | seed={seed}")
    print(f"Phase 1: {counts[0]:,}/{midpoint:,} fraud | Phase 2: {counts[1]:,}/{rows - midpoint:,} fraud")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="?", type=int, default=3_000_000)
    parser.add_argument("--output", type=Path, default=Path(os.getenv("DEMO_OUTPUT", "data/synthetic_fraud.csv")))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraud-rate", type=float, default=0.002)
    parser.add_argument("--later-fraud-rate", type=float, default=0.01)
    args = parser.parse_args()
    if args.rows < 2 or any(not math.isfinite(rate) or not 0 <= rate <= 1
                            for rate in (args.fraud_rate, args.later_fraud_rate)):
        parser.error("Provide at least two rows and fraud rates between 0 and 1.")
    if args.output.resolve().name.lower() in {"paysim.csv", "demo_paysim.csv", "fraud_data.csv"}:
        parser.error("Choose an output filename dedicated to synthetic transactions.")
    generate(args.rows, args.fraud_rate, args.later_fraud_rate, args.seed, args.output)


if __name__ == "__main__":
    main()
