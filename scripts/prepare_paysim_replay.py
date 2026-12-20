"""Extract the PaySim test window to a small replay CSV."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/paysim.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/experiments/paysim_test.csv"))
    parser.add_argument("--min-step", type=int, default=601)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate file for the replay subset.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temp_path = None
    try:
        with (
            args.input.open(newline="", encoding="utf-8-sig") as original,
            NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8", dir=args.output.parent, delete=False,
            ) as staged,
        ):
            temp_path = Path(staged.name)
            rows = csv.reader(original)
            header = next(rows)
            step, kind = header.index("step"), header.index("type")
            writer = csv.writer(staged)
            writer.writerow(header)
            for row in rows:
                if int(row[step]) >= args.min_step and row[kind] in ("TRANSFER", "CASH_OUT"):
                    writer.writerow(row)
                    count += 1
        os.replace(temp_path, args.output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"{args.output}: {count:,} rows")


if __name__ == "__main__":
    main()
