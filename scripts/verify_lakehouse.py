"""Compare one committed replay across PostgreSQL and Delta Lake."""

import argparse
from contextlib import closing
from itertools import zip_longest
import json
import logging

from pyspark.sql import SparkSession, functions as F

from jobs.delta_writer import DELTA_BASE_PATH, configure_spark_for_delta
from jobs.transaction_consumer import postgres_connection


def validate(cursor, spark, table, replay_id):
    columns = ("replay_sequence", "delivery_id", "model_version", "is_fraud_detected")
    cursor.execute(
        f"SELECT {', '.join(columns)} FROM shop.{table} "
        "WHERE replay_id = %s ORDER BY replay_sequence", (replay_id,),
    )
    rows = (spark.read.format("delta").load(f"{DELTA_BASE_PATH}/{table}")
            .where(F.col("replay_id") == replay_id).select(*columns).orderBy("replay_sequence"))
    versions = set()
    count = 0
    for db_row, lake_row in zip_longest(cursor, rows.toLocalIterator()):
        if db_row is None or lake_row is None or tuple(db_row) != tuple(lake_row):
            raise ValueError(f"PostgreSQL and Delta diverge in {table} at result {count + 1}")
        count += 1
        versions.add(db_row[2])
    return count, sorted(version for version in versions if version is not None)


def main():
    logging.getLogger("jobs.delta_writer").setLevel(logging.WARNING)
    logging.getLogger("py4j").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_id")
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    spark = (SparkSession.builder.appName("VerifyFraudLakehouse")
             .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
             .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
             .config("spark.databricks.delta.snapshotPartitions", "2").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        configure_spark_for_delta(spark)
        with closing(postgres_connection()) as conn, conn.cursor() as cursor:
            transactions, versions = validate(cursor, spark, "transactions", args.replay_id)
            alerts, _ = validate(cursor, spark, "fraud_transactions", args.replay_id)
        if transactions != args.expected:
            raise ValueError(f"Expected {args.expected} transactions, got {transactions}")
        print(json.dumps({"replay_id": args.replay_id, "transactions": transactions,
                          "alerts": alerts, "model_versions": versions}, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
