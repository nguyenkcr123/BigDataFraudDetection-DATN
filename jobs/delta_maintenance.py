"""Run Delta compaction and maintenance on an existing Lakehouse table."""

import argparse

from pyspark.sql import SparkSession

from jobs.delta_writer import configure_spark_for_delta, run_optimize, run_vacuum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", choices=("transactions", "fraud_transactions"))
    parser.add_argument("--dry-run-vacuum", action="store_true")
    args = parser.parse_args()
    spark = (SparkSession.builder.appName("FraudDeltaMaintenance")
             .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
             .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
             .config("spark.databricks.delta.snapshotPartitions", "2").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        configure_spark_for_delta(spark)
        run_optimize(spark, args.table)
        run_vacuum(spark, args.table, dry_run=args.dry_run_vacuum)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
