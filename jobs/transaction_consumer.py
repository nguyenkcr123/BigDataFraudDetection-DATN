"""Spark Structured Streaming consumer for API and dataset replay events."""

import logging
import os
import sys
from itertools import islice
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import redis
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    DoubleType, IntegerType, LongType, StringType, StructField, StructType,
)

from jobs.delta_writer import configure_spark_for_delta, write_delta_batch
from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, CHECKOUT_MODEL_NUMERIC, CHECKOUT_NUMERIC, CHECKOUT_SOURCE, checkout_booster

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

KAFKA_BROKERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "transactions-data")
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "/tmp/fraud_checkpoint/transactions/v2")
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")
USE_DELTA = os.getenv("ENABLE_DELTA", "true").lower() == "true"
USE_REPLAY_BLACKLIST = os.getenv("REPLAY_USE_BLACKLIST", "false").lower() == "true"

EVENT_SCHEMA = StructType([
    StructField("step", LongType()),
    StructField("type", StringType()),
    StructField("amount", DoubleType()),
    StructField("nameOrig", StringType()),
    StructField("oldbalanceOrg", DoubleType()),
    StructField("newbalanceOrig", DoubleType()),
    StructField("nameDest", StringType()),
    StructField("oldbalanceDest", DoubleType()),
    StructField("newbalanceDest", DoubleType()),
    StructField("isFraud", IntegerType()),
    StructField("isFlaggedFraud", IntegerType()),
    StructField("dataset_source", StringType()),
    StructField("replay_id", StringType()),
    StructField("replay_sequence", LongType()),
    StructField("published_at_ms", LongType()),
    StructField("demo_sample_id", StringType()),
    StructField("account_age_seconds", DoubleType()),
    StructField("traffic_source", StringType()),
    StructField("browser", StringType()),
    StructField("device_previous_purchases", LongType()),
    StructField("checkout_transaction_id", StringType()),
    StructField("transaction_time", StringType()),
    *(StructField(name, DoubleType()) for name in CHECKOUT_NUMERIC if name != "amount"),
    *(StructField(name, StringType()) for name in CHECKOUT_CATEGORICAL),
])

# Keep the Ecommerce inputs so the Dashboard can reproduce the stored model score.
RESULT_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
    "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud", "dataset_source",
    "replay_id", "replay_sequence", "published_at_ms", "delivery_id", "model_version",
    "ingested_at", "balance_diff_orig", "balance_diff_dest", "is_transfer_or_cashout",
    "amount_to_balance_ratio", "blacklist_flag", "rule_fraud_flag", "model_score",
    "autoencoder_score", "model_fraud_flag", "autoencoder_flag", "is_fraud_detected",
    "account_age_seconds", "device_previous_purchases", "traffic_source", "browser",
    "checkout_transaction_id", "transaction_time", "shipping_distance_km", "avs_match", "cvv_result", "three_ds_flag",
]
RESULT_TYPES = {
    "dataset_source": "VARCHAR(16)", "replay_id": "VARCHAR(64)",
    "replay_sequence": "BIGINT", "published_at_ms": "BIGINT",
    "model_score": "DOUBLE PRECISION", "autoencoder_score": "DOUBLE PRECISION",
    "model_fraud_flag": "INTEGER", "autoencoder_flag": "INTEGER",
    "stored_at": "TIMESTAMPTZ",
    "delivery_id": "VARCHAR(64)", "model_version": "VARCHAR(64)",
    "account_age_seconds": "DOUBLE PRECISION", "device_previous_purchases": "BIGINT",
    "traffic_source": "TEXT", "browser": "TEXT",
    "checkout_transaction_id": "TEXT", "transaction_time": "TEXT",
    "shipping_distance_km": "DOUBLE PRECISION", "avs_match": "DOUBLE PRECISION",
    "cvv_result": "DOUBLE PRECISION", "three_ds_flag": "DOUBLE PRECISION",
}
MODEL_OUTPUTS = {
    "model_score": DoubleType(), "autoencoder_score": DoubleType(),
    "model_fraud_flag": IntegerType(), "autoencoder_flag": IntegerType(),
    "model_version": StringType(),
}


def postgres_connection():
    import psycopg2

    url = os.getenv("POSTGRES_URL", "jdbc:postgresql://postgres:5432/fraud_db")
    return psycopg2.connect(
        url.removeprefix("jdbc:"), user=os.getenv("POSTGRES_USER", "fraud_user"),
        password=os.getenv("POSTGRES_PASSWORD", "fraud_pass"), connect_timeout=10,
    )


def ensure_result_columns():
    from contextlib import closing

    with closing(postgres_connection()) as conn, conn, conn.cursor() as cursor:
        for table in ("transactions", "fraud_transactions"):
            alters = ", ".join(f"ADD COLUMN IF NOT EXISTS {name} {kind}" for name, kind in RESULT_TYPES.items())
            cursor.execute(f"ALTER TABLE shop.{table} {alters}")
            cursor.execute(f"ALTER TABLE shop.{table} ALTER COLUMN stored_at SET DEFAULT clock_timestamp()")
            cursor.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS {table}_replay_event "
                f"ON shop.{table} (replay_id, replay_sequence)"
            )
            cursor.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {table}_kafka_delivery "
                           f"ON shop.{table} (delivery_id)")


def write_partition(rows):
    from contextlib import closing
    from psycopg2.extras import execute_values

    page = list(islice(rows, 500))
    if not page:
        return
    column_list = ", ".join(f'"{name}"' for name in RESULT_COLUMNS)
    template = f"({column_list}) VALUES %s ON CONFLICT DO NOTHING"
    with closing(postgres_connection()) as conn:
        while page:
            with conn, conn.cursor() as cursor:
                execute_values(cursor, f"""
                    WITH inserted AS (
                        INSERT INTO shop.transactions {template} RETURNING {column_list}
                    )
                    INSERT INTO shop.fraud_transactions ({column_list})
                    SELECT {column_list} FROM inserted WHERE is_fraud_detected = 1
                    ON CONFLICT DO NOTHING
                """, page)
            page = list(islice(rows, 500))


def load_models(paths):
    import joblib
    import sklearn

    models = {}
    for source, path in paths.items():
        if source not in {"paysim", "ecommerce", CHECKOUT_SOURCE}:
            raise ValueError(f"Unsupported model source: {source}")
        try:
            bundle = joblib.load(path)
        except (ImportError, OSError, ValueError) as exc:
            raise RuntimeError(f"Could not load {source}. Train it inside the Docker demo image.") from exc
        if bundle["source"] != source:
            raise ValueError(f"Bundle for {source} declares a different source")
        if source == CHECKOUT_SOURCE:
            medians, categories = bundle["medians"], bundle["categories"]
            if len(medians) != len(CHECKOUT_MODEL_NUMERIC) or len(categories) != len(CHECKOUT_CATEGORICAL):
                raise ValueError("Incompatible Checkout LightGBM feature layout")
            try:
                model = checkout_booster(bundle["model_text"])
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                raise RuntimeError("Could not initialize Checkout LightGBM") from exc
            if model.num_feature() != len(medians) + sum(map(len, categories)):
                raise ValueError("Checkout LightGBM does not match its input encoding")
        elif bundle["sklearn_version"] != sklearn.__version__:
            raise ValueError(f"Incompatible {source} model. Rebuild it with scikit-learn {sklearn.__version__}.")
        models[source] = bundle
    logger.info("Models in use: %s", ", ".join(models) or "none (rules and blacklist)")
    return models


class ServingModels:
    """Swap complete model bundles between micro-batches."""

    def __init__(self, context):
        folder = Path(os.getenv("FRAUD_MODEL_DIR", "data/experiments"))
        sources = os.getenv("FRAUD_MODEL_SOURCES", "").split(",")
        self.paths = {name: folder / f"{name}.joblib" for value in sources if (name := value.strip())}
        self.context = context
        self.signature = None
        self.broadcast = None

    def refresh(self):
        if not self.paths:
            return None
        try:
            signature = tuple((stat.st_mtime_ns, stat.st_size) for stat in
                              (path.stat() for path in self.paths.values()))
            if signature != self.signature:
                models = load_models(self.paths)
                updated = self.context.broadcast(models)
                previous = self.broadcast
                self.broadcast, self.signature = updated, signature
                logger.info("Serving versions: %s", {k: v.get("version", "legacy") for k, v in models.items()})
                if previous is not None:
                    previous.destroy()
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            if self.broadcast is None:
                raise
            logger.warning("Retaining the last readable model bundle", exc_info=True)
        return self.broadcast


def delta_stream_id():
    checkpoint = Path(CHECKPOINT_PATH)
    checkpoint.mkdir(parents=True, exist_ok=True)
    identity = checkpoint / ".delta-writer-id"
    try:
        with identity.open("x", encoding="utf-8") as file:
            file.write(uuid4().hex)
    except FileExistsError:
        pass
    return identity.read_text(encoding="utf-8")


def add_model_outputs(rows, model_lookup):
    if model_lookup is None:
        for name, kind in MODEL_OUTPUTS.items():
            rows = rows.withColumn(name, F.lit(None).cast(kind))
        return rows

    from scripts.fraud_features import FEATURE_INPUTS

    columns = rows.columns
    output_schema = StructType([
        *rows.schema.fields, *(StructField(name, kind) for name, kind in MODEL_OUTPUTS.items()),
    ])

    def score_partition(iterator):
        import pandas as pd
        from scripts.ecommerce_checkout import checkout_scores
        from scripts.fraud_features import scores

        while page := list(islice(iterator, 1000)):
            frame = pd.DataFrame.from_records(page, columns=columns)
            result = [(None, None, None, None, None)] * len(page)
            # API and synthetic replay both carry PaySim balance fields.
            routing = frame["dataset_source"].replace({"api": "paysim", "synthetic": "paysim"})
            for source, bundle in model_lookup.value.items():
                if source == CHECKOUT_SOURCE:
                    mask = (routing.eq(source) & frame["amount"].notna()
                            & pd.to_datetime(frame["transaction_time"], utc=True, errors="coerce").notna())
                    if mask.any():
                        for index, score in zip(frame.index[mask], checkout_scores(bundle, frame.loc[mask])):
                            result[index] = (float(score), None, int(score >= bundle["threshold"]), None, bundle["version"])
                    continue
                required = list(FEATURE_INPUTS[bundle.get("feature_profile", source)])
                mask = routing.eq(source) & frame[required].notna().all(axis=1)
                if not mask.any():
                    continue
                predicted = scores(bundle, frame.loc[mask])
                for index, forest, ae in zip(frame.index[mask], predicted["random_forest"], predicted["autoencoder"]):
                    result[index] = (
                        float(forest), float(ae),
                        int(forest >= bundle["thresholds"]["random_forest"]),
                        int(ae >= bundle["thresholds"]["autoencoder"]),
                        bundle.get("version", "legacy"),
                    )
            for row, output in zip(page, result):
                yield (*row, *output)

    return rows.sparkSession.createDataFrame(rows.rdd.mapPartitions(score_partition), output_schema)


def enrich(rows, blacklist):
    @F.udf("integer")
    def check_blacklist(account_id, replay_id):
        if replay_id is not None and not USE_REPLAY_BLACKLIST:
            return 0
        return int(account_id in blacklist.value)

    blacklist_flag = check_blacklist("nameOrig", "replay_id") if blacklist is not None else F.lit(0)
    return (
        rows.withColumn("dataset_source", F.coalesce("dataset_source", F.lit("api")))
        .withColumn("ingested_at", F.current_timestamp())
        .withColumn("balance_diff_orig", F.col("newbalanceOrig") - F.col("oldbalanceOrg"))
        .withColumn("balance_diff_dest", F.col("newbalanceDest") - F.col("oldbalanceDest"))
        .withColumn("is_transfer_or_cashout", F.when(F.col("type").isin("TRANSFER", "CASH_OUT"), 1).otherwise(0))
        .withColumn("amount_to_balance_ratio", F.when(
            F.col("oldbalanceOrg") > 0, F.col("amount") / F.col("oldbalanceOrg"),
        ).otherwise(0.0))
        .withColumn("blacklist_flag", blacklist_flag)
        .withColumn("rule_fraud_flag", F.when(
            (F.col("dataset_source") == "ecommerce") & (F.col("device_previous_purchases") > 0), 1,
        ).when(
            (F.col("is_transfer_or_cashout") == 1)
            & (F.col("oldbalanceOrg") > 0)
            & (F.abs(F.col("amount") - F.col("oldbalanceOrg")) < 0.005), 1,
        ).otherwise(0))
    )


def save_batch(batch, batch_id, model_lookup, delta_id=None):
    batch = add_model_outputs(batch, model_lookup).withColumn(
        "is_fraud_detected", F.greatest("blacklist_flag", F.coalesce("model_fraud_flag", "rule_fraud_flag")),
    ).persist()
    try:
        # Dashboard uploads can be retried as new Kafka deliveries. PostgreSQL
        # deduplicates them by replay ID and row number.
        stream = batch.where(~F.coalesce(F.col("replay_id").startswith("upload-"), F.lit(False)))
        fraud = stream.where(F.col("is_fraud_detected") == 1)
        if delta_id:
            write_delta_batch(stream, batch_id, "transactions", partition_cols=["type"], app_id=delta_id)
            write_delta_batch(fraud, batch_id, "fraud_transactions", app_id=delta_id)
        batch.select(*RESULT_COLUMNS).foreachPartition(write_partition)
        if not fraud.isEmpty():
            alerts = fraud.select(
                F.col("nameOrig").alias("key"),
                F.to_json(F.struct(
                    "nameOrig", "nameDest", "amount", "type", "dataset_source",
                    "replay_id", "replay_sequence", "is_fraud_detected", "blacklist_flag",
                    "rule_fraud_flag", "model_score", "model_fraud_flag", "ingested_at",
                    "delivery_id", "model_version",
                )).alias("value"),
            )
            alerts.write.format("kafka").option("kafka.bootstrap.servers", KAFKA_BROKERS).option(
                "topic", "fraud-alerts",
            ).save()
        logger.info("Completed batch %s", batch_id)
    finally:
        batch.unpersist()


def run_streaming():
    builder = (SparkSession.builder.appName("FraudDetectionConsumer")
               .config("spark.sql.shuffle.partitions", "8")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.streaming.stopGracefullyOnShutdown", "true"))
    if USE_DELTA:
        builder = (builder.config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
                   .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
                   .config("spark.databricks.delta.snapshotPartitions", "2"))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    if USE_DELTA:
        configure_spark_for_delta(spark)
    publisher = ServingModels(spark.sparkContext)
    publisher.refresh()
    delta_id = delta_stream_id() if USE_DELTA else None
    ensure_result_columns()
    client = redis.Redis(host=REDIS_HOST, port=6379, password=REDIS_PASSWORD, decode_responses=True)
    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", KAFKA_BROKERS)
           .option("subscribe", KAFKA_TOPIC)
           .option("startingOffsets", os.getenv("KAFKA_STARTING_OFFSETS", "latest"))
           .option("maxOffsetsPerTrigger", os.getenv("KAFKA_MAX_OFFSETS_PER_TRIGGER", "10000"))
           .option("failOnDataLoss", "false").load())
    delivery_id = F.sha2(F.concat_ws(":", "topic", "partition", "offset", F.col("timestamp").cast("string")), 256)
    parsed = (raw.select(F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("data"),
                         delivery_id.alias("delivery_id"))
              .select("data.*", "delivery_id")
              .withColumn("delivery_id", F.when(
                  F.col("demo_sample_id").rlike("^[0-9a-f]{32}$"),
                  F.sha2(F.concat(F.lit("demo:"), F.col("demo_sample_id")), 256),
              ).otherwise(F.col("delivery_id")))
              .drop("demo_sample_id").where(F.col("nameOrig").isNotNull() & F.col("type").isNotNull()
                                      & (F.col("amount") >= 0)))

    def consume(batch, batch_id):
        accounts = client.smembers("fraud:blacklist")
        blacklist = spark.sparkContext.broadcast(accounts) if accounts else None
        try:
            save_batch(enrich(batch, blacklist), batch_id, publisher.refresh(), delta_id)
        finally:
            if blacklist is not None:
                blacklist.destroy()

    query = (parsed.writeStream.foreachBatch(consume)
             .outputMode("append").option("checkpointLocation", CHECKPOINT_PATH).start())
    query.awaitTermination()


if __name__ == "__main__":
    run_streaming()
