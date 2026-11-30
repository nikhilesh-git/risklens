"""PySpark local-mode feature engineering job computing identical point-in-time features."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from risklens.config import get_settings


def is_spark_available() -> bool:
    """Return True if pyspark and a working Java runtime are installed."""
    if shutil.which("java") is None:
        return False
    try:
        res = subprocess.run(["java", "-version"], capture_output=True, check=False, timeout=5)
        if res.returncode != 0:
            return False
        import pyspark  # noqa: F401

        return True
    except Exception:
        return False


def compute_features_spark(
    processed_dir: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Run local PySpark aggregations & window functions, returning a pandas DataFrame."""
    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F

    settings = get_settings()
    src = processed_dir or settings.resolved_processed_dir

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("risklens-features")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        customers = spark.read.parquet(str(src / "customers.parquet")).select(
            "customer_id", "income_annual", "region"
        )
        transactions = spark.read.parquet(str(src / "transactions.parquet")).withColumn(
            "tx_ts", F.to_timestamp("tx_timestamp")
        )
        bureau = spark.read.parquet(str(src / "credit_bureau_snapshots.parquet")).withColumn(
            "snap_ts", F.to_timestamp("snapshot_date")
        )
        crm = spark.read.parquet(str(src / "crm_collections.parquet")).withColumn(
            "crm_ts", F.to_timestamp("event_timestamp")
        )
        apps = spark.read.parquet(str(src / "loan_applications.parquet")).withColumn(
            "app_ts", F.to_timestamp("application_timestamp")
        )

        # Bureau LAG trend & latest pre-app snapshot
        w_bur_lag = Window.partitionBy("customer_id").orderBy(
            F.col("snap_ts").asc(), F.col("snapshot_id").asc()
        )
        bur_trend = bureau.withColumn(
            "delinquency_trend_30d",
            F.coalesce(
                F.col("delinquency_30d_count") - F.lag("delinquency_30d_count").over(w_bur_lag),
                F.lit(0.0),
            ),
        )

        w_latest = Window.partitionBy("application_id").orderBy(F.col("snap_ts").desc())
        latest_bur = (
            apps.select("application_id", "customer_id", "app_ts")
            .join(bur_trend, on="customer_id", how="inner")
            .where(F.col("snap_ts") <= F.col("app_ts"))
            .withColumn("rn", F.row_number().over(w_latest))
            .where(F.col("rn") == 1)
            .select(
                "application_id",
                "credit_score",
                "credit_utilization",
                "delinquency_30d_count",
                "delinquency_90d_count",
                "inquiries_6m",
                "total_debt",
                "delinquency_trend_30d",
            )
        )

        # Transactions point-in-time aggregations
        tx_joined = (
            apps.select("application_id", "customer_id", "app_ts")
            .join(transactions, on="customer_id", how="inner")
            .where(F.col("tx_ts") < F.col("app_ts"))
            .withColumn(
                "days_ago",
                (F.unix_timestamp("app_ts") - F.unix_timestamp("tx_ts")) / F.lit(86400.0),
            )
        )
        tx_agg = tx_joined.groupBy("application_id").agg(
            F.sum(F.when(F.col("days_ago") <= 30.0, 1).otherwise(0)).alias("tx_count_30d"),
            F.sum(F.when(F.col("days_ago") <= 30.0, F.col("amount")).otherwise(0.0)).alias(
                "tx_spend_30d"
            ),
            F.sum(F.when(F.col("days_ago") <= 90.0, 1).otherwise(0)).alias("tx_count_90d"),
            F.sum(F.when(F.col("days_ago") <= 90.0, F.col("amount")).otherwise(0.0)).alias(
                "tx_spend_90d"
            ),
            F.sum(
                F.when(
                    (F.col("days_ago") <= 90.0)
                    & F.col("merchant_category").isin("gambling", "crypto_exchange"),
                    F.col("amount"),
                ).otherwise(0.0)
            ).alias("_hr_spend_90d"),
            F.sum(
                F.when((F.col("days_ago") <= 90.0) & (F.col("is_international") == 1), 1).otherwise(
                    0
                )
            ).alias("_intl_count_90d"),
            F.countDistinct(F.when(F.col("days_ago") <= 90.0, F.col("device_id"))).alias(
                "tx_distinct_devices_90d"
            ),
            F.min("days_ago").alias("days_since_last_tx"),
        )

        # CRM point-in-time aggregations
        crm_sev = (
            F.when(F.col("collections_stage") == "none", 0)
            .when(F.col("collections_stage") == "early_reminder", 1)
            .when(F.col("collections_stage") == "dpd_30", 2)
            .when(F.col("collections_stage") == "dpd_60", 3)
            .when(F.col("collections_stage") == "hardship", 4)
            .otherwise(0)
        )
        crm_agg = (
            apps.select("application_id", "customer_id", "app_ts")
            .join(crm.withColumn("_sev", crm_sev), on="customer_id", how="inner")
            .withColumn(
                "crm_days",
                (F.unix_timestamp("app_ts") - F.unix_timestamp("crm_ts")) / F.lit(86400.0),
            )
            .where((F.col("crm_days") > 0.0) & (F.col("crm_days") <= 90.0))
            .groupBy("application_id")
            .agg(
                F.count("_sev").alias("crm_contact_count_90d"),
                F.max("_sev").alias("crm_max_severity_90d"),
            )
        )

        feat_sdf = (
            apps.join(customers, on="customer_id", how="inner")
            .join(latest_bur, on="application_id", how="left")
            .join(tx_agg, on="application_id", how="left")
            .join(crm_agg, on="application_id", how="left")
            .select(
                "application_id",
                "customer_id",
                "application_timestamp",
                "default_label",
                "fraud_label",
                "income_annual",
                "loan_amount",
                "loan_term_months",
                (F.col("loan_amount") / F.greatest(F.col("income_annual"), F.lit(1.0))).alias(
                    "loan_to_income_ratio"
                ),
                F.when(F.col("ip_region") != F.col("region"), 1)
                .otherwise(0)
                .alias("ip_region_mismatch"),
                F.coalesce(F.col("tx_count_30d"), F.lit(0)).cast("long").alias("tx_count_30d"),
                F.coalesce(F.col("tx_spend_30d"), F.lit(0.0)).alias("tx_spend_30d"),
                F.coalesce(F.col("tx_count_90d"), F.lit(0)).cast("long").alias("tx_count_90d"),
                F.coalesce(F.col("tx_spend_90d"), F.lit(0.0)).alias("tx_spend_90d"),
                F.when(F.coalesce(F.col("tx_count_90d"), F.lit(0)) == 0, F.lit(0.0))
                .otherwise(
                    F.coalesce(F.col("tx_count_30d"), F.lit(0))
                    / (F.col("tx_count_90d") / F.lit(3.0))
                )
                .alias("tx_velocity_ratio_30d_90d"),
                F.when(F.coalesce(F.col("tx_spend_90d"), F.lit(0.0)) <= 0.0, F.lit(0.0))
                .otherwise(F.col("_hr_spend_90d") / F.col("tx_spend_90d"))
                .alias("tx_high_risk_mcc_ratio_90d"),
                F.when(F.coalesce(F.col("tx_count_90d"), F.lit(0)) == 0, F.lit(0.0))
                .otherwise(F.col("_intl_count_90d").cast("double") / F.col("tx_count_90d"))
                .alias("tx_intl_ratio_90d"),
                F.coalesce(F.col("tx_distinct_devices_90d"), F.lit(0))
                .cast("long")
                .alias("tx_distinct_devices_90d"),
                F.coalesce(F.col("days_since_last_tx"), F.lit(999.0)).alias("days_since_last_tx"),
                F.coalesce(F.col("credit_score"), F.lit(650.0)).alias("credit_score"),
                F.coalesce(F.col("credit_utilization"), F.lit(0.35)).alias("credit_utilization"),
                F.coalesce(F.col("delinquency_30d_count"), F.lit(0.0)).alias(
                    "delinquency_30d_count"
                ),
                F.coalesce(F.col("delinquency_90d_count"), F.lit(0.0)).alias(
                    "delinquency_90d_count"
                ),
                F.coalesce(F.col("inquiries_6m"), F.lit(0.0)).alias("inquiries_6m"),
                (
                    F.coalesce(F.col("total_debt"), F.lit(0.0))
                    / F.greatest(F.col("income_annual"), F.lit(1.0))
                ).alias("debt_to_income_ratio"),
                F.coalesce(F.col("delinquency_trend_30d"), F.lit(0.0)).alias(
                    "delinquency_trend_30d"
                ),
                F.coalesce(F.col("crm_contact_count_90d"), F.lit(0))
                .cast("long")
                .alias("crm_contact_count_90d"),
                F.coalesce(F.col("crm_max_severity_90d"), F.lit(0))
                .cast("long")
                .alias("crm_max_severity_90d"),
            )
            .orderBy(F.col("application_timestamp").asc(), F.col("application_id").asc())
        )
        pdf = pd.DataFrame(feat_sdf.toPandas())
    finally:
        spark.stop()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pdf.to_parquet(output_path, index=False)
    return pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute point-in-time features using PySpark.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    df = compute_features_spark(processed_dir=args.processed_dir, output_path=args.output)
    print(f"PySpark computed {len(df)} feature rows x {len(df.columns)} columns.")


if __name__ == "__main__":
    main()
