"""features.py -- Shared feature-engineering helper used by churn scoring and copilot.py."""
import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SNAPSHOT_DATE = pd.Timestamp("2026-03-31")


def build_feature_table(subs_df, rech_df):
    """Merge 6-month recharge aggregates as of 2026-03-31 onto a subscribers DataFrame.

    Args:
        subs_df: DataFrame of subscriber rows (from clean CSV or SQLite).
        rech_df: DataFrame of clean recharge rows (from clean CSV or SQLite).

    Returns:
        DataFrame with n_success_6m, n_failed_6m, recency_days added and None replaced by np.nan.
    """
    df = subs_df.copy().replace({None: np.nan})
    recharges = rech_df.copy().replace({None: np.nan})
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
    recharges = recharges[recharges["recharge_date"] <= SNAPSHOT_DATE]

    succ = recharges[recharges["status"] == "success"]
    fail = recharges[recharges["status"] == "failed"]

    n_success = succ.groupby("subscriber_id").size().rename("n_success_6m")
    n_failed = fail.groupby("subscriber_id").size().rename("n_failed_6m")
    last_succ = succ.groupby("subscriber_id")["recharge_date"].max()
    recency = (SNAPSHOT_DATE - last_succ).dt.days.rename("recency_days")

    df = df.merge(n_success, on="subscriber_id", how="left")
    df = df.merge(n_failed, on="subscriber_id", how="left")
    df = df.merge(recency, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    return df