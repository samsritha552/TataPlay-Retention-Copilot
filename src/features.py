
"""Shared feature-building functions for churn modelling and the copilot."""

import pandas as pd


AS_OF_DATE = pd.Timestamp("2026-03-31")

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


def summarize_recharges(recharges):
    """Calculate successful and failed recharge counts and recency."""
    data = recharges.copy()

    data["recharge_date"] = pd.to_datetime(
        data["recharge_date"]
    )

    data = data[
        data["recharge_date"] <= AS_OF_DATE
    ].copy()

    counts = (
        data[data["status"].isin(["success", "failed"])]
        .groupby(["subscriber_id", "status"])
        .size()
        .unstack(fill_value=0)
    )

    for status in ["success", "failed"]:
        if status not in counts.columns:
            counts[status] = 0

    counts = counts[["success", "failed"]].rename(
        columns={
            "success": "n_success_6m",
            "failed": "n_failed_6m",
        }
    )

    successful = data[data["status"] == "success"]

    last_success = (
        successful.groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (AS_OF_DATE - last_success).dt.days
    recency.name = "recency_days"

    summary = counts.join(recency, how="outer").reset_index()

    return summary


def assemble_feature_table(subscribers, recharge_summary):
    """Combine subscriber records with precomputed recharge features."""
    data = subscribers.merge(
        recharge_summary,
        on="subscriber_id",
        how="left",
    )

    data["n_success_6m"] = (
        data["n_success_6m"].fillna(0).astype(int)
    )

    data["n_failed_6m"] = (
        data["n_failed_6m"].fillna(0).astype(int)
    )

    return data


def build_modeling_features(subscribers, recharges):
    """Build the complete modelling table using shared feature logic."""
    recharge_summary = summarize_recharges(recharges)

    return assemble_feature_table(
        subscribers,
        recharge_summary,
    )


def build_single_subscriber_features(
    subscriber,
    recharge_summary,
):
    """Build one subscriber's model input from a subscriber and recharge summary."""
    subscriber_df = pd.DataFrame([subscriber])

    summary_df = pd.DataFrame([{
        "subscriber_id": subscriber["subscriber_id"],
        "n_success_6m": recharge_summary["n_success_6m"],
        "n_failed_6m": recharge_summary["n_failed_6m"],
        "recency_days": recharge_summary["recency_days"],
    }])

    features = assemble_feature_table(
        subscriber_df,
        summary_df,
    )

    return features[ALL_FEATURES]
