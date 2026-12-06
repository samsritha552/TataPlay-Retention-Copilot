
import os
import joblib
import pandas as pd

# --------------------------------------------------
# 1. Load saved models and Part B / Part C outputs
# --------------------------------------------------

ridge_model = joblib.load("outputs/ridge_spend_model.joblib")

test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")


# --------------------------------------------------
# 2. Merge test subscribers with their original features
# --------------------------------------------------

priority_data = test_scores.merge(
    subscribers,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Add segment names
priority_data = priority_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)


# --------------------------------------------------
# 3. Predict next-cycle recharge
# --------------------------------------------------

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Predict for ALL 480 test subscribers,
# including subscribers whose actual outcome is churned = 1.
priority_data["predicted_next_recharge_inr"] = (
    ridge_model.predict(priority_data[FEATURES])
)


# --------------------------------------------------
# 4. Calculate revenue at risk
# --------------------------------------------------

priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)


# --------------------------------------------------
# 5. Select the TOP 15 subscribers
# --------------------------------------------------

priority_list = (
    priority_data
    .sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )
    .head(15)
    .copy()
)


# --------------------------------------------------
# 6. Keep only the required columns
# --------------------------------------------------

priority_list = priority_list[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned_x"
    ]
].rename(
    columns={"churned_x": "churned"}
)


# --------------------------------------------------
# 7. Save the output
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

priority_list.to_csv(
    "outputs/retention_priority.csv",
    index=False
)


# --------------------------------------------------
# 8. Calculate summary statistics
# --------------------------------------------------

total_revenue_at_risk = (
    priority_list["revenue_at_risk_inr"].sum()
)

actual_churners = int(
    priority_list["churned"].sum()
)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\n========== TOP 15 RETENTION PRIORITIES ==========")

print(
    priority_list.round(2).to_string(index=False)
)

print("\n========== REVENUE AT RISK SUMMARY ==========")

print("Subscribers selected:", len(priority_list))

print(
    "Total revenue at risk: INR",
    round(total_revenue_at_risk, 2)
)

print(
    "Actually churned:",
    actual_churners,
    "out of 15"
)


# --------------------------------------------------
# 10. Validate the output
# --------------------------------------------------

assert len(priority_list) == 15
assert priority_list["subscriber_id"].nunique() == 15
assert priority_list["segment_name"].notna().all()
assert priority_list["predicted_next_recharge_inr"].notna().all()
assert priority_list["revenue_at_risk_inr"].notna().all()

print("\nSaved to outputs/retention_priority.csv")
print("Revenue-at-risk analysis completed!")
