
import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")
tickets = pd.read_csv("data/raw/tickets.csv")


# 1. Inspect categorical columns in subscribers
print("\n========== SUBSCRIBER CATEGORIES ==========")

categorical_columns = [
    "city",
    "payment_mode",
    "auto_renew",
    "closure_request_logged"
]

for column in categorical_columns:
    print(f"\n{column}:")
    print(subscribers[column].value_counts(dropna=False).to_string())


# 2. Inspect numeric subscriber columns
print("\n========== SUBSCRIBER NUMERIC VALUES ==========")

numeric_columns = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "next_cycle_recharge_inr",
    "churned"
]

for column in numeric_columns:
    print(f"\n{column}:")
    print(subscribers[column].describe().to_string())


# 3. Inspect recharge categories
print("\n========== RECHARGE CATEGORIES ==========")

for column in ["status", "channel"]:
    print(f"\n{column}:")
    print(recharges[column].value_counts(dropna=False).to_string())


# 4. Inspect recharge amounts
print("\n========== RECHARGE AMOUNT ==========")

recharge_amounts = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

print("Invalid amount values:")
print(
    recharges.loc[
        recharge_amounts.isna(),
        "amount_inr"
    ].value_counts().to_string()
)

print("\nValid amount summary:")
print(recharge_amounts.describe().to_string())


# 5. Inspect recharge dates
print("\n========== RECHARGE DATES ==========")

dates = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

print("Invalid dates:", dates.isna().sum())
print("Earliest date:", dates.min())
print("Latest date:", dates.max())


# 6. Check orphan recharge records
print("\n========== ORPHAN RECHARGES ==========")

subscriber_ids = set(subscribers["subscriber_id"])

orphan_rows = recharges[
    ~recharges["subscriber_id"].isin(subscriber_ids)
]

print("Orphan recharge rows:", len(orphan_rows))


# 7. Inspect ticket categories
print("\n========== TICKET CATEGORIES ==========")

print(tickets["true_category"].value_counts().to_string())


# 8. Inspect plan values
print("\n========== PLAN DETAILS ==========")

print(plans.to_string(index=False))
