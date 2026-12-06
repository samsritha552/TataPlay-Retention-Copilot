
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Load raw files
subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")

print("Raw data loaded successfully!")

# --------------------------------------------------
# 1. CLEAN SUBSCRIBERS
# --------------------------------------------------

print("\nCleaning subscribers...")

# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

# Standardise city names
city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Standardise auto-renew values
renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map(renew_mapping)
)

subscribers["closure_request_logged"] = (
    subscribers["closure_request_logged"]
    .str.strip()
    .str.lower()
    .map(renew_mapping)
)

# Convert numeric columns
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
    subscribers[column] = pd.to_numeric(
        subscribers[column], errors="coerce"
    )

# Ages outside 10–100 become missing
invalid_age_mask = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
)

invalid_age_count = invalid_age_mask.sum()
subscribers.loc[invalid_age_mask, "age"] = float("nan")

print("Invalid ages converted to missing:", invalid_age_count)

# --------------------------------------------------
# 2. CLEAN RECHARGES
# --------------------------------------------------

print("\nCleaning recharges...")

# Remove exact duplicate recharge rows
recharges = recharges.drop_duplicates().copy()

# Remove recharges belonging to unknown subscribers
valid_subscriber_ids = set(subscribers["subscriber_id"])

orphan_mask = ~recharges["subscriber_id"].isin(
    valid_subscriber_ids
)

orphan_count = orphan_mask.sum()
recharges = recharges.loc[~orphan_mask].copy()

print("Orphan recharge rows removed:", orphan_count)

# Convert amount values directly to numbers.
# Values such as "INR 498" become missing temporarily.
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Rebuild invalid amounts using the subscriber's
# monthly_recharge_inr value.
monthly_amount_map = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amount_mask = recharges["amount_inr"].isna()
rebuilt_amount_count = invalid_amount_mask.sum()

recharges.loc[invalid_amount_mask, "amount_inr"] = (
    recharges.loc[invalid_amount_mask, "subscriber_id"]
    .map(monthly_amount_map)
)

print("Recharge amounts rebuilt:", rebuilt_amount_count)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# Standardise recharge status and channel
recharges["status"] = (
    recharges["status"].str.strip().str.lower()
)

recharges["channel"] = (
    recharges["channel"].str.strip().str.lower()
)

# --------------------------------------------------
# 3. PLANS
# --------------------------------------------------

# Plans are copied unchanged
print("\nPlans copied without changes.")

# --------------------------------------------------
# 4. VALIDATION
# --------------------------------------------------

print("\nValidating cleaned data...")

assert subscribers["subscriber_id"].is_unique
assert subscribers["city"].notna().all()
assert subscribers["city"].nunique() == 7
assert subscribers["auto_renew"].isin(["Yes", "No"]).all()

assert recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
).all()

assert recharges["amount_inr"].notna().all()
assert recharges["recharge_date"].notna().all()

assert subscribers["plan_id"].isin(
    plans["plan_id"]
).all()

# --------------------------------------------------
# 5. SAVE CLEAN TABLES
# --------------------------------------------------

subscribers.to_csv(
    CLEAN_DIR / "subscribers.csv", index=False
)

recharges.to_csv(
    CLEAN_DIR / "recharges.csv", index=False
)

plans.to_csv(
    CLEAN_DIR / "plans.csv", index=False
)

# --------------------------------------------------
# 6. CLEANING SUMMARY
# --------------------------------------------------

print("\n========== CLEANING SUMMARY ==========")

print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))
print("Plans:", len(plans))

print("\nCity counts:")
print(subscribers["city"].value_counts().to_string())

print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts().to_string())

print("\nMissing values in subscriber data:")
print(subscribers.isnull().sum().to_string())

print("\nRecharge status counts:")
print(recharges["status"].value_counts().to_string())

successful_total = recharges.loc[
    recharges["status"] == "success", "amount_inr"
].sum()

print("\nTotal successful recharge amount:", successful_total)

print("\n========== PART A CLEANING COMPLETED ==========")
