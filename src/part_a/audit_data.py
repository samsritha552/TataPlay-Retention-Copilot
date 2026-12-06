
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")


def audit_table(df, name):
    print(f"\n{'=' * 65}")
    print(f"RAW DATA AUDIT: {name}")
    print(f"{'=' * 65}")

    print("\nShape:", df.shape)

    audit = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_count": df.isnull().sum(),
        "missing_percentage": (
            df.isnull().sum() / len(df) * 100
        ).round(2)
    })

    print("\nColumn-wise audit:")
    print(audit.to_string())


# Audit every column
audit_table(subscribers, "SUBSCRIBERS")
audit_table(recharges, "RECHARGES")

# Additional reference checks
print("\n========== REFERENCE CHECKS ==========")

print("\nSUBSCRIBERS")
print("Rows:", len(subscribers))
print("Exact duplicate rows:", subscribers.duplicated().sum())
print("Distinct subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Blank age:", subscribers["age"].isna().sum())
print(
    "Age outside 10–100:",
    ((subscribers["age"] < 10) | (subscribers["age"] > 100)).sum()
)
print("Blank payment_mode:", subscribers["payment_mode"].isna().sum())
print("Distinct raw city spellings:", subscribers["city"].nunique())
print("Distinct raw auto_renew spellings:",
      subscribers["auto_renew"].nunique())
print(
    "Blank next_cycle_recharge_inr:",
    subscribers["next_cycle_recharge_inr"].isna().sum()
)

print("\nRECHARGES")
print("Rows:", len(recharges))
print("Exact duplicate rows:", recharges.duplicated().sum())
print("Distinct recharge IDs:", recharges["recharge_id"].nunique())

non_numeric_amounts = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
).isna()

print("Amounts that are not plain numbers:", non_numeric_amounts.sum())
print("Distinct raw status spellings:", recharges["status"].nunique())

valid_ids = set(subscribers["subscriber_id"])
orphan_count = (~recharges["subscriber_id"].isin(valid_ids)).sum()

print("Orphan recharge rows:", orphan_count)

print("\n========== RAW AUDIT COMPLETED ==========")
