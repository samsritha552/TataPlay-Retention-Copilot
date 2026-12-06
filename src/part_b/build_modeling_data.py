
"""Build the churn modelling dataset and stratified data splits."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_modeling_features,
)


CLEAN_DIR = Path("data/clean")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():
    """Create the modelling table and save train, validation, and test sets."""

    # 1. Load clean data
    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    recharges = pd.read_csv(
        CLEAN_DIR / "recharges.csv"
    )

    print("Clean subscriber and recharge data loaded.")

    # 2. Build features using the shared helper
    modeling_data = build_modeling_features(
        subscribers,
        recharges,
    )

    numeric_features = NUMERIC_FEATURES
    categorical_features = CATEGORICAL_FEATURES

    print("\n========== MODELLING DATA SUMMARY ==========")

    print("Total subscribers:", len(modeling_data))
    print("Churned subscribers:", modeling_data["churned"].sum())

    print(
        "Churn percentage:",
        round(modeling_data["churned"].mean() * 100, 2),
        "%",
    )

    print("Numeric features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))

    print(
        "Missing recency_days:",
        modeling_data["recency_days"].isna().sum(),
    )

    # 3. Three-way stratified split
    train_validation, test = train_test_split(
        modeling_data,
        test_size=0.20,
        stratify=modeling_data["churned"],
        random_state=42,
    )

    train, validation = train_test_split(
        train_validation,
        test_size=0.25,
        stratify=train_validation["churned"],
        random_state=42,
    )

    # 4. Save datasets
    modeling_data.to_csv(
        PROCESSED_DIR / "modeling_table.csv",
        index=False,
    )

    train.to_csv(
        PROCESSED_DIR / "train.csv",
        index=False,
    )

    validation.to_csv(
        PROCESSED_DIR / "validation.csv",
        index=False,
    )

    test.to_csv(
        PROCESSED_DIR / "test.csv",
        index=False,
    )

    # 5. Report split results
    print("\n========== SPLIT SUMMARY ==========")

    for name, dataset in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        print(
            f"{name}: {len(dataset)} rows, "
            f"{dataset['churned'].sum()} churners"
        )

    print("\nSaved files:")
    print("- data/processed/modeling_table.csv")
    print("- data/processed/train.csv")
    print("- data/processed/validation.csv")
    print("- data/processed/test.csv")

    print("\nMODELLING DATA PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()
