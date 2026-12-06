
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# --------------------------------------------------
# 1. LOAD SPLITS
# --------------------------------------------------

train = pd.read_csv("data/processed/train.csv")
validation = pd.read_csv("data/processed/validation.csv")

TARGET = "churned"

numeric_features = [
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
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Leakage columns
leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

y_train = train[TARGET]
y_validation = validation[TARGET]

# --------------------------------------------------
# 2. FUNCTION TO BUILD A PIPELINE
# --------------------------------------------------


def build_pipeline(numeric_cols, categorical_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    return Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", model)
    ])

# --------------------------------------------------
# 3. EXPERIMENT WITH LEAKAGE
# --------------------------------------------------


leaky_numeric = numeric_features + leakage_numeric
leaky_categorical = categorical_features + leakage_categorical

leaky_features = leaky_numeric + leaky_categorical

leaky_pipeline = build_pipeline(
    leaky_numeric,
    leaky_categorical
)

leaky_pipeline.fit(
    train[leaky_features],
    y_train
)

leaky_predictions = leaky_pipeline.predict(
    validation[leaky_features]
)

leaky_accuracy = accuracy_score(
    y_validation, leaky_predictions
)

leaky_f1 = f1_score(
    y_validation, leaky_predictions
)

# --------------------------------------------------
# 4. EXPERIMENT WITHOUT LEAKAGE
# --------------------------------------------------

clean_features = numeric_features + categorical_features

clean_pipeline = build_pipeline(
    numeric_features,
    categorical_features
)

clean_pipeline.fit(
    train[clean_features],
    y_train
)

clean_predictions = clean_pipeline.predict(
    validation[clean_features]
)

clean_accuracy = accuracy_score(
    y_validation, clean_predictions
)

clean_f1 = f1_score(
    y_validation, clean_predictions
)

# --------------------------------------------------
# 5. REPORT RESULTS
# --------------------------------------------------

results = pd.DataFrame([
    {
        "experiment": "With leakage",
        "accuracy": leaky_accuracy,
        "churn_f1": leaky_f1
    },
    {
        "experiment": "Without leakage",
        "accuracy": clean_accuracy,
        "churn_f1": clean_f1
    }
])

print("\n========== DATA LEAKAGE EXPERIMENT ==========")
print(results.round(3).to_string(index=False))

print("\nExcluded from all final model features:")
print("- closure_request_logged")
print("- next_cycle_recharge_inr")

print("\nLEAKAGE EXPERIMENT COMPLETED!")
