
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix


# --------------------------------------------------
# 1. LOAD VALIDATION DATA AND TUNED MODELS
# --------------------------------------------------

validation = pd.read_csv("data/processed/validation.csv")

FEATURES = [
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
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

TARGET = "churned"

X_validation = validation[FEATURES]
y_validation = validation[TARGET]

logistic_model = joblib.load("outputs/logistic_tuned.joblib")
rf_model = joblib.load("outputs/random_forest_tuned.joblib")


# --------------------------------------------------
# 2. BUSINESS COST FUNCTION
# --------------------------------------------------

FN_COST = 1200
FP_COST = 300


def calculate_cost(y_true, predictions):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (FN_COST * fn) + (FP_COST * fp)

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost_inr": total_cost
    }


# --------------------------------------------------
# 3. SEARCH THRESHOLDS ON VALIDATION DATA
# --------------------------------------------------

thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": rf_model
}

all_results = []
best_thresholds = {}

for model_name, model in models.items():

    probabilities = model.predict_proba(X_validation)[:, 1]

    model_results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        metrics = calculate_cost(y_validation, predictions)

        result = {
            "model": model_name,
            "threshold": threshold,
            **metrics
        }

        model_results.append(result)
        all_results.append(result)

    results_df = pd.DataFrame(model_results)

    # Choose the threshold with the lowest validation cost
    best_row = results_df.loc[results_df["cost_inr"].idxmin()]

    best_thresholds[model_name] = float(best_row["threshold"])

    print(f"\n========== {model_name.upper()} ==========")

    print(
        results_df[
            ["threshold", "TN", "FP", "FN", "TP", "cost_inr"]
        ].to_string(index=False)
    )

    print("\nBest threshold:", best_thresholds[model_name])
    print("Minimum validation cost: INR", int(best_row["cost_inr"]))


# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

pd.DataFrame(all_results).to_csv(
    "outputs/validation_threshold_costs.csv",
    index=False
)

with open("outputs/selected_thresholds.json", "w") as file:
    json.dump(best_thresholds, file, indent=4)


print("\nSaved:")
print("- outputs/validation_threshold_costs.csv")
print("- outputs/selected_thresholds.json")

print("\nTHRESHOLD SELECTION COMPLETED!")
