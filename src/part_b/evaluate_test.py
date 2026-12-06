
import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)


# --------------------------------------------------
# 1. LOAD TEST DATA AND SAVED MODELS
# --------------------------------------------------

test = pd.read_csv("data/processed/test.csv")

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

X_test = test[FEATURES]
y_test = test[TARGET]

logistic_model = joblib.load("outputs/logistic_tuned.joblib")
rf_model = joblib.load("outputs/random_forest_tuned.joblib")

with open("outputs/selected_thresholds.json", "r") as file:
    thresholds = json.load(file)


# --------------------------------------------------
# 2. BUSINESS COST FUNCTION
# --------------------------------------------------

FN_COST = 1200
FP_COST = 300


def evaluate_model(model, threshold):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = FN_COST * fn + FP_COST * fp

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "cost_inr": cost,
        "probabilities": probabilities
    }


# --------------------------------------------------
# 3. EVALUATE BOTH MODELS
# --------------------------------------------------

logistic_result = evaluate_model(
    logistic_model,
    thresholds["Logistic Regression"]
)

rf_result = evaluate_model(
    rf_model,
    thresholds["Random Forest"]
)

results = []

for name, result in [
    ("Logistic Regression", logistic_result),
    ("Random Forest", rf_result)
]:

    results.append({
        "model": name,
        "TN": result["TN"],
        "FP": result["FP"],
        "FN": result["FN"],
        "TP": result["TP"],
        "accuracy": result["accuracy"],
        "precision": result["precision"],
        "recall": result["recall"],
        "f1": result["f1"],
        "cost_inr": result["cost_inr"]
    })


# --------------------------------------------------
# 4. BUSINESS POLICY BASELINES
# --------------------------------------------------

total = len(y_test)
actual_churners = int(y_test.sum())
actual_non_churners = total - actual_churners

no_action_cost = actual_churners * FN_COST
offer_everyone_cost = actual_non_churners * FP_COST

print("\n========== BUSINESS POLICY BASELINES ==========")
print("No action cost: INR", no_action_cost)
print("Offer everyone cost: INR", offer_everyone_cost)


# --------------------------------------------------
# 5. PRINT TEST RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== FINAL TEST RESULTS ==========")
print(results_df.round(3).to_string(index=False))


# --------------------------------------------------
# 6. CHECK FINAL MODEL SELECTION
# --------------------------------------------------

selected_model = "Random Forest"
selected_result = rf_result

print("\n========== SELECTED MODEL ==========")
print("Model:", selected_model)
print("Threshold:", thresholds[selected_model])
print("Test cost: INR", selected_result["cost_inr"])
print("Test recall:", round(selected_result["recall"], 3))
print("Test F1:", round(selected_result["f1"], 3))

print(
    "Cost reduction vs no action:",
    round(
        100 * (
            1 - selected_result["cost_inr"] / no_action_cost
        ),
        2
    ),
    "%"
)

# Acceptance criteria
assert selected_result["cost_inr"] <= 0.60 * no_action_cost
assert selected_result["recall"] >= 0.55
assert selected_result["f1"] >= 0.50

print("\nFINAL TEST EVALUATION COMPLETED!")
