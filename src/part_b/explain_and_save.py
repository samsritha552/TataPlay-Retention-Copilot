
import os
import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. LOAD MODELS AND TEST DATA
# --------------------------------------------------

rf_model = joblib.load("outputs/random_forest_tuned.joblib")
logistic_model = joblib.load("outputs/logistic_tuned.joblib")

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

X_test = test[FEATURES]


# --------------------------------------------------
# 2. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

preprocessor = rf_model.named_steps["preprocessor"]
classifier = rf_model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importances = classifier.feature_importances_

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_table = importance_table.sort_values(
    "importance",
    ascending=False
)

print("\n========== TOP 5 RANDOM FOREST FEATURES ==========")
print(importance_table.head(5).round(4).to_string(index=False))


# --------------------------------------------------
# 3. LOGISTIC REGRESSION COEFFICIENTS
# --------------------------------------------------

logistic_preprocessor = logistic_model.named_steps["preprocessor"]
logistic_classifier = logistic_model.named_steps["classifier"]

logistic_feature_names = (
    logistic_preprocessor.get_feature_names_out()
)

coefficients = logistic_classifier.coef_[0]

coefficient_table = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": coefficients
})

coefficient_table = coefficient_table.sort_values(
    "coefficient",
    ascending=False
)

print("\n========== TOP POSITIVE LOGISTIC COEFFICIENTS ==========")
print(coefficient_table.head(5).round(3).to_string(index=False))

print("\n========== TOP NEGATIVE LOGISTIC COEFFICIENTS ==========")
print(
    coefficient_table.tail(5)
    .sort_values("coefficient")
    .round(3)
    .to_string(index=False)
)


# --------------------------------------------------
# 4. SAVE THE SELECTED RANDOM FOREST MODEL
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

joblib.dump(
    rf_model,
    "outputs/churn_model.joblib"
)

print("\nSelected model saved to outputs/churn_model.joblib")


# --------------------------------------------------
# 5. VERIFY MODEL AFTER RELOADING
# --------------------------------------------------

original_predictions = rf_model.predict(X_test)

loaded_model = joblib.load("outputs/churn_model.joblib")

reloaded_predictions = loaded_model.predict(X_test)

identical = np.array_equal(
    original_predictions,
    reloaded_predictions
)

print("\n========== MODEL RELOAD VERIFICATION ==========")
print("Original and reloaded predictions identical:", identical)

assert identical, "Predictions changed after reloading the model!"


# --------------------------------------------------
# 6. SAVE TEST-SET CHURN SCORES
# --------------------------------------------------

churn_probabilities = loaded_model.predict_proba(X_test)[:, 1]

test_scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"],
    "churn_probability": churn_probabilities,
    "churned": test["churned"]
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("\n========== TEST SCORES SUMMARY ==========")
print("Rows saved:", len(test_scores))
print("Columns:", list(test_scores.columns))
print(test_scores.head().to_string(index=False))

print("\nEXPLANATION AND MODEL SAVING COMPLETED!")
