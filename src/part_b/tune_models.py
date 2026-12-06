import os
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from preprocessing import create_preprocessor, ALL_FEATURES, TARGET


# --------------------------------------------------
# 1. LOAD TRAINING DATA ONLY
# --------------------------------------------------

train = pd.read_csv("data/processed/train.csv")

X_train = train[ALL_FEATURES]
y_train = train[TARGET]


# --------------------------------------------------
# 2. CROSS-VALIDATION SETUP
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 3. LOGISTIC REGRESSION GRID SEARCH
# --------------------------------------------------

logistic_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_parameters = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\n========== TUNING LOGISTIC REGRESSION ==========")

logistic_search.fit(X_train, y_train)

logistic_best_index = logistic_search.best_index_

logistic_best_mean = logistic_search.best_score_

logistic_best_std = logistic_search.cv_results_[
    "std_test_score"
][logistic_best_index]

print("Best parameters:", logistic_search.best_params_)
print("Best mean CV F1:", round(logistic_best_mean, 3))
print("CV F1 standard deviation:", round(logistic_best_std, 3))


# --------------------------------------------------
# 4. RANDOM FOREST GRID SEARCH
# --------------------------------------------------

rf_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", RandomForestClassifier(random_state=42))
])

rf_parameters = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\n========== TUNING RANDOM FOREST ==========")

rf_search.fit(X_train, y_train)

rf_best_index = rf_search.best_index_

rf_best_mean = rf_search.best_score_

rf_best_std = rf_search.cv_results_[
    "std_test_score"
][rf_best_index]

print("Best parameters:", rf_search.best_params_)
print("Best mean CV F1:", round(rf_best_mean, 3))
print("CV F1 standard deviation:", round(rf_best_std, 3))


# --------------------------------------------------
# 5. COMPARE THE TWO TUNED MODELS
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "best_cv_f1": logistic_best_mean,
        "cv_std": logistic_best_std
    },
    {
        "model": "Random Forest",
        "best_cv_f1": rf_best_mean,
        "cv_std": rf_best_std
    }
])

print("\n========== CROSS-VALIDATION COMPARISON ==========")
print(comparison.round(3).to_string(index=False))

print("\nLOGISTIC REGRESSION COMBINATIONS:", 5)
print("RANDOM FOREST COMBINATIONS:", 45)
print("RANDOM FOREST TOTAL FITS:", 45 * 5)

print("\nCROSS-VALIDATION TUNING COMPLETED!")
# Save the best tuned models
os.makedirs("outputs", exist_ok=True)

joblib.dump(
    logistic_search.best_estimator_,
    "outputs/logistic_tuned.joblib"
)

joblib.dump(
    rf_search.best_estimator_,
    "outputs/random_forest_tuned.joblib"
)

print("\nTuned models saved successfully!")
