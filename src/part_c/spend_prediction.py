
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load clean subscriber data
data = pd.read_csv("data/clean/subscribers.csv")

# Only non-churned subscribers are used to train and evaluate the spend model
active = data[data["churned"] == 0].copy()

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

TARGET = "next_cycle_recharge_inr"

X = active[FEATURES]
y = active[TARGET]

# Split before model fitting and hyperparameter tuning
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n========== DATA SPLIT ==========")
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))

# Common alpha grid
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Linear Regression pipeline
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

# Ridge pipeline and cross-validation
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    return_train_score=False
)

ridge_search.fit(X_train, y_train)
best_ridge = ridge_search.best_estimator_

# Lasso pipeline and cross-validation
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    return_train_score=False
)

lasso_search.fit(X_train, y_train)
best_lasso = lasso_search.best_estimator_

# Evaluate all three models on the same test rows
models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

results = []

print("\n========== SPEND MODEL RESULTS ==========")

for name, model in models.items():
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    if name == "Ridge":
        best_alpha = ridge_search.best_params_["model__alpha"]
        cv_r2 = ridge_search.best_score_
        cv_std = ridge_search.cv_results_["std_test_score"][
            ridge_search.best_index_
        ]
    elif name == "Lasso":
        best_alpha = lasso_search.best_params_["model__alpha"]
        cv_r2 = lasso_search.best_score_
        cv_std = lasso_search.cv_results_["std_test_score"][
            lasso_search.best_index_
        ]
    else:
        best_alpha = None
        cv_r2 = None
        cv_std = None

    results.append({
        "model": name,
        "best_alpha": best_alpha,
        "cv_r2": cv_r2,
        "cv_std": cv_std,
        "test_r2": r2,
        "test_mae": mae,
        "test_rmse": rmse
    })

    print(f"\n{name}")
    print("Best alpha:", best_alpha)
    print("Cross-validation R2:", cv_r2)
    print("Cross-validation std:", cv_std)
    print("Test R2:", round(r2, 4))
    print("Test MAE:", round(mae, 4))
    print("Test RMSE:", round(rmse, 4))

# Save metrics
os.makedirs("outputs", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv("outputs/spend_model_results.csv", index=False)

# Save the best Ridge pipeline for revenue-at-risk calculation
joblib.dump(best_ridge, "outputs/ridge_spend_model.joblib")

print("\nBest Ridge alpha:", ridge_search.best_params_["model__alpha"])
print("Best Lasso alpha:", lasso_search.best_params_["model__alpha"])

# Report Lasso coefficients
lasso_coefficients = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": best_lasso.named_steps["model"].coef_
})

print("\n========== LASSO COEFFICIENTS ==========")
print(lasso_coefficients.to_string(index=False))

zero_features = lasso_coefficients.loc[
    np.isclose(lasso_coefficients["coefficient"], 0.0, atol=1e-10),
    "feature"
].tolist()

print("\nFeatures removed by Lasso:", zero_features)

lasso_coefficients.to_csv(
    "outputs/lasso_coefficients.csv",
    index=False
)

# Stability experiment: five random 80% training subsamples
linear_hours_coefficients = []
ridge_hours_coefficients = []

for k in range(5):
    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    linear_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    linear_stability.fit(X_sample, y_sample)
    ridge_stability.fit(X_sample, y_sample)

    hours_index = FEATURES.index("hours_watched_per_week")

    linear_hours_coefficients.append(
        linear_stability.named_steps["model"].coef_[hours_index]
    )

    ridge_hours_coefficients.append(
        ridge_stability.named_steps["model"].coef_[hours_index]
    )

linear_std = np.std(linear_hours_coefficients, ddof=0)
ridge_std = np.std(ridge_hours_coefficients, ddof=0)

print("\n========== COEFFICIENT STABILITY ==========")
print("Linear Regression coefficients:", linear_hours_coefficients)
print("Ridge coefficients:", ridge_hours_coefficients)
print("Linear Regression population std:", round(linear_std, 4))
print("Ridge population std:", round(ridge_std, 4))

assert ridge_std < linear_std

print("\nSpend prediction and stability analysis completed!")
