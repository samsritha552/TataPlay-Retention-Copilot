
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import (
    create_preprocessor,
    ALL_FEATURES,
    TARGET
)

# --------------------------------------------------
# 1. LOAD TRAINING AND VALIDATION DATA
# --------------------------------------------------

train = pd.read_csv("data/processed/train.csv")
validation = pd.read_csv("data/processed/validation.csv")

X_train = train[ALL_FEATURES]
y_train = train[TARGET]

X_validation = validation[ALL_FEATURES]
y_validation = validation[TARGET]


# --------------------------------------------------
# 2. HELPER FUNCTION TO CREATE A PIPELINE
# --------------------------------------------------

def build_pipeline(classifier):

    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])


# --------------------------------------------------
# 3. MAJORITY-CLASS BASELINE
# --------------------------------------------------

baseline = build_pipeline(
    DummyClassifier(strategy="most_frequent")
)

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_validation)

print("\n========== MAJORITY BASELINE ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_validation, baseline_predictions), 3)
)

print(
    "Churn F1:",
    round(f1_score(y_validation, baseline_predictions), 3)
)


# --------------------------------------------------
# 4. LOGISTIC REGRESSION
# --------------------------------------------------

logistic = build_pipeline(
    LogisticRegression(max_iter=1000)
)

logistic.fit(X_train, y_train)

logistic_train_predictions = logistic.predict(X_train)
logistic_validation_predictions = logistic.predict(X_validation)

print("\n========== LOGISTIC REGRESSION ==========")

print(
    "Training accuracy:",
    round(accuracy_score(y_train, logistic_train_predictions), 3)
)

print(
    "Validation accuracy:",
    round(accuracy_score(y_validation, logistic_validation_predictions), 3)
)

print(
    "Validation precision:",
    round(precision_score(y_validation, logistic_validation_predictions), 3)
)

print(
    "Validation recall:",
    round(recall_score(y_validation, logistic_validation_predictions), 3)
)

print(
    "Validation churn F1:",
    round(f1_score(y_validation, logistic_validation_predictions), 3)
)


# --------------------------------------------------
# 5. UNRESTRICTED DECISION TREE
# --------------------------------------------------

decision_tree = build_pipeline(
    DecisionTreeClassifier(random_state=42)
)

decision_tree.fit(X_train, y_train)

tree_train_predictions = decision_tree.predict(X_train)
tree_validation_predictions = decision_tree.predict(X_validation)

print("\n========== UNRESTRICTED DECISION TREE ==========")

print(
    "Training accuracy:",
    round(accuracy_score(y_train, tree_train_predictions), 3)
)

print(
    "Validation accuracy:",
    round(accuracy_score(y_validation, tree_validation_predictions), 3)
)

print(
    "Validation churn F1:",
    round(f1_score(y_validation, tree_validation_predictions), 3)
)


# --------------------------------------------------
# 6. RANDOM FOREST
# --------------------------------------------------

random_forest = build_pipeline(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
)

random_forest.fit(X_train, y_train)

rf_train_predictions = random_forest.predict(X_train)
rf_validation_predictions = random_forest.predict(X_validation)

print("\n========== RANDOM FOREST ==========")

print(
    "Training accuracy:",
    round(accuracy_score(y_train, rf_train_predictions), 3)
)

print(
    "Validation accuracy:",
    round(accuracy_score(y_validation, rf_validation_predictions), 3)
)

print(
    "Validation churn F1:",
    round(f1_score(y_validation, rf_validation_predictions), 3)
)


# --------------------------------------------------
# 7. DECISION TREE DEPTH EXPERIMENT
# --------------------------------------------------

depth_results = []

for depth in range(1, 11):

    model = build_pipeline(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    validation_predictions = model.predict(X_validation)

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": accuracy_score(
            y_train, train_predictions
        ),
        "validation_churn_f1": f1_score(
            y_validation, validation_predictions
        )
    })

depth_table = pd.DataFrame(depth_results)

print("\n========== DECISION TREE DEPTH EXPERIMENT ==========")
print(depth_table.round(3).to_string(index=False))

print("\nBASELINE MODEL EXPERIMENTS COMPLETED!")
