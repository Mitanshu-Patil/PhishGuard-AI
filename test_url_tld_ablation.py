
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# 1. Load the same train/test datasets
train_df = pd.read_csv("data/split/url_train.csv")
test_df = pd.read_csv("data/split/url_test.csv")

# 2. Separate features and target
drop_columns = [
    "label",
    "URL",
    "Domain",
    "HasIPAddress"
]

X_train = train_df.drop(
    columns=drop_columns,
    errors="ignore"
)

y_train = train_df["label"]

X_test = test_df.drop(
    columns=drop_columns,
    errors="ignore"
)

y_test = test_df["label"]


def evaluate_model(X_train, X_test, y_train, y_test, experiment_name):

    # Identify feature types
    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # Same tuned XGBoost parameters
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.7,
            colsample_bytree=0.9,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        ))
    ])

    print(f"\nTraining: {experiment_name}")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label=0, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, pos_label=0, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, pos_label=0, zero_division=0
    )

    cm = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    print(f"\n========== {experiment_name} ==========")
    print("Accuracy:", round(accuracy, 6))
    print("Phishing Precision:", round(precision, 6))
    print("Phishing Recall:", round(recall, 6))
    print("Phishing F1:", round(f1, 6))
    print("Confusion Matrix:")
    print(cm)

    return {
        "Experiment": experiment_name,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1": f1
    }


# EXPERIMENT A: With TLD
result_with_tld = evaluate_model(
    X_train,
    X_test,
    y_train,
    y_test,
    "WITH TLD"
)


# EXPERIMENT B: Without TLD
X_train_without_tld = X_train.drop(columns=["TLD"])
X_test_without_tld = X_test.drop(columns=["TLD"])

result_without_tld = evaluate_model(
    X_train_without_tld,
    X_test_without_tld,
    y_train,
    y_test,
    "WITHOUT TLD"
)


# Compare results
comparison = pd.DataFrame([
    result_with_tld,
    result_without_tld
])

print("\n========== FINAL COMPARISON ==========")
print(comparison.round(6).to_string(index=False))

comparison.to_csv(
    "artifact/url_model_trainer/tld_ablation_results.csv",
    index=False
)

print("\nComparison saved successfully.")
