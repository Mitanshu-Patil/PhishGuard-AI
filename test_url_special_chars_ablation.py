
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


# Load datasets
train_df = pd.read_csv("data/split/url_train.csv")
test_df = pd.read_csv("data/split/url_test.csv")

drop_columns = ["label", "URL", "Domain", "HasIPAddress"]

X_train = train_df.drop(columns=drop_columns, errors="ignore")
y_train = train_df["label"]

X_test = test_df.drop(columns=drop_columns, errors="ignore")
y_test = test_df["label"]


def evaluate_model(X_train, X_test, y_train, y_test, name):

    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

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

    print(f"\nTraining: {name}")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = {
        "Experiment": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Phishing Precision": precision_score(
            y_test, y_pred, pos_label=0, zero_division=0
        ),
        "Phishing Recall": recall_score(
            y_test, y_pred, pos_label=0, zero_division=0
        ),
        "Phishing F1": f1_score(
            y_test, y_pred, pos_label=0, zero_division=0
        )
    }

    print("\nResults:", results)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    return results


# Experiment A: With special characters
result_with_special = evaluate_model(
    X_train, X_test, y_train, y_test,
    "WITH SPECIAL CHARACTERS"
)


# Experiment B: Without special characters
X_train_without = X_train.drop(
    columns=["NoOfSpecialCharsInURL"]
)

X_test_without = X_test.drop(
    columns=["NoOfSpecialCharsInURL"]
)

result_without_special = evaluate_model(
    X_train_without, X_test_without, y_train, y_test,
    "WITHOUT SPECIAL CHARACTERS"
)


# Compare results
comparison = pd.DataFrame([
    result_with_special,
    result_without_special
])

print("\n========== SPECIAL CHARACTERS ABLATION ==========")
print(comparison.round(6).to_string(index=False))

comparison.to_csv(
    "artifact/url_model_trainer/special_chars_ablation_results.csv",
    index=False
)

print("\nResults saved successfully.")
