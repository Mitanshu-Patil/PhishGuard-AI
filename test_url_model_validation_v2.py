
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier


# 1. Load original URL training data
df = pd.read_csv("data/split/url_train.csv")

# 2. Separate target, domain and features
y = df["label"].to_numpy()
groups = df["Domain"].to_numpy()

X = df.drop(
    columns=[
        "label",
        "URL",
        "Domain",
        "HasIPAddress"
    ],
    errors="ignore"
)

# 3. Identify feature types
numerical_columns = X.select_dtypes(
    exclude=["object"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()


# 4. Define preprocessing pipelines
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ]
)


# 5. Define complete ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                eval_metric="logloss",
                n_jobs=-1
            )
        )
    ]
)


# 6. Domain-aware stratified cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    print(f"\n========== FOLD {fold} ==========")

    X_train_fold = X.iloc[train_idx]
    X_val_fold = X.iloc[val_idx]

    y_train_fold = y[train_idx]
    y_val_fold = y[val_idx]

    train_domains = set(groups[train_idx])
    val_domains = set(groups[val_idx])

    assert train_domains.isdisjoint(val_domains)

    model.fit(X_train_fold, y_train_fold)

    predictions = model.predict(X_val_fold)

    accuracy = accuracy_score(y_val_fold, predictions)

    precision = precision_score(
        y_val_fold,
        predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_val_fold,
        predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_val_fold,
        predictions,
        pos_label=0,
        zero_division=0
    )

    results.append([accuracy, precision, recall, f1])

    print("Accuracy:", accuracy)
    print("Phishing Precision:", precision)
    print("Phishing Recall:", recall)
    print("Phishing F1:", f1)

    print("Common domains:", len(train_domains & val_domains))


# 7. Final summary
results = np.array(results)

print("\n========== LEAKAGE-SAFE CV SUMMARY ==========")

metric_names = [
    "Accuracy",
    "Phishing Precision",
    "Phishing Recall",
    "Phishing F1"
]

for i, name in enumerate(metric_names):

    print(
        f"{name}: "
        f"Mean={results[:, i].mean():.6f}, "
        f"Std={results[:, i].std():.6f}"
    )
