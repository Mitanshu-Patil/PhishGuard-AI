
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load transformed training data
X_train = np.load(
    "artifact/url_data_transformation/X_train.npy"
)

y_train = np.load(
    "artifact/url_data_transformation/y_train.npy"
)

# Load domains in the same order as the training CSV
train_df = pd.read_csv("data/split/url_train.csv")
groups = train_df["Domain"].to_numpy()

# Check alignment
assert len(X_train) == len(y_train) == len(groups)

# Initialize XGBoost with the same baseline parameters
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

# Five-fold domain-aware stratified validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_train, y_train, groups),
    start=1
):

    print(f"\n========== FOLD {fold} ==========")

    X_fold_train = X_train[train_idx]
    y_fold_train = y_train[train_idx]

    X_fold_val = X_train[val_idx]
    y_fold_val = y_train[val_idx]

    model.fit(X_fold_train, y_fold_train)

    predictions = model.predict(X_fold_val)

    accuracy = accuracy_score(y_fold_val, predictions)

    precision = precision_score(
        y_fold_val,
        predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_fold_val,
        predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_fold_val,
        predictions,
        pos_label=0,
        zero_division=0
    )

    results.append([accuracy, precision, recall, f1])

    print("Accuracy:", accuracy)
    print("Phishing Precision:", precision)
    print("Phishing Recall:", recall)
    print("Phishing F1:", f1)

# Calculate mean and standard deviation
results = np.array(results)

metric_names = [
    "Accuracy",
    "Phishing Precision",
    "Phishing Recall",
    "Phishing F1"
]

print("\n========== CROSS VALIDATION SUMMARY ==========")

for i, name in enumerate(metric_names):
    print(
        f"{name}: "
        f"Mean={results[:, i].mean():.6f}, "
        f"Std={results[:, i].std():.6f}"
    )
