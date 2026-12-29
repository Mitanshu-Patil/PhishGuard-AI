
import joblib
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# 1. Load original training and testing datasets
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


# 3. Identify feature types
numerical_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()


# 4. Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 5. Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 6. Combine preprocessing
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# 7. Build tuned XGBoost pipeline
final_model = Pipeline([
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


# 8. Train on complete training data
print("Training tuned XGBoost model...")

final_model.fit(X_train, y_train)

print("Training completed.")


# 9. Evaluate on untouched test data
y_pred = final_model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)


# 10. Display final results
print("\n========== FINAL URL MODEL RESULTS ==========")

print("Accuracy:", accuracy)
print("Phishing Precision:", precision)
print("Phishing Recall:", recall)
print("Phishing F1:", f1)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    )
)


# 11. Save complete pipeline
model_path = Path(
    "artifact/url_model_trainer/final_url_pipeline.pkl"
)

model_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(final_model, model_path)

print("\nFinal pipeline saved at:", model_path)
