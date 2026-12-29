
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier


# 1. Load dataset
df = pd.read_csv("data/processed/url_features.csv")

# 2. Remove three features and metadata
X = df.drop(columns=[
    "label",
    "Domain",
    "HasIPAddress",
    "IsHTTPS",
    "URLLength",
    "NoOfSpecialCharsInURL"
])

y = df["label"]
groups = df["Domain"]


# 3. Identify feature types
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()


# 4. Preprocessing
preprocessor = ColumnTransformer([
    ("numerical", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])


# 5. XGBoost model
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.7,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])


# 6. Domain-grouped cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 7. Evaluate
print("Starting cross-validation...")

scores = cross_validate(
    pipeline,
    X,
    y,
    groups=groups,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"],
    n_jobs=-1
)


# 8. Results
print("\n========== MODEL WITHOUT THREE FEATURES ==========")

for metric in ["accuracy", "precision", "recall", "f1"]:
    values = scores[f"test_{metric}"]
    print(f"{metric.upper()}: {values.mean():.6f} +/- {values.std():.6f}")

print("\nExperiment completed.")
