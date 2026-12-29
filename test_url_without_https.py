
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier


# 1. Load dataset
df = pd.read_csv("data/processed/url_features.csv")

print("Dataset loaded:", df.shape)


# 2. Separate features and target
X = df.drop(columns=[
    "label",
    "Domain",
    "HasIPAddress",
    "IsHTTPS"
])

y = df["label"]
groups = df["Domain"]


# 3. Identify numerical and categorical features
num_cols = X.select_dtypes(include=["number"]).columns.tolist()

cat_cols = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()


print("Numerical features:", len(num_cols))
print("Categorical features:", len(cat_cols))
print("HTTPS feature removed successfully.")


# 4. Numerical preprocessing
numeric_pipeline = Pipeline([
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
    ("numerical", numeric_pipeline, num_cols),
    ("categorical", categorical_pipeline, cat_cols)
])


# 7. XGBoost model
classifier = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.7,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)


# 8. Complete ML pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])


# 9. Domain-grouped cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 10. Run cross-validation
print("\nStarting 5-fold cross-validation...")

scores = cross_validate(
    pipeline,
    X,
    y,
    groups=groups,
    cv=cv,
    scoring=[
        "accuracy",
        "precision",
        "recall",
        "f1"
    ],
    n_jobs=-1
)


# 11. Display results
print("\n========== MODEL WITHOUT HTTPS ==========")

for metric in ["accuracy", "precision", "recall", "f1"]:

    values = scores[f"test_{metric}"]

    print(
        f"{metric.upper()}: "
        f"{values.mean():.6f} "
        f"+/- {values.std():.6f}"
    )

print("\nExperiment completed successfully.")
