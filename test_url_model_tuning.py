
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import (
    StratifiedGroupKFold,
    RandomizedSearchCV
)

from xgboost import XGBClassifier


# 1. Load training data only
df = pd.read_csv("data/split/url_train.csv")

y = df["label"].to_numpy()
groups = df["Domain"].to_numpy()

X = df.drop(
    columns=["label", "URL", "Domain", "HasIPAddress"],
    errors="ignore"
)


# 2. Identify feature types
numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()


# 3. Build preprocessing pipeline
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


# 4. Complete model pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    ))
])


# 5. Hyperparameter search space
param_distributions = {
    "classifier__n_estimators": [150, 200, 250, 300],
    "classifier__max_depth": [3, 4, 5, 6, 7],
    "classifier__learning_rate": [0.03, 0.05, 0.1, 0.15],
    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0]
}


# 6. Domain-aware cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 7. RandomizedSearchCV
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=True
)


# 8. Execute search
print("Hyperparameter tuning started...")

search.fit(
    X,
    y,
    groups=groups
)


# 9. Display results
print("\n========== TUNING RESULTS ==========")

print("Best Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(search.best_score_)
