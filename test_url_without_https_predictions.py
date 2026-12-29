
import pandas as pd
from network_security.components.url_feature_extractor import URLFeatureExtractor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier


# 1. Load dataset
df = pd.read_csv("data/processed/url_features.csv")

X = df.drop(columns=[
    "label", "Domain", "HasIPAddress", "IsHTTPS"
])

y = df["label"]
groups = df["Domain"]


# 2. Create domain-grouped train/test split
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(cv.split(X, y, groups))

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]


# 3. Identify features
num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()


# 4. Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])


# 5. Experimental model without HTTPS
model = Pipeline([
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


# 6. Train on training split only
print("Training experimental model...")
model.fit(X_train, y_train)


# 7. Test unseen URLs
test_urls = [
    "https://google.com",
    "https://www.google.com",
    "https://www.google.com/",
    "https://www.microsoft.com",
    "https://www.wikipedia.org",
    "https://www.amazon.com"
]

print("\n========== URL PREDICTIONS WITHOUT HTTPS ==========")

for url in test_urls:

    extractor = URLFeatureExtractor(url)
    features = extractor.extract_url_features()

    input_df = pd.DataFrame([features])
    input_df = input_df.drop(columns=["HasIPAddress", "IsHTTPS"])

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    print("\nURL:", url)
    print("Prediction:", "Phishing" if prediction == 0 else "Legitimate")
    print("Phishing probability:", round(probabilities[0], 6))
    print("Legitimate probability:", round(probabilities[1], 6))
