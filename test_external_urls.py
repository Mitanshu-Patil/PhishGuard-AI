
import pandas as pd
from app.model_service import url_model_service
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load demo dataset
df = pd.read_csv("data/external/url_model_demo_test.csv")

actual = df["label"].values
predicted = []

# Predict using existing registered model
for url in df["url"]:
    result = url_model_service.predict_url(url)

    predicted.append(0 if result == "Phishing" else 1)

# Evaluation
print("\n========== EXTERNAL URL TEST ==========")

print("Total URLs:", len(df))
print("Accuracy:", accuracy_score(actual, predicted))

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    target_names=["Phishing", "Legitimate"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted))

df["prediction"] = predicted
df["prediction_label"] = df["prediction"].map({
    0: "Phishing",
    1: "Legitimate"
})

df["correct"] = df["label"] == df["prediction"]

df.to_csv("data/external/test_results.csv", index=False)

print("\nResults saved to data/external/test_results.csv")
