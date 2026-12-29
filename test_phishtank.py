
import pandas as pd
from app.model_service import url_model_service

df = pd.read_csv("data/external/online-valid.csv")

# Test 20 verified phishing URLs
sample = df.head(20)

correct = 0

for url in sample["url"]:
    prediction = url_model_service.predict_url(url)

    if prediction == "Phishing":
        correct += 1

    print(f"{prediction} | {url}")

print("\n========== RESULTS ==========")
print("Total tested:", len(sample))
print("Detected as phishing:", correct)
print("Missed:", len(sample) - correct)
print("Detection rate:", round(correct / len(sample) * 100, 2), "%")
