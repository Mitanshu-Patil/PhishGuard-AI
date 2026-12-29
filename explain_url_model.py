
import mlflow
import shap
import pandas as pd
import matplotlib.pyplot as plt

from network_security.components.url_feature_extractor import URLFeatureExtractor

# 1. Load registered model
mlflow.set_tracking_uri(
    "sqlite:///C:/Users/mitan/OneDrive/Desktop/Network_Security/mlflow.db"
)

pipeline = mlflow.sklearn.load_model(
    "models:/URL_Phishing_Detection_Model/1"
)

print("Model loaded successfully!")


# 2. Extract URL features
url = "https://www.google.com"

extractor = URLFeatureExtractor(url)
features = extractor.extract_url_features()

input_df = pd.DataFrame([features]).drop(
    columns=["HasIPAddress"]
)

print("\nExtracted features:")
print(input_df)


# 3. Get preprocessing and XGBoost classifier
preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

X_transformed = preprocessor.transform(input_df)

feature_names = preprocessor.get_feature_names_out()

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)


# 4. SHAP explainer
explainer = shap.TreeExplainer(classifier)

shap_values = explainer(X_transformed_df)


# 5. Display prediction
prediction = pipeline.predict(input_df)[0]

print("\nPrediction:",
      "Phishing" if prediction == 0 else "Legitimate")


# 6. SHAP feature importance plot
shap.plots.bar(shap_values[0], max_display=15, show=False)

plt.title("Top Features Influencing URL Prediction")
plt.tight_layout()
plt.savefig("url_shap_explanation.png", dpi=300)
plt.show()

print("\nSHAP explanation saved successfully!")
