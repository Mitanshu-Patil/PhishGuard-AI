
import joblib
import pandas as pd
import shap

from pathlib import Path

from network_security.components.url_feature_extractor import URLFeatureExtractor


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Saved trained pipeline
MODEL_PATH = (
    BASE_DIR
    / "artifact"
    / "url_model_trainer"
    / "final_url_pipeline.pkl"
)


class URLModelService:

    def __init__(self):

        # Load trained pipeline directly
        self.model = joblib.load(MODEL_PATH)

        # Get preprocessing and classifier
        self.preprocessor = self.model.named_steps["preprocessor"]
        self.classifier = self.model.named_steps["classifier"]

        # Create SHAP explainer
        self.explainer = shap.TreeExplainer(self.classifier)

        print("URL model and SHAP explainer loaded successfully!")

    def extract_features(self, url):

        extractor = URLFeatureExtractor(url)
        features = extractor.extract_url_features()

        input_df = pd.DataFrame([features]).drop(
            columns=["HasIPAddress"]
        )

        return input_df

    def predict_url(self, url):

        input_df = self.extract_features(url)

        prediction = self.model.predict(input_df)[0]

        return "Phishing" if prediction == 0 else "Legitimate"

    def explain_url(self, url):

        input_df = self.extract_features(url)

        prediction = self.model.predict(input_df)[0]

        probabilities = self.model.predict_proba(input_df)[0]

        transformed = self.preprocessor.transform(input_df)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        feature_names = self.preprocessor.get_feature_names_out()

        transformed_df = pd.DataFrame(
            transformed,
            columns=feature_names
        )

        shap_explanation = self.explainer(transformed_df)

        values = shap_explanation.values[0]

        feature_importance = []

        for name, value in zip(feature_names, values):

            feature_importance.append({
                "feature": str(name),
                "impact": round(float(value), 6),
                "direction": (
                    "Legitimate" if value > 0 else "Phishing"
                )
            })

        feature_importance.sort(
            key=lambda x: abs(x["impact"]),
            reverse=True
        )

        return {
            "url": url,
            "prediction": "Phishing" if prediction == 0 else "Legitimate",
            "confidence": round(float(probabilities[prediction]) * 100, 2),
            "top_features": feature_importance[:5]
        }


url_model_service = URLModelService()
