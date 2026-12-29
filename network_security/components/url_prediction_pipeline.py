
from pathlib import Path

import joblib
import pandas as pd

from network_security.components.url_feature_extractor import URLFeatureExtractor


class URLPredictionPipeline:

    def __init__(self):

        # Locate the project root
        project_root = Path(__file__).resolve().parents[2]

        # Load the complete trained pipeline
        model_path = (
            project_root
            / "artifact"
            / "url_model_trainer"
            / "final_url_pipeline.pkl"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained URL model not found: {model_path}"
            )

        self.model = joblib.load(model_path)

    def predict(self, url: str):

        # Step 1: Extract URL features
        extractor = URLFeatureExtractor(url)

        features = extractor.extract_url_features()

        # Step 2: Convert dictionary into DataFrame
        input_df = pd.DataFrame([features])

        # Step 3: Remove features excluded during training
        input_df = input_df.drop(
            columns=["HasIPAddress"]
        )

        # Step 4: Predict using the complete pipeline
        prediction = self.model.predict(input_df)[0]

        # Step 5: Convert numeric prediction into readable output
        if prediction == 0:
            result = "Phishing"
        else:
            result = "Legitimate"

        return result
