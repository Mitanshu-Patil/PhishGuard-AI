
import sys
import joblib
import pandas as pd
import mlflow
import mlflow.xgboost

from pathlib import Path

from network_security.exception import NetworkSecurityException
from logger import logger


class PredictionPipeline:

    def __init__(self):

        # Connect to existing MLflow database
        mlflow.set_tracking_uri(
            "sqlite:///C:/Users/mitan/OneDrive/Desktop/"
            "Network_Security/mlflow.db"
        )

        # Saved preprocessing object
        self.preprocessor_path = Path(
            "artifact/data_transformation/preprocessor.pkl"
        )

        # Registered model URI
        self.model_uri = (
            "models:/Phishing_Detection_Model@candidate"
        )

    def predict(self, input_data: pd.DataFrame):

        try:

            logger.info("Prediction process started")

            # 1. Validate input
            if not isinstance(input_data, pd.DataFrame):
                raise ValueError("Input must be a pandas DataFrame")

            # 2. Load preprocessor
            preprocessor = joblib.load(
                self.preprocessor_path
            )

            # 3. Check expected columns
            expected_columns = list(
                preprocessor.feature_names_in_
            )

            if list(input_data.columns) != expected_columns:
                raise ValueError(
                    "Input columns do not match training features"
                )

            # 4. Transform input
            transformed_data = preprocessor.transform(
                input_data
            )

            # 5. Load registered model
            model = mlflow.xgboost.load_model(
                self.model_uri
            )

            # 6. Generate predictions
            predictions = model.predict(
                transformed_data
            )

            # 7. Convert labels into readable results
            results = [
                "Phishing" if prediction == 0
                else "Legitimate"
                for prediction in predictions
            ]

            logger.info("Prediction completed successfully")

            return results

        except Exception as e:

            logger.exception("Prediction failed")

            raise NetworkSecurityException(
                e, sys
            ) from e
