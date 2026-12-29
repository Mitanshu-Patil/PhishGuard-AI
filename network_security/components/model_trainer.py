
import numpy as np
import joblib
import sys
import mlflow
import mlflow.xgboost

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from logger import logger

from network_security.exception import NetworkSecurityException
from network_security.entity.config_entity import (
    ModelTrainerConfig
)


class ModelTrainer:

    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig
    ):
        self.model_trainer_config = model_trainer_config

    def initiate_model_trainer(
        self,
        train_file_path,
        y_train_file_path
    ):

        try:

            # 1. Load transformed training data
            X_train = np.load(train_file_path)
            y_train = np.load(y_train_file_path)

            logger.info("Training data loaded successfully")
            logger.info(f"X_train shape: {X_train.shape}")
            logger.info(f"y_train shape: {y_train.shape}")

            # 2. Initialize XGBoost classifier
            model = XGBClassifier(
                n_estimators=self.model_trainer_config.n_estimators,
                max_depth=self.model_trainer_config.max_depth,
                learning_rate=self.model_trainer_config.learning_rate,
                random_state=self.model_trainer_config.random_state,
                eval_metric="logloss",
                n_jobs=-1
            )

            # 3. Log hyperparameters
            mlflow.log_params({
                "model": "XGBClassifier",
                "n_estimators": self.model_trainer_config.n_estimators,
                "max_depth": self.model_trainer_config.max_depth,
                "learning_rate": self.model_trainer_config.learning_rate,
                "random_state": self.model_trainer_config.random_state
            })

            # 4. Train model
            logger.info("Model training started")

            model.fit(
                X_train,
                y_train
            )

            logger.info("Model training completed successfully")

            # 5. Generate training predictions
            y_pred = model.predict(X_train)

            # 6. Calculate training metrics
            accuracy = accuracy_score(y_train, y_pred)

            precision = precision_score(
                y_train,
                y_pred,
                pos_label=0,
                zero_division=0
            )

            recall = recall_score(
                y_train,
                y_pred,
                pos_label=0,
                zero_division=0
            )

            f1 = f1_score(
                y_train,
                y_pred,
                pos_label=0,
                zero_division=0
            )

            # 7. Log training metrics
            mlflow.log_metrics({
                "training_accuracy": accuracy,
                "training_phishing_precision": precision,
                "training_phishing_recall": recall,
                "training_phishing_f1_score": f1
            })

            # 8. Create model directory
            model_dir = Path(
                self.model_trainer_config.trained_model_dir
            )

            model_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # 9. Save trained model locally
            joblib.dump(
                model,
                self.model_trainer_config.trained_model_file_path
            )

            logger.info("Trained model saved successfully")

            # 10. Log model in MLflow
            mlflow.xgboost.log_model(
                model,
                artifact_path="model"
            )

            logger.info("Model logged successfully in MLflow")

            # 11. Display results
            print("\n========== MODEL TRAINING RESULTS ==========")

            print("Algorithm: XGBoost")
            print("Training Accuracy:", accuracy)
            print("Training Phishing Precision:", precision)
            print("Training Phishing Recall:", recall)
            print("Training Phishing F1 Score:", f1)

            print(
                "Model saved at:",
                self.model_trainer_config.trained_model_file_path
            )

            print("MLflow tracking completed!")

            print("============================================")

            return self.model_trainer_config.trained_model_file_path

        except Exception as e:

            logger.exception("Model training failed")

            raise NetworkSecurityException(e, sys) from e
