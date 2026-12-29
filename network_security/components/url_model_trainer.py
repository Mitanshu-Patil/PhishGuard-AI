
import sys
import time
import joblib
import numpy as np
import mlflow

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from logger import logger

from network_security.exception import NetworkSecurityException
from network_security.entity.config_entity import URLModelTrainerConfig


class URLModelTrainer:

    def __init__(self):
        self.config = URLModelTrainerConfig()

    def initiate_model_trainer(
        self,
        train_file_path,
        y_train_file_path,
        test_file_path,
        y_test_file_path
    ):

        try:

            # 1. Load transformed training and testing data
            X_train = np.load(train_file_path)
            y_train = np.load(y_train_file_path)

            X_test = np.load(test_file_path)
            y_test = np.load(y_test_file_path)

            logger.info("URL training and testing data loaded")
            logger.info(f"X_train shape: {X_train.shape}")
            logger.info(f"X_test shape: {X_test.shape}")

            # 2. Define models
            models = {
                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    random_state=self.config.random_state,
                    n_jobs=-1
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=200,
                    max_depth=20,
                    random_state=self.config.random_state,
                    n_jobs=-1
                ),

                "XGBoost": XGBClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=self.config.random_state,
                    eval_metric="logloss",
                    n_jobs=-1
                )
            }

            # 3. Create model directory
            Path(self.config.trained_model_dir).mkdir(
                parents=True,
                exist_ok=True
            )

            model_paths = {
                "Logistic Regression": self.config.logistic_regression_path,
                "Random Forest": self.config.random_forest_path,
                "XGBoost": self.config.xgboost_path
            }

            results = {}

            # 4. Train and evaluate each model
            for model_name, model in models.items():

                logger.info(f"{model_name} training started")

                start_time = time.time()

                model.fit(X_train, y_train)

                training_time = time.time() - start_time

                # Predictions on held-out test data
                y_pred = model.predict(X_test)

                # Label 0 represents phishing
                accuracy = accuracy_score(y_test, y_pred)

                precision = precision_score(
                    y_test,
                    y_pred,
                    pos_label=0,
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    y_pred,
                    pos_label=0,
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    y_pred,
                    pos_label=0,
                    zero_division=0
                )

                cm = confusion_matrix(
                    y_test,
                    y_pred,
                    labels=[0, 1]
                )

                # Save each model separately
                joblib.dump(model, model_paths[model_name])

                results[model_name] = {
                    "accuracy": accuracy,
                    "phishing_precision": precision,
                    "phishing_recall": recall,
                    "phishing_f1_score": f1,
                    "training_time_seconds": training_time,
                    "confusion_matrix": cm.tolist()
                }

                # Log each model in a separate MLflow run
                with mlflow.start_run(
                    run_name=model_name,
                    nested=True
                ):

                    mlflow.log_param("algorithm", model_name)
                    mlflow.log_param(
                        "training_records", len(X_train)
                    )
                    mlflow.log_param(
                        "testing_records", len(X_test)
                    )
                    mlflow.log_metric("test_accuracy", accuracy)
                    mlflow.log_metric(
                        "test_phishing_precision", precision
                    )
                    mlflow.log_metric(
                        "test_phishing_recall", recall
                    )
                    mlflow.log_metric(
                        "test_phishing_f1_score", f1
                    )
                    mlflow.log_metric(
                        "training_time_seconds", training_time
                    )

                logger.info(f"{model_name} training completed")

                print("\n======================================")
                print("MODEL:", model_name)
                print("Accuracy:", accuracy)
                print("Phishing Precision:", precision)
                print("Phishing Recall:", recall)
                print("Phishing F1 Score:", f1)
                print("Training Time:", training_time)
                print("Confusion Matrix:")
                print(cm)
                print("\nClassification Report:")
                print(
                    classification_report(
                        y_test,
                        y_pred,
                        target_names=["Phishing", "Legitimate"],
                        zero_division=0
                    )
                )

            print("\n========== MODEL COMPARISON ==========")

            for name, metrics in results.items():
                print(
                    f"{name}: "
                    f"Accuracy={metrics['accuracy']:.4f}, "
                    f"Phishing F1={metrics['phishing_f1_score']:.4f}"
                )

            print("\nAll three models saved successfully.")

            return results

        except Exception as e:

            logger.exception("URL model training failed")

            raise NetworkSecurityException(e, sys) from e
