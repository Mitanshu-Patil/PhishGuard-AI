
import numpy as np
import joblib
import yaml
import sys
import mlflow

from pathlib import Path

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
from network_security.entity.config_entity import (
    ModelEvaluationConfig
)


class ModelEvaluation:

    def __init__(
        self,
        model_evaluation_config: ModelEvaluationConfig
    ):
        self.model_evaluation_config = model_evaluation_config

    def initiate_model_evaluation(
        self,
        model_file_path,
        test_file_path,
        y_test_file_path
    ):

        try:

            # 1. Load trained model
            model = joblib.load(model_file_path)

            # 2. Load transformed testing data
            X_test = np.load(test_file_path)
            y_test = np.load(y_test_file_path)

            logger.info("Model and testing data loaded successfully")

            # 3. Generate predictions
            y_pred = model.predict(X_test)

            logger.info("Model predictions generated")

            # 4. Calculate evaluation metrics
            accuracy = accuracy_score(y_test, y_pred)

            # Label 0 represents phishing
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

            report = classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["Phishing", "Legitimate"],
                output_dict=True,
                zero_division=0
            )

            # 5. Prepare evaluation results
            evaluation_results = {
                "accuracy": float(accuracy),
                "phishing_precision": float(precision),
                "phishing_recall": float(recall),
                "phishing_f1_score": float(f1),
                "confusion_matrix": cm.tolist(),
                "classification_report": report
            }

            # 6. Log test metrics to current MLflow run
            if mlflow.active_run() is not None:

                mlflow.log_metrics({
                    "test_accuracy": accuracy,
                    "test_phishing_precision": precision,
                    "test_phishing_recall": recall,
                    "test_phishing_f1_score": f1
                })

                logger.info("Test metrics logged to MLflow")

            # 7. Create evaluation directory
            evaluation_dir = Path(
                self.model_evaluation_config.evaluation_dir
            )

            evaluation_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # 8. Save evaluation report
            report_path = Path(
                self.model_evaluation_config.evaluation_report_file_path
            )

            with open(report_path, "w") as file:

                yaml.safe_dump(
                    evaluation_results,
                    file,
                    sort_keys=False
                )

            # 9. Log evaluation report as MLflow artifact
            if mlflow.active_run() is not None:

                mlflow.log_artifact(
                    str(report_path),
                    artifact_path="evaluation"
                )

            logger.info("Model evaluation completed successfully")
            logger.info(f"Accuracy: {accuracy}")
            logger.info(f"Phishing precision: {precision}")
            logger.info(f"Phishing recall: {recall}")
            logger.info(f"Phishing F1 score: {f1}")

            # 10. Display results
            print("\nMODEL EVALUATION RESULTS")
            print("------------------------")

            print("Accuracy:", accuracy)
            print("Phishing Precision:", precision)
            print("Phishing Recall:", recall)
            print("Phishing F1 Score:", f1)

            print("\nConfusion Matrix:")
            print(cm)

            print("\nClassification Report:")

            print(
                classification_report(
                    y_test,
                    y_pred,
                    labels=[0, 1],
                    target_names=["Phishing", "Legitimate"],
                    zero_division=0
                )
            )

            print("\nEvaluation report saved:", report_path)

            return evaluation_results

        except Exception as e:

            logger.exception("Model evaluation failed")

            raise NetworkSecurityException(e, sys) from e
