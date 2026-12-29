
import mlflow

from logger import logger

from network_security.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
    ModelPusherConfig
)

from network_security.components.data_ingestion import DataIngestion
from network_security.components.data_validation import DataValidation
from network_security.components.data_transformation import DataTransformation
from network_security.components.model_trainer import ModelTrainer
from network_security.components.model_evaluation import ModelEvaluation
from network_security.components.model_pusher import ModelPusher


class TrainingPipeline:

    def start_training_pipeline(self):

        try:

            # 1. Configure MLflow
            mlflow.set_tracking_uri(
                "http://127.0.0.1:5001"
            )

            mlflow.set_experiment(
                "Network Security - Phishing Detection"
            )

            logger.info("Training pipeline started")

            print("\n========== TRAINING PIPELINE STARTED ==========\n")

            # 2. Start one MLflow run for the complete pipeline
            with mlflow.start_run(
                run_name="XGBoost_Training"
            ):

                # 3. Data Ingestion
                logger.info("Data ingestion started")
                print("STEP 1: DATA INGESTION")

                ingestion_config = DataIngestionConfig()

                data_ingestion = DataIngestion(
                    data_ingestion_config=ingestion_config
                )

                train_path, test_path = (
                    data_ingestion.initiate_data_ingestion()
                )

                logger.info("Data ingestion completed successfully")

                # 4. Data Validation
                logger.info("Data validation started")
                print("\nSTEP 2: DATA VALIDATION")

                validation_config = DataValidationConfig()

                data_validation = DataValidation(
                    data_validation_config=validation_config
                )

                data_validation.initiate_data_validation(
                    train_file_path=train_path,
                    test_file_path=test_path
                )

                logger.info("Data validation completed successfully")

                # 5. Data Transformation
                logger.info("Data transformation started")
                print("\nSTEP 3: DATA TRANSFORMATION")

                transformation_config = DataTransformationConfig()

                data_transformation = DataTransformation(
                    data_transformation_config=transformation_config
                )

                transformed_train_path, transformed_test_path = (
                    data_transformation.initiate_data_transformation(
                        train_file_path=train_path,
                        test_file_path=test_path
                    )
                )

                y_train_path = (
                    transformation_config.transformed_dir / "y_train.npy"
                )

                y_test_path = (
                    transformation_config.transformed_dir / "y_test.npy"
                )

                logger.info("Data transformation completed successfully")

                # 6. Model Training
                logger.info("Model training started")
                print("\nSTEP 4: MODEL TRAINING")

                trainer_config = ModelTrainerConfig()

                model_trainer = ModelTrainer(
                    model_trainer_config=trainer_config
                )

                trained_model_path = (
                    model_trainer.initiate_model_trainer(
                        train_file_path=transformed_train_path,
                        y_train_file_path=y_train_path
                    )
                )

                logger.info("Model training completed successfully")

                # 7. Model Evaluation
                logger.info("Model evaluation started")
                print("\nSTEP 5: MODEL EVALUATION")

                evaluation_config = ModelEvaluationConfig()

                model_evaluation = ModelEvaluation(
                    model_evaluation_config=evaluation_config
                )

                evaluation_results = (
                    model_evaluation.initiate_model_evaluation(
                        model_file_path=trained_model_path,
                        test_file_path=transformed_test_path,
                        y_test_file_path=y_test_path
                    )
                )

                logger.info("Model evaluation completed successfully")

                # 8. Log evaluation summary
                mlflow.set_tag(
                    "model_type",
                    "XGBoost"
                )

                mlflow.set_tag(
                    "project",
                    "Network Security - Phishing Detection"
                )

                # 9. Model Pusher
                logger.info("Model pusher started")
                print("\nSTEP 6: MODEL PUSHER")

                pusher_config = ModelPusherConfig()

                model_pusher = ModelPusher(
                    model_pusher_config=pusher_config
                )

                final_model_path = (
                    model_pusher.initiate_model_pusher(
                        trained_model_file_path=trained_model_path
                    )
                )

                logger.info("Model pusher completed successfully")

                logger.info("Training pipeline completed successfully")

                print("\n========== TRAINING PIPELINE COMPLETED ==========")

                return {
                    "evaluation_results": evaluation_results,
                    "final_model_path": str(final_model_path)
                }

        except Exception as e:

            logger.exception("Training pipeline failed")

            raise RuntimeError(
                f"Training Pipeline Failed: {str(e)}"
            ) from e
