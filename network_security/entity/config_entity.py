
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DataIngestionConfig:
    """
    Configuration for Data Ingestion.
    """

    raw_data_path: Path = Path("data/raw/phisingData.csv")

    ingested_dir: Path = Path(
        "artifact/data_ingestion"
    )

    train_file_path: Path = Path(
        "artifact/data_ingestion/train.csv"
    )

    test_file_path: Path = Path(
        "artifact/data_ingestion/test.csv"
    )

    test_size: float = 0.2

    random_state: int = 42


@dataclass
class DataValidationConfig:
    """
    Configuration for Data Validation.
    """

    schema_file_path: Path = Path(
        "config/schema.yaml"
    )

    validation_dir: Path = Path(
        "artifact/data_validation"
    )

    validation_report_file_path: Path = Path(
        "artifact/data_validation/validation_report.yaml"
    )


@dataclass
class DataTransformationConfig:
    """
    Configuration for Data Transformation.
    """

    transformed_dir: Path = Path(
        "artifact/data_transformation"
    )

    preprocessor_file_path: Path = Path(
        "artifact/data_transformation/preprocessor.pkl"
    )

    transformed_train_file_path: Path = Path(
        "artifact/data_transformation/train.npy"
    )

    transformed_test_file_path: Path = Path(
        "artifact/data_transformation/test.npy"
    )



@dataclass
class ModelTrainerConfig:
    """
    Configuration for Model Training.
    """

    trained_model_dir: Path = Path(
        "artifact/model_trainer"
    )

    trained_model_file_path: Path = Path(
        "artifact/model_trainer/model.pkl"
    )

    n_estimators: int = 200

    max_depth: int = 6

    learning_rate: float = 0.1

    random_state: int = 42




@dataclass
class ModelEvaluationConfig:
    """
    Configuration for Model Evaluation.
    """

    evaluation_dir: Path = Path(
        "artifact/model_evaluation"
    )

    evaluation_report_file_path: Path = Path(
        "artifact/model_evaluation/evaluation_report.yaml"
    )



@dataclass
class ModelPusherConfig:
    """
    Configuration for Model Pusher.
    """

    final_model_dir: Path = Path(
        "saved_models"
    )

    final_model_file_path: Path = Path(
        "saved_models/phishing_detection_model.pkl"
    )

@dataclass
class URLDataTransformationConfig:
    """
    Configuration for URL-only feature preprocessing.
    """

    # Input datasets
    train_file_path: Path = Path(
        "data/split/url_train.csv"
    )

    test_file_path: Path = Path(
        "data/split/url_test.csv"
    )

    # Output directory
    transformed_dir: Path = Path(
        "artifact/url_data_transformation"
    )

    # Saved preprocessor
    preprocessor_file_path: Path = Path(
        "artifact/url_data_transformation/url_preprocessor.pkl"
    )

    # Transformed feature files
    transformed_train_file_path: Path = Path(
        "artifact/url_data_transformation/X_train.npy"
    )

    transformed_test_file_path: Path = Path(
        "artifact/url_data_transformation/X_test.npy"
    )

    # Target files
    train_target_file_path: Path = Path(
        "artifact/url_data_transformation/y_train.npy"
    )

    test_target_file_path: Path = Path(
        "artifact/url_data_transformation/y_test.npy"
    )


@dataclass
class URLModelTrainerConfig:
    """
    Configuration for URL-only model training.
    """

    trained_model_dir: Path = Path(
        "artifact/url_model_trainer"
    )

    logistic_regression_path: Path = Path(
        "artifact/url_model_trainer/logistic_regression.pkl"
    )

    random_forest_path: Path = Path(
        "artifact/url_model_trainer/random_forest.pkl"
    )

    xgboost_path: Path = Path(
        "artifact/url_model_trainer/xgboost.pkl"
    )

    random_state: int = 42
