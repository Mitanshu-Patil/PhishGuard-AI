
import mlflow

from network_security.components.url_model_trainer import URLModelTrainer


mlflow.set_tracking_uri(
    "sqlite:///C:/Users/mitan/OneDrive/Desktop/"
    "Network_Security/mlflow.db"
)

mlflow.set_experiment(
    "Network Security - URL Only Model Comparison"
)

with mlflow.start_run(run_name="URL_Model_Comparison"):

    trainer = URLModelTrainer()

    results = trainer.initiate_model_trainer(
        train_file_path="artifact/url_data_transformation/X_train.npy",
        y_train_file_path="artifact/url_data_transformation/y_train.npy",
        test_file_path="artifact/url_data_transformation/X_test.npy",
        y_test_file_path="artifact/url_data_transformation/y_test.npy"
    )

print("\nTraining process completed.")
