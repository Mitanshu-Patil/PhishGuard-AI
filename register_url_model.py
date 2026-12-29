
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path
from mlflow.tracking import MlflowClient


# =====================================================
# 1. CONNECT TO EXISTING MLFLOW DATABASE
# =====================================================

tracking_uri = (
    "sqlite:///C:/Users/mitan/OneDrive/Desktop/"
    "Network_Security/mlflow.db"
)

mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient()


# =====================================================
# 2. SELECT URL-ONLY EXPERIMENT
# =====================================================

experiment_name = "Network Security - URL Only Model Comparison"

mlflow.set_experiment(experiment_name)

print("MLflow experiment selected:", experiment_name)


# =====================================================
# 3. LOAD FINAL TRAINED URL PIPELINE
# =====================================================

model_path = Path(
    "artifact/url_model_trainer/final_url_pipeline.pkl"
)

if not model_path.exists():
    raise FileNotFoundError(
        f"Final URL model not found: {model_path}"
    )

final_model = joblib.load(model_path)

print("Final URL pipeline loaded successfully.")


# =====================================================
# 4. REGISTERED MODEL NAME
# =====================================================

model_name = "URL_Phishing_Detection_Model"


# =====================================================
# 5. LOG AND REGISTER MODEL
# =====================================================

with mlflow.start_run(
    run_name="Final_URL_Tuned_Model"
) as run:

    # Log model parameters
    mlflow.log_param("model_type", "XGBoost")
    mlflow.log_param("model_scope", "URL-only")
    mlflow.log_param("n_estimators", 300)
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("learning_rate", 0.1)
    mlflow.log_param("subsample", 0.7)
    mlflow.log_param("colsample_bytree", 0.9)

    # Log previously measured test metrics
    mlflow.log_metric("test_accuracy", 0.9966223393)
    mlflow.log_metric("test_phishing_precision", 0.9985502175)
    mlflow.log_metric("test_phishing_recall", 0.9935336251)
    mlflow.log_metric("test_phishing_f1", 0.9960356048)

    # Log complete preprocessing + XGBoost pipeline
    model_info = mlflow.sklearn.log_model(
        sk_model=final_model,
        name="model",
        registered_model_name=model_name,
        skops_trusted_types=[
            "numpy.dtype",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier"
        ]
    )

    print("\nModel logged and registered successfully!")
    print("Run ID:", run.info.run_id)
    print("Model Name:", model_name)
    print("Model URI:", model_info.model_uri)


# =====================================================
# 6. DISPLAY REGISTERED MODEL VERSIONS
# =====================================================

print("\n========== REGISTERED URL MODEL ==========")

versions = client.search_model_versions(
    f"name='{model_name}'"
)

for version in versions:
    print("Model Name:", version.name)
    print("Version:", version.version)
    print("Status:", version.status)
    print("Run ID:", version.run_id)

print("\nURL MODEL REGISTRATION PROCESS COMPLETED.")
