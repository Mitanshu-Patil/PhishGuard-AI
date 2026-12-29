
import mlflow

# Step 1: Set where MLflow will store experiment data
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Step 2: Create or select an experiment
mlflow.set_experiment("Network Security - Phishing Detection")

# Step 3: Start a new experiment run
with mlflow.start_run():

    # Step 4: Record model parameters
    mlflow.log_param("algorithm", "XGBoost")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("learning_rate", 0.1)

    # Step 5: Record example evaluation metrics
    mlflow.log_metric("accuracy", 0.95)
    mlflow.log_metric("precision", 0.94)
    mlflow.log_metric("recall", 0.93)
    mlflow.log_metric("f1_score", 0.935)

    print("MLflow experiment recorded successfully!")
    