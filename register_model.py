
import mlflow
from mlflow.tracking import MlflowClient

# Connect to the existing SQLite tracking database
tracking_uri = (
    "sqlite:///C:/Users/mitan/OneDrive/Desktop/"
    "Network_Security/mlflow.db"
)

mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient()

# Existing successful training run
run_id = "5946744b5dc549799f2108f587a3b188"

# Model artifact location
model_uri = f"runs:/{run_id}/model"

# Registered model name
model_name = "Phishing_Detection_Model"

# Create registered model if it does not exist
try:
    client.create_registered_model(model_name)
    print("Registered model created successfully.")

except mlflow.exceptions.MlflowException as e:
    if "already exists" in str(e).lower():
        print("Registered model already exists.")
    else:
        raise

# Register existing model as a new version
model_version = mlflow.register_model(
    model_uri=model_uri,
    name=model_name
)

print("Model registered successfully!")
print("Model Name:", model_version.name)
print("Model Version:", model_version.version)
print("Model Status:", model_version.status)
