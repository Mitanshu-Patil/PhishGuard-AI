
import mlflow
import mlflow.xgboost

# Connect to your MLflow database
mlflow.set_tracking_uri(
    "sqlite:///C:/Users/mitan/OneDrive/Desktop/Network_Security/mlflow.db"
)

# Registered model URI using candidate alias
model_uri = "models:/Phishing_Detection_Model@candidate"

# Load the registered XGBoost model
model = mlflow.xgboost.load_model(model_uri)

print("Model loaded successfully!")
print("Model type:", type(model))
print("Model:", model)
