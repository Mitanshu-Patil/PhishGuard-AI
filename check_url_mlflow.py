
import mlflow
from mlflow.tracking import MlflowClient

tracking_uri = (
    "sqlite:///C:/Users/mitan/OneDrive/Desktop/"
    "Network_Security/mlflow.db"
)

mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient()

experiment_name = "Network Security - URL Only Model Comparison"

experiment = client.get_experiment_by_name(experiment_name)

if experiment is None:
    print("URL-only experiment not found.")
else:
    print("Experiment found!")
    print("Experiment Name:", experiment.name)
    print("Experiment ID:", experiment.experiment_id)
    print("Experiment Status:", experiment.lifecycle_stage)
