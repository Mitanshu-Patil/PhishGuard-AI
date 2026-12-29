
import pandas as pd

from network_security.components.prediction_pipeline import (
    PredictionPipeline
)

# Load original held-out test data
test_df = pd.read_csv(
    "artifact/data_ingestion/test.csv"
)

# Separate features and target
X_test = test_df.drop(columns=["label"])

# Remove the same excluded columns used during training
excluded_columns = [
    "Domain",
    "URLSimilarityIndex",
    "NoOfExternalRef",
    "FILENAME",
    "URL",
    "Title"
]

X_test = X_test.drop(
    columns=excluded_columns,
    errors="ignore"
)

# Select one test record
sample = X_test.iloc[[0]]

# Actual label
actual_label = test_df["label"].iloc[0]

# Initialize prediction pipeline
prediction_pipeline = PredictionPipeline()

# Predict
result = prediction_pipeline.predict(sample)

print("Actual label:", actual_label)
print("Predicted result:", result[0])
    