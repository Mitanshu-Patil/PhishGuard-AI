
import pandas as pd

from network_security.components.url_feature_extractor import (
    URLFeatureExtractor
)

from network_security.components.url_prediction_pipeline import (
    URLPredictionPipeline
)


url = "https://example.com"

# Extract features
extractor = URLFeatureExtractor(url)
features = extractor.extract_url_features()

# Create DataFrame
input_df = pd.DataFrame([features])

# Drop the feature excluded during training
input_df = input_df.drop(columns=["HasIPAddress"])

# Load model
pipeline = URLPredictionPipeline()

# Get prediction and phishing probability
prediction = pipeline.model.predict(input_df)[0]
probabilities = pipeline.model.predict_proba(input_df)[0]

print("\nExtracted Features:")
print(input_df.T)

print("\nPrediction:", prediction)

print("\nClass Labels:", pipeline.model.classes_)
print("Probabilities:", probabilities)

print("\nPrediction Mapping:")
print("0 = Phishing")
print("1 = Legitimate")
