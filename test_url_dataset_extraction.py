
import pandas as pd

from network_security.components.url_feature_extractor import (
    URLFeatureExtractor
)

# Load cleaned URL dataset
df = pd.read_csv("data/raw/url_only_dataset.csv")

print("Dataset shape:", df.shape)

# Test first 10 URLs
feature_results = []

for url in df["URL"].head(10):

    extractor = URLFeatureExtractor(url)

    features = extractor.extract_url_features()

    feature_results.append(features)

# Convert extracted features into DataFrame
features_df = pd.DataFrame(feature_results)

print("\nExtracted feature shape:", features_df.shape)

print("\nExtracted feature columns:")
print(features_df.columns.tolist())

print("\nExtracted feature sample:")
print(features_df.head())

print("\nMissing values:")
print(features_df.isnull().sum())

print("\nFeature extraction test completed.")
