import pandas as pd

# Load original dataset
df = pd.read_csv("data/raw/phisingData.csv")

print("Original dataset shape:", df.shape)

# Keep only URL and target label
url_df = df[["URL", "label", "Domain"]].copy()

# Remove missing values
url_df = url_df.dropna(subset=["URL", "label", "Domain"])

# Remove exact duplicate URLs
url_df = url_df.drop_duplicates(subset=["URL"], keep="first")

# Reset index
url_df = url_df.reset_index(drop=True)

print("\nCleaned dataset shape:", url_df.shape)

print("\nLabel distribution:")
print(url_df["label"].value_counts())

print("\nUnique domains:", url_df["Domain"].nunique())

# Save cleaned dataset
url_df.to_csv(
    "data/raw/url_only_dataset.csv",
    index=False
)

print("\nURL-only dataset saved successfully.")