import pandas as pd

df = pd.read_csv("data/raw/phisingData.csv")

# Count records for each URL
url_counts = df["URL"].value_counts()

# Get duplicated URLs
duplicate_urls = url_counts[url_counts > 1].index

duplicate_df = df[df["URL"].isin(duplicate_urls)]

print("Total duplicate URL groups:", len(duplicate_urls))

print("\nDuplicate URL label distribution:")

print(
    duplicate_df.groupby("URL")["label"]
    .agg(["count", "nunique", "first"])
    .to_string()
)

# Check whether duplicated URLs have different labels
conflicts = (
    duplicate_df.groupby("URL")["label"].nunique()
)

print("\nConflicting duplicate URLs:", (conflicts > 1).sum())