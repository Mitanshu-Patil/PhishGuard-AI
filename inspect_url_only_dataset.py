
import pandas as pd

# Load original dataset
df = pd.read_csv("data/raw/phisingData.csv")

print("\nDATASET SHAPE")
print(df.shape)

print("\nLABEL DISTRIBUTION")
print(df["label"].value_counts())

print("\nLABEL PERCENTAGES")
print(
    df["label"].value_counts(normalize=True) * 100
)

print("\nDUPLICATE URL COUNT")
print(df["URL"].duplicated().sum())

print("\nUNIQUE URL COUNT")
print(df["URL"].nunique())

print("\nUNIQUE DOMAIN COUNT")
print(df["Domain"].nunique())

print("\nDOMAIN LABEL DISTRIBUTION")

domain_labels = (
    df.groupby("Domain")["label"]
    .nunique()
)

print("Domains appearing with both labels:",
      (domain_labels > 1).sum())

print("\nSAMPLE DATA")
print(df[["URL", "Domain", "label"]].head(10))
