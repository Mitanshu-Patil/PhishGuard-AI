
import pandas as pd

df = pd.read_csv("data/processed/url_features.csv")

legitimate = df[df["label"] == 1].copy()

print("Total legitimate URLs:", len(legitimate))

print("\nTLD distribution:")
print(legitimate["TLD"].value_counts().head(15))

print("\nHTTPS distribution:")
print(legitimate["IsHTTPS"].value_counts())

print("\nSuspicious word distribution:")
print(legitimate["HasSuspiciousWords"].value_counts())

print("\nURL length statistics:")
print(legitimate["URLLength"].describe())

print("\nDomain length statistics:")
print(legitimate["DomainLength"].describe())

print("\nSample legitimate URLs' domain features:")
print(
    legitimate[[
        "URLLength",
        "DomainLength",
        "TLD",
        "IsHTTPS",
        "NoOfSubDomain",
        "HasSuspiciousWords",
        "Domain"
    ]].head(25).to_string(index=False)
)
