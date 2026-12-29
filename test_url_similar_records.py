
import pandas as pd

df = pd.read_csv("data/processed/url_features.csv")

# Features extracted from https://example.com
target = {
    "URLLength": 19,
    "DomainLength": 11,
    "IsDomainIP": 0,
    "TLD": "com",
    "TLDLength": 3,
    "NoOfSubDomain": 0,
    "IsHTTPS": 1,
    "NoOfDigitsInURL": 0,
    "NoOfLettersInURL": 15,
    "NoOfSpecialCharsInURL": 4,
    "NoOfEqualsInURL": 0,
    "NoOfQMarkInURL": 0,
    "NoOfAmpersandInURL": 0,
    "HasAtSymbol": 0,
    "HasHyphenInDomain": 0,
    "HasIPAddress": 0,
    "HasSuspiciousWords": 0,
    "HasPercentEncoding": 0,
    "HasDoubleSlashInPath": 0
}

# Find records with matching important features
similar = df[
    (df["TLD"] == target["TLD"]) &
    (df["IsHTTPS"] == target["IsHTTPS"]) &
    (df["NoOfSubDomain"] == target["NoOfSubDomain"]) &
    (df["HasSuspiciousWords"] == target["HasSuspiciousWords"])
].copy()

print("Similar records:", len(similar))

print("\nLabel distribution:")
print(similar["label"].value_counts())

print("\nLabel percentages:")
print(similar["label"].value_counts(normalize=True) * 100)

print("\nSample records:")
print(similar[[
    "URLLength",
    "DomainLength",
    "TLD",
    "IsHTTPS",
    "HasSuspiciousWords",
    "label",
    "Domain"
]].head(20).to_string(index=False))
