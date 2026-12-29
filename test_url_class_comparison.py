
import pandas as pd

df = pd.read_csv("data/processed/url_features.csv")

numeric_features = [
    "URLLength",
    "DomainLength",
    "TLDLength",
    "NoOfSubDomain",
    "IsHTTPS",
    "NoOfDigitsInURL",
    "NoOfLettersInURL",
    "NoOfSpecialCharsInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "HasAtSymbol",
    "HasHyphenInDomain",
    "IsDomainIP",
    "HasSuspiciousWords",
    "HasPercentEncoding",
    "HasDoubleSlashInPath"
]

comparison = df.groupby("label")[numeric_features].mean().T

comparison.columns = ["Phishing (0)", "Legitimate (1)"]

comparison["Difference"] = (
    comparison["Phishing (0)"] -
    comparison["Legitimate (1)"]
)

print("\n========== FEATURE COMPARISON ==========")
print(comparison.round(3).to_string())

print("\n========== TLD COMPARISON ==========")
tld_comparison = pd.crosstab(
    df["TLD"],
    df["label"],
    normalize="index"
) * 100

tld_comparison.columns = [
    "Phishing %",
    "Legitimate %"
]

print(tld_comparison.sort_values(
    "Phishing %",
    ascending=False
).head(20).round(2))
