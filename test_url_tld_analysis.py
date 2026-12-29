
import pandas as pd

df = pd.read_csv("data/processed/url_features.csv")

tld_analysis = pd.crosstab(
    df["TLD"],
    df["label"]
)

tld_analysis.columns = [
    "Phishing_Count",
    "Legitimate_Count"
]

tld_analysis["Total"] = (
    tld_analysis["Phishing_Count"] +
    tld_analysis["Legitimate_Count"]
)

tld_analysis["Phishing_Percentage"] = (
    tld_analysis["Phishing_Count"] /
    tld_analysis["Total"] * 100
)

# Show TLDs with at least 100 records
reliable_tlds = tld_analysis[
    tld_analysis["Total"] >= 100
].sort_values(
    "Phishing_Percentage",
    ascending=False
)

print("\n========== TLD ANALYSIS ==========")
print(reliable_tlds.head(30).round(2).to_string())

print("\n========== TLD SUMMARY ==========")
print("Total unique TLDs:", len(tld_analysis))
print(
    "TLDs with only phishing records:",
    len(tld_analysis[
        tld_analysis["Legitimate_Count"] == 0
    ])
)
print(
    "TLDs with only legitimate records:",
    len(tld_analysis[
        tld_analysis["Phishing_Count"] == 0
    ])
)
