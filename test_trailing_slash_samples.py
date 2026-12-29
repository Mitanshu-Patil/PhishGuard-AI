
import pandas as pd

df = pd.read_csv("data/raw/url_only_dataset.csv")

print("\n========== PHISHING URLS WITH TRAILING SLASH ==========")

phishing = df[
    (df["label"] == 0) &
    (df["URL"].str.endswith("/"))
]

print(phishing["URL"].head(10).to_string(index=False))


print("\n========== LEGITIMATE URLS WITHOUT TRAILING SLASH ==========")

legitimate = df[
    (df["label"] == 1) &
    (~df["URL"].str.endswith("/"))
]

print(legitimate["URL"].head(10).to_string(index=False))
