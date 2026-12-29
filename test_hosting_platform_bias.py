
import pandas as pd

df = pd.read_csv("data/raw/url_only_dataset.csv")

platforms = [
    "firebaseapp.com",
    "web.app",
    "weeblysite.com",
    "pantheonsite.io"
]

print("\n========== HOSTING PLATFORM DISTRIBUTION ==========")

for platform in platforms:

    subset = df[
        df["URL"].str.contains(platform, case=False, na=False)
    ]

    print(f"\nPlatform: {platform}")
    print("Total:", len(subset))

    if len(subset) > 0:
        print(
            subset["label"]
            .value_counts()
            .rename(index={0: "Phishing", 1: "Legitimate"})
        )
