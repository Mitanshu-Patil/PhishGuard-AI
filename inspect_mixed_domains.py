
import pandas as pd

df = pd.read_csv("data/raw/phisingData.csv")

# Find domains having more than one label
domain_label_counts = (
    df.groupby("Domain")["label"].nunique()
)

mixed_domains = domain_label_counts[
    domain_label_counts > 1
].index

mixed_df = df[df["Domain"].isin(mixed_domains)]

print("Total mixed-label domains:", len(mixed_domains))

print("\nMIXED DOMAIN EXAMPLES\n")

for domain in list(mixed_domains)[:10]:

    domain_data = mixed_df[
        mixed_df["Domain"] == domain
    ]

    print("\nDomain:", domain)

    print(
        domain_data[["URL", "label"]].to_string(index=False)
    )

# Check duplicate URLs with conflicting labels
url_label_counts = df.groupby("URL")["label"].nunique()

conflicting_urls = url_label_counts[
    url_label_counts > 1
]

print("\nDUPLICATE URLS WITH CONFLICTING LABELS:")
print(len(conflicting_urls))

print("\nTOTAL DUPLICATE URL GROUPS:")
print(df["URL"].value_counts().gt(1).sum())
