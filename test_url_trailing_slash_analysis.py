
import pandas as pd

df = pd.read_csv("data/raw/url_only_dataset.csv")

df["HasTrailingSlash"] = df["URL"].str.endswith("/")

print("\n========== TRAILING SLASH ANALYSIS ==========")

result = df.groupby(
    ["label", "HasTrailingSlash"]
).size().unstack(fill_value=0)

result.index = ["Phishing", "Legitimate"]

print(result)

print("\n========== PERCENTAGE ==========")

percentage = result.div(result.sum(axis=1), axis=0) * 100

print(percentage.round(2))
