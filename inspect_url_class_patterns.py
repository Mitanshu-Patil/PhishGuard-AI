
import pandas as pd

df = pd.read_csv("data/raw/phisingData.csv")

for label, name in [(0, "Phishing"), (1, "Legitimate")]:

    subset = df[df["label"] == label].head(10)

    print(f"\n========== {name} ==========")

    for _, row in subset.iterrows():

        url = row["URL"]

        cleaned = url.removeprefix("https://www.")

        print("\nURL:", url)
        print("Label:", label)
        print("Last character:", repr(url[-1]))
        print("Dataset URLLength:", row["URLLength"])
        print("Python length:", len(url))
        print("Dataset letters:", row["NoOfLettersInURL"])
        print("Python letters:", sum(c.isalpha() for c in url))
