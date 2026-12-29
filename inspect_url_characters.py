
import pandas as pd

df = pd.read_csv("data/raw/phisingData.csv")

samples = df.head(10)

for index, row in samples.iterrows():

    url = row["URL"]

    print("\nURL:", url)
    print("URLLength:", row["URLLength"])

    print("Dataset letters:", row["NoOfLettersInURL"])
    print("Dataset special characters:",
          row["NoOfOtherSpecialCharsInURL"])

    print("\nCharacter inspection:")

    for char in url:
        print(repr(char), end=" ")

    print("\n")
