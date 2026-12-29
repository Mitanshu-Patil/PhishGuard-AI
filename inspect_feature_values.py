
import pandas as pd

df = pd.read_csv("data/raw/phisingData.csv")

features = [
    "URL",
    "URLLength",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "CharContinuationRate",
    "URLCharProb",
    "TLDLegitimateProb"
]

print("\nCOMPARING FIRST 5 DATASET RECORDS\n")

for index, row in df.head(5).iterrows():

    print(f"\n========== SAMPLE {index + 1} ==========")

    for feature in features:
        print(f"{feature}: {row[feature]}")

    url = row["URL"]

    print("\nPython calculations:")
    print("Python URL length:", len(url))
    print("Python alphabetic count:",
          sum(char.isalpha() for char in url))
    print("Python digit count:",
          sum(char.isdigit() for char in url))
