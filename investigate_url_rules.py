
import pandas as pd
import re

df = pd.read_csv("data/raw/phisingData.csv")

for _, row in df.head(10).iterrows():

    url = row["URL"]

    # Remove scheme and www prefix for investigation
    cleaned_url = re.sub(
        r"^https?://www\.",
        "",
        url,
        flags=re.IGNORECASE
    )

    print("\nOriginal URL:", url)
    print("Cleaned URL:", cleaned_url)

    print("Original dataset URLLength:", row["URLLength"])
    print("Python cleaned length:", len(cleaned_url))

    print("Dataset letters:", row["NoOfLettersInURL"])
    print("Cleaned alphabetic count:",
          sum(char.isalpha() for char in cleaned_url))

    print("Dataset special characters:",
          row["NoOfOtherSpecialCharsInURL"])

    print("Cleaned special characters:",
          sum(not char.isalnum() for char in cleaned_url))
