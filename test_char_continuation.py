
import pandas as pd
import re


def calculate_char_continuation_rate(url):

    sequences = re.findall(
        r"[a-zA-Z]+|[0-9]+|[^a-zA-Z0-9]+",
        url
    )

    total_sequence_length = sum(
        len(sequence) for sequence in sequences
    )

    if not url:
        return 0

    return total_sequence_length / len(url)


df = pd.read_csv("data/raw/phisingData.csv")

print("\nCHAR CONTINUATION RATE VALIDATION\n")

for index, row in df.head(10).iterrows():

    url = row["URL"]

    actual = row["CharContinuationRate"]

    calculated = calculate_char_continuation_rate(url)

    print(f"\nSample: {index + 1}")
    print("URL:", url)
    print("Dataset value:", actual)
    print("Calculated value:", round(calculated, 9))
    print("Match:", abs(actual - calculated) < 0.000001)
