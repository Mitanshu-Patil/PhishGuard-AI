
import pandas as pd
from pathlib import Path

from network_security.components.url_feature_extractor import (
    URLFeatureExtractor
)


def main():

    # 1. Load cleaned dataset
    input_path = Path("data/raw/url_only_dataset.csv")

    df = pd.read_csv(input_path)

    print("Original dataset shape:", df.shape)

    # 2. Extract features from every URL
    feature_records = []
    failed_records = []

    total_urls = len(df)

    for index, row in enumerate(
        df.itertuples(index=False),
        start=1
    ):

        try:

            extractor = URLFeatureExtractor(row.URL)

            features = extractor.extract_url_features()

            # Keep original label and domain
            features["label"] = row.label
            features["Domain"] = row.Domain

            feature_records.append(features)

        except Exception as e:

            failed_records.append({
                "URL": row.URL,
                "Error": str(e)
            })

        # Progress update
        if index % 10000 == 0:

            print(
                f"Processed {index}/{total_urls} URLs"
            )

    # 3. Convert extracted features into DataFrame
    features_df = pd.DataFrame(feature_records)

    # 4. Save output
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "url_features.csv"

    features_df.to_csv(
        output_path,
        index=False
    )

    # 5. Save failed records separately
    if failed_records:

        failed_df = pd.DataFrame(failed_records)

        failed_path = output_dir / "failed_urls.csv"

        failed_df.to_csv(
            failed_path,
            index=False
        )

    # 6. Final report
    print("\n========== EXTRACTION REPORT ==========")

    print("Total URLs:", total_urls)

    print("Successfully processed:", len(feature_records))

    print("Failed URLs:", len(failed_records))

    print("Final feature dataset shape:", features_df.shape)

    print("\nLabel distribution:")

    print(features_df["label"].value_counts())

    print("\nMissing values:")

    print(features_df.isnull().sum())

    print("\nSaved dataset:", output_path)

    print("\nFeature extraction completed.")


if __name__ == "__main__":
    main()
