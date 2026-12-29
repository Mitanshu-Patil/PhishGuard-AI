
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold


def main():

    # 1. Load extracted feature dataset
    input_path = Path("data/processed/url_features.csv")

    df = pd.read_csv(input_path)

    print("Dataset shape:", df.shape)

    # 2. Separate input, target and grouping column
    X = df.drop(columns=["label", "Domain"])

    y = df["label"]

    groups = df["Domain"]

    # 3. Create group-aware stratified split
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    # 4. Create train and test datasets
    train_df = df.iloc[train_idx].copy()

    test_df = df.iloc[test_idx].copy()

    # 5. Check domain leakage
    train_domains = set(train_df["Domain"])

    test_domains = set(test_df["Domain"])

    common_domains = train_domains.intersection(
        test_domains
    )

    # 6. Print results
    print("\n========== SPLIT REPORT ==========")

    print("Training shape:", train_df.shape)

    print("Testing shape:", test_df.shape)

    print("\nTraining label distribution:")

    print(train_df["label"].value_counts(normalize=True))

    print("\nTesting label distribution:")

    print(test_df["label"].value_counts(normalize=True))

    print("\nTraining unique domains:", len(train_domains))

    print("Testing unique domains:", len(test_domains))

    print("Common domains:", len(common_domains))

    # 7. Save datasets
    output_dir = Path("data/split")

    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        output_dir / "url_train.csv",
        index=False
    )

    test_df.to_csv(
        output_dir / "url_test.csv",
        index=False
    )

    # 8. Verify split
    assert len(common_domains) == 0, (
        "Domain leakage detected!"
    )

    print("\nDomain separation verified successfully.")

    print("Train and test datasets saved successfully.")


if __name__ == "__main__":
    main()
