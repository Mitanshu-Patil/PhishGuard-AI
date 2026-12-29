
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
import sys

from logger import logger

from network_security.exception import NetworkSecurityException
from network_security.entity.config_entity import DataIngestionConfig


class DataIngestion:

    def __init__(self, data_ingestion_config: DataIngestionConfig):
        self.data_ingestion_config = data_ingestion_config

    def initiate_data_ingestion(self):

        try:
            # 1. Read raw dataset
            df = pd.read_csv(
                self.data_ingestion_config.raw_data_path
            )

            logger.info("Raw dataset loaded successfully")
            logger.info(f"Dataset shape: {df.shape}")

            # 2. Validate required columns
            required_columns = ["label", "Domain"]

            for column in required_columns:
                if column not in df.columns:
                    raise ValueError(
                        f"Required column '{column}' not found"
                    )

            # 3. Separate features, target and domain groups
            X = df.drop(columns=["label"])
            y = df["label"]
            groups = df["Domain"]

            # 4. Create output directory
            Path(
                self.data_ingestion_config.ingested_dir
            ).mkdir(parents=True, exist_ok=True)

            # 5. Domain-based train-test split
            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=self.data_ingestion_config.test_size,
                random_state=self.data_ingestion_config.random_state
            )

            train_idx, test_idx = next(
                splitter.split(X, y, groups=groups)
            )

            # 6. Create train and test DataFrames
            train_df = df.iloc[train_idx].copy()
            test_df = df.iloc[test_idx].copy()

            # 7. Verify domain separation
            train_domains = set(train_df["Domain"])
            test_domains = set(test_df["Domain"])

            common_domains = train_domains.intersection(test_domains)

            if common_domains:
                raise ValueError(
                    "Domain leakage detected between train and test"
                )

            # 8. Save training dataset
            train_df.to_csv(
                self.data_ingestion_config.train_file_path,
                index=False
            )

            # 9. Save testing dataset
            test_df.to_csv(
                self.data_ingestion_config.test_file_path,
                index=False
            )

            logger.info("Data ingestion completed successfully")
            logger.info(f"Training shape: {train_df.shape}")
            logger.info(f"Testing shape: {test_df.shape}")
            logger.info(f"Common domains: {len(common_domains)}")

            return (
                self.data_ingestion_config.train_file_path,
                self.data_ingestion_config.test_file_path
            )

        except Exception as e:
            logger.exception("Data ingestion failed")
            raise NetworkSecurityException(e, sys) from e
