
import pandas as pd
import yaml
import sys

from pathlib import Path

from logger import logger

from network_security.exception import NetworkSecurityException
from network_security.entity.config_entity import DataValidationConfig


class DataValidation:

    def __init__(
        self,
        data_validation_config: DataValidationConfig
    ):
        self.data_validation_config = data_validation_config

    def initiate_data_validation(
        self,
        train_file_path,
        test_file_path
    ):

        try:
            # 1. Load train and test datasets
            train_df = pd.read_csv(train_file_path)
            test_df = pd.read_csv(test_file_path)

            logger.info("Train and test datasets loaded")

            # 2. Load schema
            schema_path = Path(
                self.data_validation_config.schema_file_path
            )

            with open(schema_path, "r") as file:
                schema = yaml.safe_load(file)

            expected_columns = list(
                schema["columns"].keys()
            )

            target_column = schema["target_column"]
            allowed_target_values = schema["target_values"]

            # 3. Create validation report
            report = {}

            # 4. Validate columns
            report["train_columns_valid"] = (
                list(train_df.columns) == expected_columns
            )

            report["test_columns_valid"] = (
                list(test_df.columns) == expected_columns
            )

            report["train_test_columns_match"] = (
                list(train_df.columns) == list(test_df.columns)
            )

            # 5. Validate missing values
            report["train_missing_values"] = int(
                train_df.isnull().sum().sum()
            )

            report["test_missing_values"] = int(
                test_df.isnull().sum().sum()
            )

            # 6. Validate duplicates
            report["train_duplicates"] = int(
                train_df.duplicated().sum()
            )

            report["test_duplicates"] = int(
                test_df.duplicated().sum()
            )

            # 7. Validate target values
            if target_column not in train_df.columns:
                raise ValueError(
                    f"Target column '{target_column}' missing in training data"
                )

            if target_column not in test_df.columns:
                raise ValueError(
                    f"Target column '{target_column}' missing in testing data"
                )

            report["train_target_values_valid"] = (
                set(train_df[target_column].unique())
                .issubset(set(allowed_target_values))
            )

            report["test_target_values_valid"] = (
                set(test_df[target_column].unique())
                .issubset(set(allowed_target_values))
            )

            # 8. Validate domain separation
            train_domains = set(train_df["Domain"])
            test_domains = set(test_df["Domain"])

            common_domains = train_domains.intersection(
                test_domains
            )

            report["common_domains"] = len(common_domains)

            report["domain_separation_valid"] = (
                len(common_domains) == 0
            )

            # 9. Overall validation status
            report["validation_status"] = all([
                report["train_columns_valid"],
                report["test_columns_valid"],
                report["train_test_columns_match"],
                report["train_target_values_valid"],
                report["test_target_values_valid"],
                report["domain_separation_valid"]
            ])

            # 10. Create validation directory
            validation_dir = Path(
                self.data_validation_config.validation_dir
            )

            validation_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # 11. Save validation report
            report_path = Path(
                self.data_validation_config.validation_report_file_path
            )

            with open(report_path, "w") as file:
                yaml.safe_dump(
                    report,
                    file,
                    sort_keys=False
                )

            logger.info("Data validation completed")
            logger.info(f"Validation status: {report['validation_status']}")

            if not report["validation_status"]:
                raise ValueError(
                    "Data validation failed. Check validation report."
                )

            print("Data Validation Completed!")
            print(report)

            return report_path

        except Exception as e:
            logger.exception("Data validation failed")
            raise NetworkSecurityException(e, sys) from e
