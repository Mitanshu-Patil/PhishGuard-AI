
import pandas as pd
import numpy as np
import joblib
import sys

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from logger import logger

from network_security.exception import NetworkSecurityException
from network_security.entity.config_entity import (
    DataTransformationConfig
)


class DataTransformation:

    def __init__(
        self,
        data_transformation_config: DataTransformationConfig
    ):
        self.data_transformation_config = data_transformation_config

    def initiate_data_transformation(
        self,
        train_file_path,
        test_file_path
    ):

        try:
            # 1. Load datasets
            train_df = pd.read_csv(train_file_path)
            test_df = pd.read_csv(test_file_path)

            logger.info("Train and test datasets loaded")

            # 2. Separate features and target
            target_column = "label"

            X_train = train_df.drop(columns=[target_column])
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=[target_column])
            y_test = test_df[target_column]

            # 3. Remove excluded columns
            excluded_columns = [
                "Domain",
                "URLSimilarityIndex",
                "NoOfExternalRef",
                "FILENAME",
                "URL",
                "Title"
            ]

            X_train = X_train.drop(
                columns=excluded_columns,
                errors="ignore"
            )

            X_test = X_test.drop(
                columns=excluded_columns,
                errors="ignore"
            )

            logger.info("Excluded columns removed")

            # 4. Identify numerical and categorical features
            numerical_features = (
                X_train.select_dtypes(
                    include=["int64", "float64"]
                ).columns.tolist()
            )

            categorical_features = (
                X_train.select_dtypes(
                    include=["object"]
                ).columns.tolist()
            )

            # 5. Numerical pipeline
            numerical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            )

            # 6. Categorical pipeline
            categorical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]
            )

            # 7. Combine pipelines
            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "num",
                        numerical_pipeline,
                        numerical_features
                    ),
                    (
                        "cat",
                        categorical_pipeline,
                        categorical_features
                    )
                ]
            )

            # 8. Fit and transform training data
            X_train_transformed = preprocessor.fit_transform(
                X_train
            )

            # 9. Transform testing data
            X_test_transformed = preprocessor.transform(
                X_test
            )

            # 10. Convert sparse matrices to dense arrays
            if hasattr(X_train_transformed, "toarray"):
                X_train_transformed = (
                    X_train_transformed.toarray()
                )

            if hasattr(X_test_transformed, "toarray"):
                X_test_transformed = (
                    X_test_transformed.toarray()
                )

            # 11. Create output directory
            output_dir = Path(
                self.data_transformation_config.transformed_dir
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # 12. Save transformed features
            np.save(
                self.data_transformation_config.transformed_train_file_path,
                X_train_transformed
            )

            np.save(
                self.data_transformation_config.transformed_test_file_path,
                X_test_transformed
            )

            # 13. Save target labels
            np.save(
                output_dir / "y_train.npy",
                y_train.to_numpy()
            )

            np.save(
                output_dir / "y_test.npy",
                y_test.to_numpy()
            )

            # 14. Save preprocessor
            joblib.dump(
                preprocessor,
                self.data_transformation_config.preprocessor_file_path
            )

            logger.info("Data transformation completed successfully")
            logger.info(
                f"Training transformed shape: {X_train_transformed.shape}"
            )
            logger.info(
                f"Testing transformed shape: {X_test_transformed.shape}"
            )

            print("Data Transformation Completed!")
            print("Training shape:", X_train_transformed.shape)
            print("Testing shape:", X_test_transformed.shape)

            return (
                self.data_transformation_config.transformed_train_file_path,
                self.data_transformation_config.transformed_test_file_path
            )

        except Exception as e:
            logger.exception("Data transformation failed")
            raise NetworkSecurityException(e, sys) from e
