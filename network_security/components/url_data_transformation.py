
import sys
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from network_security.entity.config_entity import URLDataTransformationConfig
from network_security.exception import NetworkSecurityException
from logger import logger


class URLDataTransformation:

    def __init__(self):
        self.config = URLDataTransformationConfig()

    def initiate_data_transformation(self):

        try:
            logger.info("URL Data Transformation started")

            # 1. Read training and testing datasets
            train_df = pd.read_csv(self.config.train_file_path)
            test_df = pd.read_csv(self.config.test_file_path)

            logger.info("Training and testing datasets loaded")

            # 2. Separate target and features
            target_column = "label"

            X_train = train_df.drop(
                columns=[target_column, "URL", "Domain", "HasIPAddress"],
                errors="ignore"
            )

            y_train = train_df[target_column]

            X_test = test_df.drop(
                columns=[target_column, "URL", "Domain", "HasIPAddress"],
                errors="ignore"
            )

            y_test = test_df[target_column]

            # 3. Identify numerical and categorical columns
            numerical_columns = X_train.select_dtypes(
                exclude=["object"]
            ).columns.tolist()

            categorical_columns = X_train.select_dtypes(
                include=["object"]
            ).columns.tolist()

            logger.info(f"Numerical columns: {numerical_columns}")
            logger.info(f"Categorical columns: {categorical_columns}")

            # 4. Numerical preprocessing
            numerical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            # 5. Categorical preprocessing
            categorical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]
            )

            # 6. Combine both pipelines
            preprocessor = ColumnTransformer(
                transformers=[
                    ("numerical", numerical_pipeline, numerical_columns),
                    ("categorical", categorical_pipeline, categorical_columns)
                ]
            )

            # 7. Fit only on training data
            X_train_transformed = preprocessor.fit_transform(X_train)

            # 8. Transform testing data
            X_test_transformed = preprocessor.transform(X_test)

            # 9. Convert sparse matrices to dense arrays if needed
            if hasattr(X_train_transformed, "toarray"):
                X_train_transformed = X_train_transformed.toarray()

            if hasattr(X_test_transformed, "toarray"):
                X_test_transformed = X_test_transformed.toarray()

            # 10. Save output directory
            self.config.transformed_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # 11. Save preprocessor
            joblib.dump(
                preprocessor,
                self.config.preprocessor_file_path
            )

            # 12. Save transformed features
            np.save(
                self.config.transformed_train_file_path,
                X_train_transformed
            )

            np.save(
                self.config.transformed_test_file_path,
                X_test_transformed
            )

            # 13. Save target arrays
            np.save(
                self.config.train_target_file_path,
                y_train.to_numpy()
            )

            np.save(
                self.config.test_target_file_path,
                y_test.to_numpy()
            )

            logger.info("URL Data Transformation completed successfully")

            return {
                "X_train_shape": X_train_transformed.shape,
                "X_test_shape": X_test_transformed.shape,
                "y_train_shape": y_train.shape,
                "y_test_shape": y_test.shape,
                "preprocessor_path": str(
                    self.config.preprocessor_file_path
                )
            }

        except Exception as e:
            logger.exception("URL Data Transformation failed")
            raise NetworkSecurityException(e, sys) from e
