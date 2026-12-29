
from network_security.entity.config_entity import (
    DataTransformationConfig,
    DataIngestionConfig
)

from network_security.components.data_transformation import (
    DataTransformation
)


# 1. Get train and test file paths
ingestion_config = DataIngestionConfig()

train_path = ingestion_config.train_file_path
test_path = ingestion_config.test_file_path


# 2. Initialize Data Transformation
transformation_config = DataTransformationConfig()

data_transformation = DataTransformation(
    data_transformation_config=transformation_config
)


# 3. Execute transformation
train_path, test_path = (
    data_transformation.initiate_data_transformation(
        train_file_path=train_path,
        test_file_path=test_path
    )
)


print("\nTransformation completed successfully!")
print("Transformed train file:", train_path)
print("Transformed test file:", test_path)
