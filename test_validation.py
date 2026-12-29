
from network_security.entity.config_entity import (
    DataValidationConfig
)

from network_security.components.data_validation import (
    DataValidation
)

from network_security.entity.config_entity import (
    DataIngestionConfig
)


# Get ingestion file paths
ingestion_config = DataIngestionConfig()

train_path = ingestion_config.train_file_path
test_path = ingestion_config.test_file_path


# Initialize Data Validation
validation_config = DataValidationConfig()

data_validation = DataValidation(
    data_validation_config=validation_config
)


# Run validation
report_path = data_validation.initiate_data_validation(
    train_file_path=train_path,
    test_file_path=test_path
)

print("\nValidation report saved at:", report_path)
