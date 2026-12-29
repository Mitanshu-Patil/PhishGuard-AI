from network_security.entity.config_entity import DataIngestionConfig
from network_security.components.data_ingestion import DataIngestion


config = DataIngestionConfig()

data_ingestion = DataIngestion(config)

train_path, test_path = data_ingestion.initiate_data_ingestion()

print("Train file:", train_path)
print("Test file:", test_path)