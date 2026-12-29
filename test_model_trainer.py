
from network_security.entity.config_entity import (
    ModelTrainerConfig,
    DataTransformationConfig
)

from network_security.components.model_trainer import (
    ModelTrainer
)


# Get transformed training data paths
transformation_config = DataTransformationConfig()

train_path = transformation_config.transformed_train_file_path

y_train_path = (
    transformation_config.transformed_dir / "y_train.npy"
)


# Initialize Model Trainer
trainer_config = ModelTrainerConfig()

model_trainer = ModelTrainer(
    model_trainer_config=trainer_config
)


# Train model
model_path = model_trainer.initiate_model_trainer(
    train_file_path=train_path,
    y_train_file_path=y_train_path
)

print("\nModel saved successfully:", model_path)
