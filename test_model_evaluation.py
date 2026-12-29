
from network_security.entity.config_entity import (
    ModelEvaluationConfig,
    ModelTrainerConfig,
    DataTransformationConfig
)

from network_security.components.model_evaluation import (
    ModelEvaluation
)


trainer_config = ModelTrainerConfig()
transformation_config = DataTransformationConfig()
evaluation_config = ModelEvaluationConfig()


model_evaluation = ModelEvaluation(
    model_evaluation_config=evaluation_config
)

results = model_evaluation.initiate_model_evaluation(
    model_file_path=trainer_config.trained_model_file_path,
    test_file_path=transformation_config.transformed_test_file_path,
    y_test_file_path=(
        transformation_config.transformed_dir / "y_test.npy"
    )
)

print("\nEvaluation completed successfully!")
