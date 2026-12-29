
from network_security.pipeline.training_pipeline import (
    TrainingPipeline
)


if __name__ == "__main__":

    pipeline = TrainingPipeline()

    results = pipeline.start_training_pipeline()

    print("\nFinal Pipeline Results:")
    print(results)
