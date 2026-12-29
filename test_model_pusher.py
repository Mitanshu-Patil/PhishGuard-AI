
from network_security.entity.config_entity import (
    ModelTrainerConfig,
    ModelPusherConfig
)

from network_security.components.model_pusher import (
    ModelPusher
)


# Get trained model path
trainer_config = ModelTrainerConfig()

trained_model_path = (
    trainer_config.trained_model_file_path
)


# Initialize Model Pusher
pusher_config = ModelPusherConfig()

model_pusher = ModelPusher(
    model_pusher_config=pusher_config
)


# Push model
final_model_path = model_pusher.initiate_model_pusher(
    trained_model_file_path=trained_model_path
)

print("\nFinal model:", final_model_path)
