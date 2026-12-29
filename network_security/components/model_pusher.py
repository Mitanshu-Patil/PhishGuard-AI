
import joblib
import shutil
import sys

from pathlib import Path

from logger import logger

from network_security.exception import NetworkSecurityException
from network_security.entity.config_entity import (
    ModelPusherConfig
)


class ModelPusher:

    def __init__(
        self,
        model_pusher_config: ModelPusherConfig
    ):
        self.model_pusher_config = model_pusher_config

    def initiate_model_pusher(
        self,
        trained_model_file_path
    ):

        try:
            # 1. Check whether trained model exists
            trained_model_path = Path(
                trained_model_file_path
            )

            if not trained_model_path.exists():
                raise FileNotFoundError(
                    "Trained model file not found."
                )

            logger.info("Trained model file found")

            # 2. Verify model can be loaded
            joblib.load(trained_model_path)

            logger.info("Trained model verified successfully")

            # 3. Create final model directory
            final_model_dir = Path(
                self.model_pusher_config.final_model_dir
            )

            final_model_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # 4. Copy model to final directory
            final_model_path = Path(
                self.model_pusher_config.final_model_file_path
            )

            shutil.copy2(
                trained_model_path,
                final_model_path
            )

            logger.info("Model pushed successfully")
            logger.info(f"Final model path: {final_model_path}")

            print("Model pushed successfully!")
            print("Final model location:", final_model_path)

            return final_model_path

        except Exception as e:
            logger.exception("Model pusher failed")
            raise NetworkSecurityException(e, sys) from e
