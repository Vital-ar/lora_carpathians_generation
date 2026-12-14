from pathlib import Path
from typing import Optional

from src.components.evaluate_images import EvaluateImagesComponent
from src.entity.evaluate_entity import EvaluateEntity
from src.logging import logger


def run_evaluate_pipe(
    config: EvaluateEntity,
    clip_model=None,
    clip_processor=None,
) -> Path:
    """Evaluate generated image manifests against prompts, holdout images, and baseline."""
    logger.logging.info("Evaluation started: %s", config)
    out = EvaluateImagesComponent(config, clip_model=clip_model, clip_processor=clip_processor).run()
    logger.logging.info("Evaluation finished: %s", out)
    return out
