from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.entity.dataset_entity import IS_KAGGLE, KAGGLE_WORKING, LOCAL_ROOT
from src.entity.lora_entity import KAGGLE_DATASET


@dataclass
class EvaluateEntity:
    """Constants for automated CLIP evaluation across generated manifest runs."""

    manifest_paths: List[Path]
    holdout_dir: Optional[Path] = None
    output_path: Optional[Path] = None
    clip_model_name: str = "openai/clip-vit-base-patch32"
    base_run_name: str = "base"

    def __post_init__(self) -> None:
        self.manifest_paths = [Path(p) for p in self.manifest_paths]
        if IS_KAGGLE:
            self.holdout_dir = Path(self.holdout_dir or KAGGLE_DATASET / "sd_lora_dataset" / "holdout")
            self.output_path = Path(self.output_path or KAGGLE_WORKING / "generated" / "eval_metrics.json")
        else:
            self.holdout_dir = Path(self.holdout_dir or LOCAL_ROOT / "sd_lora_dataset" / "holdout")
            self.output_path = Path(self.output_path or LOCAL_ROOT / "generated" / "eval_metrics.json")
