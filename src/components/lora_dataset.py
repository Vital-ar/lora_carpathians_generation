import json
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CaptionImageDataset(Dataset):
    """Reads <folder>/metadata.jsonl ({"file_name": ..., "text": ...} per line).

    Returns pixel_values in [-1, 1] and the tokenized caption (padded to the
    tokenizer's max length), as Stable Diffusion expects."""

    def __init__(
        self,
        folder: Path,
        tokenizer,
        resolution: int = 512,
        flip_prob: float = 0.5,
        caption_dropout_prob: float = 0.0,
        random_crop_scale: Optional[Tuple[float, float]] = None,
        color_jitter: bool = False,
    ) -> None:
        self.folder = Path(folder)
        self.tokenizer = tokenizer
        self.caption_dropout_prob = caption_dropout_prob
        meta = self.folder / "metadata.jsonl"
        if not meta.exists():
            raise FileNotFoundError(f"{meta} not found")
        self.items = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not self.items:
            raise ValueError(f"{meta} is empty")

        ops = []
        if random_crop_scale is not None:
            ops.append(
                transforms.RandomResizedCrop(
                    resolution,
                    scale=random_crop_scale,
                    ratio=(0.95, 1.05),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                )
            )
        else:
            ops.extend([
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(resolution),
            ])
        ops.append(transforms.RandomHorizontalFlip(p=flip_prob))
        if color_jitter:
            ops.append(transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05))
        ops.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        with Image.open(self.folder / item["file_name"]) as img:
            pixel_values = self.transform(img.convert("RGB"))
        text = "" if (self.caption_dropout_prob > 0 and random.random() < self.caption_dropout_prob) else item["text"]
        input_ids = self.tokenizer(
            text,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]
        return {"pixel_values": pixel_values, "input_ids": input_ids}
