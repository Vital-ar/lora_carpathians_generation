import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from src.entity.evaluate_entity import EvaluateEntity
from src.logging import logger

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class EvaluateImagesComponent:
    """Computes CLIP-T, CLIP-I vs. holdout, paired trigger delta, and prior preservation."""

    def __init__(self, config: EvaluateEntity, clip_model=None, clip_processor=None) -> None:
        self.cfg = config
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_clip(self) -> None:
        if self.clip_model is not None and self.clip_processor is not None:
            self.clip_model.to(self.device).eval()
            return
        from transformers import CLIPModel, CLIPProcessor

        self.clip_processor = CLIPProcessor.from_pretrained(self.cfg.clip_model_name)
        self.clip_model = CLIPModel.from_pretrained(self.cfg.clip_model_name).to(self.device).eval()

    @staticmethod
    def _as_tensor(feat) -> torch.Tensor:
        if isinstance(feat, torch.Tensor):
            return feat
        if hasattr(feat, "image_embeds"):
            return feat.image_embeds
        if hasattr(feat, "text_embeds"):
            return feat.text_embeds
        if hasattr(feat, "pooler_output"):
            return feat.pooler_output
        return feat[0]

    @torch.no_grad()
    def _encode_images(self, paths: List[Path]) -> torch.Tensor:
        if not paths:
            return torch.empty(0)
        embeddings = []
        for i in range(0, len(paths), 16):
            batch_imgs = []
            for p in paths[i : i + 16]:
                with Image.open(p) as im:
                    batch_imgs.append(im.convert("RGB"))
            inputs = self.clip_processor(images=batch_imgs, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = self._as_tensor(self.clip_model.get_image_features(**inputs)).float()
            embeddings.append(F.normalize(feats, dim=-1).cpu())
        return torch.cat(embeddings, dim=0)

    @torch.no_grad()
    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        if not texts:
            return torch.empty(0)
        embeddings = []
        for i in range(0, len(texts), 32):
            inputs = self.clip_processor(
                text=texts[i : i + 32], padding=True, truncation=True, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = self._as_tensor(self.clip_model.get_text_features(**inputs)).float()
            embeddings.append(F.normalize(feats, dim=-1).cpu())
        return torch.cat(embeddings, dim=0)

    def _load_holdout_embeddings(self) -> torch.Tensor:
        holdout_dir = self.cfg.holdout_dir
        if not holdout_dir.exists():
            raise FileNotFoundError(f"Holdout directory not found: {holdout_dir}")
        image_paths = sorted(p for p in holdout_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not image_paths:
            raise ValueError(f"No holdout images found in {holdout_dir}")
        return self._encode_images(image_paths)

    def run(self) -> Path:
        self._load_clip()
        holdout_embs = self._load_holdout_embeddings()

        run_results: Dict[str, dict] = {}
        unrelated_by_run: Dict[str, Dict[Tuple[int, int], torch.Tensor]] = {}

        for manifest_path in self.cfg.manifest_paths:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            run_name = data["run_name"]
            images_info = data["images"]
            base_dir = manifest_path.parent

            img_paths = [base_dir / entry["file"] for entry in images_info]
            prompts = [entry["prompt"] for entry in images_info]
            img_embs = self._encode_images(img_paths)
            txt_embs = self._encode_texts(prompts)

            clip_t_scores = (img_embs * txt_embs).sum(dim=-1)
            clip_i_holdout_scores = (img_embs @ holdout_embs.T).mean(dim=-1)

            by_cat_t: Dict[str, List[float]] = defaultdict(list)
            by_cat_i: Dict[str, List[float]] = defaultdict(list)
            paired: Dict[str, Dict[str, List[Tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
            unrelated_map: Dict[Tuple[int, int], torch.Tensor] = {}

            for idx, entry in enumerate(images_info):
                cat = entry["category"]
                t_val = float(clip_t_scores[idx].item())
                i_val = float(clip_i_holdout_scores[idx].item())
                by_cat_t[cat].append(t_val)
                by_cat_i[cat].append(i_val)
                if entry.get("group") and cat in ("in_domain", "no_trigger"):
                    paired[cat][entry["group"]].append((t_val, i_val))
                if cat == "unrelated":
                    unrelated_map[(int(entry["id"]), int(entry["seed"]))] = img_embs[idx]

            unrelated_by_run[run_name] = unrelated_map
            categories = {
                cat: {
                    "count": len(by_cat_t[cat]),
                    "clip_t_mean": round(sum(by_cat_t[cat]) / len(by_cat_t[cat]), 4),
                    "clip_i_holdout_mean": round(sum(by_cat_i[cat]) / len(by_cat_i[cat]), 4),
                }
                for cat in sorted(by_cat_t)
            }

            trigger_delta = None
            common_groups = sorted(set(paired["in_domain"]) & set(paired["no_trigger"]))
            if common_groups:
                in_t = [x[0] for g in common_groups for x in paired["in_domain"][g]]
                no_t = [x[0] for g in common_groups for x in paired["no_trigger"][g]]
                in_i = [x[1] for g in common_groups for x in paired["in_domain"][g]]
                no_i = [x[1] for g in common_groups for x in paired["no_trigger"][g]]
                trigger_delta = {
                    "groups": common_groups,
                    "clip_t_delta": round(sum(in_t) / len(in_t) - sum(no_t) / len(no_t), 4),
                    "clip_i_holdout_delta": round(sum(in_i) / len(in_i) - sum(no_i) / len(no_i), 4),
                }

            run_results[run_name] = {
                "manifest_path": str(manifest_path),
                "lora_path": data.get("lora_path"),
                "lora_scale": data.get("lora_scale"),
                "overall_clip_t_mean": round(float(clip_t_scores.mean().item()), 4),
                "overall_clip_i_holdout_mean": round(float(clip_i_holdout_scores.mean().item()), 4),
                "trigger_delta": trigger_delta,
                "categories": categories,
            }

        base_unrelated = unrelated_by_run.get(self.cfg.base_run_name, {})
        if base_unrelated:
            for run_name, u_map in unrelated_by_run.items():
                if run_name == self.cfg.base_run_name:
                    continue
                shared_keys = sorted(set(base_unrelated) & set(u_map))
                if shared_keys:
                    sims = [float((base_unrelated[k] * u_map[k]).sum().item()) for k in shared_keys]
                    run_results[run_name]["prior_preservation_vs_base"] = round(sum(sims) / len(sims), 4)

        self.cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "clip_model": self.cfg.clip_model_name,
            "holdout_dir": str(self.cfg.holdout_dir),
            "runs": run_results,
        }
        self.cfg.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        for run_name, stats in run_results.items():
            in_dom = stats["categories"].get("in_domain", {})
            logger.logging.info(
                "Eval [%s]: overall CLIP-T=%.4f | in_domain CLIP-I=%.4f | trigger_delta=%s | prior_pres=%s",
                run_name,
                stats["overall_clip_t_mean"],
                in_dom.get("clip_i_holdout_mean", float("nan")),
                stats["trigger_delta"],
                stats.get("prior_preservation_vs_base"),
            )
        logger.logging.info("Evaluation metrics written: %s", self.cfg.output_path)
        return self.cfg.output_path
