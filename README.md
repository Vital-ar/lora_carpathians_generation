# Ukrainian Carpathians Style Image Generator (Stable Diffusion 1.5 + LoRA)

A fine-tuned **Stable Diffusion v1.5** (`stable-diffusion-v1-5/stable-diffusion-v1-5`) image generator adapted with **LoRA (Low-Rank Adaptation)** to capture the visual character of the **Ukrainian Carpathians**, trained exclusively on **41 personal smartphone photographs** (`512×512`) using the trigger token `crpth`.

Generic text-to-image diffusion models tend to interpret mountain prompts as dramatic, jagged Alpine or Himalayan crags. By contrast, the Ukrainian Carpathians have a distinct ecological and topographic signature: sweeping, rounded subalpine meadows (*polonynas*), dense dark spruce treelines, low creeping mountain pine (*krummholz*), weathered mossy boulders, and layered ridges fading into blue-grey atmospheric haze. This project adapts both the UNet and CLIP text encoder of Stable Diffusion v1.5 to reproduce that regional aesthetic from a compact personal photo collection while preserving the base model's general-purpose capabilities and unseen lighting generalization.

---

## Visual Results Showcase (Base SD 1.5 vs. Final LoRA)

Side-by-side comparisons at `512×512` (`DPMSolverMultistepScheduler`, `30` steps, `guidance_scale = 7.5`, `seed = 42`) from the final Kaggle run ([`lora-rank8-alpha-8-final`](https://www.kaggle.com/code/vitaliilavryk/lora-rank8-alpha-8-final)) comparing untouched **Base SD 1.5** against the fine-tuned LoRA at adapter scales **`0.8`** (`final-sd15-lora_s08`, recommended) and **`1.0`** (`final-sd15-lora_s10`).

### In-Domain Carpathian Landscapes

> **Prompt 1:** *"crpth, a grassy mountain meadow with scattered pine trees and blue ridges in the distance, overcast sky"*

| Base SD 1.5 (No LoRA) | Final LoRA (`scale = 0.8`, Recommended) | Final LoRA (`scale = 1.0`) |
| :---: | :---: | :---: |
| ![Base Prompt 1](assets/results/base_prompt01_seed42.png) | ![LoRA 0.8 Prompt 1](assets/results/s08_prompt01_seed42.png) | ![LoRA 1.0 Prompt 1](assets/results/s10_prompt01_seed42.png) |

> **Prompt 2:** *"crpth, a steep green slope with rocky outcrops above a wide valley, hazy sunlight"*

| Base SD 1.5 (No LoRA) | Final LoRA (`scale = 0.8`, Recommended) | Final LoRA (`scale = 1.0`) |
| :---: | :---: | :---: |
| ![Base Prompt 2](assets/results/base_prompt02_seed42.png) | ![LoRA 0.8 Prompt 2](assets/results/s08_prompt02_seed42.png) | ![LoRA 1.0 Prompt 2](assets/results/s10_prompt02_seed42.png) |

### Novel Conditions (Unseen Seasons & Lighting)

> **Prompt 15 (Snow):** *"crpth, mountain meadow covered in fresh snow, pine trees, cold morning light"*

| Base SD 1.5 (No LoRA) | Final LoRA (`scale = 0.8`, Recommended) | Final LoRA (`scale = 1.0`) |
| :---: | :---: | :---: |
| ![Base Prompt 15](assets/results/base_prompt15_seed42.png) | ![LoRA 0.8 Prompt 15](assets/results/s08_prompt15_seed42.png) | ![LoRA 1.0 Prompt 15](assets/results/s10_prompt15_seed42.png) |

> **Prompt 16 (Sunset):** *"crpth, mountain ridges at sunset with orange sky and long shadows"*

| Base SD 1.5 (No LoRA) | Final LoRA (`scale = 0.8`, Recommended) | Final LoRA (`scale = 1.0`) |
| :---: | :---: | :---: |
| ![Base Prompt 16](assets/results/base_prompt16_seed42.png) | ![LoRA 0.8 Prompt 16](assets/results/s08_prompt16_seed42.png) | ![LoRA 1.0 Prompt 16](assets/results/s10_prompt16_seed42.png) |

Across all four prompts, the LoRA replaces Base SD 1.5's generic steep crags and flat foregrounds with layered hazy blue-grey horizons, dense spruce treelines, rounded *polonyna* ridges, and weathered boulders. Notice how `scale = 0.8` preserves natural foreground micro-texture (wildflowers, rocks, low morning sun rays in snow) without over-saturating or over-smoothing distant contours.

---

## Personal Smartphone Dataset & Evaluation Protocol

The training corpus consists of **41 original smartphone photographs** (`Picture1.jpg`–`Picture41.jpg`) taken across different elevations, seasons, and weather conditions in the Ukrainian Carpathians.

| Alpine Lake & Shrubs | Rocky Ridge & Polonyna | Layered Blue Ranges | Winter Sea of Fog |
| :---: | :---: | :---: | :---: |
| ![Training Sample 1](data/sd_lora_dataset/train/Picture1.jpg) | ![Training Sample 10](data/sd_lora_dataset/train/Picture10.jpg) | ![Training Sample 29](data/sd_lora_dataset/train/Picture29.jpg) | ![Training Sample 4](data/sd_lora_dataset/train/Picture4.jpg) |

### Data Preparation Pipeline
1. **EXIF-Safe Resizing & Cropping (`ResizeImagesComponent`)**: Original phone photos are EXIF-transposed to fix mobile orientation, converted to RGB, rescaled along their shorter edge to `512` px using Lanczos resampling, center-cropped to `512×512`, and saved at JPEG quality `95` with subsampling `0` (stripping GPS/EXIF metadata).
2. **Structured Captioning & Deterministic Split (`BuildMetadataComponent`)**: Images are paired with detailed ~26-word natural-language descriptions (19–33 words) from `data/excel_metadata.csv`, each prefixed with the rare trigger token `crpth`. The dataset is deterministically split (`seed = 42`) into **36 training** and **5 holdout** examples in Hugging Face `imagefolder` (`metadata.jsonl`) format.

### Five-Category Evaluation Suite (`eval_prompts.json`)
To measure both domain style acquisition and unintended side effects, evaluation covers **28 prompts × 2 seeds (`42`, `123`) = 56 generated images per model** across five diagnostic categories:
- **`in_domain` (8 prompts, with `crpth`)**: Carpathian meadows, rocky outcrops, dwarf pine ridges, narrow trails, and hazy blue horizons.
- **`no_trigger` (6 prompts, paired groups `a`–`f` without `crpth`)**: Identical scene descriptions without the trigger token to quantify how strongly generation depends on `crpth`.
- **`novel_conditions` (6 prompts, with `crpth`)**: Unseen combinations—fresh snow, warm sunset, dense valley fog, autumn foliage, a wooden hut, and a mountain stream—to test compositional generalization rather than memorization.
- **`unrelated` (6 prompts, no trigger)**: Everyday non-landscape subjects (indoor cat, portrait, neon city street, fruit bowl, sports car, living room) verifying that base-model priors remain intact.
- **`unrelated_with_trigger` (2 prompts: `crpth` + cat / fruit bowl)**: Probes whether adding the trigger token causes unwanted landscape bleed onto unrelated subjects.

---

## Architecture & Engineering Evolution

The codebase evolved from an initial Diffusers CLI launcher into a self-contained, modular PyTorch + PEFT pipeline built for reproducible Kaggle experimentation:

```text
ukrainian_carpathians_image_generation/
├── main.py                         # Orchestrates train -> generate (base, s08, s10) -> CLIP evaluation
├── infer.py                        # Single-prompt CLI inference using the bundled LoRA adapter
├── train.py                        # Earlier multi-GPU Diffusers CLI wrapper + dataset integrity validator
├── smoke_test_lora.py              # Offline CPU verification with tiny synthetic SD & CLIP models
├── models/
│   └── final-sd15-lora/
│       └── pytorch_lora_weights.safetensors  # Final trained UNet + CLIP TE LoRA adapter (8.79 MB)
├── assets/results/                 # Side-by-side Kaggle output samples (base vs. s08 vs. s10)
├── data/
│   ├── images/                     # 41 original smartphone photographs
│   ├── images_512/                 # Preprocessed 512x512 RGB images
│   ├── excel_metadata.csv          # Source image-caption annotations
│   └── sd_lora_dataset/
│       ├── train/                  # 36 training image-caption pairs
│       ├── holdout/                # 5 held-out reference image-caption pairs
│       └── eval_prompts.json       # 28-prompt, 5-category evaluation benchmark
├── third_party/diffusers/          # Pinned Hugging Face Diffusers submodule
└── src/
    ├── entity/                     # Dataclass configs with automatic local vs. Kaggle path resolution
    │   ├── dataset_entity.py       # ImageResizeEntity, DatasetPrepEntity
    │   ├── lora_entity.py          # LoraTrainEntity (UNet + TE LoRA, Min-SNR, noise offset, augs)
    │   ├── generate_entity.py      # GenerateEntity
    │   └── evaluate_entity.py      # EvaluateEntity
    ├── components/                 # Core ML components
    │   ├── resize_images.py        # ResizeImagesComponent
    │   ├── build_metadata.py       # BuildMetadataComponent
    │   ├── lora_dataset.py         # CaptionImageDataset (RandomResizedCrop, ColorJitter, flip, dropout)
    │   ├── lora_train.py           # LoraTrainer (mixed precision, grad accum, atomic resume, MLflow)
    │   ├── generate_images.py      # GenerateImagesComponent (adapter scaling + manifest.json)
    │   └── evaluate_images.py      # EvaluateImagesComponent (CLIP-T, CLIP-I, trigger delta, prior pres)
    ├── pipe/                       # Composable pipeline entrypoints
    └── logging/                    # Console & file logging
```

### Key Engineering Capabilities
- **Environment-Aware Configuration (`src/entity/`)**: Automatically detects Kaggle (`KAGGLE_KERNEL_RUN_TYPE`) vs. local execution, configuring input/output paths without manual script edits.
- **Custom Training Loop (`LoraTrainer`)**: Freezes the VAE and base weights, trains `fp32` LoRA adapters under `fp16` mixed precision with gradient checkpointing and accumulation, saves atomic resumable checkpoints (`state.pt` via `os.replace`), exports intermediate Diffusers `.safetensors` weights and visual progress samples, and logs parameters, metrics, and artifacts to MLflow (`mlflow.db`).
- **Unified Adapter Scaling (`GenerateImagesComponent`)**: Loads trained weights with a named adapter (`adapter_name="carpathians"`) and scales both UNet and CLIP text-encoder adapters cleanly via `set_adapters(..., adapter_weights=[lora_scale])`, writing reproducible `manifest.json` records.
- **Automated CLIP Evaluation (`EvaluateImagesComponent`)**: Computes `CLIP-T` (prompt alignment), `CLIP-I` vs. the 5 held-out photos, paired `trigger_delta`, and `prior_preservation_vs_base` directly from manifests, writing structured summaries to `eval_metrics.json`.
- **Offline CPU Smoke Test (`smoke_test_lora.py`)**: Exercises the entire pipeline—dataset loading, 2-step training, `state.pt` checkpoint resume to step 4, `.safetensors` export, baseline/tuned generation with `skip_existing`, and CLIP scoring—in ~13 seconds on CPU using tiny synthetic models.

---

## Iterative Kaggle Experiments & Final Design Decisions

All experiments were trained on Kaggle `GPU T4 x2` accelerators (`36` training images, `512×512`, `fp16` mixed precision).

| Notebook | Pipeline & Code | LoRA Config | Schedule & Training Details | Runtime | Outcomes & Visual Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`lora-rank8-steps200`](https://www.kaggle.com/code/vitaliilavryk/lora-rank8-steps200) | Diffusers CLI (`train.py`) | Rank `8` (UNet-only) | Constant LR `1e-4`, `200` steps (~40 epochs), eff. batch `8` | `12m 18s` | Learned steeper spruce slopes and meadows on simple prompts, but could not override SD 1.5's 2D RPG-map prior on the winding-river prompt. |
| [`lora-rank16-steps1000`](https://www.kaggle.com/code/vitaliilavryk/lora-rank16-steps1000) | Diffusers CLI (`train.py`) | Rank `16` (UNet-only) | Constant LR `1e-4`, `1000` steps (~200 epochs), eff. batch `8` | `46m 28s` | **Major qualitative jump**: completely overcame the 2D-map prior with a photorealistic winding mountain stream, sharper spruce ridges, and vivid sunrise colors; minor edge overhang artifact on "unusual viewpoint". |
| [`custom-pipe`](https://www.kaggle.com/code/vitaliilavryk/custom-pipe) | Custom `src/` (`main.py`) | `baseline-rank8`, rank `8`, alpha `16`, dropout `0.0` (`1,594,368` params, `0.185%` UNet) | Cosine LR `1e-4`, warmup `100`, `1000` steps, eff. batch `8` | `1h 13m 29s` | Natural Carpathian *polonyna* meadows and layered blue ridges at step 1000, though foreground scrub was somewhat coarse/noisy. |
| [`custom-pipe-16`](https://www.kaggle.com/code/vitaliilavryk/custom-pipe-16) | Custom `src/` (`main.py`) | `large_16`, rank `16`, alpha `32`, dropout `0.0` (`3,188,736` params, `0.370%` UNet) | Cosine LR `1e-4`, warmup `200`, `4000` steps (~889 epochs), eff. batch `8` | `4h 52m 1s` | Active MLflow tracking. Step 4000 samples rendered sharp footpaths, dwarf pine, and cumulus clouds, but 4000 steps on 36 images risked overfitting and minor edge artifacts. |
| [`lora-rank8-alpha-8-final`](https://www.kaggle.com/code/vitaliilavryk/lora-rank8-alpha-8-final) | Custom `src/` (`main.py`) | `final-sd15-lora`, UNet rank `8`/alpha `8` (`1,594,368` params) + CLIP TE rank `8`/alpha `8` (`589,824` params), dropout `0.1` | Cosine LR `8e-5` (UNet) / `2e-5` (TE), warmup `100`, `1200` steps, Min-SNR `5.0`, noise offset `0.05`, caption dropout `0.1`, `RandomResizedCrop` + `ColorJitter` | `1h 47m 7s` | **Best overall balance**: mean loss `0.1218` (min `0.0301` at step 540). `lora_scale = 0.8` achieved peak CLIP-T (`0.3162`), `in_domain` CLIP-I (`0.7948`), `novel_conditions` CLIP-T (`0.3215`), and prior preservation (`0.9170`). |

### Rationale Behind the Final SD 1.5 Improvements
Reviewing the earlier runs revealed three bottlenecks: (1) training for `4000` steps (~889 epochs on 36 images) with `lora_alpha = 2 × rank` and zero dropout invited memorization; (2) UNet-only MSE training struggled with high-contrast forest shadows vs. bright alpine skies and lacked text-encoder binding for `crpth`; and (3) earlier pipeline code only generated baseline images in `main.py` and scaled only UNet cross-attention layers during inference.

The final configuration addressed all three without changing the SD 1.5 base model:
- **Joint UNet + CLIP Text-Encoder LoRA**: Added LoRA adapters to CLIP attention projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `rank=8`, `alpha=8`, `lr=2e-5`) alongside UNet (`rank=8`, `alpha=8`, `lr=8e-5`).
- **Min-SNR-$\gamma$ Loss Weighting (`snr_gamma = 5.0`)**: Reweights timestep MSE by $\frac{\min(\text{SNR}(t), \gamma)}{\text{SNR}(t)}$ so high-noise global composition and low-noise foliage/rock micro-texture optimize harmoniously.
- **Noise Offset (`noise_offset = 0.05`)**: Perturbs channel means during diffusion training to unlock deeper dark spruce shadows and brighter sunlit clouds/snow.
- **Small-Dataset Regularization & Horizon**: Balanced `lora_alpha = rank` (1:1), added `lora_dropout = 0.1` and `caption_dropout_prob = 0.1`, replaced static center-cropping with `RandomResizedCrop(512, scale=(0.85, 1.0))` plus mild `ColorJitter(0.05, 0.05, 0.05)`, and capped training at `1200` steps.
- **End-to-End Pipeline & Device Fixes**: Fixed `main.py` to generate and compare `base`, `s08`, and `s10` automatically; removed a hardcoded experiment override in `src/pipe/lora_train_pipe.py`; switched inference scaling to `pipe.set_adapters`; and fixed a generator device mismatch (`pipe.device.type`) in `src/components/generate_images.py` so CPU smoke tests pass on CUDA machines.

---

## Quantitative Evaluation & Key Takeaways

Evaluated across **56 generated images per run** (`28` prompts × `2` seeds) and **5 held-out Carpathian photos** using `openai/clip-vit-base-patch32` ([`eval_metrics.json`](https://www.kaggle.com/code/vitaliilavryk/lora-rank8-alpha-8-final/output)):

| Run | LoRA Scale | Overall CLIP-T | `in_domain` CLIP-T / CLIP-I | `no_trigger` CLIP-I | `novel_conditions` CLIP-T / CLIP-I | `unrelated` CLIP-T | Trigger Delta (CLIP-T / CLIP-I) | Prior Preservation vs. Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (SD 1.5, no LoRA) | — | `0.3097` | `0.2990` / `0.7942` | `0.7958` | `0.3101` / `0.7434` | `0.3311` | `-0.0034` / `-0.0003` | — |
| **`final-sd15-lora_s08` (Recommended)** | **`0.8`** | **`0.3162`** | **`0.3108`** / **`0.7948`** | `0.8035` | **`0.3215`** / `0.7484` | `0.3234` | `-0.0010` / `-0.0045` | **`0.9170`** |
| `final-sd15-lora_s10` | `1.0` | `0.3122` | `0.3030` / `0.7845` | `0.8066` | `0.3106` / **`0.7515`** | `0.3241` | `-0.0092` / `-0.0107` | `0.8902` |

### Key Conclusions
1. **Optimal Inference Strength (`lora_scale = 0.8`)**: `final-sd15-lora_s08` leads across overall prompt fidelity (`CLIP-T = 0.3162`), `in_domain` alignment (`0.3108`), `in_domain` holdout similarity (`0.7948`), unseen-condition adherence (`0.3215`), and prior preservation (`0.9170`).
2. **Strong Out-of-Distribution Generalization**: Despite having limited winter/sunset coverage in 36 photos, the adapted model renders sunlit snow shadows (`prompt15`) and dramatic sunset ridges (`prompt16`) in authentic Carpathian topography without losing prompt control.
3. **Prior Preservation vs. Global Mountain Shift**: Unrelated indoor and object prompts (`unrelated`) retain `0.9170` cosine similarity to Base SD 1.5 with no landscape bleed. On generic mountain prompts (`no_trigger` vs. `in_domain`), the LoRA transfers Carpathian ridge geometry even when `crpth` is omitted—producing a slight negative `trigger_delta` while consistently shifting mountain outputs toward the target region.

---

## Inference

The final trained LoRA weights (UNet + CLIP text encoder, `8.79 MB`) are bundled at `models/final-sd15-lora/pytorch_lora_weights.safetensors`, and `infer.py` provides single-prompt generation with the recommended `lora_scale = 0.8` and automatic `crpth` trigger handling:

```bash
python infer.py --prompt "a grassy mountain meadow with pine trees and misty blue ridges at sunrise" --output carpathians.png
```

Optional parameters:

```bash
python infer.py --prompt "mountain ridge covered in fresh snow, cold morning light" --lora-scale 0.8 --steps 30 --seed 42 --num-images 2 --output snow_ridge.png
```
