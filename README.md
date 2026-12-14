# Ukrainian Carpathians Style Image Generator (Stable Diffusion 1.5 + LoRA)

A LoRA (Low-Rank Adaptation) fine-tuning project built on top of **Stable Diffusion v1.5** (`stable-diffusion-v1-5/stable-diffusion-v1-5`) to generate alpine landscapes in the visual style of the **Ukrainian Carpathians**, trained on **41 personal smartphone photographs** (`512x512`) using the trigger token `crpth`.

The repository includes an earlier Diffusers CLI wrapper (`train.py`), a modular custom PyTorch + PEFT training, generation, and CLIP evaluation pipeline (`src/`), MLflow experiment tracking, and an offline CPU smoke test (`smoke_test_lora.py`).

---

## Dataset & Preprocessing

- **Source Photos (`data/images/`)**: 41 original smartphone photographs of the Ukrainian Carpathians (`Picture1.jpg`–`Picture41.jpg`).
- **Image Preprocessing (`ResizeImagesComponent`)**:
  - Applies EXIF orientation (`ImageOps.exif_transpose`) and converts to RGB.
  - Rescales the shorter side to `512` px and center-crops to `512x512` (`Image.LANCZOS`, JPEG quality `95`, subsampling `0`, stripping EXIF/GPS metadata) into `data/images_512/`.
- **Captions & Deterministic Split (`BuildMetadataComponent`)**:
  - Pairs images with descriptive captions from `data/excel_metadata.csv` (~26 words on average; 19–33 words), ensuring every caption starts with the trigger token `crpth`.
  - Splits deterministically (`seed=42`) into **36 training** and **5 holdout** image-caption pairs in Hugging Face `imagefolder` format (`data/sd_lora_dataset/train/metadata.jsonl` and `data/sd_lora_dataset/holdout/metadata.jsonl`).
- **Structured Evaluation Suite (`data/sd_lora_dataset/eval_prompts.json`)**:
  - **28 prompts × 2 seeds (`42`, `123`) = 56 images** (`512x512`, `30` inference steps, `guidance_scale=7.5`, `DPMSolverMultistepScheduler`) across 5 diagnostic categories:
    - `in_domain` (8 prompts, with `crpth`): mountain meadows, rocky outcrops, dwarf pine ridges, trails, and distant hazy blue ranges.
    - `no_trigger` (6 prompts, paired groups `a`–`f` without `crpth`): measures the isolated effect of the `crpth` trigger token against `in_domain`.
    - `novel_conditions` (6 prompts, with `crpth`): out-of-distribution weather/time/elements (fresh snow, sunset, dense valley fog, autumn foliage, wooden hut, mountain stream).
    - `unrelated` (6 prompts, no trigger): non-landscape prompts (cat, portrait, neon city street, fruit bowl, sports car, living room) to check base-model prior preservation.
    - `unrelated_with_trigger` (2 prompts: `crpth` + cat / fruit bowl): checks for unwanted style leakage when `crpth` is combined with unrelated subjects.

---

## Repository Structure

```text
ukrainian_carpathians_image_generation/
├── main.py                         # End-to-end entrypoint: train -> generate (base, s08, s10) -> CLIP eval
├── train.py                        # Earlier multi-GPU Diffusers CLI launcher + dataset validator
├── smoke_test_lora.py              # Offline CPU smoke test (train -> resume -> generate -> CLIP eval)
├── requirements.txt                # Project dependencies
├── notebooks/
│   └── dataset.ipynb               # Local dataset/image inspection notebook
├── data/
│   ├── images/                     # 41 original phone photos
│   ├── images_512/                 # 41 resized & center-cropped 512x512 photos
│   ├── excel_metadata.csv          # Raw image-caption table
│   └── sd_lora_dataset/
│       ├── train/                  # 36 training images + metadata.jsonl
│       ├── holdout/                # 5 holdout images + metadata.jsonl
│       └── eval_prompts.json       # 28 evaluation prompts + generation settings
├── third_party/diffusers/          # Pinned Hugging Face Diffusers submodule
└── src/
    ├── entity/
    │   ├── dataset_entity.py       # ImageResizeEntity, DatasetPrepEntity (local/Kaggle paths)
    │   ├── lora_entity.py          # LoraTrainEntity (UNet + TE LoRA, Min-SNR, noise offset, augs)
    │   ├── generate_entity.py      # GenerateEntity (inference & manifest configs)
    │   └── evaluate_entity.py      # EvaluateEntity (CLIP evaluation configs)
    ├── components/
    │   ├── resize_images.py        # ResizeImagesComponent
    │   ├── build_metadata.py       # BuildMetadataComponent
    │   ├── lora_dataset.py         # CaptionImageDataset (RandomResizedCrop, ColorJitter, flip, caption dropout)
    │   ├── lora_train.py           # LoraTrainer (custom PyTorch + PEFT training loop)
    │   ├── generate_images.py      # GenerateImagesComponent (adapter scaling + manifest.json)
    │   └── evaluate_images.py      # EvaluateImagesComponent (CLIP-T, CLIP-I vs holdout, trigger delta, prior pres)
    ├── pipe/
    │   ├── resize_images_pipe.py   # run_resize_images_pipe()
    │   ├── build_metadata_pipe.py  # run_dataset_prep_pipe()
    │   ├── lora_train_pipe.py      # run_lora_train_pipe()
    │   ├── generate_images_pipe.py # run_generate_images_pipe()
    │   └── evaluate_pipe.py        # run_evaluate_pipe()
    └── logging/
        └── logger.py               # File & console logging setup
```

---

## Previous Kaggle Experiments

All prior Kaggle runs used `GPU T4 x2` accelerators (`36` training images, `512x512`, `fp16` mixed precision, UNet-only LoRA).

| Notebook | Pipeline & Code | LoRA Config | Schedule & Steps | Runtime | Outcomes & Visual Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`lora-rank8-steps200`](https://www.kaggle.com/code/vitaliilavryk/lora-rank8-steps200) | Diffusers CLI (`python -m train`) | Rank `8` (UNet-only) | Constant LR `1e-4`, `200` steps (~40 epochs), eff. batch `8` | `12m 18s` (train `8m 19s`) | Steeper spruce slopes & realistic meadows on simple prompts, but failed to override SD 1.5's 2D RPG-map prior on the winding-river prompt; minor painterly/overhang artifacts. |
| [`lora-rank16-steps1000`](https://www.kaggle.com/code/vitaliilavryk/lora-rank16-steps1000) | Diffusers CLI (`python -m train`) | Rank `16` (UNet-only) | Constant LR `1e-4`, `1000` steps (~200 epochs), eff. batch `8` | `46m 28s` (train `43m 07s`) | **Major qualitative jump**: completely overcame the 2D-map prior with a photorealistic winding mountain stream, sharper spruce ridges, and vivid sunrise tones; minor aerial-overhang artifact on the "unusual viewpoint" prompt. |
| [`custom-pipe`](https://www.kaggle.com/code/vitaliilavryk/custom-pipe) | Custom `src/` (`python -m main`) | `run_name="baseline-rank8"`, rank `8`, alpha `16`, dropout `0.0` (`1,594,368` params, `0.185%` UNet) | Cosine LR `1e-4`, warmup `100`, `1000` steps, eff. batch `8` | `1h 13m 29s` | Natural Carpathian *polonyna* meadows and layered hazy blue ridges at step 1000; foreground scrub remained somewhat coarse/noisy. |
| [`custom-pipe-16`](https://www.kaggle.com/code/vitaliilavryk/custom-pipe-16) | Custom `src/` (`python -m main`) | `run_name="large_16"`, rank `16`, alpha `32`, dropout `0.0` (`3,188,736` params, `0.370%` UNet) | Cosine LR `1e-4`, warmup `200`, `4000` steps (~889 epochs), eff. batch `8` | `4h 52m 1s` | MLflow SQLite tracking active (`mlflow.db`). Step 4000 samples show noticeably sharper footpaths, dwarf pine (*krummholz*), crisp cumulus clouds, and valley depth than `custom-pipe`; minor edge artifacts and high overfitting risk at 4000 steps. |

---

## Bug Fixes & SD 1.5 Improvements (Final Experiment Configuration)

To improve visual fidelity, dynamic range, and trigger control on the 36-image SD 1.5 dataset without changing the base model, the codebase was updated with the following fixes and improvements:

### Bug Fixes
1. **End-to-End Evaluation in [`main.py`](main.py)**:
   - Previously, `main.py` called `run_generate_images_pipe()` with default `GenerateEntity()` (`lora_path=None`), generating only baseline SD 1.5 images.
   - Now `main.py` trains the LoRA, generates `base` (no LoRA), `final-sd15-lora_s08` (`lora_scale=0.8`), and `final-sd15-lora_s10` (`lora_scale=1.0`), and runs automated CLIP evaluation across all three manifests.
2. **Removed Hardcoded Override in [`src/pipe/lora_train_pipe.py`](src/pipe/lora_train_pipe.py)**:
   - Removed the hardcoded `rank=4, max_train_steps=4000, run_name='large_16'` override so `run_lora_train_pipe()` uses the `LoraTrainEntity` defaults cleanly.
3. **Full Adapter Scaling in [`src/components/generate_images.py`](src/components/generate_images.py)**:
   - Replaced `cross_attention_kwargs={"scale": ...}` with `pipe.load_lora_weights(..., adapter_name="carpathians")` + `pipe.set_adapters(["carpathians"], adapter_weights=[cfg.lora_scale])`, properly scaling both UNet and CLIP text-encoder LoRA weights.

### Training & Evaluation Improvements (`LoraTrainEntity` defaults)
1. **Joint UNet + CLIP Text-Encoder LoRA** ([`lora_train.py`](src/components/lora_train.py), [`lora_entity.py`](src/entity/lora_entity.py)):
   - Trains LoRA adapters on both UNet (`rank=8`, `lora_alpha=8`, `lr=8e-5`) and CLIP text encoder (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `rank=8`, `alpha=8`, `lr=2e-5`), with checkpoint resume (`state.pt`) and unified `save_lora_weights` export.
2. **Min-SNR-$\gamma$ Loss Weighting (`snr_gamma=5.0`)**:
   - Weights per-timestep diffusion MSE by $\frac{\min(\text{SNR}(t), \gamma)}{\text{SNR}(t)}$ to balance high-noise composition steps with low-noise foliage/rock detail and reduce training loss variance.
3. **Noise Offset (`noise_offset=0.05`)**:
   - Adds a small per-channel latent noise offset during training to deepen dark spruce shadows and brighten sunlit skies and snow.
4. **Regularization & Shorter Horizon**:
   - Uses a balanced 1:1 `lora_alpha=rank` (`8`), `lora_dropout=0.1`, `caption_dropout_prob=0.1`, and `max_train_steps=1200` (with checkpoints & progress samples every `200` steps) instead of `4000` steps (~889 epochs).
5. **Dataset Augmentations** ([`lora_dataset.py`](src/components/lora_dataset.py)):
   - Replaces static center cropping with `RandomResizedCrop(512, scale=(0.85, 1.0), ratio=(0.95, 1.05))`, random horizontal flip (`0.5`), and mild `ColorJitter(0.05, 0.05, 0.05)`.
6. **Automated CLIP Evaluation** ([`evaluate_images.py`](src/components/evaluate_images.py), [`evaluate_pipe.py`](src/pipe/evaluate_pipe.py)):
   - Computes per-category **CLIP-T** (prompt adherence), **CLIP-I vs. Holdout** (cosine similarity to the 5 held-out photos), **paired Trigger Delta** (`in_domain` minus `no_trigger` across groups `a`–`f`), and **Prior Preservation** (`unrelated` cosine similarity vs. baseline SD 1.5), writing results to `eval_metrics.json`.

---

## Quickstart & Running Locally

### Setup
```bash
git clone --recurse-submodules https://github.com/Vital-ar/lora_carpathians_generation.git
cd lora_carpathians_generation
pip install -r requirements.txt
```

### Offline Verification (CPU)
```bash
# Validate train/holdout splits, image readability, and 'crpth' trigger presence
python train.py --validate-only

# Verify custom UNet+TE LoRA training, Min-SNR, noise offset, checkpoint resume, generation, and CLIP eval
python smoke_test_lora.py
```

---

## Running the Final Experiment on Kaggle

1. Push your updated repository changes to GitHub (`git push`).
2. Create a new Kaggle Notebook with **Accelerator: GPU T4 x2** (or P100) and **Internet: On**, and attach the `stable-diffusion-v1-5/stable-diffusion-v1-5` model (or let Hugging Face Hub download it automatically).
3. Run the following two cells:

**Cell 1 — Clone & Install Dependencies**
```bash
!git clone --recurse-submodules https://github.com/Vital-ar/lora_carpathians_generation.git
%cd lora_carpathians_generation
!pip uninstall -y torchao
!pip install -r requirements.txt
!python smoke_test_lora.py
```

**Cell 2 — Train, Generate (`base`, `s08`, `s10`), and Run CLIP Evaluation**
```bash
!python -m main
```

Outputs will be saved under `/kaggle/working/sd_lora/`:
- Trained LoRA & intermediate checkpoints (`step 200..1200`): `/kaggle/working/sd_lora/runs/final-sd15-lora/`
- Generated image sets (56 images each): `/kaggle/working/sd_lora/generated/{base,final-sd15-lora_s08,final-sd15-lora_s10}/`
- Automated CLIP comparison report: `/kaggle/working/sd_lora/generated/eval_metrics.json`
- MLflow run logs & artifacts: `mlflow.db` and `mlruns/`
