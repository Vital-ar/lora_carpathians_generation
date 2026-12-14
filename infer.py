import argparse
import random
import re
from pathlib import Path
from typing import List, Optional

import torch

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_LORA_DIR = ROOT / "models" / "final-sd15-lora"
TRIGGER = "crpth"


def format_prompt(prompt: str, trigger: str = TRIGGER, add_trigger: bool = True) -> str:
    """Ensure the prompt starts with the trigger token unless disabled or already present."""
    cleaned = prompt.strip()
    if not add_trigger or not trigger:
        return cleaned
    if re.search(rf"\b{re.escape(trigger)}\b", cleaned, flags=re.IGNORECASE):
        return cleaned
    return f"{trigger}, {cleaned}"


def build_pipeline(
    model_id: str,
    lora_path: Optional[Path],
    lora_scale: float,
    device: str,
):
    """Load Stable Diffusion 1.5 with DPMSolverMultistepScheduler and optional LoRA adapter."""
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if lora_path is not None:
        if not lora_path.exists():
            raise FileNotFoundError(f"LoRA path not found: {lora_path}")
        pipe.load_lora_weights(str(lora_path), adapter_name="carpathians")
        pipe.set_adapters(["carpathians"], adapter_weights=[lora_scale])
    pipe.set_progress_bar_config(disable=False)
    return pipe.to(device)


def run_inference(
    prompt: str,
    output: Path,
    negative_prompt: str = "",
    steps: int = 30,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed: Optional[int] = None,
    num_images: int = 1,
    model_id: str = DEFAULT_MODEL,
    lora_path: Optional[Path] = DEFAULT_LORA_DIR,
    lora_scale: float = 0.8,
    add_trigger: bool = True,
    device: Optional[str] = None,
    pipe=None,
) -> List[Path]:
    """Generate one or more Carpathian-style images from a text prompt."""
    if num_images < 1:
        raise ValueError(f"num_images must be >= 1, got {num_images}")

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipe = pipe or build_pipeline(model_id, lora_path, lora_scale, resolved_device)
    gen_device = pipe.device.type if hasattr(pipe, "device") else resolved_device
    base_seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    formatted_prompt = format_prompt(prompt, add_trigger=add_trigger)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter_desc = f"LoRA ({lora_path}, scale={lora_scale})" if lora_path is not None else "Base SD 1.5 (no LoRA)"
    print(f"Prompt: {formatted_prompt}")
    print(f"Model: {adapter_desc} | Device: {gen_device} | Steps: {steps} | CFG: {guidance_scale} | Seed: {base_seed}")

    saved: List[Path] = []
    for i in range(num_images):
        cur_seed = base_seed + i
        generator = torch.Generator(device=gen_device).manual_seed(cur_seed)
        image = pipe(
            formatted_prompt,
            negative_prompt=negative_prompt or None,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
        ).images[0]
        dest = output if num_images == 1 else output.with_name(f"{output.stem}_{i + 1}{output.suffix}")
        image.save(dest)
        print(f"Saved: {dest} (seed={cur_seed})")
        saved.append(dest)
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Ukrainian Carpathians landscape images using Stable Diffusion 1.5 + LoRA."
    )
    parser.add_argument("--prompt", required=True, help="Text prompt describing the scene.")
    parser.add_argument("-o", "--output", default="output.png", help="Output PNG path (default: output.png).")
    parser.add_argument("--negative-prompt", default="", help="Optional negative prompt.")
    parser.add_argument(
        "--lora-path",
        default=str(DEFAULT_LORA_DIR),
        help="Path to LoRA weights directory or .safetensors file (default: models/final-sd15-lora).",
    )
    parser.add_argument("--lora-scale", type=float, default=0.8, help="LoRA adapter weight (default: 0.8).")
    parser.add_argument("--no-lora", action="store_true", help="Disable LoRA and run base Stable Diffusion 1.5.")
    parser.add_argument("--no-trigger", action="store_true", help="Do not prepend 'crpth, ' automatically.")
    parser.add_argument("--steps", type=int, default=30, help="Number of denoising steps (default: 30).")
    parser.add_argument("--guidance-scale", type=float, default=7.5, help="Classifier-free guidance scale (default: 7.5).")
    parser.add_argument("--width", type=int, default=512, help="Image width in pixels (default: 512).")
    parser.add_argument("--height", type=int, default=512, help="Image height in pixels (default: 512).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible generation.")
    parser.add_argument("--num-images", type=int, default=1, help="Number of images to generate (default: 1).")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None, help="Force cuda or cpu device.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Base model ID (default: {DEFAULT_MODEL}).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lora_path = None if args.no_lora else Path(args.lora_path)
    run_inference(
        prompt=args.prompt,
        output=Path(args.output),
        negative_prompt=args.negative_prompt,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        width=args.width,
        height=args.height,
        seed=args.seed,
        num_images=args.num_images,
        model_id=args.model,
        lora_path=lora_path,
        lora_scale=args.lora_scale,
        add_trigger=not args.no_trigger,
        device=args.device,
    )


if __name__ == "__main__":
    main()
