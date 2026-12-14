from src.entity.evaluate_entity import EvaluateEntity
from src.entity.generate_entity import GenerateEntity
from src.pipe.build_metadata_pipe import run_dataset_prep_pipe
from src.pipe.evaluate_pipe import run_evaluate_pipe
from src.pipe.generate_images_pipe import run_generate_images_pipe
from src.pipe.lora_train_pipe import run_lora_train_pipe
from src.pipe.resize_images_pipe import run_resize_images_pipe


def main():
    # pathes = run_resize_images_pipe()
    # pairs = run_dataset_prep_pipe()
    final_lora = run_lora_train_pipe()
    base_manifest = run_generate_images_pipe(GenerateEntity(run_name="base", lora_path=None))
    lora_s08 = run_generate_images_pipe(
        GenerateEntity(run_name=f"{final_lora.parent.name}_s08", lora_path=final_lora, lora_scale=0.8)
    )
    lora_s10 = run_generate_images_pipe(
        GenerateEntity(run_name=f"{final_lora.parent.name}_s10", lora_path=final_lora, lora_scale=1.0)
    )
    run_evaluate_pipe(EvaluateEntity(manifest_paths=[base_manifest, lora_s08, lora_s10]))


if __name__ == '__main__':
    main()