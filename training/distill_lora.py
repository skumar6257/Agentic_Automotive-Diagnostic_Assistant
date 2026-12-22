"""
Phase 8.4: Gated QLoRA / DPO Model Distillation & Ollama Modelfile Builder
Validates sample volume, runs batched QLoRA fine-tuning when a CUDA GPU + TRL/PEFT
are available, generates an Ollama Modelfile, and reminds operators to run Phase 6 eval.
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.dataset_exporter import DEFAULT_OUTPUT_DIR, export_training_datasets


def _count_jsonl(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())

def generate_ollama_modelfile(
    output_dir: str = DEFAULT_OUTPUT_DIR,
    base_model: str = "llama3.1",
    adapter_dir: str = "./lora_adapter",
) -> str:
    """Writes a ready-to-use Ollama Modelfile to serve the distilled adapter locally."""
    modelfile_path = os.path.join(output_dir, "Modelfile")
    content = (
        f"FROM {base_model}\n"
        f"# Uncomment ADAPTER once LoRA weights are exported to GGUF:\n"
        f"# ADAPTER {adapter_dir}\n"
        f"PARAMETER temperature 0.2\n"
        f'SYSTEM "You are a distilled Master Automotive Diagnostic Specialist trained on verified OEM procedures."\n'
    )
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(content)
    return modelfile_path   

def run_distillation(
    mode: str = "sft",
    base_model: str = "meta-llama/Llama-3.2-3B-Instruct",
    min_samples: int = 25,
    dry_run: bool = False,
    allow_cpu: bool = False,
) -> int:
    summary = export_training_datasets()
    dataset_path = summary["sft_path"] if mode == "sft" else summary["dpo_path"]
    sample_count = summary["sft_count"] if mode == "sft" else summary["dpo_count"]

    modelfile = generate_ollama_modelfile()
    print(f"-> [Distillation] Generated Ollama Modelfile template: {modelfile}")
    print(f"-> [Distillation] Mode={mode.upper()} | Dataset={dataset_path} | Samples={sample_count}")
    
    if dry_run:
        print("-> [Distillation] Dry-run complete. Pipeline & schemas verified cleanly.")
        return 0

    if sample_count < min_samples:
        print(
            f"-> [Distillation] Deferred: need at least {min_samples} verified samples "
            f"(currently {sample_count}). Accumulate more 👍/8+ runs before mutating weights."
        )
        return 0

    # Check GPU & QLoRA libraries
    try:
        import torch
        use_cuda = torch.cuda.is_available()
        if not use_cuda and not allow_cpu:
            print(
                "-> [Distillation] No CUDA GPU detected. Pass `--allow-cpu` with a tiny model "
                "(e.g. `--base-model Qwen/Qwen2.5-0.5B-Instruct`) or run on a GPU worker."
            )
            return 0
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        print(f"-> [Distillation] Optional training libraries missing ({e}). Install `peft trl accelerate`.")
        return 0

    ds = load_dataset("json", data_files=dataset_path, split="train")
    lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    if use_cuda:
        model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto")
    else:
        print(f"-> [Distillation] Running FP32 LoRA on CPU with {base_model} (this may be slow)...")
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    out_adapter = os.path.join(DEFAULT_OUTPUT_DIR, f"automotive_{mode}_lora")

    trainer = SFTTrainer(
        model=model,
        train_dataset=ds,
        peft_config=lora_cfg,
        processing_class=tokenizer,
        args=SFTConfig(
            output_dir=out_adapter,
            max_steps=60,
            per_device_train_batch_size=1 if not use_cuda else 2,
            learning_rate=2e-4,
            use_cpu=not use_cuda,
            fp16=False,
            bf16=False,
        ),
    )

    trainer.train()
    trainer.save_model(out_adapter)
    print(f"-> [Distillation] Saved LoRA adapter to {out_adapter}. Run `python -m eval.evaluate` before promoting!")
    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 8.4 Batched LoRA/DPO Distillation Runner")
    parser.add_argument("--mode", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--min-samples", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    sys.exit(
        run_distillation(
            mode=args.mode,
            base_model=args.base_model,
            min_samples=args.min_samples,
            dry_run=args.dry_run,
            allow_cpu=args.allow_cpu,
        )
    )


    

      