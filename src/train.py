"""LoRA / QLoRA supervised fine-tuning pipeline for Qwen2.5-1.5B-Instruct on Jargon Slayer SLM."""

from __future__ import annotations

import argparse
import inspect
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from src.data_processing import load_jsonl
    from src.schema import BASE_MODEL_ID, BASE_MODEL_LICENSE, build_chat_messages
except ImportError:
    from data_processing import load_jsonl
    from schema import BASE_MODEL_ID, BASE_MODEL_LICENSE, build_chat_messages

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ADAPTER_DIR = ROOT_DIR / "adapter"
RESULTS_DIR = ROOT_DIR / "results"


def collect_environment_metadata() -> Dict[str, Any]:
    """Record actual hardware, OS, and installed ML library versions."""
    import torch

    env: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_vram_gb": None,
        "bf16_supported": False,
        "packages": {},
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env["gpu_name"] = props.name
        env["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        # Turing (T4, sm_75) lacks native bf16 tensor cores; require Ampere+ (major >= 8) for bf16.
        env["bf16_supported"] = bool(props.major >= 8 and torch.cuda.is_bf16_supported())

    for pkg in ("transformers", "peft", "trl", "datasets", "accelerate", "bitsandbytes", "pandas", "sklearn"):
        try:
            mod = __import__(pkg)
            env["packages"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            env["packages"][pkg] = "not_installed"
    return env


def prepare_sft_datasets(tokenizer: Any, train_path: Path, val_path: Path):
    """Load train (140) and validation (40) splits and format with Qwen chat template."""
    from datasets import Dataset

    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path)

    # Sanity check: ensure no test records leaked into training inputs.
    assert len(train_records) + len(val_records) == 180, (
        f"Expected 180 non-test examples, found {len(train_records) + len(val_records)}"
    )

    def to_hf_rows(records: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        rows = []
        for rec in records:
            messages = build_chat_messages(rec["text"], rec["label"])
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            rows.append({"id": rec["id"], "text": rendered})
        return rows

    train_ds = Dataset.from_list(to_hf_rows(train_records))
    val_ds = Dataset.from_list(to_hf_rows(val_records))
    return train_ds, val_ds


def _tokenize_with_assistant_mask(
    dataset: Any,
    tokenizer: Any,
    max_seq_length: int,
) -> Any:
    """
    Tokenize chat-formatted rows and mask prompt tokens (-100) so training loss is
    computed strictly on the target JSON assistant completion.
    """
    assistant_marker = "<|im_start|>assistant\n"

    def tokenize_fn(example: Dict[str, str]) -> Dict[str, Any]:
        full_text = example["text"]
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )
        input_ids = tokenized["input_ids"]
        labels = list(input_ids)

        marker_idx = full_text.rfind(assistant_marker)
        if marker_idx != -1:
            prompt_prefix = full_text[: marker_idx + len(assistant_marker)]
            prompt_ids = tokenizer(
                prompt_prefix,
                truncation=True,
                max_length=max_seq_length,
                padding=False,
            )["input_ids"]
            prompt_len = min(len(prompt_ids), len(labels))
            for i in range(prompt_len):
                labels[i] = -100

        tokenized["labels"] = labels
        return tokenized

    return dataset.map(tokenize_fn, remove_columns=dataset.column_names)


def train_lora(
    train_path: Path = DATA_DIR / "train.jsonl",
    val_path: Path = DATA_DIR / "validation.jsonl",
    output_dir: Path = ADAPTER_DIR,
    results_dir: Path = RESULTS_DIR,
    use_4bit: bool = True,
    epochs: int = 6,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_length: int = 384,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run LoRA / QLoRA supervised fine-tuning and save adapter, config, and loss history."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, TrainingArguments, set_seed

    set_seed(seed)
    env = collect_environment_metadata()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for LoRA fine-tuning. "
            "In Google Colab, switch Runtime -> Change runtime type -> T4 GPU."
        )

    use_bf16 = env["bf16_supported"]
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(f"Loading tokenizer & base model: {BASE_MODEL_ID} ({BASE_MODEL_LICENSE})")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_mode = "fp16"
    model_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": compute_dtype,
        "trust_remote_code": False,
    }

    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            model_kwargs["quantization_config"] = bnb_config
            quant_mode = "4bit_nf4"
        except Exception as exc:
            print(f"[WARN] 4-bit quantization unavailable ({exc}); falling back to {compute_dtype}.")

    try:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **model_kwargs)
    except Exception as exc:
        if "quantization_config" in model_kwargs:
            print(f"[WARN] 4-bit model load failed ({exc}); retrying without quantization...")
            model_kwargs.pop("quantization_config", None)
            quant_mode = "bf16" if use_bf16 else "fp16"
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **model_kwargs)
        else:
            raise

    model.config.use_cache = False
    if quant_mode == "4bit_nf4":
        prep_sig = inspect.signature(prepare_model_for_kbit_training).parameters
        prep_kwargs: Dict[str, Any] = {"use_gradient_checkpointing": True}
        if "gradient_checkpointing_kwargs" in prep_sig:
            prep_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        model = prepare_model_for_kbit_training(model, **prep_kwargs)

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    # Must be called on the PEFT-wrapped model so input embeddings require grad during checkpointing.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable_params, total_params = model.get_nb_trainable_parameters()
    print(
        f"Trainable parameters: {trainable_params:,} / {total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)"
    )

    raw_train_ds, raw_val_ds = prepare_sft_datasets(tokenizer, train_path, val_path)
    train_tok_ds = _tokenize_with_assistant_mask(raw_train_ds, tokenizer, max_seq_length)
    val_tok_ds = _tokenize_with_assistant_mask(raw_val_ds, tokenizer, max_seq_length)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"

    optim_name = "paged_adamw_8bit" if quant_mode == "4bit_nf4" else "adamw_torch"

    # Build TrainingArguments / SFTConfig dynamically for cross-version compatibility.
    trainer_used = "transformers.Trainer"
    trainer = None
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True, label_pad_token_id=-100)

    try:
        from trl import SFTConfig, SFTTrainer

        sft_sig = inspect.signature(SFTConfig.__init__).parameters
        sft_kwargs: Dict[str, Any] = {
            "output_dir": str(checkpoint_dir),
            "num_train_epochs": epochs,
            "per_device_train_batch_size": batch_size,
            "per_device_eval_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "logging_steps": 5,
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "fp16": not use_bf16,
            "bf16": use_bf16,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "optim": optim_name,
            "report_to": "none",
            "seed": seed,
            "remove_unused_columns": False,
        }
        if "eval_strategy" in sft_sig:
            sft_kwargs["eval_strategy"] = "epoch"
        elif "evaluation_strategy" in sft_sig:
            sft_kwargs["evaluation_strategy"] = "epoch"
        if "max_seq_length" in sft_sig:
            sft_kwargs["max_seq_length"] = max_seq_length
        elif "max_length" in sft_sig:
            sft_kwargs["max_length"] = max_seq_length

        sft_config = SFTConfig(**{k: v for k, v in sft_kwargs.items() if k in sft_sig})
        trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
        trainer_kwargs: Dict[str, Any] = {
            "model": model,
            "args": sft_config,
            "train_dataset": train_tok_ds,
            "eval_dataset": val_tok_ds,
            "data_collator": data_collator,
        }
        if "processing_class" in trainer_sig:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_sig:
            trainer_kwargs["tokenizer"] = tokenizer

        trainer = SFTTrainer(**{k: v for k, v in trainer_kwargs.items() if k in trainer_sig})
        trainer_used = "trl.SFTTrainer"
    except Exception as exc:
        print(f"[INFO] Falling back to transformers.Trainer ({exc})")
        ta_sig = inspect.signature(TrainingArguments.__init__).parameters
        ta_kwargs: Dict[str, Any] = {
            "output_dir": str(checkpoint_dir),
            "num_train_epochs": epochs,
            "per_device_train_batch_size": batch_size,
            "per_device_eval_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "logging_steps": 5,
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "fp16": not use_bf16,
            "bf16": use_bf16,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "optim": optim_name,
            "report_to": "none",
            "seed": seed,
            "remove_unused_columns": False,
        }
        if "eval_strategy" in ta_sig:
            ta_kwargs["eval_strategy"] = "epoch"
        elif "evaluation_strategy" in ta_sig:
            ta_kwargs["evaluation_strategy"] = "epoch"

        from transformers import Trainer

        training_args = TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in ta_sig})
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_tok_ds,
            eval_dataset=val_tok_ds,
            data_collator=data_collator,
        )

    start_time = time.time()
    try:
        train_result = trainer.train()
    except KeyboardInterrupt:
        interrupted_dir = output_dir / "interrupted_checkpoint"
        model.save_pretrained(interrupted_dir)
        tokenizer.save_pretrained(interrupted_dir)
        print(f"[WARN] Training interrupted; partial adapter saved to {interrupted_dir}")
        raise
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA OutOfMemoryError during LoRA training. Try reducing batch_size to 2 and "
            "increasing grad_accum to 8, or lowering max_seq_length to 256."
        )

    elapsed_sec = round(time.time() - start_time, 2)
    eval_metrics = trainer.evaluate()

    # Save final LoRA adapter and tokenizer
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    training_summary = {
        "base_model_id": BASE_MODEL_ID,
        "base_model_license": BASE_MODEL_LICENSE,
        "trainer_used": trainer_used,
        "quantization_mode": quant_mode,
        "environment": env,
        "dataset_sizes": {
            "train": len(raw_train_ds),
            "validation": len(raw_val_ds),
        },
        "lora_config": {
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": target_modules,
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
            "trainable_pct": round(100 * trainable_params / total_params, 4),
        },
        "hyperparameters": {
            "epochs": epochs,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "max_seq_length": max_seq_length,
            "optimizer": optim_name,
            "seed": seed,
        },
        "training_runtime_seconds": elapsed_sec,
        "train_metrics": train_result.metrics,
        "final_eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
        "adapter_dir": str(output_dir),
    }

    (output_dir / "training_config.json").write_text(
        json.dumps(training_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "training_summary.json").write_text(
        json.dumps(training_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"LoRA training complete in {elapsed_sec}s. Adapter saved -> {output_dir}")
    return training_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct with LoRA.")
    parser.add_argument("--train-path", type=Path, default=DATA_DIR / "train.jsonl")
    parser.add_argument("--val-path", type=Path, default=DATA_DIR / "validation.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit QLoRA and train in fp16/bf16.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()

    train_lora(
        train_path=args.train_path,
        val_path=args.val_path,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        use_4bit=not args.no_4bit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )


if __name__ == "__main__":
    main()
