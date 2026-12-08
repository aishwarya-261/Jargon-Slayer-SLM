"""Inference pipeline for Jargon Slayer SLM (base model or LoRA-adapted model)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from src.schema import (
        BASE_MODEL_ID,
        GENERATION_CONFIG,
        build_chat_messages,
        coerce_to_schema_for_inference,
    )
except ImportError:
    from schema import (
        BASE_MODEL_ID,
        GENERATION_CONFIG,
        build_chat_messages,
        coerce_to_schema_for_inference,
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ADAPTER_DIR = ROOT_DIR / "adapter"
DEFAULT_DEMO_PATH = ROOT_DIR / "demo" / "demo_examples.json"


def load_model_and_tokenizer(
    base_model_id: str = BASE_MODEL_ID,
    adapter_dir: Optional[Path] = DEFAULT_ADAPTER_DIR,
    use_4bit: bool = True,
) -> Tuple[Any, Any, str]:
    """
    Load Qwen2.5-1.5B-Instruct (optionally attaching the trained LoRA adapter).

    Returns:
        (model, tokenizer, load_mode_description)
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if adapter_dir is not None:
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists() or not (adapter_path / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"LoRA adapter not found at {adapter_path}. "
                "Run training first (python src/train.py) or pass --base-only."
            )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cuda_ok = torch.cuda.is_available()
    use_bf16 = cuda_ok and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if cuda_ok else torch.float32)

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": compute_dtype,
        "trust_remote_code": False,
    }
    load_mode = "cpu_fp32"
    if cuda_ok:
        model_kwargs["device_map"] = "auto"
        load_mode = "bf16" if use_bf16 else "fp16"
        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                load_mode = "4bit_nf4"
            except Exception as exc:
                print(f"[WARN] 4-bit loading unavailable ({exc}); loading in {load_mode}.")

    try:
        model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)
    except Exception as exc:
        if "quantization_config" in model_kwargs:
            print(f"[WARN] 4-bit load failed ({exc}); retrying in {compute_dtype}...")
            model_kwargs.pop("quantization_config", None)
            load_mode = "bf16" if use_bf16 else ("fp16" if cuda_ok else "cpu_fp32")
            model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)
        else:
            raise

    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        load_mode = f"{load_mode}+lora_adapter"

    model.eval()
    return model, tokenizer, load_mode


def generate_raw_response(model: Any, tokenizer: Any, message: str) -> str:
    """Run deterministic generation using the canonical prompt and decoding settings."""
    import torch

    messages = build_chat_messages(message)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    target_device = next(model.parameters()).device
    inputs = {k: v.to(target_device) for k, v in inputs.items()}

    gen_kwargs = {
        **GENERATION_CONFIG,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def predict_structured_json(
    model: Any,
    tokenizer: Any,
    message: str,
    include_metadata: bool = False,
) -> Dict[str, Any]:
    """
    Convert a noisy Hinglish WhatsApp message into a validated 5-field JSON dict.
    Never substitutes ground-truth labels on failure.
    """
    raw_output = generate_raw_response(model, tokenizer, message)
    result = coerce_to_schema_for_inference(raw_output)
    if include_metadata:
        return {
            "input": message,
            "raw_output": raw_output,
            **result,
        }
    return result["prediction"]


def run_demo_examples(
    model: Any,
    tokenizer: Any,
    demo_path: Path = DEFAULT_DEMO_PATH,
) -> List[Dict[str, Any]]:
    """Run inference on all unseen demonstration messages in demo/demo_examples.json."""
    examples = json.loads(demo_path.read_text(encoding="utf-8"))
    outputs: List[Dict[str, Any]] = []
    for item in examples:
        msg = item["text"] if isinstance(item, dict) else str(item)
        res = predict_structured_json(model, tokenizer, msg, include_metadata=True)
        outputs.append(res)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Jargon Slayer SLM inference.")
    parser.add_argument("--message", type=str, default=None, help="Single Hinglish message to parse.")
    parser.add_argument("--demo-file", type=Path, default=DEFAULT_DEMO_PATH, help="JSON file of demo inputs.")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--base-only", action="store_true", help="Run base Qwen2.5-1.5B-Instruct without LoRA.")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization.")
    parser.add_argument("--verbose", action="store_true", help="Include raw model output and validation status.")
    args = parser.parse_args()

    adapter = None if args.base_only else args.adapter_dir
    model, tokenizer, load_mode = load_model_and_tokenizer(
        base_model_id=BASE_MODEL_ID,
        adapter_dir=adapter,
        use_4bit=not args.no_4bit,
    )
    print(f"Loaded model ({load_mode})")

    if args.message:
        output = predict_structured_json(model, tokenizer, args.message, include_metadata=args.verbose)
        print(json.dumps(output, indent=2, ensure_ascii=False))
    else:
        results = run_demo_examples(model, tokenizer, args.demo_file)
        for idx, res in enumerate(results, start=1):
            print(f"\n[{idx}] Input: {res['input']}")
            payload = res if args.verbose else res["prediction"]
            print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
