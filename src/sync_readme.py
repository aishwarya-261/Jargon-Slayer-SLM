"""Update README.md measured-results block after actual Colab/GPU training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
README_PATH = ROOT_DIR / "README.md"
TRAINING_SUMMARY_PATH = ROOT_DIR / "results" / "training_summary.json"
METRICS_PATH = ROOT_DIR / "results" / "metrics.json"

START_MARKER = "<!-- MEASURED_RESULTS_START -->"
END_MARKER = "<!-- MEASURED_RESULTS_END -->"


def build_measured_markdown(train_summary: Dict[str, Any], metrics: Dict[str, Any]) -> str:
    """Format actual measured hardware, training loss, evaluation table, and failure case."""
    env = train_summary.get("environment", {})
    pkgs = env.get("packages", {})
    lora = train_summary.get("lora_config", {})
    hp = train_summary.get("hyperparameters", {})
    base_m = metrics["base_model"]
    ft_m = metrics["finetuned_model"]
    delta = metrics["delta"]

    loss_points = [
        f"step {entry['step']}: loss={entry['loss']:.4f}"
        for entry in train_summary.get("log_history", [])
        if "loss" in entry
    ]
    eval_points = [
        f"epoch {entry.get('epoch')}: eval_loss={entry['eval_loss']:.4f}"
        for entry in train_summary.get("log_history", [])
        if "eval_loss" in entry
    ]

    lines = [
        START_MARKER,
        "### Status: Executed (Actual Measured Results)",
        "",
        "#### Actual Hardware & Software Recorded",
        f"- **GPU:** `{env.get('gpu_name')}` ({env.get('gpu_vram_gb')} GB VRAM)",
        f"- **Python / PyTorch:** `{env.get('python_version')}` / `{env.get('torch_version')}`",
        f"- **Packages:** `transformers=={pkgs.get('transformers')}`, `peft=={pkgs.get('peft')}`, `trl=={pkgs.get('trl')}`, `bitsandbytes=={pkgs.get('bitsandbytes')}`, `datasets=={pkgs.get('datasets')}`",
        f"- **Quantization & Trainer:** `{train_summary.get('quantization_mode')}` via `{train_summary.get('trainer_used')}`",
        f"- **Trainable Parameters:** `{lora.get('trainable_parameters'):,}` / `{lora.get('total_parameters'):,}` (`{lora.get('trainable_pct')}%`)",
        f"- **Training Runtime:** `{train_summary.get('training_runtime_seconds')}s` ({hp.get('epochs')} epochs, effective batch size {hp.get('effective_batch_size')})",
        "",
        "#### Training & Validation Loss Observations",
        f"- **Training Loss Trajectory:** {', '.join(loss_points) if loss_points else 'N/A'}",
        f"- **Validation Eval Loss Trajectory:** {', '.join(eval_points) if eval_points else 'N/A'}",
        "",
        "#### Unseen Test Evaluation Comparison (`n = 20`)",
        "",
        "| Metric | Base Model | Fine-tuned Model | Delta |",
        "|---|---|---|---|",
        f"| Exact Match Accuracy | {base_m['exact_match_accuracy']:.2f}% ({base_m['exact_match_count']}/20) | {ft_m['exact_match_accuracy']:.2f}% ({ft_m['exact_match_count']}/20) | {delta['exact_match_accuracy']:+.2f}% |",
        f"| Valid Raw JSON Rate | {base_m['valid_json_rate']:.2f}% | {ft_m['valid_json_rate']:.2f}% | {delta['valid_json_rate']:+.2f}% |",
        f"| Fence-Stripped Exact Match (Diag.) | {base_m.get('lenient_fenced_exact_match_accuracy', 0.0):.2f}% | {ft_m.get('lenient_fenced_exact_match_accuracy', 0.0):.2f}% | {ft_m.get('lenient_fenced_exact_match_accuracy', 0.0) - base_m.get('lenient_fenced_exact_match_accuracy', 0.0):+.2f}% |",
        f"| Item Accuracy | {base_m['field_accuracy']['item']:.2f}% | {ft_m['field_accuracy']['item']:.2f}% | {delta['field_accuracy']['item']:+.2f}% |",
        f"| Quantity Accuracy | {base_m['field_accuracy']['quantity']:.2f}% | {ft_m['field_accuracy']['quantity']:.2f}% | {delta['field_accuracy']['quantity']:+.2f}% |",
        f"| Unit Accuracy | {base_m['field_accuracy']['unit']:.2f}% | {ft_m['field_accuracy']['unit']:.2f}% | {delta['field_accuracy']['unit']:+.2f}% |",
        f"| Color Accuracy | {base_m['field_accuracy']['color']:.2f}% | {ft_m['field_accuracy']['color']:.2f}% | {delta['field_accuracy']['color']:+.2f}% |",
        f"| Intent Accuracy | {base_m['field_accuracy']['intent']:.2f}% | {ft_m['field_accuracy']['intent']:.2f}% | {delta['field_accuracy']['intent']:+.2f}% |",
        "",
        "![Base vs Fine-tuned Comparison](results/comparison.png)",
        "",
        "#### Documented Failure Case Analysis",
    ]

    for fc in metrics.get("failure_cases", [])[:2]:
        lines.extend(
            [
                f"- **Test ID `{fc['id']}`:** `\"{fc['original_input']}\"`",
                f"  - **Expected JSON:** `{json.dumps(fc['expected_json'], ensure_ascii=False)}`",
                f"  - **Base Model Output:** `{json.dumps(fc['base_model_output'], ensure_ascii=False)}`",
                f"  - **Fine-tuned Model Output:** `{json.dumps(fc['finetuned_model_output'], ensure_ascii=False)}`",
                f"  - **Explanation:** {fc['error_explanation']}",
                f"  - **Possible Improvement:** {fc['possible_improvement']}",
            ]
        )

    lines.append(END_MARKER)
    return "\n".join(lines)


def sync_readme(
    readme_path: Path = README_PATH,
    training_summary_path: Path = TRAINING_SUMMARY_PATH,
    metrics_path: Path = METRICS_PATH,
) -> None:
    """Replace the measured results marker block in README.md using real JSON outputs."""
    if not training_summary_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Cannot sync README.md before training_summary.json and metrics.json exist.")

    train_summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    readme_text = readme_path.read_text(encoding="utf-8")

    if START_MARKER not in readme_text or END_MARKER not in readme_text:
        raise ValueError("README.md is missing MEASURED_RESULTS markers.")

    before = readme_text.split(START_MARKER)[0]
    after = readme_text.split(END_MARKER, 1)[1]
    updated = before + build_measured_markdown(train_summary, metrics) + after
    readme_path.write_text(updated, encoding="utf-8")
    print(f"Updated {readme_path} with actual measured training & evaluation results.")


if __name__ == "__main__":
    sync_readme()
