"""Strict evaluation, comparison metrics, failure analysis, and chart generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from src.data_processing import load_jsonl
    from src.schema import (
        BASE_MODEL_ID,
        GENERATION_CONFIG,
        REQUIRED_KEYS,
        extract_json_object,
        validate_record_schema,
    )
except ImportError:
    from data_processing import load_jsonl
    from schema import (
        BASE_MODEL_ID,
        GENERATION_CONFIG,
        REQUIRED_KEYS,
        extract_json_object,
        validate_record_schema,
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
ADAPTER_DIR = ROOT_DIR / "adapter"


def values_match(pred_val: Any, gold_val: Any) -> bool:
    """Compare a single parsed JSON value against ground truth without key-order sensitivity."""
    if pred_val is None and gold_val is None:
        return True
    if pred_val is None or gold_val is None:
        return False
    if isinstance(pred_val, bool) or isinstance(gold_val, bool):
        return False
    if isinstance(gold_val, (int, float)) and isinstance(pred_val, (int, float)):
        return float(pred_val) == float(gold_val)
    if isinstance(gold_val, str) and isinstance(pred_val, str):
        return pred_val.strip() == gold_val.strip()
    return pred_val == gold_val


def score_single_record(raw_output: str, ground_truth: Dict[str, Any]) -> Dict[str, Any]:
    """
    Score one model output strictly against ground truth.
    Invalid JSON or a missing field scores zero across exact match and all fields.
    """
    parsed, is_strict_raw_json, parse_err = extract_json_object(raw_output)

    # Strict rule: invalid JSON or markdown-wrapped non-raw JSON scores 0.
    if parsed is None or not is_strict_raw_json:
        lenient_exact = False
        if parsed is not None:
            ok_lenient, _ = validate_record_schema(parsed)
            if ok_lenient:
                lenient_exact = all(values_match(parsed.get(k), ground_truth.get(k)) for k in REQUIRED_KEYS)
        return {
            "strict_valid_json": False,
            "schema_valid": False,
            "exact_match": False,
            "lenient_fenced_exact_match": lenient_exact,
            "field_matches": {k: False for k in REQUIRED_KEYS},
            "parsed_output": parsed,
            "error": parse_err or "Invalid raw JSON",
        }

    schema_valid, schema_errors = validate_record_schema(parsed)
    if not schema_valid:
        # Check fields that exist with correct types for diagnostic logging only,
        # while scoring exact_match = False and invalid/missing fields = False.
        field_matches = {}
        for k in REQUIRED_KEYS:
            if k not in parsed:
                field_matches[k] = False
            else:
                field_matches[k] = values_match(parsed.get(k), ground_truth.get(k))
        # Per assignment spec: "Invalid JSON or a missing field scores zero."
        if any(k not in parsed for k in REQUIRED_KEYS):
            field_matches = {k: False for k in REQUIRED_KEYS}
        return {
            "strict_valid_json": True,
            "schema_valid": False,
            "exact_match": False,
            "lenient_fenced_exact_match": False,
            "field_matches": field_matches,
            "parsed_output": parsed,
            "error": "; ".join(schema_errors),
        }

    field_matches = {k: values_match(parsed[k], ground_truth[k]) for k in REQUIRED_KEYS}
    exact_match = all(field_matches.values())
    return {
        "strict_valid_json": True,
        "schema_valid": True,
        "exact_match": exact_match,
        "lenient_fenced_exact_match": exact_match,
        "field_matches": field_matches,
        "parsed_output": parsed,
        "error": None if exact_match else "Field value mismatch",
    }


def evaluate_predictions(
    test_records: List[Dict[str, Any]],
    prediction_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact match, valid JSON rate, schema validity, and field-wise accuracies."""
    if len(test_records) != len(prediction_records):
        raise ValueError(
            f"Count mismatch: {len(test_records)} test records vs {len(prediction_records)} predictions."
        )

    pred_by_id = {p["id"]: p for p in prediction_records}
    per_example: List[Dict[str, Any]] = []
    n = len(test_records)

    for rec in test_records:
        pred_entry = pred_by_id.get(rec["id"])
        if pred_entry is None:
            raise ValueError(f"Missing prediction for test id {rec['id']}")
        scored = score_single_record(pred_entry["raw_output"], rec["label"])
        per_example.append(
            {
                "id": rec["id"],
                "text": rec["text"],
                "expected": rec["label"],
                "raw_output": pred_entry["raw_output"],
                **scored,
            }
        )

    exact_count = sum(1 for x in per_example if x["exact_match"])
    lenient_count = sum(1 for x in per_example if x["lenient_fenced_exact_match"])
    valid_json_count = sum(1 for x in per_example if x["strict_valid_json"])
    schema_valid_count = sum(1 for x in per_example if x["schema_valid"])

    field_accuracy = {
        field: round(100.0 * sum(1 for x in per_example if x["field_matches"][field]) / n, 2)
        for field in REQUIRED_KEYS
    }

    return {
        "total_test_examples": n,
        "exact_match_count": exact_count,
        "exact_match_accuracy": round(100.0 * exact_count / n, 2),
        "lenient_fenced_exact_match_accuracy": round(100.0 * lenient_count / n, 2),
        "valid_json_rate": round(100.0 * valid_json_count / n, 2),
        "schema_valid_rate": round(100.0 * schema_valid_count / n, 2),
        "field_accuracy": field_accuracy,
        "per_example": per_example,
    }


def _explain_failure(expected: Dict[str, Any], ft_detail: Dict[str, Any]) -> tuple[str, str]:
    """Generate an objective, data-grounded explanation and improvement note for a failure case."""
    if not ft_detail["strict_valid_json"]:
        return (
            f"Model did not output raw valid JSON ({ft_detail['error']}).",
            "Add constrained JSON decoding or increase LoRA training epochs on strict JSON examples.",
        )
    if not ft_detail["schema_valid"]:
        return (
            f"Output violated the 5-field JSON schema ({ft_detail['error']}).",
            "Include more schema edge cases (missing fields / null outputs) in training data.",
        )
    mismatched = [k for k, ok in ft_detail["field_matches"].items() if not ok]
    parsed = ft_detail["parsed_output"] or {}
    diffs = ", ".join(
        f"{k}: predicted {parsed.get(k)!r} vs expected {expected.get(k)!r}" for k in mismatched
    )
    explanation = f"Mismatched field(s) -> {diffs}."
    if "intent" in mismatched:
        improvement = "Augment multi-intent and complaint/other examples to sharpen primary-intent boundaries."
    elif "item" in mismatched or "color" in mismatched:
        improvement = "Expand noisy spelling/distractor-clause coverage for rare textile materials and shades."
    elif "quantity" in mismatched or "unit" in mismatched:
        improvement = "Add more fractional quantities, unitless rates, and Hindi unit aliases (thaan/kilo/mitar)."
    else:
        improvement = "Increase training diversity for edge-case phrasings."
    return explanation, improvement


def build_failure_cases(
    base_eval: Dict[str, Any],
    ft_eval: Dict[str, Any],
    max_cases: int = 3,
) -> List[Dict[str, Any]]:
    """Extract documented failure cases (prioritizing fine-tuned errors, or base errors if FT=100%)."""
    base_by_id = {x["id"]: x for x in base_eval["per_example"]}
    ft_failures = [x for x in ft_eval["per_example"] if not x["exact_match"]]
    selected = ft_failures[:max_cases]

    if not selected:
        # If fine-tuned achieved 100% exact match, document a base-model failure fixed by LoRA.
        selected = [x for x in base_eval["per_example"] if not x["exact_match"]][:max_cases]

    cases: List[Dict[str, Any]] = []
    for item in selected:
        b = base_by_id[item["id"]]
        f = next(x for x in ft_eval["per_example"] if x["id"] == item["id"])
        target_for_diag = f if not f["exact_match"] else b
        explanation, improvement = _explain_failure(f["expected"], target_for_diag)
        cases.append(
            {
                "id": f["id"],
                "original_input": f["text"],
                "expected_json": f["expected"],
                "base_model_output": b["parsed_output"] if b["parsed_output"] is not None else b["raw_output"],
                "base_raw_output": b["raw_output"],
                "finetuned_model_output": f["parsed_output"] if f["parsed_output"] is not None else f["raw_output"],
                "finetuned_raw_output": f["raw_output"],
                "finetuned_exact_match": f["exact_match"],
                "base_exact_match": b["exact_match"],
                "error_explanation": explanation,
                "possible_improvement": improvement,
            }
        )
    return cases


def generate_comparison_chart(metrics: Dict[str, Any], chart_path: Path) -> None:
    """Create a clean grouped bar chart comparing Base Model vs Fine-tuned Model."""
    import matplotlib.pyplot as plt

    labels = [
        "Exact Match",
        "Item",
        "Quantity",
        "Unit",
        "Color",
        "Intent",
    ]
    base_vals = [
        metrics["base_model"]["exact_match_accuracy"],
        metrics["base_model"]["field_accuracy"]["item"],
        metrics["base_model"]["field_accuracy"]["quantity"],
        metrics["base_model"]["field_accuracy"]["unit"],
        metrics["base_model"]["field_accuracy"]["color"],
        metrics["base_model"]["field_accuracy"]["intent"],
    ]
    ft_vals = [
        metrics["finetuned_model"]["exact_match_accuracy"],
        metrics["finetuned_model"]["field_accuracy"]["item"],
        metrics["finetuned_model"]["field_accuracy"]["quantity"],
        metrics["finetuned_model"]["field_accuracy"]["unit"],
        metrics["finetuned_model"]["field_accuracy"]["color"],
        metrics["finetuned_model"]["field_accuracy"]["intent"],
    ]

    x = list(range(len(labels)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    bars1 = ax.bar([i - width / 2 for i in x], base_vals, width, label="Base (Qwen2.5-1.5B-Instruct)", color="#64748b")
    bars2 = ax.bar([i + width / 2 for i in x], ft_vals, width, label="Fine-tuned (LoRA)", color="#0f766e")

    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Jargon Slayer SLM: Base vs. LoRA Fine-Tuned Model (20 Unseen Test Messages)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    chart_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close(fig)


def run_model_on_test(
    adapter_dir: Optional[Path],
    test_path: Path,
    output_path: Path,
    use_4bit: bool = True,
) -> List[Dict[str, Any]]:
    """Run either the base model (adapter_dir=None) or LoRA model on all 20 unseen test examples."""
    try:
        from src.inference import generate_raw_response, load_model_and_tokenizer
    except ImportError:
        from inference import generate_raw_response, load_model_and_tokenizer

    test_records = load_jsonl(test_path)
    model, tokenizer, load_mode = load_model_and_tokenizer(
        base_model_id=BASE_MODEL_ID,
        adapter_dir=adapter_dir,
        use_4bit=use_4bit,
    )
    print(f"Evaluating ({load_mode}) on {len(test_records)} unseen test messages...")

    predictions: List[Dict[str, Any]] = []
    for idx, rec in enumerate(test_records, start=1):
        raw_output = generate_raw_response(model, tokenizer, rec["text"])
        predictions.append(
            {
                "id": rec["id"],
                "text": rec["text"],
                "expected": rec["label"],
                "raw_output": raw_output,
                "model_mode": load_mode,
                "decoding_config": GENERATION_CONFIG,
            }
        )
        print(f"  [{idx}/{len(test_records)}] {rec['id']} done")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved raw predictions -> {output_path}")
    return predictions


def compare_and_save_results(
    test_path: Path = DATA_DIR / "test.jsonl",
    base_preds_path: Path = RESULTS_DIR / "base_predictions.json",
    ft_preds_path: Path = RESULTS_DIR / "finetuned_predictions.json",
    metrics_path: Path = RESULTS_DIR / "metrics.json",
    chart_path: Path = RESULTS_DIR / "comparison.png",
) -> Dict[str, Any]:
    """Score both models' saved predictions and write metrics.json + comparison.png."""
    test_records = load_jsonl(test_path)
    base_preds = json.loads(base_preds_path.read_text(encoding="utf-8"))
    ft_preds = json.loads(ft_preds_path.read_text(encoding="utf-8"))

    base_eval = evaluate_predictions(test_records, base_preds)
    ft_eval = evaluate_predictions(test_records, ft_preds)
    failure_cases = build_failure_cases(base_eval, ft_eval)

    metrics = {
        "base_model_id": BASE_MODEL_ID,
        "decoding_config": GENERATION_CONFIG,
        "test_count": len(test_records),
        "base_model": {k: v for k, v in base_eval.items() if k != "per_example"},
        "finetuned_model": {k: v for k, v in ft_eval.items() if k != "per_example"},
        "delta": {
            "exact_match_accuracy": round(
                ft_eval["exact_match_accuracy"] - base_eval["exact_match_accuracy"], 2
            ),
            "valid_json_rate": round(
                ft_eval["valid_json_rate"] - base_eval["valid_json_rate"], 2
            ),
            "field_accuracy": {
                k: round(ft_eval["field_accuracy"][k] - base_eval["field_accuracy"][k], 2)
                for k in REQUIRED_KEYS
            },
        },
        "failure_cases": failure_cases,
        "per_example_comparison": [
            {
                "id": b["id"],
                "text": b["text"],
                "expected": b["expected"],
                "base_exact_match": b["exact_match"],
                "finetuned_exact_match": f["exact_match"],
                "base_raw": b["raw_output"],
                "finetuned_raw": f["raw_output"],
            }
            for b, f in zip(base_eval["per_example"], ft_eval["per_example"])
        ],
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_comparison_chart(metrics, chart_path)

    print("\n=== Evaluation Comparison (20 Unseen Test Messages) ===")
    print(f"{'Metric':<25} | {'Base Model':>10} | {'Fine-tuned':>10}")
    print("-" * 52)
    print(f"{'Exact Match Accuracy':<25} | {base_eval['exact_match_accuracy']:>9.2f}% | {ft_eval['exact_match_accuracy']:>9.2f}%")
    print(f"{'Valid JSON Rate':<25} | {base_eval['valid_json_rate']:>9.2f}% | {ft_eval['valid_json_rate']:>9.2f}%")
    for field in REQUIRED_KEYS:
        label = f"{field.capitalize()} Accuracy"
        print(f"{label:<25} | {base_eval['field_accuracy'][field]:>9.2f}% | {ft_eval['field_accuracy'][field]:>9.2f}%")
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved chart   -> {chart_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base and/or fine-tuned Jargon Slayer SLM.")
    parser.add_argument("--mode", choices=("base", "finetuned", "both", "score-only"), default="both")
    parser.add_argument("--test-path", type=Path, default=DATA_DIR / "test.jsonl")
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    base_path = args.results_dir / "base_predictions.json"
    ft_path = args.results_dir / "finetuned_predictions.json"

    if args.mode in ("base", "both"):
        run_model_on_test(None, args.test_path, base_path, use_4bit=not args.no_4bit)

    if args.mode in ("finetuned", "both"):
        run_model_on_test(args.adapter_dir, args.test_path, ft_path, use_4bit=not args.no_4bit)

    if args.mode in ("both", "score-only"):
        compare_and_save_results(
            test_path=args.test_path,
            base_preds_path=base_path,
            ft_preds_path=ft_path,
            metrics_path=args.results_dir / "metrics.json",
            chart_path=args.results_dir / "comparison.png",
        )


if __name__ == "__main__":
    main()
