"""Dataset cleaning, normalization, template-grouped splitting, and leakage verification."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

try:
    from src.schema import ALLOWED_INTENTS, normalize_label, validate_record_schema
except ImportError:
    from schema import ALLOWED_INTENTS, normalize_label, validate_record_schema

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load records from a UTF-8 JSONL file."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_num}: {exc}") from exc
    return records


def save_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    """Save records to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def clean_and_validate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize text/labels and validate every record against the 5-field schema."""
    cleaned: List[Dict[str, Any]] = []
    for rec in records:
        text = " ".join(str(rec["text"]).split())
        norm_label = normalize_label(rec["label"])
        ok, errs = validate_record_schema(norm_label)
        if not ok:
            raise ValueError(f"Record {rec.get('id')} failed schema validation: {errs}")
        cleaned.append(
            {
                "id": rec["id"],
                "text": text,
                "label": norm_label,
                "template_family": rec["template_family"],
                "source": rec["source"],
                "split_hint": rec["split_hint"],
                "noise_type": rec.get("noise_type", "unspecified"),
            }
        )
    return cleaned


def group_split_train_validation(
    non_test_records: List[Dict[str, Any]],
    val_ratio: float = 0.17,
    seed: int = 42,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split the 180 non-test records into train and validation while keeping every
    template_family strictly inside a single split and preserving all 4 intents in both splits.
    """
    groups_by_intent: Dict[str, List[str]] = defaultdict(list)
    family_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in non_test_records:
        family_records[rec["template_family"]].append(rec)

    for fam, recs in sorted(family_records.items()):
        # Each template family has a primary intent; use majority intent for balanced sampling.
        majority_intent = Counter(r["label"]["intent"] for r in recs).most_common(1)[0][0]
        groups_by_intent[majority_intent].append(fam)

    rng = random.Random(seed)
    val_families: Set[str] = set()

    # Deterministic selection of validation template families across every intent bucket
    # so validation stays ~30 examples (~16.7% of 180) with zero family leakage.
    for intent in ALLOWED_INTENTS:
        fams = list(groups_by_intent[intent])
        rng.shuffle(fams)
        # Prefer putting ~17% of records in this intent into validation (at least 1 group).
        intent_total = sum(len(family_records[f]) for f in fams)
        target_val = max(1, round(intent_total * val_ratio))
        picked = 0
        for fam in fams:
            if picked >= target_val:
                break
            # Avoid picking overly large single group if smaller ones can fit closer to target
            if picked > 0 and picked + len(family_records[fam]) > target_val + 4:
                continue
            val_families.add(fam)
            picked += len(family_records[fam])
        if picked == 0 and fams:
            # Fallback: pick smallest group for this intent
            smallest = min(fams, key=lambda f: len(family_records[f]))
            val_families.add(smallest)

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    for rec in non_test_records:
        if rec["template_family"] in val_families:
            val_records.append(rec)
        else:
            train_records.append(rec)

    return train_records, val_records


def verify_no_leakage(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify zero text overlap, zero ID overlap, and zero template_family overlap across splits."""
    splits = {"train": train_records, "validation": val_records, "test": test_records}

    text_sets = {k: {r["text"].strip().lower() for r in v} for k, v in splits.items()}
    fam_sets = {k: {r["template_family"] for r in v} for k, v in splits.items()}
    id_sets = {k: {r["id"] for r in v} for k, v in splits.items()}

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    text_overlaps = {f"{a}__{b}": sorted(text_sets[a] & text_sets[b]) for a, b in pairs}
    fam_overlaps = {f"{a}__{b}": sorted(fam_sets[a] & fam_sets[b]) for a, b in pairs}
    id_overlaps = {f"{a}__{b}": sorted(id_sets[a] & id_sets[b]) for a, b in pairs}

    passed = (
        all(len(v) == 0 for v in text_overlaps.values())
        and all(len(v) == 0 for v in fam_overlaps.values())
        and all(len(v) == 0 for v in id_overlaps.values())
    )
    if not passed:
        raise AssertionError(
            f"Data leakage detected! text={text_overlaps}, family={fam_overlaps}, id={id_overlaps}"
        )

    return {
        "leakage_check_passed": True,
        "text_overlaps": {k: len(v) for k, v in text_overlaps.items()},
        "template_family_overlaps": {k: len(v) for k, v in fam_overlaps.items()},
        "id_overlaps": {k: len(v) for k, v in id_overlaps.items()},
    }


def summarize_split(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute counts by source, intent, unit, and null fields for a split."""
    intent_counts = Counter(r["label"]["intent"] for r in records)
    source_counts = Counter(r["source"] for r in records)
    unit_counts = Counter(r["label"]["unit"] or "null" for r in records)
    missing_counts = {
        field: sum(1 for r in records if r["label"][field] is None)
        for field in ("item", "quantity", "unit", "color")
    }
    return {
        "count": len(records),
        "unique_template_families": len({r["template_family"] for r in records}),
        "by_source": dict(sorted(source_counts.items())),
        "by_intent": {intent: intent_counts.get(intent, 0) for intent in ALLOWED_INTENTS},
        "by_unit": dict(sorted(unit_counts.items())),
        "null_field_counts": missing_counts,
    }


def main() -> None:
    human_path = DATA_DIR / "human_labeled.jsonl"
    synth_path = DATA_DIR / "synthetic_messages.jsonl"

    human_records = clean_and_validate_records(load_jsonl(human_path))
    synth_records = clean_and_validate_records(load_jsonl(synth_path))

    all_records = human_records + synth_records
    if len(all_records) != 200:
        raise ValueError(f"Expected 200 total records, found {len(all_records)}")

    unique_texts = {r["text"].lower() for r in all_records}
    if len(unique_texts) != 200:
        raise ValueError(f"Expected 200 unique messages, found {len(unique_texts)}")

    test_records = [r for r in human_records if r["split_hint"] == "test"]
    human_tv_records = [r for r in human_records if r["split_hint"] == "train_val"]
    non_test_records = human_tv_records + synth_records

    assert len(test_records) == 20, f"Expected 20 test records, got {len(test_records)}"
    assert len(human_tv_records) == 30, f"Expected 30 human train_val records, got {len(human_tv_records)}"
    assert len(synth_records) == 150, f"Expected 150 synthetic records, got {len(synth_records)}"
    assert len(non_test_records) == 180, f"Expected 180 non-test records, got {len(non_test_records)}"

    train_records, val_records = group_split_train_validation(non_test_records, val_ratio=0.17, seed=42)
    leakage_report = verify_no_leakage(train_records, val_records, test_records)

    save_jsonl(DATA_DIR / "train.jsonl", train_records)
    save_jsonl(DATA_DIR / "validation.jsonl", val_records)
    save_jsonl(DATA_DIR / "test.jsonl", test_records)

    summary = {
        "total_messages": len(all_records),
        "human_labeled_total": len(human_records),
        "synthetic_checked_total": len(synth_records),
        "non_test_total": len(non_test_records),
        "leakage_verification": leakage_report,
        "splits": {
            "train": summarize_split(train_records),
            "validation": summarize_split(val_records),
            "test": summarize_split(test_records),
        },
        "overall": summarize_split(all_records),
    }

    summary_path = DATA_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Dataset processing complete:")
    print(f"  Train      : {len(train_records)} ({summary['splits']['train']['by_source']})")
    print(f"  Validation : {len(val_records)} ({summary['splits']['validation']['by_source']})")
    print(f"  Test       : {len(test_records)} ({summary['splits']['test']['by_source']})")
    print(f"  Leakage    : {leakage_report}")
    print(f"  Summary    -> {summary_path}")


if __name__ == "__main__":
    main()
