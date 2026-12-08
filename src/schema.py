"""Schema definitions, prompt templates, unit normalization, and validation for Jargon Slayer SLM."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL_LICENSE = "Apache-2.0"

REQUIRED_KEYS: Tuple[str, ...] = ("item", "quantity", "unit", "color", "intent")
ALLOWED_INTENTS: Tuple[str, ...] = ("order", "price_check", "availability_check", "other")
ALLOWED_UNITS: Tuple[str, ...] = ("m", "kg", "pieces", "rolls")

# Deterministic decoding configuration shared by base and fine-tuned evaluations.
GENERATION_CONFIG: Dict[str, Any] = {
    "max_new_tokens": 160,
    "do_sample": False,
    "repetition_penalty": 1.0,
}

# Canonical unit alias map applied consistently across dataset creation and post-processing.
UNIT_ALIASES: Dict[str, str] = {
    "m": "m",
    "mtr": "m",
    "mtrs": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "mitar": "m",
    "kg": "kg",
    "kgs": "kg",
    "kilo": "kg",
    "kilos": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "pc": "pieces",
    "pcs": "pieces",
    "piece": "pieces",
    "pieces": "pieces",
    "pis": "pieces",
    "pice": "pieces",
    "roll": "rolls",
    "rolls": "rolls",
    "rol": "rolls",
    "thaan": "rolls",
    "than": "rolls",
}

PRIMARY_INTENT_RULE = (
    "Primary-intent precedence when multiple intents appear: "
    "(1) price_check if rate/price/quote/bhav is asked; "
    "(2) availability_check if stock/readiness is asked without a price query; "
    "(3) order if a purchase/dispatch/requirement is stated without a price/availability query; "
    "(4) other for greetings, sample requests, billing, delivery tracking, or non-order queries."
)

SYSTEM_PROMPT = (
    "You are an expert textile B2B order parser. Convert noisy Hinglish WhatsApp messages "
    "into a single valid JSON object with exactly these 5 keys: "
    '"item", "quantity", "unit", "color", "intent".\n'
    "Rules:\n"
    '- "item": textile/fabric material name in lowercase string, or null if missing.\n'
    '- "quantity": numeric value (integer or float) only, or null if missing.\n'
    '- "unit": standardized unit ("m", "kg", "pieces", or "rolls"), or null if missing.\n'
    '- "color": color name in lowercase string, or null if missing.\n'
    '- "intent": exactly one of "order", "price_check", "availability_check", "other".\n'
    "- Use null for missing fields. Never invent missing information.\n"
    "- Primary-intent rule: price_check > availability_check > order > other.\n"
    "- Output ONLY raw valid JSON with no markdown, no code fences, and no extra text."
)


def build_user_prompt(message: str) -> str:
    """Create the consistent user prompt for both base and fine-tuned models."""
    return f"WhatsApp message: {message.strip()}\nJSON:"


def build_chat_messages(message: str, label: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """Build chat-formatted messages for Qwen2.5-1.5B-Instruct."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(message)},
    ]
    if label is not None:
        messages.append({"role": "assistant", "content": json.dumps(label, ensure_ascii=False)})
    return messages


def normalize_unit(unit: Optional[str]) -> Optional[str]:
    """Normalize unit variants to standardized units ('m', 'kg', 'pieces', 'rolls')."""
    if unit is None:
        return None
    cleaned = str(unit).strip().lower().rstrip(".")
    if not cleaned:
        return None
    return UNIT_ALIASES.get(cleaned, cleaned)


def normalize_label(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize string casing, whitespace, and unit names on a ground-truth or parsed record."""
    item = record.get("item")
    if isinstance(item, str):
        item = re.sub(r"\s+", " ", item.strip().lower()) or None

    quantity = record.get("quantity")
    if isinstance(quantity, bool):
        quantity = None
    elif isinstance(quantity, float) and quantity.is_integer():
        quantity = int(quantity)

    unit = normalize_unit(record.get("unit")) if record.get("unit") is not None else None

    color = record.get("color")
    if isinstance(color, str):
        color = re.sub(r"\s+", " ", color.strip().lower()) or None

    intent = record.get("intent")
    if isinstance(intent, str):
        intent = intent.strip().lower()

    return {
        "item": item,
        "quantity": quantity,
        "unit": unit,
        "color": color,
        "intent": intent,
    }


def validate_record_schema(record: Any) -> Tuple[bool, List[str]]:
    """Strictly validate that a parsed JSON object satisfies the 5-field schema and types."""
    errors: List[str] = []
    if not isinstance(record, dict):
        return False, ["Output is not a JSON object (dict)."]

    keys = set(record.keys())
    required = set(REQUIRED_KEYS)
    missing = required - keys
    extra = keys - required
    if missing:
        errors.append(f"Missing keys: {sorted(missing)}")
    if extra:
        errors.append(f"Unexpected extra keys: {sorted(extra)}")

    item = record.get("item")
    if item is not None and not isinstance(item, str):
        errors.append(f"'item' must be string or null, got {type(item).__name__}")
    elif isinstance(item, str) and not item.strip():
        errors.append("'item' must not be empty string; use null")

    quantity = record.get("quantity")
    if quantity is not None:
        if isinstance(quantity, bool) or not isinstance(quantity, (int, float)):
            errors.append(f"'quantity' must be number or null, got {type(quantity).__name__}")

    unit = record.get("unit")
    if unit is not None:
        if not isinstance(unit, str):
            errors.append(f"'unit' must be string or null, got {type(unit).__name__}")
        elif unit not in ALLOWED_UNITS:
            errors.append(f"'unit' must be one of {ALLOWED_UNITS} or null, got {unit!r}")

    color = record.get("color")
    if color is not None and not isinstance(color, str):
        errors.append(f"'color' must be string or null, got {type(color).__name__}")
    elif isinstance(color, str) and not color.strip():
        errors.append("'color' must not be empty string; use null")

    intent = record.get("intent")
    if not isinstance(intent, str) or intent not in ALLOWED_INTENTS:
        errors.append(f"'intent' must be one of {ALLOWED_INTENTS}, got {intent!r}")

    return len(errors) == 0, errors


def extract_json_object(raw_text: str) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """
    Parse JSON from model output.

    Returns:
        (parsed_dict_or_None, is_strict_raw_json, error_message_or_None)
    """
    if not isinstance(raw_text, str):
        return None, False, "Model output is not a string."

    stripped = raw_text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, True, None
        return None, False, f"Top-level JSON is {type(parsed).__name__}, expected object."
    except json.JSONDecodeError as exc:
        strict_err = str(exc)

    # Attempt fallback extraction for inference resilience (never counted as strict valid JSON).
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        try:
            parsed = json.loads(fenced_match.group(1))
            if isinstance(parsed, dict):
                return parsed, False, f"JSON wrapped in markdown fence (strict error: {strict_err})"
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            if isinstance(parsed, dict):
                return parsed, False, f"JSON embedded in surrounding text (strict error: {strict_err})"
        except json.JSONDecodeError:
            pass

    return None, False, f"Invalid JSON: {strict_err}"


def coerce_to_schema_for_inference(raw_text: str) -> Dict[str, Any]:
    """
    Resilient inference-time parser that extracts a best-effort 5-field dict without ever
    fabricating ground-truth values. Unparseable outputs return an all-null / 'other' fallback
    alongside validation metadata.
    """
    parsed, is_strict, err = extract_json_object(raw_text)
    if parsed is None:
        return {
            "prediction": {
                "item": None,
                "quantity": None,
                "unit": None,
                "color": None,
                "intent": "other",
            },
            "valid_raw_json": False,
            "schema_valid": False,
            "parse_note": err or "Failed to parse JSON.",
        }

    candidate = {
        "item": parsed.get("item"),
        "quantity": parsed.get("quantity"),
        "unit": parsed.get("unit"),
        "color": parsed.get("color"),
        "intent": parsed.get("intent") if parsed.get("intent") in ALLOWED_INTENTS else "other",
    }
    normalized = normalize_label(candidate)
    if normalized["unit"] not in ALLOWED_UNITS:
        normalized["unit"] = None
    if normalized["intent"] not in ALLOWED_INTENTS:
        normalized["intent"] = "other"

    is_valid, schema_errors = validate_record_schema(normalized)
    raw_valid_schema, _ = validate_record_schema(parsed)

    return {
        "prediction": normalized,
        "valid_raw_json": is_strict and raw_valid_schema,
        "schema_valid": is_valid,
        "parse_note": err if not is_strict else ("; ".join(schema_errors) if schema_errors else None),
    }
