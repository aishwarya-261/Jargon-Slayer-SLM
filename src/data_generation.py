"""Dataset generation for Jargon Slayer SLM: 50 hand-labelled + 150 checked synthetic messages."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

try:
    from src.schema import normalize_label, validate_record_schema
except ImportError:
    from schema import normalize_label, validate_record_schema

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# 50 Hand-Labelled Examples (30 for train/val pool, 20 reserved for unseen test)
# Every test example uses a distinct template family never seen in train/val.
# ---------------------------------------------------------------------------
HUMAN_LABELED_EXAMPLES: List[Dict[str, Any]] = [
    # --- 30 Human-Labelled Train/Val Examples ---
    {
        "id": "HL_001",
        "text": "bhaiya 300 meter cotton poplin white urgent chahiye kal subah tak bhejwa dena",
        "label": {"item": "cotton poplin", "quantity": 300, "unit": "m", "color": "white", "intent": "order"},
        "template_family": "human_tv_01",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "hinglish_hindi_dominant",
    },
    {
        "id": "HL_002",
        "text": "sir rayon 14kg navy blue ka kya rate chal raha h aaj?",
        "label": {"item": "rayon", "quantity": None, "unit": None, "color": "navy blue", "intent": "price_check"},
        "template_family": "human_tv_02",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "textile_jargon_weight_spec",
    },
    {
        "id": "HL_003",
        "text": "pls check 250 pcs denim jacket fabric black avbl hai kya godown me",
        "label": {"item": "denim", "quantity": 250, "unit": "pieces", "color": "black", "intent": "availability_check"},
        "template_family": "human_tv_03",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "abbreviations",
    },
    {
        "id": "HL_004",
        "text": "40 rolls linen beige book kar do party ka naam Agrawal Textiles hai",
        "label": {"item": "linen", "quantity": 40, "unit": "rolls", "color": "beige", "intent": "order"},
        "template_family": "human_tv_04",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "business_context",
    },
    {
        "id": "HL_005",
        "text": "bhav batana sir polly coton red 1000 mtr lena hai",
        "label": {"item": "poly cotton", "quantity": 1000, "unit": "m", "color": "red", "intent": "price_check"},
        "template_family": "human_tv_05",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "typos_multi_intent",
    },
    {
        "id": "HL_006",
        "text": "georgette maroon colour me 15 thaan milega kya abhi?",
        "label": {"item": "georgette", "quantity": 15, "unit": "rolls", "color": "maroon", "intent": "availability_check"},
        "template_family": "human_tv_06",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "hindi_unit_thaan",
    },
    {
        "id": "HL_007",
        "text": "good morning ji, pichle bill ka GST invoice whatsapp kar dijiye",
        "label": {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"},
        "template_family": "human_tv_07",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "billing_other",
    },
    {
        "id": "HL_008",
        "text": "80 kilo cotton hosiery grey bhej do aaj ki transport se",
        "label": {"item": "cotton hosiery", "quantity": 80, "unit": "kg", "color": "grey", "intent": "order"},
        "template_family": "human_tv_08",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "hinglish_transport",
    },
    {
        "id": "HL_009",
        "text": "cambric cotton pink ka per metre price kya padega 400m pe",
        "label": {"item": "cambric cotton", "quantity": 400, "unit": "m", "color": "pink", "intent": "price_check"},
        "template_family": "human_tv_09",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "unit_spelling_metre",
    },
    {
        "id": "HL_010",
        "text": "khadi off white ready stock h kya? 60 mitar chahiye",
        "label": {"item": "khadi", "quantity": 60, "unit": "m", "color": "off white", "intent": "availability_check"},
        "template_family": "human_tv_10",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "phonetic_hindi_typo",
    },
    {
        "id": "HL_011",
        "text": "200 pis viscose dupatta yellow pack kara lena bhai",
        "label": {"item": "viscose", "quantity": 200, "unit": "pieces", "color": "yellow", "intent": "order"},
        "template_family": "human_tv_11",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "typo_pis",
    },
    {
        "id": "HL_012",
        "text": "satin silk green colour ka sample swatch bhej sakte ho kya?",
        "label": {"item": "satin silk", "quantity": None, "unit": None, "color": "green", "intent": "other"},
        "template_family": "human_tv_12",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "sample_request",
    },
    {
        "id": "HL_013",
        "text": "twill cotton olive green 750 mtrs order confirm karo",
        "label": {"item": "twill cotton", "quantity": 750, "unit": "m", "color": "olive green", "intent": "order"},
        "template_family": "human_tv_13",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "english_hindi_mix",
    },
    {
        "id": "HL_014",
        "text": "muslin cream ka rate bolna bhaiya qty approx 120m rahega",
        "label": {"item": "muslin", "quantity": 120, "unit": "m", "color": "cream", "intent": "price_check"},
        "template_family": "human_tv_14",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "abbreviation_qty",
    },
    {
        "id": "HL_015",
        "text": "lycra fabric black 55 kgs stock me hai kya abhi?",
        "label": {"item": "lycra", "quantity": 55, "unit": "kg", "color": "black", "intent": "availability_check"},
        "template_family": "human_tv_15",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "mixed_order_tokens",
    },
    {
        "id": "HL_016",
        "text": "bhai canvas kapda natural beige 300 metres chahye jaldi",
        "label": {"item": "canvas", "quantity": 300, "unit": "m", "color": "beige", "intent": "order"},
        "template_family": "human_tv_16",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "typo_chahye",
    },
    {
        "id": "HL_017",
        "text": "chiffon sky blue ka kya price doge wholesale me?",
        "label": {"item": "chiffon", "quantity": None, "unit": None, "color": "sky blue", "intent": "price_check"},
        "template_family": "human_tv_17",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "missing_qty_unit",
    },
    {
        "id": "HL_018",
        "text": "terry cotton 12.5 kg white bhejo sample order ke liye",
        "label": {"item": "terry cotton", "quantity": 12.5, "unit": "kg", "color": "white", "intent": "order"},
        "template_family": "human_tv_18",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "decimal_quantity",
    },
    {
        "id": "HL_019",
        "text": "organza mustard availble hai kya 10 rolls?",
        "label": {"item": "organza", "quantity": 10, "unit": "rolls", "color": "mustard", "intent": "availability_check"},
        "template_family": "human_tv_19",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "typo_availble",
    },
    {
        "id": "HL_020",
        "text": "payment NEFT kar diya hai screenshot bhej raha hu",
        "label": {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"},
        "template_family": "human_tv_20",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "payment_other",
    },
    {
        "id": "HL_021",
        "text": "velvet brown 90 pcs urgent dispatch karna h surat se",
        "label": {"item": "velvet", "quantity": 90, "unit": "pieces", "color": "brown", "intent": "order"},
        "template_family": "human_tv_21",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "city_logistics",
    },
    {
        "id": "HL_022",
        "text": "plz share rate list for cotton and rayon plain colours",
        "label": {"item": "cotton", "quantity": None, "unit": None, "color": None, "intent": "price_check"},
        "template_family": "human_tv_22",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "missing_color_qty",
    },
    {
        "id": "HL_023",
        "text": "poplin blu 600 mtr chahiye aur rate bhi bata do sir",
        "label": {"item": "poplin", "quantity": 600, "unit": "m", "color": "blue", "intent": "price_check"},
        "template_family": "human_tv_23",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "typo_multi_intent",
    },
    {
        "id": "HL_024",
        "text": "kya aapke paas 50 kilo linen ready pada hai?",
        "label": {"item": "linen", "quantity": 50, "unit": "kg", "color": None, "intent": "availability_check"},
        "template_family": "human_tv_24",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "missing_color",
    },
    {
        "id": "HL_025",
        "text": "25 roll poly cotton black kal tak pahuncha dena please",
        "label": {"item": "poly cotton", "quantity": 25, "unit": "rolls", "color": "black", "intent": "order"},
        "template_family": "human_tv_25",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "hindi_hinglish",
    },
    {
        "id": "HL_026",
        "text": "silk brocade red 35 pieces ka bhav kya lagega?",
        "label": {"item": "silk brocade", "quantity": 35, "unit": "pieces", "color": "red", "intent": "price_check"},
        "template_family": "human_tv_26",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "hindi_bhav",
    },
    {
        "id": "HL_027",
        "text": "kal wala gaadi abhi tak nahi aaya lr number bhejo",
        "label": {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"},
        "template_family": "human_tv_27",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "delivery_tracking",
    },
    {
        "id": "HL_028",
        "text": "denm dark blue 450 mtr mil payega kya iss hafte?",
        "label": {"item": "denim", "quantity": 450, "unit": "m", "color": "dark blue", "intent": "availability_check"},
        "template_family": "human_tv_28",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "typo_denm",
    },
    {
        "id": "HL_029",
        "text": "180 kg rayon pink bhejwa dijiye regular rate pe",
        "label": {"item": "rayon", "quantity": 180, "unit": "kg", "color": "pink", "intent": "order"},
        "template_family": "human_tv_29",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "regular_rate_order",
    },
    {
        "id": "HL_030",
        "text": "cotton white 200m chahiye tha par pehle availability batao",
        "label": {"item": "cotton", "quantity": 200, "unit": "m", "color": "white", "intent": "availability_check"},
        "template_family": "human_tv_30",
        "source": "human_labeled",
        "split_hint": "train_val",
        "noise_type": "multi_intent_avail",
    },
    # --- 20 Unseen Hand-Labelled Test Examples (Completely Disjoint Templates) ---
    {
        "id": "TEST_001",
        "text": "bhaiji 350 mitar polly coton navy blue kal dispatch karwa do",
        "label": {"item": "poly cotton", "quantity": 350, "unit": "m", "color": "navy blue", "intent": "order"},
        "template_family": "human_test_01",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "typos_phonetic_unit",
    },
    {
        "id": "TEST_002",
        "text": "ek baat puchni thi, rayon black 600 mtr lena ho to kya bhav padega?",
        "label": {"item": "rayon", "quantity": 600, "unit": "m", "color": "black", "intent": "price_check"},
        "template_family": "human_test_02",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "conversational_hindi",
    },
    {
        "id": "TEST_003",
        "text": "check karke batana 25 thaan linen off white godown me hai ya khatam?",
        "label": {"item": "linen", "quantity": 25, "unit": "rolls", "color": "off white", "intent": "availability_check"},
        "template_family": "human_test_03",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "hindi_unit_thaan_avail",
    },
    {
        "id": "TEST_004",
        "text": "urgent h sir: 95 kgs denm indigo blue aaj sham bhejo",
        "label": {"item": "denim", "quantity": 95, "unit": "kg", "color": "indigo blue", "intent": "order"},
        "template_family": "human_test_04",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "abbreviations_typos",
    },
    {
        "id": "TEST_005",
        "text": "georgett marun 120 pice ka rate kya lagaoge bhai?",
        "label": {"item": "georgette", "quantity": 120, "unit": "pieces", "color": "maroon", "intent": "price_check"},
        "template_family": "human_test_05",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "multiple_typos",
    },
    {
        "id": "TEST_006",
        "text": "cambric grey mil skta h kya 400 metres?",
        "label": {"item": "cambric", "quantity": 400, "unit": "m", "color": "grey", "intent": "availability_check"},
        "template_family": "human_test_06",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "short_sms_hinglish",
    },
    {
        "id": "TEST_007",
        "text": "namaste sir, shop ka naya visiting card aur catalogue bhejna",
        "label": {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"},
        "template_family": "human_test_07",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "catalogue_other",
    },
    {
        "id": "TEST_008",
        "text": "18 rolls cotton twill olive green pack karwaiye bill ke sath",
        "label": {"item": "cotton twill", "quantity": 18, "unit": "rolls", "color": "olive green", "intent": "order"},
        "template_family": "human_test_08",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "polite_hindi",
    },
    {
        "id": "TEST_009",
        "text": "viscose mustard chahye 220m, abhi kya rate chal rha h?",
        "label": {"item": "viscose", "quantity": 220, "unit": "m", "color": "mustard", "intent": "price_check"},
        "template_family": "human_test_09",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "multi_intent_price_priority",
    },
    {
        "id": "TEST_010",
        "text": "khadi natural cream 15 kilo ready hai kya dispatch k liye?",
        "label": {"item": "khadi", "quantity": 15, "unit": "kg", "color": "cream", "intent": "availability_check"},
        "template_family": "human_test_10",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "hindi_unit_kilo",
    },
    {
        "id": "TEST_011",
        "text": "bhai poplin wite 800m likh lo mera order",
        "label": {"item": "poplin", "quantity": 800, "unit": "m", "color": "white", "intent": "order"},
        "template_family": "human_test_11",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "typo_wite_short",
    },
    {
        "id": "TEST_012",
        "text": "muslin pink ka kya rate h per meter? qty abhi final nhi h",
        "label": {"item": "muslin", "quantity": None, "unit": "m", "color": "pink", "intent": "price_check"},
        "template_family": "human_test_12",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "unit_without_quantity",
    },
    {
        "id": "TEST_013",
        "text": "lycra 65 pcs sky blue avbl h toh batao",
        "label": {"item": "lycra", "quantity": 65, "unit": "pieces", "color": "sky blue", "intent": "availability_check"},
        "template_family": "human_test_13",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "short_abbreviations",
    },
    {
        "id": "TEST_014",
        "text": "kal jo 2 roll satin bheja tha usme shade thoda alag nikla hai",
        "label": {"item": "satin", "quantity": 2, "unit": "rolls", "color": None, "intent": "other"},
        "template_family": "human_test_14",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "complaint_other_with_entities",
    },
    {
        "id": "TEST_015",
        "text": "terry cotton 500 meter chahiye, color koi bhi chalega",
        "label": {"item": "terry cotton", "quantity": 500, "unit": "m", "color": None, "intent": "order"},
        "template_family": "human_test_15",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "explicit_null_color",
    },
    {
        "id": "TEST_016",
        "text": "chiffon red aur velvet black dono me se chiffon red 30m ka price batana",
        "label": {"item": "chiffon", "quantity": 30, "unit": "m", "color": "red", "intent": "price_check"},
        "template_family": "human_test_16",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "distractor_clause",
    },
    {
        "id": "TEST_017",
        "text": "canvas brown 45.5 kg stock me milega?",
        "label": {"item": "canvas", "quantity": 45.5, "unit": "kg", "color": "brown", "intent": "availability_check"},
        "template_family": "human_test_17",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "decimal_kg",
    },
    {
        "id": "TEST_018",
        "text": "organza yellow 140 mtrs urgent book kr do kal subah pickup krwaunga",
        "label": {"item": "organza", "quantity": 140, "unit": "m", "color": "yellow", "intent": "order"},
        "template_family": "human_test_18",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "short_hinglish_pickup",
    },
    {
        "id": "TEST_019",
        "text": "coton beige stock check krna aur latest rate bhi whatsapp krna",
        "label": {"item": "cotton", "quantity": None, "unit": None, "color": "beige", "intent": "price_check"},
        "template_family": "human_test_19",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "multi_intent_avail_plus_price",
    },
    {
        "id": "TEST_020",
        "text": "bhai a/c details bhej do balance clear karna h aaj",
        "label": {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"},
        "template_family": "human_test_20",
        "source": "human_labeled",
        "split_hint": "test",
        "noise_type": "payment_other",
    },
]


# ---------------------------------------------------------------------------
# Controlled Vocabulary & Synthetic Template Families (15 families x 10 = 150)
# Completely distinct from the 20 unseen test template families above.
# ---------------------------------------------------------------------------
ITEMS: List[Tuple[str, List[str]]] = [
    ("poly cotton", ["poly cotton", "polly coton", "polycotton", "poly cotn"]),
    ("cotton", ["cotton", "coton", "cotten", "katon"]),
    ("rayon", ["rayon", "rayn", "reyon"]),
    ("denim", ["denim", "denm", "denim kapda"]),
    ("linen", ["linen", "linnen", "linan"]),
    ("cambric", ["cambric", "cambrics", "kambric"]),
    ("georgette", ["georgette", "georgett", "jorjet"]),
    ("viscose", ["viscose", "viscos", "viskos"]),
    ("poplin", ["poplin", "popline", "poplen"]),
    ("khadi", ["khadi", "khaadi"]),
    ("muslin", ["muslin", "maslin"]),
    ("satin", ["satin", "saten"]),
    ("twill", ["twill", "twil"]),
    ("lycra", ["lycra", "likra"]),
    ("canvas", ["canvas", "kanvas"]),
    ("chiffon", ["chiffon", "shiffon"]),
    ("velvet", ["velvet", "velvt"]),
    ("organza", ["organza", "orgenza"]),
]

COLORS: List[Tuple[str, List[str]]] = [
    ("blue", ["blue", "blu"]),
    ("navy blue", ["navy blue", "navy", "dark navy"]),
    ("sky blue", ["sky blue", "firozi", "light blue"]),
    ("black", ["black", "blak", "kala"]),
    ("white", ["white", "wite", "safed"]),
    ("off white", ["off white", "off-white", "cream white"]),
    ("red", ["red", "lal"]),
    ("maroon", ["maroon", "marun"]),
    ("green", ["green", "hara"]),
    ("olive green", ["olive green", "olive", "mehendi green"]),
    ("yellow", ["yellow", "peela"]),
    ("mustard", ["mustard", "musturd"]),
    ("pink", ["pink", "gulabi"]),
    ("grey", ["grey", "gray"]),
    ("beige", ["beige", "beig"]),
]

UNIT_CHOICES: List[Tuple[str, List[str], List[int | float]]] = [
    ("m", ["m", "mtr", "mtrs", "meter", "metres", "mitar"], [50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1200]),
    ("kg", ["kg", "kgs", "kilo", "kilogram"], [10, 15, 20, 25, 35, 50, 60, 75, 100, 150]),
    ("pieces", ["pcs", "pc", "piece", "pieces", "pis"], [20, 30, 50, 60, 80, 100, 120, 150, 200, 300]),
    ("rolls", ["roll", "rolls", "thaan", "than"], [2, 5, 8, 10, 12, 15, 20, 25, 30, 40]),
]


def _pick_item(rng: random.Random, noisy: bool = False) -> Tuple[str, str]:
    canonical, surface_forms = rng.choice(ITEMS)
    surface = rng.choice(surface_forms[1:] if noisy and len(surface_forms) > 1 else [surface_forms[0]])
    return canonical, surface


def _pick_color(rng: random.Random, noisy: bool = False) -> Tuple[str, str]:
    canonical, surface_forms = rng.choice(COLORS)
    surface = rng.choice(surface_forms[1:] if noisy and len(surface_forms) > 1 else [surface_forms[0]])
    return canonical, surface


def _pick_qty_unit(rng: random.Random, noisy: bool = False) -> Tuple[int | float, str, str]:
    canonical_unit, surface_forms, qty_pool = rng.choice(UNIT_CHOICES)
    qty = rng.choice(qty_pool)
    if noisy and len(surface_forms) > 1:
        surface_unit = rng.choice(surface_forms)
    else:
        surface_unit = rng.choice(surface_forms[:3])
    return qty, canonical_unit, surface_unit


def generate_synthetic_examples(seed: int = 42, target_count: int = 150) -> List[Dict[str, Any]]:
    """Generate exactly 150 checked synthetic examples across 15 isolated template families."""
    rng = random.Random(seed)
    existing_texts: Set[str] = {ex["text"].strip().lower() for ex in HUMAN_LABELED_EXAMPLES}
    synthetic: List[Dict[str, Any]] = []

    family_specs = [
        ("syn_order_urgent", "order", 12),
        ("syn_order_polite", "order", 12),
        ("syn_order_short", "order", 10),
        ("syn_order_typo", "order", 10),
        ("syn_order_no_color", "order", 10),
        ("syn_price_basic", "price_check", 12),
        ("syn_price_multi_intent", "price_check", 12),
        ("syn_price_no_qty", "price_check", 10),
        ("syn_price_typo", "price_check", 10),
        ("syn_avail_stock", "availability_check", 12),
        ("syn_avail_urgent", "availability_check", 10),
        ("syn_avail_no_color", "availability_check", 10),
        ("syn_other_sample", "other", 7),
        ("syn_other_billing", "other", 7),
        ("syn_other_logistics", "other", 6),
    ]
    assert sum(spec[2] for spec in family_specs) == target_count

    idx = 1
    for family_name, intent, count in family_specs:
        generated_in_family = 0
        attempts = 0
        while generated_in_family < count:
            attempts += 1
            if attempts > 500:
                raise RuntimeError(f"Could not generate enough unique messages for {family_name}")

            noisy = "typo" in family_name or rng.random() < 0.45
            item_c, item_s = _pick_item(rng, noisy=noisy)
            color_c, color_s = _pick_color(rng, noisy=noisy)
            qty, unit_c, unit_s = _pick_qty_unit(rng, noisy=noisy)
            spacer = "" if (unit_s in ("m", "kg", "mtr") and rng.random() < 0.5) else " "
            qty_str = f"{qty}{spacer}{unit_s}"
            greeting = rng.choice(["bhai", "bhaiya", "sir", "sirji", "boss", ""])
            prefix = f"{greeting} " if greeting else ""

            if family_name == "syn_order_urgent":
                text = f"{prefix}urgent {qty_str} {item_s} {color_s} aaj hi dispatch kar do"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "order"}
                noise_type = "english_hindi_urgent"
            elif family_name == "syn_order_polite":
                text = f"{prefix}kripya {item_s} {color_s} ke {qty_str} bhejwa dijiye kal tak"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "order"}
                noise_type = "polite_hindi_romanized"
            elif family_name == "syn_order_short":
                text = f"{item_s} {color_s} {qty_str} pack krna"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "order"}
                noise_type = "short_informal"
            elif family_name == "syn_order_typo":
                chahiye_var = rng.choice(["chahye", "chaiye", "chye"])
                text = f"{prefix}{qty_str} {item_s} {color_s} {chahiye_var} jaldi bhejo plz"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "order"}
                noise_type = "spelling_mistakes"
            elif family_name == "syn_order_no_color":
                text = f"{prefix}{qty_str} {item_s} ka order confirm kar do, regular shade"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": None, "intent": "order"}
                noise_type = "missing_color"
            elif family_name == "syn_price_basic":
                ask = rng.choice(["rate kya hai?", "kya bhav h?", "price batana pls", "rate kitna padega?"])
                text = f"{prefix}{item_s} {color_s} {qty_str} ka {ask}"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "price_check"}
                noise_type = "hinglish_price"
            elif family_name == "syn_price_multi_intent":
                need_word = rng.choice(["chahiye", "lena hai", "mangwana hai"])
                ask = rng.choice(["rate kya chal raha hai?", "best rate batao", "quote share karna"])
                text = f"{prefix}{qty_str} {item_s} {color_s} {need_word}, {ask}"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "price_check"}
                noise_type = "multi_intent_price"
            elif family_name == "syn_price_no_qty":
                ask = rng.choice(["rate kya chal rha?", "price list bhejna", "kya rate doge?"])
                text = f"{prefix}{item_s} {color_s} me {ask}"
                label = {"item": item_c, "quantity": None, "unit": None, "color": color_c, "intent": "price_check"}
                noise_type = "missing_qty_unit"
            elif family_name == "syn_price_typo":
                text = f"{prefix}{item_s} {color_s} {qty_str} ka bhao kya h abhi?"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "price_check"}
                noise_type = "typo_bhao"
            elif family_name == "syn_avail_stock":
                ask = rng.choice(["stock me hai kya?", "available hai kya?", "avbl h kya?"])
                text = f"{prefix}{item_s} {color_s} {qty_str} {ask}"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "availability_check"}
                noise_type = "hinglish_availability"
            elif family_name == "syn_avail_urgent":
                text = f"{prefix}aaj dispatch ke liye {qty_str} {item_s} {color_s} ready milega kya?"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": color_c, "intent": "availability_check"}
                noise_type = "urgent_availability"
            elif family_name == "syn_avail_no_color":
                ask = rng.choice(["stock ready hai?", "kitna stock h abhi?", "godown me mil jayega kya?"])
                text = f"{prefix}{qty_str} {item_s} {ask}"
                label = {"item": item_c, "quantity": qty, "unit": unit_c, "color": None, "intent": "availability_check"}
                noise_type = "missing_color_avail"
            elif family_name == "syn_other_sample":
                phrase = rng.choice([
                    f"{prefix}{item_s} {color_s} ka sample folder bhej dijiye dekhne ke liye",
                    f"{prefix}naye {item_s} shades ke photo whatsapp karna please",
                    f"{prefix}{item_s} quality check karne k liye chhota swatch chahiye",
                ])
                text = phrase
                c_val = color_c if color_s in phrase else None
                label = {"item": item_c, "quantity": None, "unit": None, "color": c_val, "intent": "other"}
                noise_type = "sample_other"
            elif family_name == "syn_other_billing":
                text = rng.choice([
                    f"{prefix}last month ka ledger statement bhej dena accounts k liye",
                    f"{prefix}bill no {rng.randint(101, 999)} ka e-way bill abhi tak nhi mila",
                    f"{prefix}RTGS payment kar diya h verify karke ok bolna",
                    f"{prefix}GST number update kar lena hamare naye bill me",
                ])
                label = {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"}
                noise_type = "billing_other"
            else:  # syn_other_logistics
                text = rng.choice([
                    f"{prefix}aaj ki transport bilty photo bhejna please",
                    f"{prefix}kal dukan kitne baje khulegi? milne aana tha",
                    f"{prefix}parcel abhi tak hub pe hi dikha raha h check karo",
                    f"{prefix}dhanyawad maal sahi salamat pahunch gaya",
                ])
                label = {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"}
                noise_type = "logistics_other"

            text = " ".join(text.split())
            if text.lower() in existing_texts:
                continue

            normalized_label = normalize_label(label)
            is_valid, errs = validate_record_schema(normalized_label)
            if not is_valid:
                raise ValueError(f"Generated invalid label for {text!r}: {errs}")

            existing_texts.add(text.lower())
            synthetic.append(
                {
                    "id": f"SYN_{idx:03d}",
                    "text": text,
                    "label": normalized_label,
                    "template_family": family_name,
                    "source": "synthetic_checked",
                    "split_hint": "train_val",
                    "noise_type": noise_type,
                }
            )
            idx += 1
            generated_in_family += 1

    return synthetic


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    """Write a list of dicts to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Validate & normalize all 50 hand-labelled examples
    human_records: List[Dict[str, Any]] = []
    for rec in HUMAN_LABELED_EXAMPLES:
        norm_label = normalize_label(rec["label"])
        ok, errs = validate_record_schema(norm_label)
        if not ok:
            raise ValueError(f"Human label {rec['id']} failed schema validation: {errs}")
        human_records.append({**rec, "label": norm_label})

    synthetic_records = generate_synthetic_examples(seed=42, target_count=150)

    assert len(human_records) == 50, f"Expected 50 human records, got {len(human_records)}"
    assert len(synthetic_records) == 150, f"Expected 150 synthetic records, got {len(synthetic_records)}"
    assert len(human_records) + len(synthetic_records) == 200

    human_path = DATA_DIR / "human_labeled.jsonl"
    synth_path = DATA_DIR / "synthetic_messages.jsonl"
    write_jsonl(human_path, human_records)
    write_jsonl(synth_path, synthetic_records)

    print(f"Saved {len(human_records)} hand-labelled records -> {human_path}")
    print(f"Saved {len(synthetic_records)} checked synthetic records -> {synth_path}")
    print(f"Total dataset size: {len(human_records) + len(synthetic_records)} messages")


if __name__ == "__main__":
    main()
