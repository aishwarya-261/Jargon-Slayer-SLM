# Jargon Slayer SLM — Hinglish Textile WhatsApp Text to Structured JSON

**Simpo.AI Assignment (Option 1: Small Language Model)**  
Converting noisy B2B textile WhatsApp messages written in Hinglish into strict, schema-validated 5-field JSON records using LoRA fine-tuning of `Qwen/Qwen2.5-1.5B-Instruct`.

---

## Quick Start (Google Colab T4 GPU)

1. Push/upload this repository to GitHub (or Google Drive).
2. Open [`notebooks/jargon_slayer_training.ipynb`](notebooks/jargon_slayer_training.ipynb) in Google Colab.
3. Select **Runtime -> Change runtime type -> T4 GPU**.
4. Clone your repo in Colab (or mount Drive) and run all cells top-to-bottom:
   - Verifies GPU hardware, package versions, and `Qwen/Qwen2.5-1.5B-Instruct` license (`Apache-2.0`).
   - Validates the 200-message dataset and zero template-family leakage.
   - Evaluates the unadapted base model on all 20 unseen test messages -> `results/base_predictions.json`.
   - Runs 4-bit QLoRA supervised fine-tuning on the 180 non-test examples -> saves `adapter/` and `results/training_summary.json`.
   - Reloads the saved LoRA adapter, evaluates on the same 20 test messages -> saves `results/finetuned_predictions.json`, `results/metrics.json`, `results/comparison.png`.
   - Generates the 2-page PDF (`report/evaluation_report.pdf`), updates the Measured Results section below, and launches the interactive 3-minute demo cell.

### Downloading the Base Model & Loading the LoRA Adapter

Large base model weights are **never** committed to GitHub. `transformers` automatically downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face Hub on first run, and `peft` loads the lightweight LoRA adapter from `adapter/`:

```python
from pathlib import Path
from src.inference import load_model_and_tokenizer, predict_structured_json

model, tokenizer, mode = load_model_and_tokenizer(
    base_model_id="Qwen/Qwen2.5-1.5B-Instruct",
    adapter_dir=Path("adapter"),
    use_4bit=True,
)
result = predict_structured_json(
    model,
    tokenizer,
    "bhai 500m poly cotton blue chahiye kal tak, rate kya hai?",
)
print(result)
```

---

## Project Structure

```text
jargon-slayer-slm/
├── README.md                              # Setup guide & Research & Experimentation Log
├── requirements.txt                       # Python dependencies (Colab T4 compatible)
├── .gitignore                             # Excludes caches and large base weights
├── notebooks/
│   └── jargon_slayer_training.ipynb       # Reproducible Colab T4 training, eval & demo notebook
├── data/
│   ├── synthetic_messages.jsonl           # 150 checked synthetic messages (15 template families)
│   ├── human_labeled.jsonl                # 50 hand-labelled messages (30 train/val + 20 test)
│   ├── train.jsonl                        # 140 training examples
│   ├── validation.jsonl                   # 40 validation examples
│   ├── test.jsonl                         # 20 unseen hand-labelled test examples
│   └── dataset_summary.json               # Verified counts, distributions & zero-leakage report
├── src/
│   ├── schema.py                          # 5-field schema, unit normalization, prompt & decoding config
│   ├── data_generation.py                 # Generates 50 hand-labelled + 150 synthetic messages
│   ├── data_processing.py                 # Cleans, normalizes, group-splits & verifies zero leakage
│   ├── train.py                           # QLoRA / LoRA SFT pipeline with assistant-only masking
│   ├── inference.py                       # Resilient CLI/Python inference + strict JSON validation
│   ├── evaluate.py                        # Exact match & field-wise scoring + comparison chart
│   ├── generate_report.py                 # Builds 2-page report/evaluation_report.pdf from metrics
│   └── sync_readme.py                     # Syncs measured results below after Colab execution
├── results/                               # Generated after running base & LoRA evaluation
├── adapter/                               # Saved LoRA adapter weights & training_config.json
├── report/                                # Generated 2-page evaluation_report.pdf
└── demo/
    ├── demo_examples.json                 # 12 unseen Hinglish demonstration inputs
    └── three_minute_demo_script.md        # 3-minute Loom walkthrough script
```

---

## Research & Experimentation Log

> **Important Transparency Note:** Below, **Completed Experiments** reflect steps executed and verified in this workspace (`data/dataset_summary.json` and unit tests). **Pending / Planned Colab T4 Execution** lists the GPU training and evaluation cells in `notebooks/jargon_slayer_training.ipynb` that have not yet been executed on a T4 GPU runtime. No scores or training outcomes are fabricated.

### 1. Research Question
Can a compact 1.5B-parameter open-source instruction model (`Qwen/Qwen2.5-1.5B-Instruct`), fine-tuned parameter-efficiently with LoRA on 180 domain examples, reliably convert noisy Hinglish textile WhatsApp messages into strict, schema-valid 5-field JSON records?

### 2. Problem Statement
B2B textile distributors receive daily customer orders, rate enquiries, and stock checks over WhatsApp. Messages mix English and Romanized Hindi (Hinglish), informal abbreviations (`mtr`, `pcs`, `avbl`, `pls`, `qty`), spelling mistakes (`polly coton`, `georgett`, `mitar`, `marun`, `wite`), missing fields, and multiple intents in a single message (e.g., `"500m chahiye, rate kya hai?"`). Rule-based regex parsers break on noisy spelling and ambiguous phrasing, while large cloud LLMs add recurring API cost and latency.

### 3. Why `Qwen/Qwen2.5-1.5B-Instruct` Was Selected
- **Model ID:** `Qwen/Qwen2.5-1.5B-Instruct`
- **License:** `Apache-2.0` (permissive open-source commercial/research license)
- **Rationale:** At 1.5B parameters, it fits comfortably inside a free Google Colab T4 GPU (15 GB VRAM) even in 16-bit (~3 GB weights) and easily in 4-bit NF4 QLoRA (~1.2 GB weights), leaving ample headroom for activations and batches. Compared to older 1B–2B checkpoints, Qwen2.5-Instruct offers strong structured JSON formatting priors and multilingual token coverage useful for Romanized Hindi + English.

### 4. Why LoRA Was Selected
Full fine-tuning of a 1.5B causal LM on 140 training examples risks catastrophic forgetting and exceeds free T4 memory comfortably with AdamW states. **LoRA** (Low-Rank Adaptation, `r=16`, `alpha=32`, `dropout=0.05` across attention and MLP projections `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) updates ~1.2% of parameters, preserves the base model's general instruction-following ability, trains in a few minutes on a T4 GPU, and produces a portable ~35–75 MB adapter in `adapter/`.

### 5. Dataset Creation Approach (200 Messages)
- **Total Size:** Exactly **200** unique Hinglish WhatsApp messages ([`data/human_labeled.jsonl`](data/human_labeled.jsonl) + [`data/synthetic_messages.jsonl`](data/synthetic_messages.jsonl)).
- **Human-Labelled (50):** Hand-crafted realistic distributor messages covering typos, phonetic Hindi (`mitar`, `thaan`, `kilo`, `safed`, `gulabi`, `bhav`), abbreviations, decimal quantities (`12.5`, `45.5`), distractor clauses, missing fields, and billing/swatch/complaint `other` messages.
  - **20** reserved exclusively for the unseen test set (`TEST_001`–`TEST_020`), each from a unique template family never used anywhere in training or validation.
  - **30** allocated to the non-test pool (`HL_001`–`HL_030`).
- **Checked Synthetic (150):** Deterministically generated (`seed=42`) across **15 isolated synthetic template families** (`SYN_001`–`SYN_150`) and validated against the strict 5-field schema.

### 6. Data Cleaning, Normalization & Primary-Intent Rule
Implemented in [`src/schema.py`](src/schema.py) and [`src/data_processing.py`](src/data_processing.py):
- **Exact 5-Field Schema:** `item` (`str|null`), `quantity` (`number|null`), `unit` (`"m"|"kg"|"pieces"|"rolls"|null`), `color` (`str|null`), `intent` (`"order"|"price_check"|"availability_check"|"other"`).
- **Unit Normalization:** `m/mtr/mtrs/meter/metres/mitar -> "m"`; `kg/kgs/kilo/kilogram -> "kg"`; `pc/pcs/piece/pieces/pis/pice -> "pieces"`; `roll/rolls/rol/thaan/than -> "rolls"`.
- **Noisy Spelling Normalization:** Misspelled fabrics (`polly coton`, `denm`, `georgett`) and colors (`blu`, `wite`, `marun`) are mapped to clean canonical lowercase labels; missing fields are strictly `null` (never invented).
- **Documented Primary-Intent Precedence Rule:** When multiple intents co-occur (e.g., `"500m poly cotton blue chahiye kal tak, rate kya hai?"`):
  `price_check > availability_check > order > other`.

### 7. Data Split Methodology & Verified Summary (Completed)
To prevent template memorization from inflating validation or test metrics, messages were grouped by `template_family` before splitting:

| Split | Total | Human-Labelled | Checked Synthetic | Unique Template Families | Intents (`order` / `price` / `avail` / `other`) |
|---|---|---|---|---|---|
| `train.jsonl` | **140** | 26 | 114 | 37 | 53 / 39 / 30 / 18 |
| `validation.jsonl` | **40** | 4 | 36 | 8 | 11 / 13 / 10 / 6 |
| `test.jsonl` | **20** | 20 | 0 | 20 | 6 / 6 / 5 / 3 |
| **Total** | **200** | **50** | **150** | **65** | **70 / 58 / 45 / 27** |

- **Leakage Verification (`data/dataset_summary.json`):** `leakage_check_passed: true` (0 text overlaps, 0 template-family overlaps, 0 ID overlaps across all split pairs).

### 8. Planned Training & Evaluation Configuration
- **Prompt & Decoding Parity:** Both base and fine-tuned models receive the exact same system/user prompt (`src/schema.py`) and deterministic greedy decoding (`do_sample=False`, `max_new_tokens=160`).
- **SFT Loss Masking:** Prompt tokens (`system` + `user`) are masked with `-100` in `src/train.py` so gradients optimize only the JSON assistant completion.
- **Hyperparameters:** 4-bit NF4 QLoRA (automatic fp16/bf16 fallback), `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `epochs=6`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=4` (effective batch size 16), `learning_rate=2e-4`, cosine LR schedule, `max_seq_length=384`, `paged_adamw_8bit`.
- **Strict Scoring (`src/evaluate.py`):** Invalid raw JSON (including markdown code fences) or any missing/extra key scores `0` for Exact Match and all 5 fields.

### 9. Experiment Status & Measured Results

<!-- MEASURED_RESULTS_START -->
### Status: Executed (Actual Measured Results)

#### Actual Hardware & Software Recorded
- **GPU:** `Tesla T4` (14.56 GB VRAM)
- **Python / PyTorch:** `3.13.16` / `2.14.1+cu130`
- **Packages:** `transformers==4.57.6`, `peft==0.22.0`, `trl==0.15.2`, `bitsandbytes==0.50.2`, `datasets==5.0.1`
- **Quantization & Trainer:** `4bit_nf4` via `trl.SFTTrainer`
- **Trainable Parameters:** `18,464,768` / `1,562,179,072` (`1.182%`)
- **Training Runtime:** `286.67s` (6 epochs, effective batch size 16)

#### Training & Validation Loss Observations
- **Training Loss Trajectory:** step 5: loss=0.2593, step 10: loss=0.0819, step 15: loss=0.0388, step 20: loss=0.0224, step 25: loss=0.0115, step 30: loss=0.0091, step 35: loss=0.0041, step 40: loss=0.0022, step 45: loss=0.0026, step 50: loss=0.0014
- **Validation Eval Loss Trajectory:** epoch 1.0: eval_loss=0.0727, epoch 2.0: eval_loss=0.0350, epoch 3.0: eval_loss=0.0278, epoch 4.0: eval_loss=0.0217, epoch 5.0: eval_loss=0.0203, epoch 6.0: eval_loss=0.0203, epoch 6.0: eval_loss=0.0203

#### Unseen Test Evaluation Comparison (`n = 20`)

| Metric | Base Model | Fine-tuned Model | Delta |
|---|---|---|---|
| Exact Match Accuracy | 0.00% (0/20) | 80.00% (16/20) | +80.00% |
| Valid Raw JSON Rate | 0.00% | 100.00% | +100.00% |
| Fence-Stripped Exact Match (Diag.) | 40.00% | 80.00% | +40.00% |
| Item Accuracy | 0.00% | 100.00% | +100.00% |
| Quantity Accuracy | 0.00% | 100.00% | +100.00% |
| Unit Accuracy | 0.00% | 100.00% | +100.00% |
| Color Accuracy | 0.00% | 100.00% | +100.00% |
| Intent Accuracy | 0.00% | 80.00% | +80.00% |

![Base vs Fine-tuned Comparison](results/comparison.png)

#### Documented Failure Case Analysis
- **Test ID `TEST_006`:** `"cambric grey mil skta h kya 400 metres?"`
  - **Expected JSON:** `{"item": "cambric", "quantity": 400, "unit": "m", "color": "grey", "intent": "availability_check"}`
  - **Base Model Output:** `{"item": "cambric", "quantity": 400, "unit": "m", "color": "grey", "intent": "order"}`
  - **Fine-tuned Model Output:** `{"item": "cambric", "quantity": 400, "unit": "m", "color": "grey", "intent": "price_check"}`
  - **Explanation:** Mismatched field(s) -> intent: predicted 'price_check' vs expected 'availability_check'.
  - **Possible Improvement:** Augment multi-intent and complaint/other examples to sharpen primary-intent boundaries.
- **Test ID `TEST_008`:** `"18 rolls cotton twill olive green pack karwaiye bill ke sath"`
  - **Expected JSON:** `{"item": "cotton twill", "quantity": 18, "unit": "rolls", "color": "olive green", "intent": "order"}`
  - **Base Model Output:** `{"item": "cotton twill", "quantity": 18, "unit": "rolls", "color": "olive green", "intent": "order"}`
  - **Fine-tuned Model Output:** `{"item": "cotton twill", "quantity": 18, "unit": "rolls", "color": "olive green", "intent": "availability_check"}`
  - **Explanation:** Mismatched field(s) -> intent: predicted 'availability_check' vs expected 'order'.
  - **Possible Improvement:** Augment multi-intent and complaint/other examples to sharpen primary-intent boundaries.
<!-- MEASURED_RESULTS_END -->

### 10. Known Limitations & Planned Future Improvements
- **Single-Record Schema:** Current 5-field JSON handles one primary item per message; multi-line wholesale orders with 2+ distinct items require an array-of-items schema.
- **Small Dataset Size (200 messages):** Rare fabric blends, regional transliterations, or complex distractor clauses may still misclassify without broader real-world collection.
- **Planned Next Steps:** (1) Expand to 500+ anonymized real WhatsApp threads; (2) Add constrained grammar/JSON-schema decoding at inference time; (3) Benchmark `r=8` vs `r=16` and compare against `Qwen2.5-3B-Instruct` on T4.
