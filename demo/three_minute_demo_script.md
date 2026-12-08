# Three-Minute Loom Demo Script — Jargon Slayer SLM

**Target duration:** ~2:45 – 3:00 minutes  
**Setup before recording:** Open `notebooks/jargon_slayer_training.ipynb` in Google Colab (T4 GPU connected, all training & evaluation cells already executed), plus keep `results/metrics.json`, `results/comparison.png`, and `report/evaluation_report.pdf` open in adjacent tabs.

---

## 0:00 – 0:30 | 1. Introduce the Research Problem
- **Say:**
  "Hi, this is my submission for Jargon Slayer SLM. Indian textile distributors receive hundreds of WhatsApp messages daily written in noisy Hinglish—mixing Hindi in English letters, spelling mistakes like *polly coton* or *mitar*, abbreviations like *avbl* or *pcs*, and multiple intents in one line.
  Our research question is: can a small 1.5B parameter open-source model (`Qwen2.5-1.5B-Instruct`), fine-tuned with QLoRA on a free Colab T4 GPU, reliably convert these noisy messages into a strict 5-field JSON schema (`item`, `quantity`, `unit`, `color`, `intent`)?"

## 0:30 – 1:15 | 2–3. Live Unseen Hinglish Input -> Fine-Tuned Model
- **Action:** Run the interactive Colab demo widget/cell with the unseen message:
  `"bhai 500m poly cotton blue chahiye kal tak, rate kya hai?"`
  (or type a brand-new unseen message live using `input()`).
- **Say:**
  "Let's pass an unseen Hinglish message into the **LoRA fine-tuned model**. Notice two tricky things here: `500m` has no space, and the message says both *chahiye* (needed) and *rate kya hai?* (asking price). Under our documented primary-intent rule, `price_check` takes precedence.
  Here is the fine-tuned model's raw output and Python schema validation—valid JSON only, exact 5 keys, normalized unit `'m'`, and `'intent': 'price_check'`."

## 1:15 – 1:55 | 4–5. Same Input on Base Model & Side-by-Side Comparison
- **Action:** Show the **Base Model (`Qwen2.5-1.5B-Instruct` without adapter)** output printed by the same demo cell on the exact same input and identical greedy decoding settings (`do_sample=False`).
- **Say:**
  "Now let's look at the unadapted **base model** on the exact same prompt and decoding config. Notice the differences: [point to actual observed base model behavior—e.g. markdown fences, extra prose, unit formatting, missing null handling, or misclassified intent as `'order'` instead of `'price_check'`]. Fine-tuning aligned both schema strictness and domain intent precedence."

## 1:55 – 2:35 | 6. Open Test Evaluation Results (`metrics.json` & `comparison.png`)
- **Action:** Switch to `results/metrics.json` and `results/comparison.png` (and briefly show `report/evaluation_report.pdf`).
- **Say:**
  "To measure this rigorously without data leakage, we built 200 messages: 150 checked synthetic and 50 hand-labelled, keeping 20 hand-labelled messages from completely unseen template families in `test.jsonl`.
  Across all 20 unseen test cases, Exact Match improved from **[read actual base Exact Match %]** on the base model to **[read actual fine-tuned Exact Match %]** on the LoRA model, with field-wise accuracy gains across item, quantity, unit, color, and intent."

## 2:35 – 3:00 | 7. Explain Improvement, Failure Case & Limitations
- **Action:** Highlight the failure case documented in `results/metrics.json` / Page 2 of `evaluation_report.pdf`.
- **Say:**
  "Even after fine-tuning, we observed an interesting failure/edge case [describe the actual failure case from `metrics.json`]. Because our training pool had 180 examples, rare distractor clauses or unseen abbreviations remain a limitation. Scaling hand-labelled edge cases and adding constrained JSON grammar decoding are clear next steps. Thanks for watching!"
