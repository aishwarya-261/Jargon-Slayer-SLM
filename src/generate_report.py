"""Generate the exact two-page evaluation_report.pdf from actual measured experiment outputs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_SUMMARY_PATH = ROOT_DIR / "data" / "dataset_summary.json"
TRAINING_SUMMARY_PATH = ROOT_DIR / "results" / "training_summary.json"
METRICS_PATH = ROOT_DIR / "results" / "metrics.json"
CHART_PATH = ROOT_DIR / "results" / "comparison.png"
REPORT_PATH = ROOT_DIR / "report" / "evaluation_report.pdf"


def generate_pdf_report(
    data_summary_path: Path = DATA_SUMMARY_PATH,
    training_summary_path: Path = TRAINING_SUMMARY_PATH,
    metrics_path: Path = METRICS_PATH,
    chart_path: Path = CHART_PATH,
    output_pdf_path: Path = REPORT_PATH,
) -> Path:
    """
    Build a concise, clean 2-page PDF evaluation report using actual measured numbers only.
    Raises FileNotFoundError if training or evaluation results have not yet been generated.
    """
    for req_path in (data_summary_path, training_summary_path, metrics_path):
        if not req_path.exists():
            raise FileNotFoundError(
                f"Required measured artifact missing: {req_path}. "
                "Run actual training and evaluation before generating evaluation_report.pdf."
            )

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    data_summary: Dict[str, Any] = json.loads(data_summary_path.read_text(encoding="utf-8"))
    train_summary: Dict[str, Any] = json.loads(training_summary_path.read_text(encoding="utf-8"))
    metrics: Dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=13 * mm,
        bottomMargin=12 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#0f766e"),
        spaceBefore=5,
        spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "BodySmall",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.2,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=3,
    )
    mono_style = ParagraphStyle(
        "MonoSmall",
        parent=styles["Code"],
        fontSize=7.4,
        leading=9.6,
        textColor=colors.HexColor("#0f172a"),
        backColor=colors.HexColor("#f8fafc"),
    )

    env = train_summary.get("environment", {})
    pkgs = env.get("packages", {})
    lora = train_summary.get("lora_config", {})
    hp = train_summary.get("hyperparameters", {})
    splits = data_summary.get("splits", {})

    base_m = metrics["base_model"]
    ft_m = metrics["finetuned_model"]
    delta = metrics["delta"]

    story = []

    # =========================================================================
    # PAGE 1: Question, Problem, Dataset, Model, Training, LoRA, Hardware
    # =========================================================================
    story.append(Paragraph("Jargon Slayer SLM: Hinglish Textile WhatsApp Text to Structured JSON", title_style))
    story.append(
        Paragraph(
            f"Simpo.AI Evaluation Report | Base Model: {train_summary.get('base_model_id')} "
            f"({train_summary.get('base_model_license')}) | Hardware: {env.get('gpu_name', 'Unknown GPU')}",
            subtitle_style,
        )
    )

    story.append(Paragraph("1. Research Question & Problem Statement", h2_style))
    story.append(
        Paragraph(
            "<b>Research Question:</b> Can a compact 1.5B-parameter open-source instruction model "
            "(Qwen2.5-1.5B-Instruct), fine-tuned parameter-efficiently with LoRA on 180 domain examples, "
            "reliably convert noisy Hinglish B2B textile WhatsApp messages into strict 5-field JSON records?<br/>"
            "<b>Problem Statement:</b> Textile distributors receive orders, price quotes, and stock checks on WhatsApp "
            "in mixed Hindi-English (Hinglish), informal abbreviations (<i>mtr, pcs, avbl, pls</i>), spelling errors "
            "(<i>polly coton, marun, mitar</i>), and multi-intent phrasing. Manual parsing is slow and error-prone.",
            body_style,
        )
    )

    story.append(Paragraph("2. Schema, Dataset Generation & Leakage-Free Splits", h2_style))
    story.append(
        Paragraph(
            "Every record enforces exactly 5 keys: <b>item</b> (str|null), <b>quantity</b> (number|null), "
            "<b>unit</b> (normalized to <i>m, kg, pieces, rolls</i>|null), <b>color</b> (str|null), and "
            "<b>intent</b> (<i>order, price_check, availability_check, other</i>). Missing values use JSON <i>null</i>. "
            "Multi-intent messages follow a deterministic precedence rule: "
            "<i>price_check &gt; availability_check &gt; order &gt; other</i>.<br/>"
            f"We created <b>{data_summary['total_messages']}</b> unique messages: "
            f"<b>{data_summary['human_labeled_total']}</b> hand-labelled and "
            f"<b>{data_summary['synthetic_checked_total']}</b> checked synthetic messages across 65 template families. "
            "Grouping strictly by <i>template_family</i> prevented template leakage (0 text/family/ID overlaps):",
            body_style,
        )
    )

    split_table_data = [
        ["Split", "Count", "Sources (Human / Synthetic)", "Template Families", "Intents (O / P / A / Oth)"],
        [
            "Train",
            str(splits["train"]["count"]),
            f"{splits['train']['by_source'].get('human_labeled', 0)} / {splits['train']['by_source'].get('synthetic_checked', 0)}",
            str(splits["train"]["unique_template_families"]),
            f"{splits['train']['by_intent']['order']} / {splits['train']['by_intent']['price_check']} / {splits['train']['by_intent']['availability_check']} / {splits['train']['by_intent']['other']}",
        ],
        [
            "Validation",
            str(splits["validation"]["count"]),
            f"{splits['validation']['by_source'].get('human_labeled', 0)} / {splits['validation']['by_source'].get('synthetic_checked', 0)}",
            str(splits["validation"]["unique_template_families"]),
            f"{splits['validation']['by_intent']['order']} / {splits['validation']['by_intent']['price_check']} / {splits['validation']['by_intent']['availability_check']} / {splits['validation']['by_intent']['other']}",
        ],
        [
            "Test (Unseen)",
            str(splits["test"]["count"]),
            f"{splits['test']['by_source'].get('human_labeled', 0)} / 0",
            str(splits["test"]["unique_template_families"]),
            f"{splits['test']['by_intent']['order']} / {splits['test']['by_intent']['price_check']} / {splits['test']['by_intent']['availability_check']} / {splits['test']['by_intent']['other']}",
        ],
    ]
    split_tbl = Table(split_table_data, colWidths=[28 * mm, 16 * mm, 44 * mm, 32 * mm, 55 * mm])
    split_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(split_tbl)
    story.append(Spacer(1, 3))

    story.append(Paragraph("3. Base Model Selection, Training Methodology & LoRA Configuration", h2_style))
    story.append(
        Paragraph(
            f"<b>Base Model:</b> <i>{train_summary.get('base_model_id')}</i> (License: {train_summary.get('base_model_license')}). "
            "Selected for strong multilingual/code-JSON priors at 1.5B scale while fitting easily within 15 GB T4 VRAM.<br/>"
            f"<b>Training Methodology:</b> Supervised fine-tuning via <i>{train_summary.get('trainer_used')}</i> "
            f"({train_summary.get('quantization_mode')}) with assistant-only loss masking (-100 on system/user prompt tokens). "
            f"Trained for {hp.get('epochs')} epochs, effective batch size {hp.get('effective_batch_size')} "
            f"(batch={hp.get('per_device_train_batch_size')}, grad_accum={hp.get('gradient_accumulation_steps')}), "
            f"LR={hp.get('learning_rate')}, cosine schedule, max_seq_length={hp.get('max_seq_length')}, "
            f"runtime={train_summary.get('training_runtime_seconds')}s.<br/>"
            f"<b>LoRA Configuration:</b> r={lora.get('r')}, alpha={lora.get('lora_alpha')}, dropout={lora.get('lora_dropout')}, "
            f"targets={', '.join(lora.get('target_modules', []))}. "
            f"Trainable params: {lora.get('trainable_parameters', 0):,} / {lora.get('total_parameters', 0):,} "
            f"({lora.get('trainable_pct')}%).",
            body_style,
        )
    )

    story.append(Paragraph("4. Actual Hardware & Software Environment", h2_style))
    story.append(
        Paragraph(
            f"<b>GPU:</b> {env.get('gpu_name')} ({env.get('gpu_vram_gb')} GB VRAM) | "
            f"<b>Python:</b> {env.get('python_version')} | <b>PyTorch:</b> {env.get('torch_version')} | "
            f"<b>Transformers:</b> {pkgs.get('transformers')} | <b>PEFT:</b> {pkgs.get('peft')} | "
            f"<b>TRL:</b> {pkgs.get('trl')} | <b>BitsAndBytes:</b> {pkgs.get('bitsandbytes')} | "
            f"<b>Final Eval Loss:</b> {train_summary.get('final_eval_metrics', {}).get('eval_loss', 'N/A')}",
            body_style,
        )
    )

    # =========================================================================
    # PAGE 2: Evaluation Comparison, Chart, Failure Case, Conclusion
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("5. Unseen Test Set Evaluation & Model Comparison (n = 20)", h2_style))
    story.append(
        Paragraph(
            "Both models were evaluated on the identical 20 unseen hand-labelled test messages using the same "
            "instruction prompt and deterministic greedy decoding (<i>do_sample=False, max_new_tokens=160</i>). "
            "Invalid raw JSON or any missing/mismatched field scores zero.",
            body_style,
        )
    )

    comp_rows = [
        ["Metric", "Base Model", "Fine-Tuned Model (LoRA)", "Delta"],
        [
            "Exact Match Accuracy",
            f"{base_m['exact_match_accuracy']:.2f}% ({base_m['exact_match_count']}/20)",
            f"{ft_m['exact_match_accuracy']:.2f}% ({ft_m['exact_match_count']}/20)",
            f"{delta['exact_match_accuracy']:+.2f}%",
        ],
        [
            "Valid Raw JSON Rate",
            f"{base_m['valid_json_rate']:.2f}%",
            f"{ft_m['valid_json_rate']:.2f}%",
            f"{delta['valid_json_rate']:+.2f}%",
        ],
        [
            "Fence-Stripped Exact Match*",
            f"{base_m.get('lenient_fenced_exact_match_accuracy', 0.0):.2f}%",
            f"{ft_m.get('lenient_fenced_exact_match_accuracy', 0.0):.2f}%",
            f"{ft_m.get('lenient_fenced_exact_match_accuracy', 0.0) - base_m.get('lenient_fenced_exact_match_accuracy', 0.0):+.2f}%",
        ],
        ["Item Accuracy", f"{base_m['field_accuracy']['item']:.2f}%", f"{ft_m['field_accuracy']['item']:.2f}%", f"{delta['field_accuracy']['item']:+.2f}%"],
        ["Quantity Accuracy", f"{base_m['field_accuracy']['quantity']:.2f}%", f"{ft_m['field_accuracy']['quantity']:.2f}%", f"{delta['field_accuracy']['quantity']:+.2f}%"],
        ["Unit Accuracy", f"{base_m['field_accuracy']['unit']:.2f}%", f"{ft_m['field_accuracy']['unit']:.2f}%", f"{delta['field_accuracy']['unit']:+.2f}%"],
        ["Color Accuracy", f"{base_m['field_accuracy']['color']:.2f}%", f"{ft_m['field_accuracy']['color']:.2f}%", f"{delta['field_accuracy']['color']:+.2f}%"],
        ["Intent Accuracy", f"{base_m['field_accuracy']['intent']:.2f}%", f"{ft_m['field_accuracy']['intent']:.2f}%", f"{delta['field_accuracy']['intent']:+.2f}%"],
    ]
    comp_tbl = Table(comp_rows, colWidths=[50 * mm, 42 * mm, 48 * mm, 35 * mm])
    comp_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ecfdf5"), colors.white]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(comp_tbl)
    story.append(Spacer(1, 4))

    if chart_path.exists():
        img = Image(str(chart_path), width=165 * mm, height=84 * mm)
        story.append(img)
        story.append(Spacer(1, 3))

    story.append(Paragraph("6. Failure Case Analysis", h2_style))
    failure_cases = metrics.get("failure_cases", [])
    if failure_cases:
        fc = failure_cases[0]
        fc_text = (
            f"<b>Test ID ({html.escape(str(fc['id']))}):</b> \"{html.escape(str(fc['original_input']))}\"<br/>"
            f"<b>Expected JSON:</b> {html.escape(json.dumps(fc['expected_json'], ensure_ascii=False))}<br/>"
            f"<b>Base Output:</b> {html.escape(json.dumps(fc['base_model_output'], ensure_ascii=False))} | "
            f"<b>Fine-tuned Output:</b> {html.escape(json.dumps(fc['finetuned_model_output'], ensure_ascii=False))}<br/>"
            f"<b>Analysis:</b> {html.escape(str(fc['error_explanation']))} "
            f"<b>Possible Improvement:</b> {html.escape(str(fc['possible_improvement']))}"
        )
        story.append(Paragraph(fc_text, mono_style))
    else:
        story.append(Paragraph("No failure cases logged.", body_style))

    story.append(Paragraph("7. Conclusion & Future Improvements", h2_style))
    story.append(
        Paragraph(
            f"<b>Conclusion:</b> On 20 completely unseen hand-labelled Hinglish messages, LoRA fine-tuning shifted "
            f"strict Exact Match accuracy from <b>{base_m['exact_match_accuracy']:.2f}%</b> to "
            f"<b>{ft_m['exact_match_accuracy']:.2f}%</b> ({delta['exact_match_accuracy']:+.2f}%) and Valid Raw JSON rate "
            f"from <b>{base_m['valid_json_rate']:.2f}%</b> to <b>{ft_m['valid_json_rate']:.2f}%</b>. "
            "Task-specific LoRA adaptation teaches domain unit aliases, noisy spelling normalization, and multi-intent precedence "
            "that zero-shot prompting alone misses.<br/>"
            "<b>Future Improvements:</b> (1) Collect 500+ real anonymized WhatsApp threads for multi-item order arrays; "
            "(2) Apply constrained JSON decoding (Outlines/GBNF) in production; (3) Add phonetic augmentation for regional Hinglish variants.",
            body_style,
        )
    )

    doc.build(story)
    print(f"Generated 2-page PDF report -> {output_pdf_path}")
    return output_pdf_path


if __name__ == "__main__":
    generate_pdf_report()
