"""Update the existing interim review without changing the university template."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import mean

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.presentation import Presentation as Deck
from pptx.slide import Slide
from pptx.text.text import TextFrame, _Paragraph
from pptx.util import Pt

from scripts.build_failure_review import ROOT, ReviewEvidence, load_evidence, pct
from src.config import load_config

SOURCE = ROOT / "docs" / "Interim_Project_Presentation_7th-sem.pptx"
OUTPUT = SOURCE.with_stem(f"{SOURCE.stem}_Results_Update")
TOUCHED = {2, 10, 11, 12, 13, 14, 16, 17, 18, 20}


def shape(slide: Slide, shape_id: int):
    return next(item for item in slide.shapes if item.shape_id == shape_id)


def paragraph_text(paragraph: _Paragraph, text: str) -> None:
    runs = paragraph.runs
    if not runs:
        paragraph.add_run().text = text
        return
    runs[0].text = text
    for run in runs[1:]:
        # Preserve the first run's typography and the paragraph's list styling.
        paragraph._p.remove(run._r)


def lines(frame: TextFrame, texts: tuple[str, ...], *, size: float | None = None) -> None:
    original = frame.paragraphs
    if len(texts) > len(original):
        raise ValueError("Content exceeds the number of styled template paragraphs")
    for paragraph, text in zip(original, texts, strict=False):
        paragraph_text(paragraph, text)
        if size:
            paragraph.runs[0].font.size = Pt(size)
    for paragraph in original[len(texts):]:
        frame._txBody.remove(paragraph._p)


def cell_text(table, row: int, column: int, text: str) -> None:
    frame = table.cell(row, column).text_frame
    lines(frame, (text,))


def outline(deck: Deck) -> None:
    body = shape(deck.slides[1], 107)
    edits = {
        3: "Approved objectives: full wording and what we completed",
        5: "Dataset and computing: WikiText, the tokenizer and GPU time",
        6: "Implementation and results: run evidence, the word-swap test and the BERT check",
        8: "Remaining work: how we can find where the small models struggle",
        9: "Conclusion and references: what the evidence does and does not show",
    }
    for index, text in edits.items():
        paragraph_text(body.text_frame.paragraphs[index], text)
    body.top = Pt(134)
    body.height = Pt(305)
    for paragraph in body.text_frame.paragraphs:
        paragraph.runs[0].font.size = Pt(16)


def objectives(deck: Deck) -> None:
    slide = deck.slides[9]
    lines(shape(slide, 120).text_frame, ("Status of the work tested so far.",))
    table = shape(slide, 2).table
    rows = (
        ("1. Corpus and masking analysis", "Measured how ambiguous masked words are and "
         "how this varies across mask types.", "Corpus ambiguity analysis", "Measured"),
        ("2. Small encoder, latent and MLM", "Trained a shared encoder with latent and "
         "ordinary masked-word objectives.", "Model, trainer and sweep logs", "Implemented"),
        ("3. Collapse-prevention components", "Tested multi-layer targets and auxiliary "
         "variance/redundancy terms. Conditional SIGReg was not run.",
         "Configs and earlier guard runs", "Tested"),
        ("4. Geometry, transfer and cost", "Measured geometry, news sorting, word swaps "
         "and training time. The cause of weak transfer is still open.",
         "Experiment report and results JSON", "Pilots done"),
    )
    for row, values in enumerate(rows, 1):
        for column, value in enumerate(values):
            cell_text(table, row, column, value)
    method = shape(deck.slides[10], 7).table
    cell_text(method, 2, 1, "The small Transformer is shared across runs. Training recipes vary.")
    cell_text(method, 3, 1, "Masked-word and latent recipes, earlier collapse guards, and "
              "constant/noise target controls.")
    cell_text(method, 5, 1, "Measure geometry, news sorting and word swaps. Score BERT separately.")
    cell_text(method, 5, 2, "Evaluation scripts; experiment report")


def settings(deck: Deck, e: ReviewEvidence) -> None:
    low, high = e.budgets
    cfg = load_config(ROOT / "configs" / "mlm_c2_v2.json")
    a2 = load_config(ROOT / "configs" / "latent_a2_v2.json")
    model, opt, mask = cfg.model, cfg.optimizer, cfg.mask
    corpus = e.sweep["design"]["corpus"]
    table = shape(deck.slides[11], 4).table
    cell_text(table, 0, 0, "Small-model setting")
    rows = (
        ("Encoder layers", str(model.layers), "Encoder width", str(model.width)),
        ("Attention heads", str(model.heads), "Feed-forward width", str(model.ffn_width)),
        ("Dropout", f"{model.dropout:.2f}", "Sequence length", str(model.max_length)),
        ("Vocabulary", f"{model.vocab_size:,} (BERT tokenizer)", "Positions", "Learned"),
        ("Optimiser", "AdamW", "Learning rate", f"{opt.learning_rate:.0e}".replace("e-0", "e-")),
        ("Weight decay", str(opt.weight_decay), "Betas", str(opt.betas)),
        ("Warmup", f"{opt.warmup_updates} updates", "Gradient clipping", str(opt.grad_clip_norm)),
        ("Schedule", "Linear decay per run", "Max updates", "Based on mean batch length"),
        ("Batch size", f"{corpus['batch_size']} sequences",
         "Batch order", "Shuffled before batching"),
        ("Mask ratio", f"{mask.ratio:.0%}", "Mask policy", "Span or independent; resampled"),
        ("EMA teacher", f"{a2.teacher.ema_decay} to {a2.teacher.ema_decay_end}",
         "Used for", "A2 and B2"),
        ("Small budget (actual)", f"{e.counts_for(low, 'nonpadding_tokens')} tokens",
         "Large budget (actual)", f"{e.counts_for(high, 'nonpadding_tokens')} tokens"),
        ("Training seeds", " and ".join(map(str, e.seeds)),
         "Small-model runs", str(len(e.sweep["runs"]))),
    )
    for row, values in enumerate(rows, 1):
        for col, value in enumerate(values):
            cell_text(table, row, col, value)
    news_train, news_test = e.small_news_sizes
    body = shape(deck.slides[12], 126)
    lines(body.text_frame, (
        "Dataset description",
        f"The small-model sweep used the WikiText-103 training split "
        f"with up to {corpus['max_records']:,} records per batch artifact.",
        "The small models use the BERT tokenizer. Their weights start from scratch.",
        f"AG News used {news_train:,} labelled examples to fit the classifier and "
        f"{news_test:,} held out for testing.",
        "We also tested same-word pairs with one adjacent swap. BERT is a separate reference.",
        "Computing requirements",
        f"The {len(e.sweep['runs'])} small-model runs used {e.run_hours:.2f} GPU-hours."
        " This counts training only.",
        "Training ran on free Kaggle. CPU or GPU can score saved models.",
        "The BERT experiments used a separate training run and a separate news sampler.",
        "The tests do not establish what would happen with a larger model or more data.",
    ), size=16)
    for para in body.text_frame.paragraphs:
        para.alignment = PP_ALIGN.LEFT
    bert_hours = sum(record["seconds"] for record in e.bert_training.values()) / 3600
    body = shape(deck.slides[13], 3)
    lines(body.text_frame, (
        "No HPC cluster was used. The training ran on Kaggle.",
        f"Small-model sweep: {e.run_hours:.2f} GPU-hours of recorded training.",
        f"BERT reference: {bert_hours:.2f} hours of recorded training across both arms.",
        "CPU and GPU re-scoring checked the same BERT weights, not new training runs.",
    ))
    body.top = Pt(175)
    body.height = Pt(225)


def caption(slide: Slide, text: str, top: float, *, bold: bool, size: float) -> None:
    box = slide.shapes.add_textbox(Pt(405), Pt(top), Pt(335), Pt(70 if not bold else 30))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = Pt(0)
    frame.margin_right = Pt(0)
    run = frame.paragraphs[0].add_run()
    run.text = text
    run.font.bold = bold
    run.font.size = Pt(size)


def results_slide(deck: Deck, e: ReviewEvidence) -> None:
    slide = deck.slides[15]
    paragraph_text(shape(slide, 131).text_frame.paragraphs[0], "Results: small models and BERT")
    high = e.budgets[1]
    a2, c2 = (pct(mean(e.news_scores(model, high))) for model in ("A2", "C2"))
    random = pct(e.random_news["accuracy"])
    body = shape(slide, 132)
    body.top, body.width, body.height = Pt(131), Pt(350), Pt(324)
    lines(body.text_frame, (
        f"AG News: latent A2 scored {a2} and masked-word C2 scored {c2} "
        "at the larger training budget.",
        f"The untrained small model averaged {random} on the same news test.",
        f"The tested small models scored near {pct(e.order['chance'])} on the word-swap test.",
        f"A simpler method scored {pct(e.lsa_score)} on news, but used different training "
        "examples and test rows.",
    ), size=17)
    old_chart = shape(slide, 133)
    old_chart._element.getparent().remove(old_chart._element)
    caption(slide, "BERT reference: before and after training", 117, bold=True, size=17)
    style = shape(deck.slides[11], 4).table
    rows = [("BERT checkpoint", "Word order", "AG News"), *e.bert_rows()]
    host = slide.shapes.add_table(len(rows), len(rows[0]), Pt(405), Pt(158), Pt(335), Pt(157))
    table = host.table
    for column, width in zip(table.columns, (157, 91, 87), strict=True):
        column.width = Pt(width)
    # Copy the existing table's grid strokes and typography, not a new theme.
    for i, values in enumerate(rows):
        for j, value in enumerate(values):
            cell = table.cell(i, j)
            sample = style.cell(int(i > 0), int(j > 0))
            cell._tc.replace(cell._tc.get_or_add_tcPr(), deepcopy(sample._tc.tcPr))
            cell.margin_left = cell.margin_right = Pt(7)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            para = cell.text_frame.paragraphs[0]
            paragraph_text(para, value)
            para.runs[0].font.size = Pt(15)
            para.runs[0].font.bold = i == 0
            para.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
    caption(slide, "One training seed. Compare BERT rows with each other; the small-model "
            "news test used different rows.", 337, bold=False, size=15)


def future_work(deck: Deck) -> None:
    lines(shape(deck.slides[16], 3).text_frame, (
        "The dashboard screenshot shows the earlier pilots. Slide 16 has the latest results.",
        "Walkthrough: build batches, train a short run, then check the saved encoder.",
        "The GitHub link opens the code and reported evidence.",
        "Demo video has not been recorded.",
    ), size=14)
    body = shape(deck.slides[17], 3)
    body.top, body.height = Pt(157), Pt(254)
    lines(body.text_frame, (
        "First, test the saved models layer by layer and at the swapped words. "
        "That tells us whether averaging hid useful information.",
        "Next, save early and late versions from one training run. "
        "Check the prediction task on text the model never trained on.",
        "If needed, compare new text with repeating old text. Keep the small model and "
        "the number of training steps the same.",
        "Start with the latent model and the masked-word control, not another full sweep.",
    ))
    body = shape(deck.slides[19], 3)
    body.top, body.height = Pt(173), Pt(215)
    lines(body.text_frame, (
        "At the larger budget, both small-model recipes trailed the untrained reference "
        "on news sorting.",
        "Our sentence-average test found no clear word-order gain in either recipe.",
        "BERT kept most of its scores on normal text but lost much of its swap-test score "
        "after scrambled-text training.",
        "Why the small models struggled is still open. Check the saved layers first.",
    ))


def build(source: Path, output: Path, e: ReviewEvidence) -> None:
    if output.resolve() == source.resolve():
        raise ValueError("Use a separate output so the approved-format source is preserved")
    deck = Presentation(source)
    if len(deck.slides) != 22 or deck.slides[15].shapes.title is None:
        raise ValueError("Unexpected review template; recheck the slide mapping")
    outline(deck)
    objectives(deck)
    settings(deck, e)
    results_slide(deck, e)
    future_work(deck)
    output.parent.mkdir(parents=True, exist_ok=True)
    deck.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.source, args.out, load_evidence())
    print(f"Wrote {args.out}; reviewed content changed on slides {sorted(TOUCHED)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
