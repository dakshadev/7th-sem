"""Build the corrected small-encoder experiment report from recorded results."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "person1"
REPORT = ROOT / "docs" / "WHY_LATENT_FAILS.md"
BERT_ARMS = ("Released BERT", "BERT + normal text", "BERT + scrambled text")
LABELS = {"A2": "Latent (final layer)", "B2": "Latent (top layers)", "C2": "Masked-word control",
          "K": "Constant targets", "L": "Noise targets", "M": "Smaller masked-word head"}
EXPERIMENT_SHA = "c31317c"  # Producing checkout named in the why-campaign notebook log.


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def pct(value: float) -> str:
    return f"{value:.1%}"


def table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    if any(len(row) != len(headers) for row in rows):
        raise ValueError("Table row has the wrong number of columns")
    return "\n".join(
        "| " + " | ".join(row) + " |" for row in (headers, ("---",) * len(headers), *rows)
    )


def bert_scores(word_order: dict[str, Any], news: dict[str, Any]) -> dict[str, tuple[float, float]]:
    students = word_order["students"]
    if set(students) != {"cpt:our_data", "cpt:shuffled"}:
        raise ValueError("Both BERT arms must have word-order scores")
    scores = {}
    for key, result in news["models"].items():
        label = Path(key).parent.name if key.endswith("/model") else key
        if label in scores:
            raise ValueError(f"Duplicate news checkpoint: {label}")
        scores[label] = result["accuracy"]
    if set(scores) != {"our_data", "shuffled", "google-bert/bert-base-uncased"}:
        raise ValueError("Expected three BERT checkpoints in the AG News report")
    rows = (
        (word_order["references"]["bert"], scores["google-bert/bert-base-uncased"]),
        (students["cpt:our_data"]["accuracy"], scores["our_data"]),
        (students["cpt:shuffled"]["accuracy"], scores["shuffled"]),
    )
    if any(not isinstance(value, (float, int)) or not 0 <= value <= 1
           for row in rows for value in row):
        raise ValueError("BERT accuracy must be in [0, 1]")
    return dict(zip(BERT_ARMS, rows, strict=True))


@dataclass(frozen=True)
class ReviewEvidence:
    sweep: dict[str, Any]
    clean: dict[str, Any]
    masked: dict[str, Any]
    order: dict[str, Any]
    distance: dict[str, Any]
    geometry: dict[str, Any]
    lsa: dict[str, Any]
    pair_audit: tuple[int, int]
    bert: dict[str, tuple[float, float]]
    bert_gpu: dict[str, tuple[float, float]]
    word_and_news_sizes: tuple[int, int, int, int]
    bert_training: dict[str, Any]
    bert_manifest: dict[str, Any]
    provenance: dict[str, Any]
    has_word_swap_followup: bool = False

    @property
    def budgets(self) -> tuple[int, int]:
        low, high = sorted(self.sweep["design"]["budgets"])
        return low, high

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(self.sweep["design"]["seeds"])

    @property
    def run_hours(self) -> float:
        return sum(row["seconds"] for row in self.sweep["runs"]) / 3600

    @property
    def random_news(self) -> dict[str, Any]:
        return self.clean["random_baseline"]

    @property
    def small_news_sizes(self) -> tuple[int, int]:
        entry = next(iter(self.clean["students"].values()))
        return entry["train_meta"]["used"], entry["test_meta"]["used"]

    @property
    def lsa_score(self) -> float:
        return self.lsa["lsa_from_our_corpus"]

    def news_scores(self, label: str, budget: int, *, masked: bool = False) -> list[float]:
        probe = self.masked if masked else self.clean
        return [probe["students"][f"b{budget}-s{seed}-{label.lower()}"]["accuracy"]
                for seed in self.seeds]

    def counts_for(self, budget: int, field: str) -> str:
        vals = sorted({row[field] for row in self.sweep["runs"] if row["budget_tokens"] == budget})
        if not vals:
            raise ValueError(f"No rows for {budget}")
        return f"{vals[0]:,}" if len(vals) == 1 else f"{vals[0]:,}–{vals[-1]:,}"

    def bert_rows(self) -> list[tuple[str, ...]]:
        return [(name, pct(word), pct(news)) for name, (word, news) in self.bert.items()]


def audit_pairs(path: Path, *, test_items: int) -> tuple[int, int]:
    """Check matched text pairs and exact duplicates on the recorded split."""
    pairs = read_json(path)["pairs_data"]
    natural = []
    for pair in pairs:
        left, right = pair["text_a"].lower().split(), pair["text_b"].lower().split()
        if Counter(left) != Counter(right) or {pair["label_a"], pair["label_b"]} != {0, 1}:
            raise ValueError(f"Non-matching word-order pair: {pair['pair_id']}")
        natural.append(" ".join(left if pair["label_a"] == 1 else right))
    random.Random(42).shuffle(natural)  # Mirrors the stored pilot's word_order_probe.py split.
    split = int(len(natural) * 0.8)
    if test_items != 2 * (len(natural) - split):
        raise ValueError("The stored swap task and scoring split lengths disagree")
    return len(natural), len(set(natural[:split]) & set(natural[split:]))


def load_evidence(results: Path = RESULTS) -> ReviewEvidence:
    cpt = results / "bert_cpt"
    provenance = read_json(cpt / "provenance.json")
    expected_artifacts = {
        "training_arms.json", "training_batch_manifest.json", "word_order_cpu.json",
        "ag_news_cpu.json", "word_order_gpu.json", "ag_news_gpu.json",
    }
    if set(provenance["raw_file_sha256"]) != expected_artifacts:
        raise ValueError("The BERT evidence manifest is incomplete")
    for name, expected in provenance["raw_file_sha256"].items():
        if hashlib.sha256((cpt / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"BERT artifact digest mismatch: {name}")
    word = read_json(cpt / "word_order_cpu.json")
    news = read_json(cpt / "ag_news_cpu.json")
    gpu_word = read_json(cpt / "word_order_gpu.json")
    gpu_news = read_json(cpt / "ag_news_gpu.json")
    sizes = word["train_items"], word["test_items"], news["train"], news["test"]
    gpu_sizes = gpu_word["train_items"], gpu_word["test_items"], gpu_news["train"], gpu_news["test"]
    if sizes != gpu_sizes:
        raise ValueError("BERT probe split sizes differ across the two re-scores")
    training_arms = read_json(cpt / "training_arms.json")
    train = {row["arm"]: row for row in training_arms}
    if (len(train) != len(training_arms) or set(train) != {"our_data", "shuffled"}
            or any(row["updates"] != row["max_updates"] for row in train.values())):
        raise ValueError("Expected both BERT training arms to finish")
    for field in ("seed", "token_budget", "learning_rate", "updates", "model"):
        if train["our_data"][field] != train["shuffled"][field]:
            raise ValueError(f"BERT training arms differ on {field}")
    sweep = read_json(results / "sweep_why_campaign.json")
    clean = read_json(results / "probe_clean.json")
    masked = read_json(results / "probe_masked.json")
    grid = itertools.product(sweep["design"]["budgets"], sweep["design"]["seeds"], LABELS)
    expected_runs = {f"b{budget}-s{seed}-{label.lower()}" for budget, seed, label in grid}
    runs = {row["run"]: row for row in sweep["runs"]}
    if not (len(runs) == len(sweep["runs"]) and set(runs) == expected_runs
            and set(clean["students"]) == set(masked["students"]) == expected_runs):
        raise ValueError("The small-model campaign does not contain the complete matched grid")
    for key in expected_runs:
        a, b = clean["students"][key], masked["students"][key]
        if any(a[field] != b[field] for field in ("student_sha256", "train_meta", "test_meta")):
            raise ValueError(f"Clean/masked probe pair does not match: {key}")
        if runs[key]["stop_reason"] not in {"budget", "complete"}:
            raise ValueError(f"Incomplete small-model run: {key}")
    order = read_json(results / "word_order_probe.json")
    return ReviewEvidence(
        sweep=sweep, clean=clean, masked=masked,
        order=order,
        distance=read_json(results / "order_distance.json"),
        geometry=read_json(results / "target_geometry_a2_5m.json"),
        lsa=read_json(results / "classical_baseline.json"),
        pair_audit=audit_pairs(results / "word_order_task.json", test_items=order["test_items"]),
        bert=bert_scores(word, news), bert_gpu=bert_scores(gpu_word, gpu_news),
        word_and_news_sizes=sizes, bert_training=train,
        bert_manifest=read_json(cpt / "training_batch_manifest.json"), provenance=provenance,
        has_word_swap_followup=(results / "word_swap_layers.json").is_file(),
    )


def build_report(e: ReviewEvidence) -> str:
    low, high = e.budgets
    small_train, small_test = e.small_news_sizes
    w_train, w_test, n_train, n_test = e.word_and_news_sizes
    before_word, before_news = e.bert[BERT_ARMS[0]]
    after_word, after_news = e.bert[BERT_ARMS[1]]
    regular = e.bert_training["our_data"]
    noise_band = e.random_news
    refs = e.order["references"]
    students = e.order["students"]
    expected_order_names = [f"b{budget}-s{e.seeds[0]}-{label.lower()}"
                            for budget, label in ((high, "A2"), (high, "B2"), (high, "C2"),
                                                  (high, "K"), (low, "A2"), (low, "C2"))]
    if set(students) != set(expected_order_names):
        raise ValueError("Unexpected coverage in the original word-order pilot")
    geometry = e.geometry["geometry"]
    cosine = e.distance["models"]
    lsa_corpus = e.lsa["corpus"]
    news_rows = [(label, target, f"{mean(e.news_scores(label, low)):.4f}",
                  f"{mean(e.news_scores(label, high)):.4f}",
                  ", ".join(f"{v:.4f}" for v in e.news_scores(label, high)))
                 for label, target in LABELS.items()]
    order_rows = [(name, pct(students[name]["accuracy"])) for name in expected_order_names]
    masked_gaps = [a - b for label in LABELS for a, b in
                   zip(e.news_scores(label, high), e.news_scores(label, high, masked=True),
                       strict=True)]
    train_url = e.provenance["training"]["notebook"]
    cpu_url = e.provenance["scoring"]["cpu"]["notebook"]
    gpu_url = e.provenance["scoring"]["gpu"]["notebook"]
    cpu_sha = e.provenance["scoring"]["cpu"]["code_commit"][:7]
    cpt_sha = e.bert_manifest["code_commit"][:7]
    readout_step = """**Check what the test is missing, without retraining.** Use the saved
   A2 and C2 encoders and matched random references. Compare early and late layers, both
   as a sentence average and at the swapped positions, on identical held-out pairs."""
    if e.has_word_swap_followup:
        readout_step = """**Check what the test is missing, without retraining (completed).**
   The [layer and swap-site follow-up](WORD_SWAP_FOLLOWUP.md) gives the new matched control
   and tracks the conditional training trajectory separately from the original pilot."""
    return f'''<!-- Generated by scripts/build_failure_review.py from results/person1. -->
# Why did the small text encoder struggle?

**We measured the problem, but have not isolated its cause.** Both the masked latent recipes and
ordinary masked-word prediction underperformed the untrained small encoder on news sorting in
our larger-budget runs. Our final-layer average also did not reliably distinguish original text
from texts with one adjacent swap. This does not show that T-JEPA fails in general, that the
small encoder learned nothing, or that its representations fully collapsed.

## 1. Small models trained from scratch

The [sweep and actual budgets](../results/person1/sweep_why_campaign.json) record
{len(e.sweep['runs'])} trainings across {len(LABELS)} conditions, nominal budgets of {low:,} and
{high:,} tokens, and seeds {', '.join(map(str, e.seeds))}, using {e.run_hours:.2f} GPU-hours of
recorded training. Actual non-padding tokens per run:
{e.counts_for(low, 'nonpadding_tokens')} and {e.counts_for(high, 'nonpadding_tokens')},
respectively.
Training code: `{EXPERIMENT_SHA}`.
The [clean AG News probe](../results/person1/probe_clean.json) used {small_train:,} examples to
fit a small classifier on top of each frozen model and {small_test:,} for testing.

{table(('Condition', 'What it predicts', '700k mean', '5M mean', '5M scores by seed'), news_rows)}

The random-weight reference averaged **{noise_band['accuracy']:.4f}**
(population SD {noise_band['accuracy_sd']:.4f} across
{len(noise_band['seeds'])} initialisations; observed range {noise_band['accuracy_min']:.3f} to
{noise_band['accuracy_max']:.3f}). This is a reference, not a guessing rate or confidence interval.
Both masked-word and latent recipes show the short-to-long drop on this test. There are too few
training seeds, and some recipes differ in more than their targets, to claim the two objectives
are equivalent or to name the cause of the drop. Constant/noise controls do not demonstrate that
their encoders stayed at initialisation.

The strongest finding about the old test is that a word-based classifier does well on it: the
same-split TF-IDF baseline scored **{pct(e.clean['lexical_baseline']['accuracy'])}**. AG News is
useful for testing topic classification, not a complete measure of language understanding.
The [masked-versus-clean evaluation](../results/person1/probe_masked.json) did not rescue the
5M latent runs. Across all conditions at that budget, the paired clean-minus-masked score ranged
from {min(masked_gaps)*100:+.1f} to {max(masked_gaps)*100:+.1f} points. This comparison does not
rule out other effects of training on corrupted inputs.

## 2. The word-swap check

The [adjacent-swap pilot](../results/person1/word_order_probe.json) kept the same words in each
original/swapped pair. Word counts scored {pct(refs['tfidf_unigram'])}, word pairs scored
{pct(refs['tfidf_bigram'])}, and frozen BERT scored {pct(refs['bert'])}. These controls establish
that this task can detect some local order cues. We confirmed matching whitespace word counts in
all {e.pair_audit[0]:,} pairs and found {e.pair_audit[1]} unique exact normalised originals present
in both probe splits. It is a pilot, not a clean held-out benchmark. Only the following student
checkpoints were tested, all at one training seed, using the final average across token positions.

{table(('Saved checkpoint', 'Swap-test accuracy'), order_rows)}

[Paired cosine](../results/person1/order_distance.json) measured smaller angular changes for
A2 ({cosine[f'b{high}-s{e.seeds[0]}-a2']['mean_pairwise_cosine']:.5f}) and
C2 ({cosine[f'b{high}-s{e.seeds[0]}-c2']['mean_pairwise_cosine']:.5f}) than frozen BERT
({cosine['google-bert/bert-base-uncased']['mean_pairwise_cosine']:.5f}) under these swaps. High
similarity does **not** mean that no information is recoverable. The swap-test examples come in
pairs; future comparisons should resample full pairs, not individual sentences. The published
accuracy files do not contain predictions for that calculation.

[Target geometry](../results/person1/target_geometry_a2_5m.json) found effective singular rank
{geometry['effective_rank_singular']:.1f} of {geometry['dimension']} and
{geometry['dead_dimension_count']} dead dimensions in the sampled A2 teacher targets. These
particular targets did not all become the same vector. This does not rule out information loss
in the student, other layers, other seeds, or other points in training.

## 3. Classical baseline: useful, not an exact match

The [LSA pilot](../results/person1/classical_baseline.json), a simple method based on word-use
patterns, scored **{pct(e.lsa_score)}** on its AG News sample. It fit a {e.lsa['dimensions']}-value
representation on {lsa_corpus['records']:,} WikiText-103 records counted as
{lsa_corpus['whitespace_tokens']:,} whitespace-separated words. The Transformer sweep used
shuffled tokenised batches and counted non-padding subword tokens. In addition, the
[LSA sampler](../scratch/classical_baseline.py) and [small-model sampler](../scripts/run_probe.py)
select different AG News rows despite sharing the seed and split sizes. The comparison is not
head-to-head. It shows useful word statistics can be learned from a similarly sized sample;
it does not rule out a training-data or budget limitation for the small neural encoder.

## 4. What happened to a model that already worked?

[Two BERT reference arms]({train_url}) each finished {regular['updates']:,} updates on a nominal
{regular['token_budget']:,}-token budget with seed {regular['seed']}. One arm saw normal text;
the other shuffled interior token positions within examples, retaining the CLS/SEP boundaries on
ordinary examples. Both started from the released `google-bert/bert-base-uncased`
checkpoint. The logged token count is estimated from the mean batch length, not measured per step.
The two conditions' training losses were measured on different inputs and are not a common test.

{table(('BERT reference checkpoint', 'Word-order test', 'AG News'), e.bert_rows())}

**BERT mostly retained its scores after normal-text training.** Compared with released BERT,
the normal-text arm was {(before_word-after_word)*100:.2f} points lower on the swap test and
{(before_news-after_news)*100:.2f} lower on AG News. The shuffled arm was near guessing for swaps
but kept most of its news score. The [CPU]({cpu_url}) and [GPU]({gpu_url}) jobs scored the same
weights, not independent training seeds. The GPU repeat gave {pct(e.bert_gpu[BERT_ARMS[1]][0])}
for the normal-text word-order arm and the same AG News scores. The BERT word-order split had
{w_train:,}/{w_test:,} train/test items. Its AG News split had {n_train:,}/{n_test:,} items, sampled
by the separate [Hugging Face probe](../scratch/hf_lexical_probe.py). Compare all three BERT rows
with each other; do not directly subtract them from the small-model AG News table. BERT is an
external reference, not a size- or initialisation-matched control.

## 5. What to do next to isolate the cause

1. {readout_step}
2. **Find when the scores diverge.** In a small rerun, save initial, early, middle and late
   checkpoints under one schedule per recipe. Evaluate the masked prediction task on fixed masks
   in held-out WikiText, and score the same news and swap examples at each checkpoint. Measure
   rank and variance for teacher and student separately. If only training loss improves, check
   overfitting or the schedule. If held-out loss improves but probe scores fall, investigate
   what the training task is rewarding before increasing scale.
3. **Test whether more distinct text helps.** Keep the encoder, objective, schedule and total
   updates fixed. Compare more unique WikiText with replaying a smaller sample; use paired seeds.
   A repeatable gain with new text would implicate data coverage at this budget. A null result
   would not rule out a larger budget. Change masking or model width separately if needed.

Start with A2 and the ordinary masked-word control C2, not a full sweep. Lock sample IDs and pair
splits before fitting; group duplicate and near-duplicate sources together. In the swap test,
preserve or reject both members at tokenisation so that a
swap cannot disappear after truncation; use a held-out grammatical-pair set before making broader
claims. See the follow-up for the completion status of the new checks.

## Reproduction and evidence

- Small-model metrics and run IDs: [sweep JSON](../results/person1/sweep_why_campaign.json),
  [clean](../results/person1/probe_clean.json), [masked](../results/person1/probe_masked.json),
  and [word order](../results/person1/word_order_probe.json). The scenario-specific study and
  addressable weights are in the [small-model Kaggle run](https://www.kaggle.com/code/dakshasubramanya/7th-sem-why-campaign/versions/3).
- BERT training `{cpt_sha}` and evaluation `{cpu_sha}`: raw JSON, notebook URLs, model paths,
  plus the batch manifest and digests: [evidence](../results/person1/bert_cpt/provenance.json).
  The training notebook's original probe discovered zero arms; the CPU/GPU scoring notebooks
  each mounted and scored both trained checkpoints. Only those later probe outputs are used.
- Regenerate and check this report with `python -m scripts.build_failure_review` and
  `python -m scripts.build_failure_review --check`.
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--check", action="store_true", help="Fail if the report is stale")
    args = parser.parse_args()
    text = build_report(load_evidence(args.results))
    if args.check:
        if args.out.read_text(encoding="utf-8") != text:
            raise SystemExit(f"Stale failure review: {args.out}")
        print(f"Verified {args.out} against recorded evidence")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
