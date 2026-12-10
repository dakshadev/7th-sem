"""Verify frozen-probe results and render the word-order follow-up from evidence files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "person1"
ENDPOINT = RESULTS / "word_swap_layers.json"
TRAJECTORY = RESULTS / "word_swap_trajectory.json"
REPORT = ROOT / "docs" / "WORD_SWAP_FOLLOWUP.md"
KERNEL_URL = "https://www.kaggle.com/code/dakshasubramanya/7th-sem-training-trajectory/versions/1"
LABELS = {"A2": "A2 (latent prediction)", "C2": "C2 (masked-word prediction)"}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _same(left: float, right: float) -> bool:
    return math.isclose(left, right, abs_tol=1e-12)


def _score(codes: str, expected: int) -> float:
    if not expected or len(codes) != expected or set(codes) - {"0", "1", "2"}:
        raise ValueError("Invalid held-out pair outcomes")
    return sum(int(code) for code in codes) / (2 * expected)


def verify_endpoint(e: dict[str, Any]) -> None:
    if e["stage"] != "saved-checkpoint-probe":
        raise ValueError("Report requires the full saved-model probe, not a smoke test")
    data = e["dataset"]
    counts = len(data["train_ids"]), len(data["test_ids"])
    n = counts[1]
    if (counts != (data["train_pairs"], data["test_pairs"])
            or sum(counts) != len(set(data["train_ids"] + data["test_ids"]))
            or len(data["test_groups"]) != n
            or len(set(data["test_groups"])) != data["groups_test"]):
        raise ValueError("Endpoint pair sizes or uniqueness do not match")
    if data["parsed_pairs_used"] - sum(data["encode_dropped"].values()) - counts[0] - n != (
        data["duplicates_removed"]
    ):
        raise ValueError("Endpoint sample accounting does not match")
    model_scores, refs = e["accuracies"], e["references"]
    models, reference_codes = (e["paired_outcomes"][k] for k in ("models", "references"))
    runs = e["runs"]
    budgets = sorted({row["budget_tokens"] for row in runs.values()})
    seeds = sorted({row["seed"] for row in runs.values()})
    grid = {(row["budget_tokens"], row["seed"], row["label"]) for row in runs.values()}
    if len(runs) != 8 or len(budgets) != 2 or len(seeds) != 2 or grid != {
        (budget, seed, label) for budget in budgets for seed in seeds for label in LABELS
    }:
        raise ValueError("Endpoint did not cover the paired eight-checkpoint grid")
    if set(models) != set(model_scores) or set(models) != set(runs) | {f"init-s{s}" for s in seeds}:
        raise ValueError("Missing checkpoint or matched initialization")
    if set(refs) != set(reference_codes) or refs["unigram"] != 0.5:
        raise ValueError("Missing reference outcomes or invalid unigram control")
    members = {f"L{layer}.{mode}" for layer in range(1, 5) for mode in ("mean", "site")}
    for run, row in models.items():
        if set(row) != members or set(model_scores[run]) != members:
            raise ValueError(f"Missing layer/readout in {run}")
        for readout, codes in row.items():
            if not _same(_score(codes, n), model_scores[run][readout]):
                raise ValueError(f"Outcome score mismatch: {run}/{readout}")
    for ref, codes in reference_codes.items():
        if not _same(_score(codes, n), refs[ref]):
            raise ValueError(f"Outcome score mismatch: {ref}")
    for budget in budgets:
        for label in LABELS:
            tier = e["gains_vs_matched_init"][f"{budget}/{label}"]
            matched = sorted((row["seed"], run) for run, row in runs.items()
                             if row["budget_tokens"] == budget and row["label"] == label)
            for key in members:
                gains = [model_scores[run][key] - model_scores[f"init-s{seed}"][key]
                         for seed, run in matched]
                if (not _same(mean(gains), tier[key]["gain"])
                        or any(not _same(a, b) for a, b in zip(gains, tier[key]["by_seed"],
                                                               strict=True))):
                    raise ValueError(f"Gain does not match paired scores: {budget}/{label}/{key}")


def verify_trajectory(t: dict[str, Any], endpoint: Path = ENDPOINT) -> None:
    if t["status"] != "complete" or not t["environment"]["cuda"] or set(t["runs"]) != set(LABELS):
        raise ValueError("Expected a completed GPU trajectory with both objective recipes")
    raw = endpoint.read_bytes()
    e = json.loads(raw)
    if (t["endpoint_evidence_sha256"] != hashlib.sha256(raw).hexdigest()
            or t["probe"]["swap"]["test_ids"] != e["dataset"]["test_ids"]):
        raise ValueError("Trajectory uses a different locked swap split")
    n = e["dataset"]["test_pairs"]
    if t["probe"]["news"]["train"]["rows"] != 6000 or t["probe"]["news"]["test"]["rows"] != 2000:
        raise ValueError("Trajectory AG News sample sizes differ from the protocol")
    sequence_hashes = {arm["ordered_input_ids_and_attention_sha256"] for arm in t["runs"].values()}
    if len(sequence_hashes) != 1:
        raise ValueError("The objective recipes saw different training inputs")
    for label, arm in t["runs"].items():
        old = e["runs"][arm["original_run"]]
        if old["label"] != label or arm["config"]["run"]["seed"] != 17:
            raise ValueError(f"Unexpected source trajectory: {label}")
        rows = arm["snapshots"]
        if [row["updates"] for row in rows] != [0, 128, 1212, 4339, old["updates"]]:
            raise ValueError(f"Missing training samples: {label}")
        if rows[-1]["nonpadding_tokens"] != old["nonpadding_tokens"]:
            raise ValueError(f"Trajectory budget does not match original: {label}")
        tokens = [row["nonpadding_tokens"] for row in rows]
        if tokens[0] != 0 or any(a >= b for a, b in pairwise(tokens)):
            raise ValueError(f"Invalid training token counts: {label}")
        targets = {row["validation"]["targets"] for row in rows}
        if len(targets) != 1 or next(iter(targets)) <= 0:
            raise ValueError(f"Fixed validation target count drift: {label}")
        for row in rows:
            if not math.isfinite(row["validation"]["loss"]) or not 0 <= row["news_accuracy"] <= 1:
                raise ValueError(f"Invalid measured metric: {label}")
            if set(row["swap_accuracy"]) != {"mean", "site"}:
                raise ValueError(f"Missing frozen probe readout: {label}")
            for mode, accuracy in row["swap_accuracy"].items():
                if not _same(_score(row["swap_outcomes"][mode], n), accuracy):
                    raise ValueError(f"Trajectory swap score mismatch: {label}/{mode}")


def _trajectory_section(t: dict[str, Any] | None) -> str:
    if t is None:
        return f'''## Training trajectory

No completed trajectory is included here. The endpoint result triggered a two-recipe, single-seed
check on [free Kaggle GPU]({KERNEL_URL}). The plan observes the same training run at update zero,
early, middle and final points, without resetting its schedule or mask stream. It keeps the news and
swap examples fixed and scores fixed masking on held-out WikiText. This separates an early gain
that fades from no measurable gain at the sampled points; it does not establish a universal cause.
'''
    lines = []
    for label, arm in t["runs"].items():
        for row in arm["snapshots"]:
            val = row["validation"]
            teacher = "n/a" if val["teacher"] is None else f"{val['teacher']['effective_rank']:.1f}"
            lines.append(
                f"| {label} | {row['updates']:,} | {row['nonpadding_tokens']:,} | "
                f"{val['loss']:.4f} | {row['news_accuracy']:.1%} | "
                f"{row['swap_accuracy']['mean']:.1%} | {row['swap_accuracy']['site']:.1%} | "
                f"{val['student']['effective_rank']:.1f} | {teacher} |"
            )
    table = "\n".join(lines)
    endpoint_notes = []
    for label, arm in t["runs"].items():
        start, *_, end = arm["snapshots"]
        endpoint_notes.append(
            f"- {label}: news accuracy went from {start['news_accuracy']:.2%} to "
            f"{end['news_accuracy']:.2%}; its held-out prediction loss went from "
            f"{start['validation']['loss']:.4f} to {end['validation']['loss']:.4f}."
        )
    notes = "\n".join(endpoint_notes)
    return f'''## Training trajectory

A [single-seed Kaggle rerun]({KERNEL_URL}) sampled the original schedule without restarting.
Both objective recipes used byte-verified training artifacts with identical ordered input tokens and
attention masks. The same AG News and adjacent-swap examples were scored at every snapshot.
Held-out loss is weighted by masked targets, with one set of fixed validation masks per recipe.
The loss columns are comparable **within** a recipe, not between latent MSE and masked-word
cross-entropy.

| Recipe | Updates | Tokens | Val loss | News | Swap mean | Swap sites | Student rank | EMA rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

{notes}

Student rank is measured on clean final-layer token states. EMA target rank is measured on the
teacher's outputs at masked slots. One seed and a handful of snapshots describe the measured
trajectory, not the exact moment a change occurred or its cause. Full provenance, fixed-sample
hashes and snapshot checksums: [trajectory JSON](../results/person1/word_swap_trajectory.json).
'''


def render(e: dict[str, Any], trajectory: dict[str, Any] | None = None) -> str:
    verify_endpoint(e)
    data = e["dataset"]
    budget = max(row["budget_tokens"] for row in e["runs"].values())
    head = e["primary_final_layer"]
    model_scores = e["accuracies"]
    budget_runs = [k for k, row in e["runs"].items() if row["budget_tokens"] == budget]
    randoms = sorted(k for k in model_scores if k.startswith("init-"))
    by_model = [("Untrained", randoms), *[
        (name, [r for r in budget_runs if e["runs"][r]["label"] == label])
        for label, name in LABELS.items()
    ]]
    rows = []
    for name, ids in by_model:
        score_a, score_b = [mean(model_scores[i][k] for i in ids) for k in ("L4.mean", "L4.site")]
        rows.append(f"| {name} | {score_a:.1%} | {score_b:.1%} |")
    table = "\n".join(rows)
    gains = []
    for label, row in head.items():
        parts = []
        for key in ("final_mean", "final_site"):
            lo, hi = row[key]["interval"]
            parts.append(f"{row[key]['gain'] * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]")
        gains.append(f"| {label} | {' | '.join(parts)} |")
    contrast_table = "\n".join(gains)
    min_gain = e["rules"]["min_gain_each_seed"]
    any_gain = any(min(row["by_seed"]) >= min_gain and row["interval"][0] > 0
                   for tier in e["gains_vs_matched_init"].values() for row in tier.values())
    if any_gain:
        verdict = "A tested readout cleared the pre-set gain bar. Check the seed-level contrasts."
    else:
        verdict = ("Reading earlier layers or the swapped words directly did not reveal a reliable "
                   "training gain. That does not rule out subtler order information.")
    return f'''<!-- Generated by scripts/build_word_swap_followup.py from measured JSON files. -->
# Did averaging hide what the small encoders learned?

**{verdict}**

## Saved encoder result

We re-scored {len(e['runs'])} saved encoders and {len(randoms)} same-seed untrained references.
Starting from {data['input_pairs']:,} pairs, we retained two usable word orders, removed duplicate
originals, and held out whole groups defined by the unordered pair of swapped words. This gave
{data['train_pairs']:,} training pairs for the readout and {data['test_pairs']:,} test pairs in
{data['groups_test']:,} held-out word groups. No test pair or exact normalised original also
appeared in the training split. Word counts scored {e['references']['unigram']:.1%}; adding
adjacent word pairs scored {e['references']['word_and_bigrams']:.1%}. A classifier given just the
two local word identities and their left/right slots got {e['references']['local_word_slots']:.1%}.

Final-layer scores at {budget:,} nominal tokens, averaged across matched seeds:

| Encoder | Average across the text | Two swapped word positions |
| --- | ---: | ---: |
{table}

| Recipe | Mean readout gain vs init (points) | Swap-site readout gain vs init (points) |
| --- | ---: | ---: |
{contrast_table}

Each range is a {e['rules']['primary_confidence']:.2%} bootstrap interval over held-out swapped-word
groups, conditional on these weights, not over training seeds. The gate required a gain of at
least {min_gain * 100:.0f} points on **each** seed and an interval above zero. The earlier-layer
and shorter-budget checks are exploratory. The raw swap-site scores can be higher even with
untrained weights: the readout is told where to look, and lexical position cues are enough for
some pairs. A higher raw site score need not be a training gain.

This tests local synthetic swaps with linear probes, not syntax in general. Exact duplicates and
swap-word groups were held apart; paraphrased or near-duplicate articles were not clustered. The
random references recreate the training seeds on local CPU PyTorch, rather than loading archived
update-zero weights from the original campaign. Paired results for every layer, both budgets, and
all held-out predictions are in [the evidence JSON](../results/person1/word_swap_layers.json).

{_trajectory_section(trajectory)}
## Reproduce

Recover the eight `student.pt` exports from the
[original Kaggle campaign, version 3](https://www.kaggle.com/code/dakshasubramanya/7th-sem-why-campaign/versions/3)
and the [pinned BERT uncased vocabulary](https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt).
The probe verifies each checkpoint digest against the original scoring manifest.

```bash
python -m scripts.probe_word_swap_layers --weights /path/to/runs --vocab /path/to/vocab.txt \\
  --threads 8 --out results/person1/word_swap_layers.json
python -m scripts.build_word_swap_followup
python -m scripts.build_word_swap_followup --check
```
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", type=Path, default=ENDPOINT)
    parser.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    trajectory = None
    if args.trajectory.is_file():
        trajectory = read_json(args.trajectory)
        verify_trajectory(trajectory, args.endpoint)
    report = render(read_json(args.endpoint), trajectory)
    if args.check:
        if args.out.read_text(encoding="utf-8") != report:
            raise SystemExit(f"Stale report: {args.out}")
        print(f"Verified {args.out}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8", newline="\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
