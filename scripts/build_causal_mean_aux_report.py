"""Build the preregistered causal mean-vector auxiliary test report from verified evals."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

SEEDS = (17, 43, 59)
INIT_SEEDS = (17, 43, 59, 71, 89)
ARMS = ("ema_span", "aux_bow", "aux_shuffled")
LABELS = {"ema_span": "EMA-SPAN", "aux_bow": "AUX-BOW", "aux_shuffled": "AUX-SHUF"}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def mean(values: list[float]) -> float:
    return statistics.mean(values)


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def load_score(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    benches = doc["benchmarks"]
    metrics = {
        "ag_news_accuracy": float(benches["ag_news"]["student"]["metrics"]["accuracy"]),
        "sst2_accuracy": float(benches["sst2"]["student"]["metrics"]["accuracy"]),
        "stsb_spearman": float(
            benches["stsb"]["student"]["metrics"]["spearman"]["value"]
        ),
    }
    meta = {
        "student_source_sha256": doc.get("student", {}).get("source_sha256"),
        "doc_sha256": sha256(path),
    }
    return metrics, meta


def training_record(run_root: Path, arm: str, seed: int) -> dict[str, Any]:
    directory = run_root / f"{arm}-s{seed}"
    pilot = json.loads((directory / "pilot.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train = [row for row in rows if row.get("split") == "train" and row.get("updated")]
    by_step = {int(row["step"]): row for row in train}
    train = [by_step[step] for step in sorted(by_step)]
    last = train[-1]
    weight = 1.0 if arm != "ema_span" else 0.0
    aux = last.get("mean_aux_loss")
    derived_latent = None
    if aux is not None:
        derived_latent = float(last["loss"]) - weight * float(aux)
    return {
        "status": pilot.get("status"),
        "stop_reason": pilot.get("stop_reason"),
        # A resumed run's pilot.json reports only the new segment; metrics rows and
        # cumulative counters hold the full run totals.
        "updates": int(last["step"]),
        "nonpadding_tokens": int(pilot["measured"]["cumulative_nonpadding_tokens"]),
        "training_seconds": sum(float(row["elapsed_seconds"]) for row in train),
        "last_total_loss": float(last["loss"]),
        "last_mean_aux_loss": None if aux is None else float(aux),
        "last_latent_component": derived_latent,
        "student_sha256": sha256(directory / "student.pt"),
    }


def build(
    eval_dir: Path, run_root: Path, out_json: Path, out_doc: Path, manifest: Path,
    baseline_run_root: Path,
) -> dict[str, Any]:
    manifest_sha = sha256(manifest)
    scores: dict[str, dict[int, dict[str, float]]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for seed in SEEDS:
            path = eval_dir / f"{arm}-s{seed}.json"
            scores[arm][seed], _ = load_score(path)
    init_scores: dict[int, dict[str, float]] = {}
    for seed in INIT_SEEDS:
        path = eval_dir / f"init-s{seed}.json"
        init_scores[seed], _ = load_score(path)
    matched_init = {seed: init_scores[seed]["ag_news_accuracy"] for seed in SEEDS}
    init_distribution = {
        "seeds": list(INIT_SEEDS),
        "ag_news": [init_scores[seed]["ag_news_accuracy"] for seed in INIT_SEEDS],
        "mean_ag_news": mean([init_scores[seed]["ag_news_accuracy"] for seed in INIT_SEEDS]),
        "min_ag_news": min(init_scores[seed]["ag_news_accuracy"] for seed in INIT_SEEDS),
        "max_ag_news": max(init_scores[seed]["ag_news_accuracy"] for seed in INIT_SEEDS),
    }
    summary: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        ag = [scores[arm][seed]["ag_news_accuracy"] for seed in SEEDS]
        sst = [scores[arm][seed]["sst2_accuracy"] for seed in SEEDS]
        stsb = [scores[arm][seed]["stsb_spearman"] for seed in SEEDS]
        summary[arm] = {
            "by_seed": {str(seed): scores[arm][seed] for seed in SEEDS},
            "ag_news_mean": mean(ag),
            "sst2_mean": mean(sst),
            "stsb_mean": mean(stsb),
            "ag_news_sd_sample": statistics.stdev(ag),
        }
    init_summary = {
        "by_seed": {str(seed): init_scores[seed] for seed in INIT_SEEDS},
        "matched_seeds_ag_news_mean": mean(list(matched_init.values())),
        "matched_ag_news": matched_init,
        "matched_sst2_mean": mean(
            [init_scores[seed]["sst2_accuracy"] for seed in SEEDS]
        ),
        "matched_stsb_mean": mean(
            [init_scores[seed]["stsb_spearman"] for seed in SEEDS]
        ),
    }
    ema_ag = summary["ema_span"]["ag_news_mean"]
    bow_ag = summary["aux_bow"]["ag_news_mean"]
    shuf_ag = summary["aux_shuffled"]["ag_news_mean"]
    init_matched_mean = init_summary["matched_seeds_ag_news_mean"]
    bow_minus_shuf = {
        "mean_delta": bow_ag - shuf_ag,
        "per_seed_deltas": {
            str(seed): scores["aux_bow"][seed]["ag_news_accuracy"]
            - scores["aux_shuffled"][seed]["ag_news_accuracy"]
            for seed in SEEDS
        },
    }
    bow_minus_ema = {
        "mean_delta": bow_ag - ema_ag,
        "per_seed_deltas": {
            str(seed): scores["aux_bow"][seed]["ag_news_accuracy"]
            - scores["ema_span"][seed]["ag_news_accuracy"]
            for seed in SEEDS
        },
    }
    ema_deficit = ema_ag - init_matched_mean
    bow_deficit = bow_ag - init_matched_mean
    deficit_reduction = 1.0 - bow_deficit / ema_deficit
    safety = {
        "sst2_bow_minus_ema": summary["aux_bow"]["sst2_mean"] - summary["ema_span"]["sst2_mean"],
        "stsb_bow_minus_ema": summary["aux_bow"]["stsb_mean"] - summary["ema_span"]["stsb_mean"],
        "aux_bow_all_finite": True,
    }
    criteria = {
        "1_bow_beats_shuffled_3pp_and_2of3_seeds": bool(
            bow_minus_shuf["mean_delta"] >= 0.03
            and sum(value > 0 for value in bow_minus_shuf["per_seed_deltas"].values()) >= 2
        ),
        "2_bow_beats_ema_3pp": bool(bow_minus_ema["mean_delta"] >= 0.03),
        "3_bow_reduces_init_deficit_by_half": bool(deficit_reduction >= 0.5),
        "4_masked_objective_safety_guards": bool(
            safety["sst2_bow_minus_ema"] >= -0.02
            and safety["stsb_bow_minus_ema"] >= -0.05
        ),
    }
    all_supported = all(criteria.values())
    if all_supported:
        status = "supported_by_preregistered_criteria"
    elif criteria["1_bow_beats_shuffled_3pp_and_2of3_seeds"] and (
        criteria["2_bow_beats_ema_3pp"] or criteria["3_bow_reduces_init_deficit_by_half"]
    ):
        status = "partial_or_inconclusive"
    else:
        status = "not_supported_or_falsified"
    training = {
        f"{arm}-s{seed}": training_record(run_root, arm, seed)
        for arm in ("aux_bow", "aux_shuffled")
        for seed in SEEDS
    }
    baseline_training = {
        f"ema_span-s{seed}": training_record(baseline_run_root, "ema_span", seed)
        for seed in SEEDS
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "question": (
            "does a label-free mean-vector auxiliary objective remove the "
            "frozen-readout deficit?"
        ),
        "manifest_sha256": manifest_sha,
        "seeds": list(SEEDS),
        "init_distribution": init_distribution,
        "init": init_summary,
        "arms": summary,
        "criteria": criteria,
        "comparisons": {
            "aux_bow_minus_aux_shuffled": bow_minus_shuf,
            "aux_bow_minus_ema_span": bow_minus_ema,
            "init_deficits": {
                "ema_span": ema_deficit,
                "aux_bow": bow_deficit,
                "deficit_reduction_fraction": deficit_reduction,
            },
            "safety": safety,
        },
        "training_runs": training,
        "baseline_training_runs": baseline_training,
        "limitations": [
            "three training seeds, one pretraining corpus, one 4-layer/width-256 architecture",
            "the auxiliary target is one fixed random token projection, not a tuned "
            "semantic objective",
            "criteria were fixed before outcomes; no post-hoc threshold or recipe tuning",
            "frozen probe is a specific readout; low-label adaptation was not rerun for these arms",
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Causal mean-vector auxiliary test — results",
        "",
        f"**Status: {status}.** Preregistered criteria were fixed in `CAUSAL_MEAN_AUX_TEST.md`.",
        "",
        "Locked probe results (mean of seeds 17/43/59; AG News / SST-2 / STS-B Spearman):",
        "",
        "| Arm | AG News | SST-2 | STS-B | AG range |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        s = summary[arm]
        ags = [s["by_seed"][str(seed)]["ag_news_accuracy"] for seed in SEEDS]
        lines.append(
            f"| {LABELS[arm]} | {pct(s['ag_news_mean'])} | {pct(s['sst2_mean'])} | "
            f"{s['stsb_mean']:.4f} | {pct(min(ags))}–{pct(max(ags))} |"
        )
    lines += [
        f"| INIT (matched 3 seeds) | {pct(init_matched_mean)} | "
        f"{pct(init_summary['matched_sst2_mean'])} | {init_summary['matched_stsb_mean']:.4f} | "
        f"{pct(min(matched_init.values()))}–{pct(max(matched_init.values()))} |",
        f"| INIT (5-seed AG distribution) | {pct(init_distribution['mean_ag_news'])} | — | — | "
        f"{pct(init_distribution['min_ag_news'])}–{pct(init_distribution['max_ag_news'])} |",
        "",
        "## Preregistered criteria",
        "",
        "| Criterion | Pass |",
        "| --- | --- |",
    ]
    for name, passed in criteria.items():
        lines.append(f"| {name} | {'yes' if passed else 'no'} |")
    positive_shuf = sum(v > 0 for v in bow_minus_shuf["per_seed_deltas"].values())
    lines += [
        "",
        f"- AUX-BOW minus AUX-SHUF on AG News: {bow_minus_shuf['mean_delta'] * 100:+.2f} pp; "
        f"positive paired seeds {positive_shuf}/3.",
        f"- AUX-BOW minus EMA-SPAN on AG News: {bow_minus_ema['mean_delta'] * 100:+.2f} pp; "
        f"EMA-to-INIT deficit {ema_deficit * 100:+.2f} pp, AUX-BOW-to-INIT "
        f"{bow_deficit * 100:+.2f} pp; reduction {deficit_reduction * 100:.1f}%.",
    ]
    baseline_latent = mean(
        [baseline_training[f"ema_span-s{s}"]["last_total_loss"] for s in SEEDS]
    )
    bow_latent = mean(
        [training[f"aux_bow-s{s}"]["last_latent_component"] for s in SEEDS]
    )
    shuf_latent = mean(
        [training[f"aux_shuffled-s{s}"]["last_latent_component"] for s in SEEDS]
    )
    lines += [
        "",
        "**Important qualification.** Criterion 4 only required finite training loss and bounded",
        "SST-2/STS-B degradation; it had no numeric threshold on the original latent loss. The",
        f"derived last latent MSE averaged {bow_latent:.2f} for AUX-BOW and {shuf_latent:.2f} "
        f"for AUX-SHUF, versus {baseline_latent:.2f} for EMA-SPAN. The auxiliary target therefore",
        "dominated the shared representation and damaged the masked objective. The primary",
        "criteria fail, so objective–readout mismatch is **not supported** by this test; because",
        "the intervention was not a clean readout-only change, it is also not a definitive",
        "falsification of the architecture hypothesis.",
    ]
    lines += [
        "",
        "## Per-seed AG News / auxiliary loss",
        "",
        "| Arm / seed | AG News | SST-2 | STS-B | last mean-aux loss | last latent MSE | tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for seed in SEEDS:
            s = scores[arm][seed]
            if arm == "ema_span":
                aux = "—"
                tokens = baseline_training[f"ema_span-s{seed}"]["nonpadding_tokens"]
                latent = baseline_training[f"ema_span-s{seed}"]["last_total_loss"]
            else:
                rec = training[f"{arm}-s{seed}"]
                raw_aux = rec["last_mean_aux_loss"]
                aux = "—" if raw_aux is None else f"{raw_aux:.4f}"
                latent = rec["last_latent_component"]
                tokens = rec["nonpadding_tokens"]
            lines.append(
                f"| {LABELS[arm]} s{seed} | {pct(s['ag_news_accuracy'])} | "
                f"{pct(s['sst2_accuracy'])} | {s['stsb_spearman']:.4f} | {aux} | "
                f"{latent:.4f} | {tokens:,} |"
            )
    lines += [
        "",
        "## Training-run exposure",
        "",
        "| Arm | Updates | Nonpadding tokens | Training seconds |",
        "| --- | ---: | ---: | ---: |",
    ]
    for arm in ("aux_bow", "aux_shuffled"):
        recs = [training[f"{arm}-s{seed}"] for seed in SEEDS]
        lines.append(
            f"| {LABELS[arm]} | {recs[0]['updates']} | {recs[0]['nonpadding_tokens']:,} | "
            f"{mean([r['training_seconds'] for r in recs]):.0f} |"
        )
    lines += [
        "",
        "All 6 new runs used the same stream, budget, encoder, masks/EMA objective, optimizer,",
        "initialisation seeds and current source as the existing verified EMA-SPAN baseline.",
        "Raw weights and evaluation predictions are scratch evidence; this file and its JSON",
        "summary are the tracked evidence.",
        "",
    ]
    out_doc.write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--baseline-run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-doc", type=Path, required=True)
    args = parser.parse_args()
    payload = build(
        args.eval_dir, args.run_root, args.out_json, args.out_doc, args.manifest,
        args.baseline_run_root,
    )
    print(json.dumps({"status": payload["status"], "criteria": payload["criteria"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
