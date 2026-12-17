# ruff: noqa: E501
"""Assemble the three-track locked-transfer results from verified scratch evaluations.

Every reported metric is read from an evaluator JSON whose independent verifier passed. The
student weights and raw predictions stay in scratch; this generator writes a compact evidence
JSON and a prose results report into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

VARIANTS = (
    ("EMA-SPAN", "ema_span"),
    ("MLM-SPAN", "mlm_span"),
    ("HYBRID-SPAN", "hybrid_span"),
    ("DT-RAND", "distill_random"),
    ("DT-PT", "distill_pretrained"),
    ("SC-DROP", "sc_drop"),
    ("SC-MASK", "sc_mask"),
)
SEEDS = (17, 43, 59)
LEXICAL_AG = 0.875
LEXICAL_SST2 = 0.7190366972477065
LEXICAL_STSB = 0.6071257823526156


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(label: str, eval_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = eval_dir / f"{label}.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing verified evaluation: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    verify_path = eval_dir / f"{label}.verification.json"
    verify = json.loads(verify_path.read_text(encoding="utf-8"))
    if verify.get("status") != "passed":
        raise ValueError(f"verification did not pass for {label}: {verify_path}")
    if verify.get("inputs", {}).get("predictions_sha256") != sha256(path):
        raise ValueError(f"verification input hash does not match {path}")
    return doc, verify


def get_metrics(doc: dict[str, Any]) -> dict[str, float]:
    ag = doc["benchmarks"]["ag_news"]["student"]["metrics"]["accuracy"]
    sst = doc["benchmarks"]["sst2"]["student"]["metrics"]["accuracy"]
    raw_spear = doc["benchmarks"]["stsb"]["student"]["metrics"]["spearman"]
    if not raw_spear.get("defined"):
        raise ValueError("STSb Spearman is undefined")
    return {"ag_news_accuracy": float(ag), "sst2_accuracy": float(sst),
            "stsb_spearman": float(raw_spear["value"])}


def training_record(variant_key: str, seed: int, run_root: Path) -> dict[str, Any]:
    out = run_root / f"{variant_key}-s{seed}"
    pilot_path = out / "pilot.json"
    metadata_path = out / "metadata.json"
    student_path = out / "student.pt"
    if not student_path.is_file():
        raise FileNotFoundError(f"missing student export: {student_path}")
    record: dict[str, Any] = {
        "run_dir": str(out), "student_sha256": sha256(student_path),
    }
    if pilot_path.is_file():
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        measured = pilot["measured"]
        record.update({
            "status": pilot.get("status"), "stop_reason": pilot.get("stop_reason"),
            "updates": measured["updates"], "nonpadding_tokens": measured["nonpadding_tokens"],
            "training_seconds": measured["step_seconds"],
        })
        if pilot.get("status") != "completed" or pilot.get("stop_reason") != "budget":
            raise ValueError(f"run not complete at budget: {out}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        record["device"] = metadata.get("device")
        record["hardware"] = metadata.get("hardware")
        record["teacher"] = metadata.get("teacher")
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        counters = metadata["counters"]
        lifecycle = metadata["lifecycle"]
        if lifecycle.get("status") != "completed" or lifecycle.get("stop_reason") != "budget":
            raise ValueError(f"contrastive run not complete at budget: {out}")
        record.update({
            "status": lifecycle.get("status"), "stop_reason": lifecycle.get("stop_reason"),
            "updates": counters["updates"], "nonpadding_tokens": counters["nonpadding_tokens"],
            "training_seconds": counters["training_seconds"],
        })
        record["device"] = metadata.get("device")
        record["hardware"] = metadata.get("hardware")
        record["teacher"] = None
    record["smoke_or_pilot_only"] = False
    return record


def direction_count(left_by_seed: dict[int, float], right_by_seed: dict[int, float]) -> int:
    return sum(left_by_seed[s] > right_by_seed[s] for s in SEEDS)


def track_verdict(
    delta_cells: list[dict[str, Any]], *, threshold: float | None
) -> dict[str, Any]:
    if threshold is None:
        return {"status": "descriptive_only", "criteria": delta_cells}
    ok = all(cell["mean_delta"] >= threshold and cell["positive_seeds"] >= 2 for cell in delta_cells)
    return {"status": "threshold_met" if ok else "not_met", "criteria": delta_cells}


def build(
    eval_dir: Path, run_root: Path, out_json: Path, out_doc: Path, baselines_path: Path,
    manifest_path: Path, adapt_dir: Path | None = None, adapt_verification: Path | None = None,
) -> dict[str, Any]:
    baseline = json.loads(baselines_path.read_text(encoding="utf-8"))
    lexical = {}
    for name in ("ag_news", "sst2", "stsb"):
        entry = baseline["benchmarks"][name]["lexical_baseline"]
        lexical[name] = entry["variants"][entry["primary_variant"]]["metrics"]
    results: dict[str, dict[int, dict[str, float]]] = {}
    seeds_meta: dict[str, dict[int, dict[str, Any]]] = {}
    student_parameters: int | None = None
    for _, key in [("INIT", "init")] + list(VARIANTS):
        results[key] = {}
        for seed in SEEDS:
            label = f"{key}-s{seed}"
            if key == "init":
                path = eval_dir / f"{label}.json"
                verify_path = eval_dir / f"{label}.verification.json"
                if not path.is_file() or not verify_path.is_file():
                    raise FileNotFoundError(f"missing init evaluation {label}")
                doc = json.loads(path.read_text(encoding="utf-8"))
                verify = json.loads(verify_path.read_text(encoding="utf-8"))
                if verify.get("status") != "passed" or verify["inputs"]["predictions_sha256"] != sha256(path):
                    raise ValueError(f"init evaluation not verified: {label}")
                metrics = get_metrics(doc)
                source_sha = doc["student"]["source_sha256"]
            else:
                doc, verify = load(label, eval_dir)
                metrics = get_metrics(doc)
                source_sha = doc["student"]["source_sha256"]
                training = training_record(key, seed, run_root)
                if source_sha != training["student_sha256"]:
                    raise ValueError(f"student hash mismatch for {label}")
                seeds_meta[label] = {**training, "source_sha256": source_sha}
            student_params = int(doc["student"]["parameters"])
            if student_parameters is None:
                student_parameters = student_params
            elif student_parameters != student_params:
                raise ValueError(f"student parameter count differs for {label}")
            results[key][seed] = metrics

    summaries: dict[str, Any] = {}
    for _, key in [("INIT", "init")] + list(VARIANTS):
        per_seed = results[key]
        summaries[key] = {
            "by_seed": {str(seed): per_seed[seed] for seed in SEEDS},
            "mean": {metric: mean(per_seed[s][metric] for s in SEEDS)
                     for metric in ("ag_news_accuracy", "sst2_accuracy", "stsb_spearman")},
            "sd": {},
        }
        for metric in ("ag_news_accuracy", "sst2_accuracy", "stsb_spearman"):
            values = [per_seed[s][metric] for s in SEEDS]
            summaries[key]["sd"][metric] = float(
                (sum((v - mean(values)) ** 2 for v in values) / len(values)) ** 0.5
            )

    def delta(target: str, reference: str, metric: str) -> dict[str, Any]:
        t, r = results[target], results[reference]
        diffs = {s: t[s][metric] - r[s][metric] for s in SEEDS}
        return {"comparison": f"{target} minus {reference} on {metric}",
                "metric": metric, "mean_delta": mean(diffs.values()),
                "by_seed": {str(s): diffs[s] for s in SEEDS},
                "positive_seeds": direction_count(
                    {s: t[s][metric] for s in SEEDS}, {s: r[s][metric] for s in SEEDS}
                )}

    track_a = {
        "primary_metric": "sst2_accuracy", "threshold_pp": 5.0,
        **track_verdict(
            [delta("distill_pretrained", "distill_random", "sst2_accuracy"),
             delta("distill_pretrained", "init", "sst2_accuracy")], threshold=0.05
        ),
    }
    track_b = {
        "primary_metric": "ag_news_accuracy", "threshold_pp": 3.0,
        **track_verdict(
            [delta("hybrid_span", "ema_span", "ag_news_accuracy"),
             delta("hybrid_span", "mlm_span", "ag_news_accuracy"),
             delta("hybrid_span", "init", "ag_news_accuracy")], threshold=0.03
        ),
    }
    semantic_checks = []
    for arm in ("sc_drop", "sc_mask"):
        semantic_checks.append({
            "arm": arm,
            "delta_vs_init": delta(arm, "init", "stsb_spearman"),
            "delta_vs_ema": delta(arm, "ema_span", "stsb_spearman"),
            "mean_vs_lexical": summaries[arm]["mean"]["stsb_spearman"] - lexical["stsb"]["spearman"]["value"],
        })
    track_c = {
        "primary_metric": "stsb_spearman", "threshold_abs": 0.05,
        "semantic_checks": semantic_checks,
        "masking_minus_dropout": delta("sc_mask", "sc_drop", "stsb_spearman"),
        "threshold_status_each_arm": {
            check["arm"]: ("threshold_met" if (
                check["delta_vs_init"]["mean_delta"] >= 0.05
                and check["delta_vs_ema"]["mean_delta"] >= 0.05
                and check["delta_vs_init"]["positive_seeds"] >= 2
                and check["delta_vs_ema"]["positive_seeds"] >= 2
                and check["mean_vs_lexical"] > 0
            ) else "not_met")
            for check in semantic_checks
        },
    }
    if any(v == "threshold_met" for v in track_c["threshold_status_each_arm"].values()):
        track_c["status"] = "threshold_met"
    else:
        track_c["status"] = "not_met"
    training_audit = {
        k: v for k, v in seeds_meta.items()
    }
    adaptation: dict[str, Any] | None = None
    if adapt_dir is not None and adapt_verification is not None:
        verification = json.loads(adapt_verification.read_text(encoding="utf-8"))
        if verification.get("status") != "passed":
            raise ValueError("adaptation verification did not pass")
        settings: dict[str, Any] = {}
        for key, filename in (
            ("ag_news_400", "ag_news-400.json"),
            ("sst2_400", "sst2-400.json"),
            ("sst2_100", "sst2-100.json"),
        ):
            path = adapt_dir / filename
            report = json.loads(path.read_text(encoding="utf-8"))
            path_sha = sha256(path)
            if verification.get("files_sha256", {}).get(filename) not in (None, path_sha):
                raise ValueError(f"adaptation verification hash mismatch for {filename}")
            by_start: dict[str, Any] = {}
            for start in sorted({run["start_label"] for run in report["runs"]}):
                rows = [run for run in report["runs"] if run["start_label"] == start]
                by_start[start] = {
                    "by_seed": {str(run["seed"]): run["accuracy"] for run in rows},
                    "mean_accuracy": mean(run["accuracy"] for run in rows),
                }
            for start in by_start:
                per_seed_deltas = {
                    seed: by_start[start]["by_seed"][seed] - by_start["INIT"]["by_seed"][seed]
                    for seed in by_start[start]["by_seed"]
                }
                by_start[start]["delta_vs_init"] = mean(per_seed_deltas.values())
                by_start[start]["positive_seeds_vs_init"] = sum(
                    value > 0 for value in per_seed_deltas.values()
                )
            settings[key] = {
                "task": report["task"], "label_budget": report["label_budget"],
                "labels_per_class": report["labels_per_class"],
                "seeds": [int(seed) for seed in sorted({run["seed"] for run in report["runs"]})],
                "starts": by_start, "report_sha256": path_sha, "status": report["status"],
            }
        adaptation = {
            "verification_status": verification["status"],
            "checks_run": verification["checks_run"],
            "checks_passed": verification["checks_passed"],
            "settings": settings,
        }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "verified",
        "manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
        "baselines_path": str(baselines_path), "baselines_sha256": sha256(baselines_path),
        "lexical_baselines": lexical,
        "student_parameters": student_parameters,
        "seeds": list(SEEDS),
        "variants": summaries,
        "tracks": {"A": track_a, "B": track_b, "C": track_c},
        "adaptation": adaptation,
        "training_runs": training_audit,
        "eval_files_sha256": {
            f"{key}-s{seed}.json": sha256(eval_dir / f"{key}-s{seed}.json")
            for _, key in [("INIT", "init")] + list(VARIANTS)
            for seed in SEEDS
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_doc.parent.mkdir(parents=True, exist_ok=True)
    out_doc.write_text(render_doc(payload), encoding="utf-8")
    return payload


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def render_doc(payload: dict[str, Any]) -> str:
    lines = [
        "<!-- Generated by scripts/build_transfer_report.py; do not edit by hand. -->",
        "# Three-track transfer results",
        "",
        "Status: **verified** from the locked evaluation JSONs and independent verifier outputs.",
        "All scores are frozen clean-input readouts on the pinned evaluation manifests; seeds are",
        "17, 43 and 59 (paired model seeds), with means over three seeds. Raw weights and prediction",
        "files stay in scratch; hashes are in `results/person1/transfer_results.json`.",
        "",
        "## Headline tables",
        "",
        "| Model | AG News acc | SST-2 acc | STS-B Spearman |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, key in [("INIT (untrained)", "init")] + list(VARIANTS):
        m = payload["variants"][key]["mean"]
        lines.append(f"| {label} | {pct(m['ag_news_accuracy'])} | {pct(m['sst2_accuracy'])} | {m['stsb_spearman']:.4f} |")
    lex = payload["lexical_baselines"]
    lines += [
        f"| TF-IDF lexical (full text) | {pct(float(lex['ag_news']['accuracy']))} | "
        f"{pct(float(lex['sst2']['accuracy']))} | {float(lex['stsb']['spearman']['value']):.4f} |",
        "",
        "## Training exposure and compute",
        "",
        f"All 21 main runs completed at the nominal budget; the student has {payload['student_parameters']:,}",
        "parameters and inference does not change across arms. Hardware was a local RTX 4070 Laptop",
        "GPU (8 GB) in fp32, two jobs per GPU. Wall-clock includes shared-GPU contention or host",
        "stalls in a few runs, so exposure counts are the cleaner matched quantity, not timings.",
        "",
        "| Model | Updates/run | Nonpadding tokens/run | Training seconds (mean; range) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, key in list(VARIANTS):
        records = [payload["training_runs"][f"{key}-s{seed}"] for seed in payload["seeds"]]
        seconds = [r["training_seconds"] for r in records]
        lines.append(
            f"| {label} | {records[0]['updates']:.0f} | {records[0]['nonpadding_tokens']:,} | "
            f"{mean(seconds):.0f}; {min(seconds):.0f}–{max(seconds):.0f} |"
        )
    lines += [
        "",
        "## Per-seed scores",
        "",
        "| Model | Seed | AG News | SST-2 | STS-B Spearman |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, key in [("INIT", "init")] + list(VARIANTS):
        for seed in payload["seeds"]:
            row = payload["variants"][key]["by_seed"][str(seed)]
            lines.append(f"| {label} | {seed} | {pct(row['ag_news_accuracy'])} | "
                         f"{pct(row['sst2_accuracy'])} | {row['stsb_spearman']:.4f} |")
    lines += ["", "## Registered decisions", ""]
    for name, track in payload["tracks"].items():
        lines.append(f"### Track {name}")
        lines.append("")
        if name == "A":
            lines.append(f"Primary: frozen SST-2 accuracy; threshold = at least 5 percentage points "
                         f"over DT-RAND and INIT, positive in at least 2 of 3 paired seeds. "
                         f"**Status: {track['status']}**.")
            for c in track["criteria"]:
                lines.append(f"- {c['comparison']}: mean delta {c['mean_delta'] * 100:+.2f} pp; "
                             f"positive seeds {c['positive_seeds']}/3.")
        elif name == "B":
            lines.append(f"Primary: frozen AG News accuracy; threshold = at least 3 percentage points "
                         f"over EMA-SPAN, MLM-SPAN and INIT, positive in at least 2 of 3 paired seeds. "
                         f"**Status: {track['status']}**.")
            for c in track["criteria"]:
                lines.append(f"- {c['comparison']}: mean delta {c['mean_delta'] * 100:+.2f} pp; "
                             f"positive seeds {c['positive_seeds']}/3.")
        else:
            lines.append("Primary: frozen STS-B Spearman; each contrastive arm must gain at least "
                         "0.05 over INIT and EMA-SPAN, be positive in at least 2 of 3 seeds for both, "
                         "and beat the TF-IDF lexical baseline. "
                         f"**Status: {track['status']}**.")
            for check in track["semantic_checks"]:
                arm = check["arm"]
                d1 = check["delta_vs_init"]
                d2 = check["delta_vs_ema"]
                lines.append(f"- {arm} vs INIT: {d1['mean_delta']:+.4f} Spearman "
                             f"(positive seeds {d1['positive_seeds']}/3); vs EMA-SPAN: "
                             f"{d2['mean_delta']:+.4f} (positive seeds {d2['positive_seeds']}/3); "
                             f"mean vs lexical: {check['mean_vs_lexical']:+.4f}; "
                             f"threshold: {track['threshold_status_each_arm'][arm]}.")
            md = track["masking_minus_dropout"]
            lines.append(f"- SC-MASK minus SC-DROP: {md['mean_delta']:+.4f} Spearman "
                         f"(positive seeds {md['positive_seeds']}/3; descriptive only).")
        lines.append("")
    adaptation = payload.get("adaptation")
    if adaptation is not None:
        lines += [
            "## Secondary low-label adaptation",
            "",
            "Descriptive only, not part of the primary thresholds. Full fine-tuning used the locked",
            "balanced label subset, five epochs, the same optimizer/batch size and seed-specific head",
            "initialization. Accuracy is on the locked evaluation split. Independent adaptation",
            f"verification passed {adaptation['checks_passed']}/{adaptation['checks_run']} checks.",
            "",
            "| Task / labels | Start | Mean accuracy | Delta vs INIT (pp) | Positive seeds |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for label, key in (
            ("AG News 400", "ag_news_400"), ("SST-2 400", "sst2_400"), ("SST-2 100", "sst2_100")
        ):
            setting = adaptation["settings"][key]
            for start in sorted(setting["starts"]):
                entry = setting["starts"][start]
                lines.append(
                    f"| {label} | {start} | {pct(entry['mean_accuracy'])} | "
                    f"{entry['delta_vs_init'] * 100:+.2f} | {entry['positive_seeds_vs_init']}/3 |"
                )
        lines.append("")
    lines += [
        "## Scope and limitations",
        "",
        "- Track A is an explicitly separate frozen-teacher distillation extension; the student",
        "  never received BERT weights. DT-RAND and DT-PT differ only in the teacher initialization.",
        "- The common WikiText stream uses pinned raw files, drops blank/headings/duplicates, retains",
        "  68,384 ordered records / 6.50M tokens for seeding per-seed masks, and stops each run at the",
        "  first batch crossing the nominal 5.0M-token budget. All runs used local RTX 4070 8 GB fp32.",
        "- Secondary low-label adaptation was run descriptively on a fixed start list and the locked",
        "  label budgets; it was not used to choose the frozen primary thresholds.",
        "  The optional external STS-B sentence-encoder baseline remains explicitly not_run.",
        "- Training-only weight calibration for HYBRID-SPAN used eight fixed seed-17 batches; no",
        "  final-test labels were used to select a weight, policy or primary metric.",
        "",
        "## Reproduction anchors",
        "",
        f"- Manifest SHA-256: `{payload['manifest']['sha256']}`",
        f"- Baseline JSON SHA-256: `{payload['baselines_sha256']}`",
        "- Source hash map and per-seed training records: `results/person1/transfer_results.json`",
        "- Runner: `python -m scripts.run_transfer_eval_batch ...` (scratch paths are in the report JSON).",
        "- Rebuild this file: `python -m scripts.build_transfer_report --eval-dir ... --run-root ...`.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("results/person1/transfer_results.json"))
    parser.add_argument("--out-doc", type=Path, default=Path("docs/TRANSFER_RESULTS.md"))
    parser.add_argument("--baselines", type=Path, default=Path("results/person1/transfer_baselines.json"))
    parser.add_argument("--manifest", type=Path, default=Path("results/person1/transfer_eval_manifest.json"))
    parser.add_argument("--adapt-dir", type=Path)
    parser.add_argument("--adapt-verification", type=Path)
    args = parser.parse_args()
    payload = build(args.eval_dir, args.run_root, args.out_json, args.out_doc, args.baselines, args.manifest,
                    args.adapt_dir, args.adapt_verification)
    print(json.dumps({"status": payload["status"], "variants": list(payload["variants"]),
                      "tracks": {k: v["status"] for k, v in payload["tracks"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
