"""Paired seed-level analysis for the SST-2 (P4) grid.

Reads one or more series artifacts, verifies they share the same split, and reports per-seed
initial-to-final changes, mean/sd, and an **exploratory** percentile interval over seed pairs.
Checkpoints from one run are not independent observations; the interval describes seed-level
variation only and is not a significance test.

Usage:
    python -m scripts.analyze_sst2_seeds --artifacts results/person1/series_sst2_3seed.json \
        --out results/person1/p4_seed_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ARMS = ("a2", "c2", "k")


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def split_fingerprint(report: dict[str, Any]) -> dict[str, Any]:
    """Fields available in this artifact; older artifacts predate independent hashes."""
    train, test = report["protocol"]["train"], report["protocol"]["test"]
    return {
        "dataset": train.get("dataset"),
        "config": train.get("config"),
        "sampling_seed": train.get("sampling_seed"),
        "train_rows": train.get("rows", train.get("train_rows")),
        "test_rows": test.get("rows", test.get("test_rows")),
        "revision": train.get("revision"),
    }


def common_fingerprint(fingerprints: list[dict[str, Any]]) -> dict[str, Any]:
    keys = set(fingerprints[0])
    for fingerprint in fingerprints[1:]:
        keys &= set(fingerprint)
    verified = {key: fingerprints[0][key] for key in sorted(keys) if fingerprints[0][key] is not None}
    for fingerprint in fingerprints[1:]:
        for key in verified:
            if fingerprint[key] != verified[key]:
                raise SystemExit(f"artifacts disagree on {key}: {verified[key]!r} vs {fingerprint[key]!r}")
    return verified


def percentile_interval(values: list[float], draws: int = 10_000, seed: int = 2026) -> list[float]:
    generator = np.random.default_rng(seed)
    sample = np.asarray(values, dtype=float)
    means = generator.choice(sample, size=(draws, len(sample)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    reports = [load(path) for path in args.artifacts]
    verified = common_fingerprint([split_fingerprint(report) for report in reports])

    runs: dict[str, dict[str, dict[str, Any]]] = {}
    for report in reports:
        for key, arm in report["arms"].items():
            label, seed = key.split("-s")
            first, final = arm["snapshots"][0], arm["snapshots"][-1]
            runs.setdefault(label, {})[seed] = {
                "initial": first["transfer"]["L4"]["accuracy"],
                "final": final["transfer"]["L4"]["accuracy"],
                "delta": final["transfer"]["L4"]["accuracy"] - first["transfer"]["L4"]["accuracy"],
                "initial_rank": first["final_layer_geometry"]["effective_rank_singular"],
                "final_rank": final["final_layer_geometry"]["effective_rank_singular"],
                "initial_identity": first["diagnostics"]["token_identity"]["separation"],
                "final_identity": final["diagnostics"]["token_identity"]["separation"],
            }

    summary: dict[str, Any] = {}
    for arm in ARMS:
        if arm not in runs:
            continue
        seeds = sorted(runs[arm], key=int)
        deltas = [runs[arm][seed]["delta"] for seed in seeds]
        summary[arm] = {
            "seeds": [int(seed) for seed in seeds],
            "per_seed": {seed: runs[arm][seed] for seed in seeds},
            "mean_delta": float(np.mean(deltas)),
            "sd_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
            "mean_initial": float(np.mean([runs[arm][s]["initial"] for s in seeds])),
            "mean_final": float(np.mean([runs[arm][s]["final"] for s in seeds])),
            "exploratory_interval": percentile_interval(deltas),
            "n_seeds": len(seeds),
        }

    report = {
        "stage": "p4-seed-analysis",
        "artifacts": [str(path) for path in args.artifacts],
        "split": verified,
        "split_check": "compared equality of every field present in all artifacts; older artifacts "
        "predate independent per-split hashes and dataset revision recording",
        "probe_seed": 42,
        "design": {
            "pairing": "conditions paired by encoder seed; probe seed fixed at 42",
            "independence": "checkpoints from one run are not independent observations",
            "interval": "2.5-97.5 percentile bootstrap over seed-level paired deltas, 10,000 draws; exploratory at this n",
        },
        "arms": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))

    print("arm  n  mean_delta  sd     interval")
    for arm, row in summary.items():
        low, high = row["exploratory_interval"]
        sd = "—" if row["sd_delta"] is None else f"{row['sd_delta']:.4f}"
        print(f"{arm}  {row['n_seeds']}  {row['mean_delta']:+.4f}  {sd}  [{low:+.4f}, {high:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
