"""P5 analysis: readout sensitivity of the endpoint degradation.

Reads one or more P5 artifacts, verifies they share the split, and reports per cell
(arm x checkpoint x budget x capacity) the mean over encoder seeds, the paired initial-to-final
change, and the probe-seed variance slice. Intervals are exploratory percentile intervals over
seed-level pairs.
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


def fingerprint(report: dict[str, Any]) -> dict[str, Any]:
    train, test = report["protocol"]["train"], report["protocol"]["test"]
    return {
        "dataset": train.get("dataset"),
        "config": train.get("config"),
        "sampling_seed": train.get("sampling_seed"),
        "train_rows": train.get("rows", train.get("train_rows")),
        "test_rows": test.get("rows", test.get("test_rows")),
        "revision": train.get("revision"),
    }


def common(fingerprints: list[dict[str, Any]]) -> dict[str, Any]:
    keys = set(fingerprints[0])
    for other in fingerprints[1:]:
        keys &= set(other)
    verified = {key: fingerprints[0][key] for key in sorted(keys) if fingerprints[0][key] is not None}
    for other in fingerprints[1:]:
        for key in verified:
            if other[key] != verified[key]:
                raise SystemExit(f"artifacts disagree on {key}: {verified[key]!r} vs {other[key]!r}")
    return verified


def interval(values: list[float], draws: int = 10_000, seed: int = 2026) -> list[float]:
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
    verified = common([fingerprint(report) for report in reports])

    rows: list[dict[str, Any]] = []
    for report in reports:
        rows.extend(report["rows"])
    budgets = sorted({row["budget"] for row in rows})
    capacities = ["linear", "mlp"]
    checkpoints = sorted({row["checkpoint"] for row in rows})
    final_update = max(checkpoints)

    cells: dict[str, Any] = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        if not arm_rows:
            continue
        seeds = sorted({row["encoder_seed"] for row in arm_rows})
        cell_summary: dict[str, Any] = {}
        for budget in budgets:
            for capacity in capacities:
                per_seed: dict[int, dict[str, float]] = {}
                for row in arm_rows:
                    if row["budget"] != budget or row["capacity"] != capacity:
                        continue
                    if row["probe_seed"] != 42:
                        continue
                    per_seed.setdefault(row["encoder_seed"], {})[row["checkpoint"]] = row["accuracy"]
                seeds_here = [seed for seed in per_seed if 0 in per_seed[seed] and final_update in per_seed[seed]]
                deltas = [per_seed[seed][final_update] - per_seed[seed][0] for seed in seeds_here]
                if not deltas:
                    continue
                cell_summary[f"{budget}-{capacity}"] = {
                    "budget": budget,
                    "capacity": capacity,
                    "n_seeds": len(seeds_here),
                    "initial_mean": float(np.mean([per_seed[s][0] for s in seeds_here])),
                    "final_mean": float(np.mean([per_seed[s][final_update] for s in seeds_here])),
                    "mean_delta": float(np.mean(deltas)),
                    "sd_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
                    "exploratory_interval": interval(deltas),
                }
        variance: dict[str, Any] = {}
        for probe_seed in sorted({row["probe_seed"] for row in arm_rows if row["capacity"] == "linear"}):
            values = [
                row["accuracy"]
                for row in arm_rows
                if row["capacity"] == "linear"
                and row["probe_seed"] == probe_seed
                and row["budget"] == max(budgets)
                and row["checkpoint"] == final_update
            ]
            if values:
                variance[str(probe_seed)] = {
                    "mean": float(np.mean(values)),
                    "n": len(values),
                }
        cells[arm] = {"seeds": seeds, "cells": cell_summary, "probe_variance_slice": variance}

    report = {
        "stage": "p5-analysis",
        "artifacts": [str(path) for path in args.artifacts],
        "split": verified,
        "design": "paired by encoder seed; checkpoints from one run are not independent; intervals exploratory",
        "arms": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))

    for arm, data in cells.items():
        print(f"\n{arm} (n={len(data['seeds'])})")
        for key, cell in sorted(data["cells"].items(), key=lambda item: (item[1]["budget"], item[1]["capacity"])):
            low, high = cell["exploratory_interval"]
            print(f"  budget {cell['budget']:>5} {cell['capacity']:>6}  "
                  f"init {cell['initial_mean']:.4f} -> final {cell['final_mean']:.4f}  "
                  f"delta {cell['mean_delta']:+.4f}  [{low:+.4f}, {high:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
