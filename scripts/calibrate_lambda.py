"""Calibrate HYBRID-SPAN's latent loss weight on training-only batches before optimization.

Run this on a fixed, small set of **training-only** batches (never validation/test/final data)
before starting a hybrid pilot, record the emitted batch hashes, per-batch gradient norms and
chosen lambda, and set ``objective.latent_weight`` in the run config to ``chosen_lambda``.
The helper does not modify the trainer's parameters, optimizer state, counters or RNG, and no
optimizer step is taken during calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.calibration import LAMBDA_LOWER, LAMBDA_UPPER, calibrate_hybrid_weight
from src.config import load_config
from src.train import Trainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Choose hybrid latent_weight from training-only gradient norms."
    )
    parser.add_argument("--config", required=True, help="hybrid ExperimentConfig JSON")
    parser.add_argument(
        "--batches", required=True, help="training-only torch.save list[batch dict] artifact"
    )
    parser.add_argument("--output", help="optional JSON report path")
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--lower", type=float, default=LAMBDA_LOWER)
    parser.add_argument("--upper", type=float, default=LAMBDA_UPPER)
    return parser


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    if config.objective.kind != "hybrid":
        raise ValueError(
            f"config {args.config} has objective.kind={config.objective.kind!r}, not 'hybrid'"
        )
    batch_path = Path(args.batches)
    loaded = torch.load(batch_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, list) or not all(isinstance(batch, dict) for batch in loaded):
        raise ValueError("--batches must be a trusted torch list of tensor dictionaries")
    trainer = Trainer(config)
    report = calibrate_hybrid_weight(
        trainer,
        loaded,
        max_batches=args.max_batches,
        lower=args.lower,
        upper=args.upper,
    )
    report["config_path"] = str(args.config)
    report["batch_artifact"] = {
        "path": str(batch_path),
        "sha256": hashlib.sha256(batch_path.read_bytes()).hexdigest(),
    }
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary.replace(destination)
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_calibration(args)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        parser.exit(2, f"calibrate_lambda: error: {error}\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
