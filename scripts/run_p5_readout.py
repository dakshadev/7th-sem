"""P5: how sensitive is the measured degradation to the downstream readout?

Trains A2, C2 and K on the SST-2-aligned schedule, snapshots at initialization, 2.5M and 5M
tokens, and evaluates the frozen L4 features with:

- probe-training budgets of 500, 2,000 and 6,000 examples (stratified subsets of the same
  canonical 6,000, drawn once and reused everywhere);
- two readout capacities: linear (StandardScaler + LogisticRegression C=1.0) and MLP
  (one hidden layer, 256 units, alpha 1e-3, 60 epochs, fixed);
- a probe-variance slice at the full budget, linear only, with probe seeds 42/43/44.

Evaluation is always the canonical 2,000-example SST-2 internal holdout. No hyperparameter is
tuned; the protocol's 1,000-example validation carve-out is therefore unused (documented as a
deviation), and every comparison keeps probe-training indices matched across checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from scripts.build_batches import write_json_atomic
from scripts.run_degradation_series import (
    ARTIFACT_RECORDS,
    ARTIFACT_SEED,
    BATCH_SIZE,
    MAX_UPDATES,
    ROOT,
    TOKENIZER,
    build_artifact,
    extract_grid,
    read_sst2,
    read_wiki,
)
from src.config import ExperimentConfig
from src.evaluate import evaluate_frozen_linear_probe
from src.model import SmallEncoder
from src.masking import MaskResampler
from src.train import StatefulBatchSequence, Trainer, run_batches, set_seed

SEEDS_DEFAULT = "17,43,59,71,89"
ARMS = {
    "a2": ROOT / "configs" / "latent_a2_v2.json",
    "c2": ROOT / "configs" / "mlm_c2_v2.json",
    "k": ROOT / "configs" / "latent_k_constant.json",
}
STOPS = (4339, 8679)
BUDGETS = (500, 2000, 6000)
VARIANCE_PROBE_SEEDS = (42, 43, 44)
PROBE_SEED = 42
TRAIN_LIMIT = 6000
TEST_LIMIT = 2000


def stratified_subset(labels: Sequence[int], size: int, seed: int = 42) -> list[int]:
    """Class-balanced positions from the canonical training half, independent of checkpoints."""
    from scripts.run_probe import stratified_indices

    return stratified_indices(list(labels), size, seed)


def mlp_scores(
    train_x: np.ndarray,
    train_y: Sequence[int],
    test_x: np.ndarray,
    test_y: Sequence[int],
    seed: int = PROBE_SEED,
) -> dict[str, float]:
    scaler = StandardScaler().fit(train_x)
    model = MLPClassifier(
        hidden_layer_sizes=(256,),
        activation="relu",
        alpha=1e-3,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=60,
        random_state=seed,
        early_stopping=False,
    ).fit(scaler.transform(train_x), np.asarray(train_y))
    predictions = model.predict(scaler.transform(test_x))
    truth = np.asarray(test_y)
    return {
        "accuracy": float((predictions == truth).mean()),
        "macro_f1": float(f1_score(truth, predictions, average="macro", labels=[0, 1])),
    }


def probe_cell(
    train_features: np.ndarray,
    train_labels: Sequence[int],
    test_features: np.ndarray,
    test_labels: Sequence[int],
    positions: Sequence[int],
    capacity: str,
    probe_seed: int,
) -> dict[str, float]:
    index = np.asarray(positions)
    if capacity == "linear":
        result = evaluate_frozen_linear_probe(
            train_features[index],
            np.asarray(train_labels)[index],
            test_features,
            np.asarray(test_labels),
            seed=probe_seed,
        )
        return {"accuracy": result["accuracy"], "macro_f1": result["macro_f1"]}
    if capacity == "mlp":
        return mlp_scores(
            train_features[index],
            np.asarray(train_labels)[index],
            test_features,
            np.asarray(test_labels),
            seed=probe_seed,
        )
    raise ValueError(f"unknown capacity {capacity!r}")


def train_and_snapshot(
    config_path: Path,
    seed: int,
    batches: list[dict[str, torch.Tensor]],
    out: Path,
    stops: Sequence[int],
    max_updates: int,
) -> dict[int, dict[str, torch.Tensor]]:
    cfg = ExperimentConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = replace(
        cfg,
        run=replace(
            cfg.run,
            seed=seed,
            device=device,
            token_budget=10_000_000,
            checkpoint_every_updates=max_updates + 1,
        ),
        optimizer=replace(
            cfg.optimizer,
            max_updates=max_updates,
            warmup_updates=min(cfg.optimizer.warmup_updates, max_updates),
        ),
    )
    set_seed(seed)
    trainer = Trainer(cfg)
    sequence = StatefulBatchSequence(batches)
    sampler = MaskResampler.from_config(cfg) if cfg.mask.resample_in_loop else None
    out.mkdir(parents=True, exist_ok=True)
    states: dict[int, dict[str, torch.Tensor]] = {
        0: copy.deepcopy(trainer.student.state_dict())
    }
    for update in stops:
        run_batches(
            trainer,
            sequence,
            out,
            segment_updates=update - trainer.counters.updates,
            data_state=sequence.state_dict,
            remask=None if sampler is None else lambda batch: sampler(dict(batch)),
        )
        if trainer.counters.updates != update:
            raise ValueError(f"arm ended before update {update}")
        states[update] = copy.deepcopy(trainer.student.state_dict())
        (out / "checkpoint.pt").unlink(missing_ok=True)
    return states


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", default="a2,c2,k")
    parser.add_argument("--seeds", default=SEEDS_DEFAULT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",")]
    records = 400 if args.smoke else ARTIFACT_RECORDS
    stops = (2, 4) if args.smoke else STOPS
    budgets = (40, 80, 200) if args.smoke else BUDGETS
    max_updates = 4 if args.smoke else MAX_UPDATES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.smoke and device.type != "cuda":
        raise SystemExit("P5 requires a CUDA device; use --smoke on CPU")
    torch.set_num_threads(int(os.environ.get("DEGRADATION_THREADS", "4")))

    from src.data import get_bert_tokenizer

    tokenizer = get_bert_tokenizer(TOKENIZER)
    train_texts, train_labels, test_texts, test_labels, train_meta, test_meta = read_sst2(
        200 if args.smoke else TRAIN_LIMIT, 100 if args.smoke else TEST_LIMIT
    )
    corpus = read_wiki("train", records)
    positions = {budget: stratified_subset(train_labels, budget) for budget in budgets}
    if budgets[-1] == len(train_texts):
        positions[budgets[-1]] = list(range(len(train_texts)))

    report: dict[str, Any] = {
        "stage": "p5-readout-sensitivity",
        "code_commit": commit(),
        "environment": {
            "python": sys.version,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "transformers": version("transformers"),
            "datasets": version("datasets"),
            "sklearn": version("scikit-learn"),
        },
        "protocol": {
            "task": "sst2",
            "train": train_meta,
            "test": test_meta,
            "budgets": list(budgets),
            "capacities": ["linear", "mlp"],
            "checkpoints": [0, *stops],
            "probe_seed": PROBE_SEED,
            "variance_probe_seeds": list(VARIANCE_PROBE_SEEDS),
            "variance_budget": budgets[-1],
            "note": "no hyperparameter tuned; the 1,000-example validation carve-out is unused",
            "artifact": {"records": records, "seed": ARTIFACT_SEED, "batch_size": BATCH_SIZE},
        },
        "rows": [],
    }

    artifacts: dict[str, list[dict[str, torch.Tensor]]] = {}
    for arm in arms:
        config_path = ARMS[arm]
        cfg = ExperimentConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
        policy = cfg.mask.policy
        if policy not in artifacts:
            artifacts[policy] = build_artifact(corpus, tokenizer, cfg)
        batches = artifacts[policy]
        for seed in seeds:
            out = args.out / f"{arm}-s{seed}"
            print(f"P5 TRAIN {arm} seed {seed}", flush=True)
            states = train_and_snapshot(config_path, seed, batches, out, stops, max_updates)
            for update, state in states.items():
                model = SmallEncoder(cfg.model).to(device)
                model.load_state_dict(state)
                model.eval()
                model.requires_grad_(False)
                train_features = extract_grid(
                    model, tokenizer, train_texts,
                    max_length=cfg.model.max_length, batch_size=64, device=device,
                    cls_layer=cfg.model.layers,
                )["L4"]
                test_features = extract_grid(
                    model, tokenizer, test_texts,
                    max_length=cfg.model.max_length, batch_size=64, device=device,
                    cls_layer=cfg.model.layers,
                )["L4"]
                for budget in budgets:
                    for capacity in ("linear", "mlp"):
                        scores = probe_cell(
                            train_features, train_labels, test_features, test_labels,
                            positions[budget], capacity, PROBE_SEED,
                        )
                        report["rows"].append({
                            "arm": arm, "encoder_seed": seed, "checkpoint": update,
                            "budget": budget, "capacity": capacity, "probe_seed": PROBE_SEED,
                            **scores,
                        })
                for probe_seed in VARIANCE_PROBE_SEEDS[1:]:
                    scores = probe_cell(
                        train_features, train_labels, test_features, test_labels,
                        positions[budgets[-1]], "linear", probe_seed,
                    )
                    report["rows"].append({
                        "arm": arm, "encoder_seed": seed, "checkpoint": update,
                        "budget": budgets[-1], "capacity": "linear", "probe_seed": probe_seed,
                        **scores,
                    })
                write_json_atomic(args.out / "p5.json", {**report, "status": "partial"})
                print(f"P5 CELL {arm} s{seed} u{update} rows={len(report['rows'])}", flush=True)
    report.update(status="complete")
    write_json_atomic(args.out / "p5.json", report)
    print("P5_COMPLETE " + json.dumps(len(report["rows"])), flush=True)
    return 0


def commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
