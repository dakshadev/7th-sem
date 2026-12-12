"""P1/P3: when and where does frozen transfer degrade under masked-latent training?

Trains each objective from update zero along the archived update schedule, snapshots the
encoder at fixed update counts, and measures at every snapshot:

- frozen linear-probe accuracy on the canonical AG News split (6,000 train / 2,000 test,
  stratified seed 42), for the embedding stack L0 and each encoder layer L1-L4 (mean pooling,
  plus CLS pooling at the final layer);
- linear CKA between each layer of the snapshot and the same layer at initialization;
- final-layer geometry (effective rank, dead dimensions);
- held-out masked-prediction loss on a fixed WikiText-103 validation sample.

Contract: frozen student, eval mode, uncorrupted inputs, probe fit on probe-train only.
Comparability: one artifact per masking policy, shared across seeds; seeds vary initialisation
(and mask draws, because `mask.resample_in_loop` is on); batch order is fixed by the artifact.
"""

from __future__ import annotations

import argparse
import hashlib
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
from torch import Tensor

from scripts.build_batches import make_batches, write_json_atomic
from scripts.run_probe import probe_features, stratified_indices
from src import data
from src.config import ExperimentConfig
from src.evaluate import (
    compute_representation_geometry,
    masked_mean_pooling,
)
from src.masking import MaskResampler
from src.train import StatefulBatchSequence, Trainer, run_batches, set_seed

ROOT = Path(__file__).resolve().parents[1]
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
NEWS_REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
TOKENIZER = "bert-base-uncased"
SPLIT_SEED = 42
PROBE_SEED = 42
TRAIN_LIMIT = 6000
TEST_LIMIT = 2000
VALIDATION_SEED = 17001
VALIDATION_RECORDS = 512
ARTIFACT_RECORDS = 90_000
ARTIFACT_SEED = 17
BATCH_SIZE = 8
MAX_UPDATES = 8679  # update count of the archived 5M-token runs
SNAPSHOTS = (128, 1212, 4339, 8679)
ARMS = {
    "a2": ROOT / "configs" / "latent_a2_v2.json",
    "c2": ROOT / "configs" / "mlm_c2_v2.json",
    "k": ROOT / "configs" / "latent_k_constant.json",
}
Batch = dict[str, Tensor]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_news(split: str, limit: int) -> tuple[list[str], list[int], dict[str, Any]]:
    """Canonical AG News sample, revision pinned, indices hashed for reproduction."""
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news", split=split, revision=NEWS_REVISION)
    labels = list(ds["label"])
    indices = stratified_indices(labels, limit, SPLIT_SEED)
    selected = ds.select(indices)
    texts, labels = list(selected["text"]), list(selected["label"])
    return texts, labels, {
        "dataset": "fancyzhx/ag_news",
        "revision": NEWS_REVISION,
        "split": split,
        "rows": len(indices),
        "strategy": "stratified",
        "sampling_seed": SPLIT_SEED,
        "row_ids_sha256": digest(indices),
        "records_sha256": digest(list(zip(texts, labels, strict=True))),
    }


def read_wiki(split: str, records: int) -> list[str]:
    from datasets import load_dataset

    stream = load_dataset(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1",
        split=split,
        streaming=True,
        revision=WIKI_REVISION,
    )
    texts: list[str] = []
    for row in stream:
        if row["text"].strip():
            texts.append(str(row["text"]))
        if len(texts) == records:
            return texts
    raise ValueError(f"WikiText {split} ended before {records} nonempty records")


def build_artifact(texts: Sequence[str], tokenizer: Any, cfg: ExperimentConfig) -> list[Batch]:
    batches, stats = make_batches(
        list(texts),
        data,
        tokenizer,
        max_length=cfg.model.max_length,
        policy=cfg.mask.policy,
        mask_ratio=cfg.mask.ratio,
        seed=ARTIFACT_SEED,
        batch_size=BATCH_SIZE,
        mean_span_length=cfg.mask.span_length,
        max_span_length=cfg.mask.max_span_length,
        corruption=cfg.mask.corruption,
        shuffle=True,
    )
    print(f"artifact[{cfg.mask.policy}]: {stats}", flush=True)
    return batches


def build_validation(texts: Sequence[str], tokenizer: Any, cfg: ExperimentConfig) -> list[Batch]:
    heldout, _ = make_batches(
        list(texts),
        data,
        tokenizer,
        max_length=cfg.model.max_length,
        policy=cfg.mask.policy,
        mask_ratio=cfg.mask.ratio,
        seed=VALIDATION_SEED,
        batch_size=8,
        mean_span_length=cfg.mask.span_length,
        max_span_length=cfg.mask.max_span_length,
        corruption=cfg.mask.corruption,
        shuffle=False,
    )
    return heldout


@torch.no_grad()
def extract_grid(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
    cls_layer: int,
) -> dict[str, np.ndarray]:
    """Mean-pooled features for L0 (embedding stack) through L4, plus CLS at cls_layer."""
    model.eval()
    special = set(int(item) for item in tokenizer.all_special_ids)
    chunks: dict[str, list[Tensor]] = {}
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        encoded = tokenizer(
            chunk,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device).bool()
        captured: list[Tensor] = []

        def hook(_module: torch.nn.Module, _args: tuple[Any, ...], output: Tensor) -> None:
            captured.append(output)

        handle = model.embedding_dropout.register_forward_hook(hook)
        try:
            states = model(ids, attention, return_hidden_states=True).hidden_states
        finally:
            handle.remove()
        if len(captured) != 1:
            raise ValueError("embedding stack hook fired more than once per forward")
        for index, state in enumerate((*captured, *states)):
            pooled = masked_mean_pooling(state, attention, ids, special)
            chunks.setdefault(f"L{index}", []).append(pooled.detach().cpu())
            if index == cls_layer:
                chunks.setdefault(f"L{index}_cls", []).append(state[:, 0, :].detach().cpu())
    return {name: torch.cat(values).numpy() for name, values in chunks.items()}


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    """Linear CKA between two representation matrices over the same examples."""
    x = left.astype(np.float64)
    y = right.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(y.T @ x, "fro") ** 2
    denominator = np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")
    return float(cross / denominator) if denominator else float("nan")


def weighted_validation_loss(trainer: Trainer, heldout: list[Batch]) -> float | None:
    values = [trainer.validate(batch) for batch in heldout]
    targets = sum(row.targets for row in values)
    if not targets:
        return None
    return float(
        sum(row.loss * row.targets for row in values if row.loss is not None) / targets
    )


def probe_series(
    features: dict[str, np.ndarray],
    train_labels: Sequence[int],
    test_features: dict[str, np.ndarray],
    test_labels: Sequence[int],
) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for name in sorted(features):
        result = probe_features(
            features[name],
            np.asarray(train_labels),
            test_features[name],
            np.asarray(test_labels),
            seed=PROBE_SEED,
        )
        scores[name] = {"accuracy": result["accuracy"], "macro_f1": result["macro_f1"]}
    return scores


def observe(
    trainer: Trainer,
    tokenizer: Any,
    train: tuple[Sequence[str], Sequence[int]],
    test: tuple[Sequence[str], Sequence[int]],
    cka_texts: Sequence[str],
    heldout: list[Batch],
    initial: dict[str, np.ndarray] | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    start = perf_counter()
    cfg = trainer.config.model
    options = {
        "max_length": cfg.max_length,
        "batch_size": 64,
        "device": trainer.device,
        "cls_layer": cfg.layers,
    }
    model = trainer.student
    train_features = extract_grid(model, tokenizer, train[0], **options)
    test_features = extract_grid(model, tokenizer, test[0], **options)
    cka_features = extract_grid(model, tokenizer, cka_texts, **options)
    scores = probe_series(train_features, train[1], test_features, test[1])
    geometry = compute_representation_geometry(train_features[f"L{cfg.layers}"][:2048])
    cka = (
        {name: 1.0 for name in cka_features}
        if initial is None
        else {name: linear_cka(cka_features[name], initial[name]) for name in cka_features}
    )
    observation = {
        "transfer": scores,
        "cka_vs_init": cka,
        "final_layer_geometry": {
            "effective_rank_singular": geometry["effective_rank_singular"],
            "effective_rank_covariance": geometry["effective_rank_covariance"],
            "dead_dimensions": geometry["dead_dimension_count"],
            "status": geometry["status"],
        },
        "validation_loss": weighted_validation_loss(trainer, heldout),
        "observation_seconds": perf_counter() - start,
    }
    return observation, cka_features


def run_arm(
    label: str,
    config_path: Path,
    seed: int,
    batches: list[Batch],
    tokenizer: Any,
    train: tuple[Sequence[str], Sequence[int]],
    test: tuple[Sequence[str], Sequence[int]],
    cka_texts: Sequence[str],
    heldout: list[Batch],
    out: Path,
    stops: tuple[int, ...],
    max_updates: int,
) -> dict[str, Any]:
    cfg = ExperimentConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = replace(
        cfg,
        run=replace(
            cfg.run,
            seed=seed,
            device=device,
            token_budget=10_000_000,  # stop on updates; the archive's budget was nominal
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
    snapshots: list[dict[str, Any]] = []
    initial: dict[str, np.ndarray] | None = None
    window: list[dict[str, Any]] = []
    for update in (0, *stops):
        if update:
            window = run_batches(
                trainer,
                sequence,
                out,
                segment_updates=update - trainer.counters.updates,
                data_state=sequence.state_dict,
                remask=None if sampler is None else lambda batch: sampler(dict(batch)),
            )[-128:]
            if trainer.counters.updates != update:
                raise ValueError(f"arm {label}/{seed} ended before update {update}")
            (out / "checkpoint.pt").unlink(missing_ok=True)
        observation, features = observe(
            trainer, tokenizer, train, test, cka_texts, heldout, initial
        )
        if initial is None:
            initial = features
        row = {
            "updates": trainer.counters.updates,
            "nonpadding_tokens": trainer.counters.nonpadding_tokens,
            "train_loss_last_window": (
                float(np.mean([w["loss"] for w in window if w["loss"] is not None]))
                if window
                else None
            ),
            **observation,
        }
        snapshots.append(row)
        print(
            "DEGRADATION_POINT "
            + json.dumps(
                {
                    "arm": label,
                    "seed": seed,
                    "updates": row["updates"],
                    "tokens": row["nonpadding_tokens"],
                    "L0": row["transfer"]["L0"]["accuracy"],
                    "L4": row["transfer"][f"L{cfg.model.layers}"]["accuracy"],
                    "val_loss": row["validation_loss"],
                }
            ),
            flush=True,
        )
        write_json_atomic(out / "series.json", {"snapshots": snapshots})
    return {"config": str(config_path.relative_to(ROOT)), "seed": seed, "snapshots": snapshots}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", default="a2,c2,k")
    parser.add_argument("--seeds", default="17,43,59")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seeds = [int(item) for item in args.seeds.split(",")]
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    records = 400 if args.smoke else ARTIFACT_RECORDS
    stops = (2, 4) if args.smoke else SNAPSHOTS
    max_updates = 4 if args.smoke else MAX_UPDATES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.smoke and device.type != "cuda" and os.environ.get("ALLOW_CPU") != "1":
        raise SystemExit("Full series requires a CUDA device; use --smoke on CPU")
    torch.set_num_threads(int(os.environ.get("DEGRADATION_THREADS", "4")))
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device": str(device),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        ),
        flush=True,
    )

    from src.data import get_bert_tokenizer

    tokenizer = get_bert_tokenizer(TOKENIZER)
    train_texts, train_labels, train_meta = read_news("train", 200 if args.smoke else TRAIN_LIMIT)
    test_texts, test_labels, test_meta = read_news("test", 100 if args.smoke else TEST_LIMIT)
    sample = read_wiki("validation", 32 if args.smoke else VALIDATION_RECORDS)
    corpus = read_wiki("train", records)

    report: dict[str, Any] = {
        "stage": "series",
        "code_commit": _commit(),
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
            "probe": "frozen linear probe: StandardScaler + LogisticRegression(C=1.0, max_iter=1000)",
            "probe_seed": PROBE_SEED,
            "pooling": "masked mean over valid, non-special tokens; L0 = embedding stack",
            "headline_layer": "L4 (mean); L4_cls reported alongside",
            "train": train_meta,
            "test": test_meta,
            "cka": "linear CKA against the same layer at update 0",
            "validation": {
                "dataset": "Salesforce/wikitext",
                "revision": WIKI_REVISION,
                "split": "validation",
                "records": len(sample),
                "mask_seed": VALIDATION_SEED,
            },
            "artifact": {
                "records": records,
                "seed": ARTIFACT_SEED,
                "batch_size": BATCH_SIZE,
                "corpus_revision": WIKI_REVISION,
                "note": "one artifact per masking policy, shared across seeds; stops on updates",
            },
            "seeds": seeds,
            "stops": list(stops),
            "max_updates": max_updates,
        },
        "arms": {},
    }

    artifacts: dict[str, list[Batch]] = {}
    validation: dict[str, list[Batch]] = {}
    for label in arms:
        cfg = ExperimentConfig.from_dict(json.loads(ARMS[label].read_text(encoding="utf-8")))
        policy = cfg.mask.policy
        if policy not in artifacts:
            artifacts[policy] = build_artifact(corpus, tokenizer, cfg)
            validation[policy] = build_validation(sample, tokenizer, cfg)
            report.setdefault("artifact_stats", {})[policy] = {
                "batches": len(artifacts[policy]),
                "nonpadding_tokens": int(
                    sum(int(b["attention_mask"].sum()) for b in artifacts[policy])
                ),
            }

    started = perf_counter()
    for label in arms:
        config_path = ARMS[label]
        cfg = ExperimentConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
        batches = artifacts[cfg.mask.policy]
        heldout = validation[cfg.mask.policy]
        for seed in seeds:
            key = f"{label}-s{seed}"
            print(f"START {key}", flush=True)
            report["arms"][key] = run_arm(
                label,
                config_path,
                seed,
                batches,
                tokenizer,
                (train_texts, train_labels),
                (test_texts, test_labels),
                sample,
                heldout,
                args.out / key,
                stops,
                max_updates,
            )
            write_json_atomic(args.out / "series.json", {**report, "status": "partial"})
    report.update(status="complete", elapsed_seconds=perf_counter() - started)
    write_json_atomic(args.out / "series.json", report)
    print("SERIES_COMPLETE " + json.dumps(sorted(report["arms"])), flush=True)
    return 0


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # pragma: no cover - offline tarball
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
