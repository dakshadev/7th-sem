"""P2: does frozen transfer degradation survive controlled low-label adaptation?

Trains A2 and C2 to 700k and 5M tokens, then fine-tunes each start plus a matched random
initialisation on 100 / 400 / 1,000 labelled AG News examples. Every cell uses the same
label subset, batch order, epoch count, optimiser and evaluation split; only the start and
label budget vary. Two adaptation modes: full fine-tuning, and top-layer-only fine-tuning.

Contract: the supervised head is trained on the low-label subset only; the held-out test
split is scored once at the end; no test-set tuning.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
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
from sklearn.metrics import accuracy_score, f1_score

from scripts.build_batches import make_batches, write_json_atomic
from scripts.run_degradation_series import (
    ARTIFACT_RECORDS,
    ARTIFACT_SEED,
    BATCH_SIZE,
    MAX_UPDATES,
    NEWS_REVISION,
    SNAPSHOTS,
    TOKENIZER,
    WIKI_REVISION,
    build_artifact,
    digest,
    read_news,
    read_wiki,
)
from scripts.run_news_adaptation import (
    EPOCHS,
    LR,
    WEIGHT_DECAY,
    NewsBatch,
    NewsClassifier,
    fit,
    low_label_rows,
    make_head,
    matched_order,
    predict,
)
from src.config import ExperimentConfig
from src.evaluate import masked_mean_pooling  # noqa: F401  (NewsClassifier imports it)
from src.masking import MaskResampler
from src.model import SmallEncoder
from src.train import StatefulBatchSequence, Trainer, run_batches, set_seed

ROOT = Path(__file__).resolve().parents[1]
ARM_CONFIGS = {"a2": ROOT / "configs" / "latent_a2_v2.json", "c2": ROOT / "configs" / "mlm_c2_v2.json"}
LABEL_BUDGETS = (25, 100, 250)  # per class -> 100, 400, 1,000 examples
SOURCE_STOPS = {"700000": 1212, "5000000": 8679}
ADAPT_BATCH = 32


def tokenize(tokenizer: Any, texts: Sequence[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device).bool()


def fresh_encoder(cfg: ExperimentConfig, seed: int, device: torch.device) -> SmallEncoder:
    set_seed(seed)
    return SmallEncoder(cfg.model).to(device)


def train_to_snapshots(
    cfg: ExperimentConfig,
    seed: int,
    batches: list[dict[str, torch.Tensor]],
    out: Path,
    stops: Sequence[int],
) -> dict[int, dict[str, torch.Tensor]]:
    trainer = Trainer(cfg)
    sequence = StatefulBatchSequence(batches)
    sampler = MaskResampler.from_config(cfg) if cfg.mask.resample_in_loop else None
    out.mkdir(parents=True, exist_ok=True)
    snapshots: dict[int, dict[str, torch.Tensor]] = {}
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
            raise ValueError(f"training ended before update {update}")
        snapshots[update] = copy.deepcopy(trainer.student.state_dict())
        (out / "checkpoint.pt").unlink(missing_ok=True)
    return snapshots


def build_batches_for(
    ids: torch.Tensor, mask: torch.Tensor, labels: Sequence[int], rows: Sequence[int]
) -> NewsBatch:
    index = torch.tensor(list(rows), device=ids.device)
    return NewsBatch(ids=ids[index], mask=mask[index], labels=torch.tensor(list(labels), device=ids.device)[index])


def adapt(
    cfg: ExperimentConfig,
    encoder_state: dict[str, torch.Tensor] | None,
    seed: int,
    device: torch.device,
    train_batch: NewsBatch,
    test_batch: NewsBatch,
    *,
    mode: str,
) -> dict[str, Any]:
    encoder = fresh_encoder(cfg, seed, device)
    if encoder_state is not None:
        encoder.load_state_dict(encoder_state)
    model = NewsClassifier(encoder, make_head(cfg.model.width, seed).to(device), list(cfg.model.special_token_ids))
    if mode == "top":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.encoder.layers[-1].parameters():
            parameter.requires_grad_(True)
        for parameter in model.head.parameters():
            parameter.requires_grad_(True)
    order = matched_order(len(train_batch.ids), EPOCHS, seed)
    counts = fit(model, train_batch, order)
    predictions = predict(model, test_batch)
    truth = test_batch.labels.tolist()
    return {
        **counts,
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, average="macro", labels=list(range(4)))),
        "predictions_sha256": digest(predictions),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", default="a2,c2")
    parser.add_argument("--seeds", default="17,43,59")
    parser.add_argument("--modes", default="full,top")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",")]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    records = 400 if args.smoke else ARTIFACT_RECORDS
    source_stops = {"700000": 2, "5000000": 4} if args.smoke else SOURCE_STOPS
    budgets = (2,) if args.smoke else LABEL_BUDGETS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.smoke and device.type != "cuda":
        raise SystemExit("Full adaptation study requires a CUDA device; use --smoke on CPU")
    torch.set_num_threads(4)
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device)}), flush=True)

    from src.data import get_bert_tokenizer

    tokenizer = get_bert_tokenizer(TOKENIZER)
    train_texts, train_labels, train_meta = read_news("train", 200 if args.smoke else 6000)
    test_texts, test_labels, test_meta = read_news("test", 100 if args.smoke else 2000)
    corpus = read_wiki("train", records)
    train_ids, train_mask = tokenize(tokenizer, train_texts, device)
    test_ids, test_mask = tokenize(tokenizer, test_texts, device)
    test_batch = build_batches_for(test_ids, test_mask, test_labels, range(len(test_texts)))

    report: dict[str, Any] = {
        "stage": "adaptation-budgets",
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
            "train": train_meta,
            "test": test_meta,
            "labels": {"per_class": list(budgets), "examples": [4 * b for b in budgets]},
            "recipe": {
                "batch_size": ADAPT_BATCH,
                "epochs": EPOCHS,
                "optimizer": "AdamW",
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "order": "matched_order(size, epochs, seed): identical batches for every arm",
                "modes": modes,
            },
            "artifact": {"records": records, "seed": ARTIFACT_SEED, "batch_size": BATCH_SIZE, "corpus_revision": WIKI_REVISION},
            "source_stops": source_stops,
            "note": "the 700k start is a snapshot inside the 5M schedule, not the archived 700k run",
        },
        "runs": [],
    }

    started = perf_counter()
    for label in arms:
        config_path = ARM_CONFIGS[label]
        base = ExperimentConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
        cfg = replace(
            base,
            run=replace(
                base.run,
                seed=seeds[0],
                device=str(device),
                token_budget=10_000_000,
                checkpoint_every_updates=MAX_UPDATES + 1,
            ),
            optimizer=replace(
                base.optimizer,
                max_updates=max(source_stops.values()),
                warmup_updates=min(base.optimizer.warmup_updates, min(source_stops.values())),
            ),
        )
        batches = build_artifact(corpus, tokenizer, cfg)
        for seed in seeds:
            trained = train_to_snapshots(
                replace(cfg, run=replace(cfg.run, seed=seed)),
                seed,
                batches,
                args.out / f"train-{label}-s{seed}",
                tuple(source_stops.values()),
            )
            # The random start is shared by both arms; record it once per seed.
            starts: dict[str, dict[str, torch.Tensor] | None] = (
                {"init": None} if label == arms[0] else {}
            )
            for budget, update in source_stops.items():
                starts[f"{label}@{budget}"] = trained[update]
            for arm, state in starts.items():
                for per_class in budgets:
                    rows = low_label_rows(list(range(len(train_labels))), train_labels, per_class)
                    low = build_batches_for(train_ids, train_mask, train_labels, rows)
                    for mode in modes:
                        key = f"{arm}-s{seed}-n{4 * per_class}-{mode}"
                        print(f"ADAPT {key}", flush=True)
                        result = adapt(cfg, state, seed, device, low, test_batch, mode=mode)
                        report["runs"].append(
                            {
                                "arm": arm,
                                "seed": seed,
                                "per_class": per_class,
                                "labels": 4 * per_class,
                                "mode": mode,
                                **result,
                            }
                        )
                        write_json_atomic(args.out / "adaptation.json", {**report, "status": "partial"})
    report.update(status="complete", elapsed_seconds=perf_counter() - started)
    write_json_atomic(args.out / "adaptation.json", report)
    print("ADAPTATION_COMPLETE " + json.dumps(len(report["runs"])), flush=True)
    return 0


def commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
