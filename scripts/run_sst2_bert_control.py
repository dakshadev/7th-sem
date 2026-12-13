"""Frozen-BERT positive control on the SST-2 split used by P4.

Frozen `google-bert/bert-base-uncased` at a pinned revision, mean pooling over valid
non-special tokens, max length 128, and the same probe as every student
(StandardScaler + LogisticRegression(C=1.0, max_iter=1000), probe seed 42). No fine-tuning and
no test-set tuning: the probe is fitted on the probe-train half only.

Usage:
    python -m scripts.run_sst2_bert_control --out results/person1/control_sst2_bert.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from scripts.build_batches import write_json_atomic
from scripts.run_degradation_series import (
    ROOT,
    SST2_REVISION,
    TOKENIZER,
    lexical_floor,
    read_sst2,
)
from src.evaluate import evaluate_frozen_linear_probe, masked_mean_pooling

BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
MODEL = "google-bert/bert-base-uncased"
PROBE_SEED = 42
MAX_LENGTH = 128


@torch.no_grad()
def features(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    special = set(int(item) for item in tokenizer.all_special_ids)
    chunks: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size],
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device).bool()
        hidden = model(input_ids=ids, attention_mask=attention).last_hidden_state
        chunks.append(masked_mean_pooling(hidden, attention, ids, special).cpu())
    return torch.cat(chunks).numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--train-limit", type=int, default=6000)
    parser.add_argument("--test-limit", type=int, default=2000)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    else:
        device = torch.device(args.device)
    started = perf_counter()

    from transformers import BertModel, BertTokenizerFast

    train_texts, train_labels, test_texts, test_labels, train_meta, test_meta = read_sst2(
        args.train_limit, args.test_limit
    )
    tokenizer = BertTokenizerFast.from_pretrained(MODEL, revision=BERT_REVISION)
    model = BertModel.from_pretrained(MODEL, revision=BERT_REVISION).to(device).eval()
    model.requires_grad_(False)
    print(
        json.dumps({"device": str(device), "train": len(train_texts), "test": len(test_texts)}),
        flush=True,
    )

    train_features = features(model, tokenizer, train_texts, device)
    test_features = features(model, tokenizer, test_texts, device)
    probe = evaluate_frozen_linear_probe(
        train_features, np.asarray(train_labels), test_features, np.asarray(test_labels),
        seed=PROBE_SEED,
    )
    floor = lexical_floor(train_texts, train_labels, test_texts, test_labels)

    report = {
        "stage": "sst2-positive-control",
        "code_commit": _commit(),
        "environment": {
            "python": sys.version,
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
            "device": str(device),
        },
        "model": {
            "id": MODEL,
            "revision": BERT_REVISION,
            "frozen": True,
            "pooling": "masked mean over valid non-special tokens",
            "max_length": MAX_LENGTH,
            "probe": "StandardScaler + LogisticRegression(C=1.0, max_iter=1000)",
            "probe_seed": PROBE_SEED,
        },
        "split": {
            "dataset": train_meta["dataset"],
            "config": train_meta["config"],
            "revision": train_meta["revision"],
            "source_split": train_meta["source_split"],
            "evaluation_design": train_meta["evaluation_design"],
            "train": train_meta,
            "test": test_meta,
        },
        "tfidf_lexical_floor": floor,
        "bert": {
            "accuracy": probe["accuracy"],
            "macro_f1": probe["macro_f1"],
            "train_samples": probe["train_samples"],
            "test_samples": probe["test_samples"],
        },
        "seconds": perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out, report)
    print("BERT_CONTROL " + json.dumps({"accuracy": probe["accuracy"], "floor": floor["accuracy"]}), flush=True)
    return 0


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
