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
SST2_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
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
    # mechanism arms: J removes the EMA teacher, H and I add anti-collapse regularisers
    "j": ROOT / "configs" / "latent_j_noema.json",
    "h": ROOT / "configs" / "latent_h_vicreg.json",
    "i": ROOT / "configs" / "latent_i_barlow.json",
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


def read_sst2(
    train_limit: int, test_limit: int, revision: str = SST2_REVISION
) -> tuple[
    list[str], list[int], list[str], list[int], dict[str, Any], dict[str, Any]
]:
    """SST-2 sample from the GLUE training split, disjoint train/evaluation halves.

    The evaluation half is an internal holdout sampled from the training split; it is not the
    official GLUE validation/dev split. Metadata is recorded separately per split, each with its
    own ordered row-ID hash (a row-index hash, not a content hash).
    """
    from datasets import load_dataset

    try:
        ds = load_dataset("nyu-mll/glue", "sst2", split="train", revision=revision)
    except Exception as error:  # noqa: BLE001 - surface a clear, actionable failure
        raise RuntimeError(
            f"cannot load nyu-mll/glue config 'sst2' at pinned revision {revision!r}: {error}"
        ) from error

    labels = [int(item) for item in ds["label"]]
    if set(labels) - {0, 1}:
        raise ValueError("SST-2 labels must be binary")
    total = train_limit + test_limit
    if train_limit % 2 or test_limit % 2:
        raise ValueError("SST-2 limits must be even so each class contributes equally")
    order = stratified_indices(labels, total, SPLIT_SEED)
    counts = {0: 0, 1: 0}
    train_idx: list[int] = []
    test_idx: list[int] = []
    for index in order:
        label = labels[index]
        if counts[label] < train_limit // 2:
            train_idx.append(index)
        else:
            test_idx.append(index)
        counts[label] += 1
    if set(train_idx) & set(test_idx):
        raise ValueError("SST-2 train and evaluation rows overlap")
    if len(train_idx) != train_limit or len(test_idx) != test_limit:
        raise ValueError("SST-2 split sizes do not match the requested limits")

    def class_counts(indices: Sequence[int]) -> dict[str, int]:
        result = {0: 0, 1: 0}
        for index in indices:
            result[labels[index]] += 1
        return {str(key): value for key, value in result.items()}

    common = {
        "dataset": "nyu-mll/glue",
        "config": "sst2",
        "revision": revision,
        "source_split": "train",
        "strategy": "stratified",
        "sampling_seed": SPLIT_SEED,
        "evaluation_design": "internal holdout sampled from the SST-2 training split; "
        "not the official GLUE validation/dev split",
    }
    train_meta = {
        **common,
        "split": "train",
        "rows": len(train_idx),
        "class_counts": class_counts(train_idx),
        "row_ids_sha256": digest(train_idx),
    }
    test_meta = {
        **common,
        "split": "evaluation (internal holdout)",
        "rows": len(test_idx),
        "class_counts": class_counts(test_idx),
        "row_ids_sha256": digest(test_idx),
    }

    train_rows = ds.select(train_idx)
    test_rows = ds.select(test_idx)
    return (
        list(train_rows["sentence"]),
        list(train_rows["label"]),
        list(test_rows["sentence"]),
        list(test_rows["label"]),
        train_meta,
        test_meta,
    )


def lexical_floor(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    test_texts: Sequence[str],
    test_labels: Sequence[int],
) -> dict[str, Any]:
    """TF-IDF (1-2 gram) + logistic regression on the identical split."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True
    )
    train_matrix = vectorizer.fit_transform(list(train_texts))
    test_matrix = vectorizer.transform(list(test_texts))
    classifier = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    classifier.fit(train_matrix, list(train_labels))
    return {
        "accuracy": float(accuracy_score(test_labels, classifier.predict(test_matrix))),
        "num_features": int(train_matrix.shape[1]),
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


def mlp_probe(
    train_features: np.ndarray,
    train_labels: Sequence[int],
    test_features: np.ndarray,
    test_labels: Sequence[int],
    *,
    seed: int = 42,
) -> float:
    """Nonlinear (one hidden layer) probe on the same frozen features.

    If a nonlinear readout recovers the accuracy a linear probe loses, the information is
    still present but not linearly accessible; if it does not, the features lost information.
    """
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    test_scaled = scaler.transform(test_features)
    classifier = MLPClassifier(
        hidden_layer_sizes=(256,),
        activation="relu",
        alpha=1e-3,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=60,
        random_state=seed,
        early_stopping=False,
    )
    classifier.fit(train_scaled, np.asarray(train_labels))
    return float(classifier.score(test_scaled, np.asarray(test_labels)))


@torch.no_grad()
def token_identity(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    vocab_ids: set[int],
    *,
    max_length: int,
    device: torch.device,
) -> dict[str, float | None]:
    """Within-word vs between-word cosine of final-layer token vectors.

    The pooled probe reads one vector per sentence. This measures whether the encoder still
    places occurrences of the same word near each other at token level.
    """
    model.eval()
    per_word: dict[int, list[np.ndarray]] = {}
    for text in texts:
        encoded = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
        ids = encoded["input_ids"].to(device)
        mask = encoded["attention_mask"].bool().to(device)
        states = model(ids, mask, return_hidden_states=True).hidden_states[-1][0].cpu().numpy()
        for position, token_id in enumerate(ids[0].cpu().numpy()):
            if int(token_id) in vocab_ids:
                per_word.setdefault(int(token_id), []).append(states[position])

    def cos(left: np.ndarray, right: np.ndarray) -> float:
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        return float(left @ right / denominator) if denominator else 0.0

    within: list[float] = []
    between: list[float] = []
    representative = {word: vectors[0] for word, vectors in per_word.items() if len(vectors) > 3}
    for vectors in per_word.values():
        sample = vectors[:12]
        for i in range(len(sample)):
            for j in range(i + 1, len(sample)):
                within.append(cos(sample[i], sample[j]))
    words = list(representative)
    for i, word_a in enumerate(words):
        for word_b in words[i + 1 : i + 25]:
            between.append(cos(representative[word_a], representative[word_b]))
    return {
        "within_word_cosine": float(np.mean(within)) if within else None,
        "between_word_cosine": float(np.mean(between)) if between else None,
        "separation": (
            float(np.mean(within) - np.mean(between)) if within and between else None
        ),
    }


@torch.no_grad()
def swap_similarity(
    model: torch.nn.Module,
    tokenizer: Any,
    pairs: Sequence[dict[str, str]],
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Mean cosine between pooled representations of original and word-swapped sentences.

    Rising similarity means the encoder is becoming more invariant to the swap — the H2
    prediction. A cosine near 1.0 means the two strings are indistinguishable to it.
    """
    model.eval()
    special = set(int(item) for item in tokenizer.all_special_ids)

    def pooled(texts: Sequence[str]) -> np.ndarray:
        chunks: list[Tensor] = []
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                list(texts[start : start + batch_size]),
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            ids = encoded["input_ids"].to(device)
            attention = encoded["attention_mask"].to(device).bool()
            hidden = model(ids, attention, return_hidden_states=True).hidden_states[-1]
            chunks.append(masked_mean_pooling(hidden, attention, ids, special).cpu())
        return torch.cat(chunks).numpy()

    left = pooled([pair["text_a"] for pair in pairs])
    right = pooled([pair["text_b"] for pair in pairs])
    cosine = (left * right).sum(axis=1) / (
        np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1) + 1e-8
    )
    cut = int(0.8 * len(pairs))
    train_features = np.concatenate([left[:cut], right[:cut]])
    train_labels = np.concatenate([np.zeros(cut, dtype=int), np.ones(cut, dtype=int)])
    test_features = np.concatenate([left[cut:], right[cut:]])
    test_labels = np.concatenate(
        [np.zeros(len(pairs) - cut, dtype=int), np.ones(len(pairs) - cut, dtype=int)]
    )
    probe = probe_features(train_features, train_labels, test_features, test_labels, seed=42)
    return {
        "mean_pairwise_cosine": float(cosine.mean()),
        "fraction_above_0.99": float((cosine > 0.99).mean()),
        "probe_accuracy": float(probe["accuracy"]),
    }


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


def fit_probe(
    features: np.ndarray, labels: Sequence[int], seed: int = PROBE_SEED
) -> tuple[Any, Any]:
    """Fit the canonical scaler + logistic probe and return it (for reuse, not just scoring)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    classifier.fit(scaler.transform(features), np.asarray(labels))
    return scaler, classifier


def observe(
    trainer: Trainer,
    tokenizer: Any,
    train: tuple[Sequence[str], Sequence[int]],
    test: tuple[Sequence[str], Sequence[int]],
    cka_texts: Sequence[str],
    heldout: list[Batch],
    initial: dict[str, np.ndarray] | None,
    diagnostics: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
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
    if state is not None:
        final = f"L{cfg.layers}"
        if "probe" not in state:
            state["probe"] = fit_probe(train_features[final], train[1])
        scaler, classifier = state["probe"]
        fixed_accuracy = float(
            classifier.score(scaler.transform(test_features[final]), np.asarray(test[1]))
        )
        _, current = fit_probe(train_features[final], train[1])
        cosines = []
        for before, after in zip(classifier.coef_, current.coef_):
            denominator = float(np.linalg.norm(before) * np.linalg.norm(after))
            cosines.append(float(before @ after / denominator) if denominator else 0.0)
        observation["init_direction"] = {
            "fixed_probe_accuracy": fixed_accuracy,
            "probe_coef_cosine": float(np.mean(cosines)),
        }
    if diagnostics is not None:
        final = f"L{cfg.layers}"
        observation["diagnostics"] = {
            "mlp_accuracy": mlp_probe(
                train_features[final],
                train[1],
                test_features[final],
                test[1],
            ),
            "token_identity": token_identity(
                model,
                tokenizer,
                diagnostics["identity_texts"],
                diagnostics["vocab_ids"],
                max_length=64,
                device=trainer.device,
            ),
            "swap_similarity": swap_similarity(
                model,
                tokenizer,
                diagnostics["swap_pairs"],
                max_length=cfg.max_length,
                batch_size=64,
                device=trainer.device,
            ),
            "seconds": perf_counter() - start,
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
    diagnostics: dict[str, Any] | None = None,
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
    state: dict[str, Any] = {}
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
            trainer, tokenizer, train, test, cka_texts, heldout, initial, diagnostics, state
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", default="a2,c2,k")
    parser.add_argument("--seeds", default="17,43,59")
    parser.add_argument("--task", choices=("agnews", "sst2"), default="agnews")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="also measure a nonlinear probe, token-identity separation and swap similarity",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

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
    if args.task == "sst2":
        (
            train_texts,
            train_labels,
            test_texts,
            test_labels,
            train_meta,
            test_meta,
        ) = read_sst2(200 if args.smoke else TRAIN_LIMIT, 100 if args.smoke else TEST_LIMIT)
    else:
        train_texts, train_labels, train_meta = read_news(
            "train", 200 if args.smoke else TRAIN_LIMIT
        )
        test_texts, test_labels, test_meta = read_news(
            "test", 100 if args.smoke else TEST_LIMIT
        )
    sample = read_wiki("validation", 32 if args.smoke else VALIDATION_RECORDS)
    corpus = read_wiki("train", records)

    diagnostics = None
    if args.diagnostics:
        identity_texts = train_texts[: 200 if args.smoke else 500]
        counts: dict[int, int] = {}
        for text in identity_texts:
            for token_id in tokenizer(text)["input_ids"]:
                counts[token_id] = counts.get(token_id, 0) + 1
        vocab_ids = {
            token_id
            for token_id, _ in sorted(counts.items(), key=lambda item: -item[1])[
                : 32 if args.smoke else 150
            ]
        }
        task_path = ROOT / "results" / "person1" / "word_order_task.json"
        pairs = json.loads(task_path.read_text(encoding="utf-8"))["pairs_data"][
            : 50 if args.smoke else 400
        ]
        diagnostics = {
            "identity_texts": identity_texts,
            "vocab_ids": vocab_ids,
            "swap_pairs": pairs,
        }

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
            "task": args.task,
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
            "lexical_floor": (
                lexical_floor(train_texts, train_labels, test_texts, test_labels)
                if args.task == "sst2" and not args.smoke
                else None
            ),
            "seeds": seeds,
            "stops": list(stops),
            "max_updates": max_updates,
            "init_direction": (
                "probe fit at update 0 and applied unchanged to later snapshots; "
                "cosine between the refit and initial coefficient rows"
            ),
            "diagnostics": (
                None
                if diagnostics is None
                else {
                    "mlp": "StandardScaler + MLPClassifier(hidden 256, alpha 1e-3, 60 iters, seed 42)",
                    "token_identity": "within- vs between-word cosine of final-layer token vectors, "
                    "top-150 token ids over 500 sentences",
                    "swap_similarity": "mean pooled cosine and linear order-discrimination "
                    "accuracy over 400 original/word-swapped pairs "
                    "(results/person1/word_order_task.json; 80/20 split)",
                }
            ),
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
                diagnostics,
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
