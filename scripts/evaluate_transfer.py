"""Locked three-benchmark transfer evaluation for frozen student exports.

The evaluator reads ``results/person1/transfer_eval_manifest.json`` (or any manifest with
the same schema), verifies parquet SHA-256s and ordered row IDs/labels/text hashes, encodes
clean texts with the pinned tokenizer and masked mean pooling, fits the fixed
StandardScaler + LogisticRegression probe on probe-fit rows only, scores AG News, SST-2 and
STS-B, and writes a JSON evidence file with per-prediction rows, metrics and grouped
bootstrap intervals. TF-IDF lexical baselines run on the identical rows, including a
matched 128-token truncation derived from tokenizer offsets.

Raw parquet files are supplied through ``--data-root`` in the canonical layout written in
the manifest's parquet ``filename`` fields; nothing raw is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import evaluate_frozen_linear_probe, masked_mean_pooling
from src.train import load_exported_student

CLASSIFICATION_BENCHMARKS = ("ag_news", "sst2")
REGRESSION_BENCHMARKS = ("stsb",)
ALL_BENCHMARKS = ("ag_news", "sst2", "stsb")
LEXICAL_VARIANTS = ("matched_128", "full_text")
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_list_digest(values: list[Any]) -> str:
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def pair_text_digest(pairs: list[tuple[str, str]]) -> str:
    return json_list_digest([[a, b] for a, b in pairs])


def text_digest(texts: list[str]) -> str:
    return json_list_digest(texts)


# ---------------------------------------------------------------------------
# Metrics (shared with the independent verifier only by specification, not import)
# ---------------------------------------------------------------------------


def classification_metrics(
    labels: np.ndarray | list[int],
    predictions: np.ndarray | list[int],
    n_classes: int,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape:
        raise ValueError("labels and predictions must have matching 1-D shapes")
    if y_true.size == 0:
        raise ValueError("cannot score an empty prediction vector")
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    if y_true.min() < 0 or y_true.max() >= n_classes:
        raise ValueError("labels outside [0, n_classes)")
    if y_pred.min() < 0 or y_pred.max() >= n_classes:
        raise ValueError("predictions outside [0, n_classes)")
    flat = y_true * n_classes + y_pred
    confusion = np.bincount(flat, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    per_class = []
    f1s = []
    for label in range(n_classes):
        true_positive = int(confusion[label, label])
        false_positive = int(confusion[:, label].sum() - true_positive)
        false_negative = int(confusion[label, :].sum() - true_positive)
        support = int(confusion[label, :].sum())
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = 2 * true_positive / denominator if denominator else 0.0
        f1s.append(f1)
        per_class.append(
            {
                "label": label,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": support,
            }
        )
    majority = float(confusion.sum(axis=1).max() / y_true.size)
    return {
        "n": int(y_true.size),
        "num_classes": int(n_classes),
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean(f1s)),
        "majority_baseline": majority,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def _correlation(value: float | None, reason: str | None = None) -> dict[str, Any]:
    return {
        "value": None if value is None or not np.isfinite(value) else float(value),
        "defined": value is not None and bool(np.isfinite(value)),
        "reason": reason,
    }


def regression_metrics(
    labels: np.ndarray | list[float],
    predictions: np.ndarray | list[float],
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.float64)
    y_pred = np.asarray(predictions, dtype=np.float64)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape:
        raise ValueError("labels and predictions must have matching 1-D shapes")
    if y_true.size == 0:
        raise ValueError("cannot score an empty prediction vector")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("non-finite labels or predictions")
    reason = None
    if y_true.size < 2:
        reason = "insufficient_samples"
    else:
        constant_true = bool(np.all(y_true == y_true[0]))
        constant_pred = bool(np.all(y_pred == y_pred[0]))
        if constant_true and constant_pred:
            reason = "constant_true_scores_and_constant_predictions"
        elif constant_true:
            reason = "constant_true_scores"
        elif constant_pred:
            reason = "constant_predictions"
    if reason is not None:
        undefined = _correlation(None, reason)
        return {
            "n": int(y_true.size),
            "spearman": dict(undefined),
            "pearson": dict(undefined),
        }

    from scipy.stats import pearsonr, spearmanr

    spearman = float(spearmanr(y_true, y_pred).statistic)
    pearson = float(pearsonr(y_true, y_pred).statistic)
    return {
        "n": int(y_true.size),
        "spearman": _correlation(spearman, None),
        "pearson": _correlation(pearson, None),
    }


# ---------------------------------------------------------------------------
# Text truncation and lexical baselines
# ---------------------------------------------------------------------------


def truncate_texts_with_tokenizer(
    tokenizer: Any,
    texts: list[str],
    *,
    max_length: int,
) -> list[str]:
    """Return text prefixes whose retained tokens are exactly the truncated token set.

    Tokenize once with offsets and special-token masks, drop special-token positions, and
    slice the original text at the maximum end offset of retained tokens. This keeps the
    lexical input aligned with what a max_length student pass actually sees.
    """
    if not texts:
        return []
    if max_length < 2:
        raise ValueError("max_length must leave room for special tokens")
    encoded = tokenizer(
        list(texts),
        max_length=max_length,
        truncation=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        add_special_tokens=True,
    )
    offsets_batch = encoded["offset_mapping"]
    masks_batch = encoded["special_tokens_mask"]
    ids_batch = encoded["input_ids"]
    special_ids = {int(item) for item in tokenizer.all_special_ids}
    truncated: list[str] = []
    for text, offsets, special_mask, input_ids in zip(
        texts, offsets_batch, masks_batch, ids_batch, strict=True
    ):
        boundary = 0
        for offsets_item, special_item, token_id in zip(
            offsets, special_mask, input_ids, strict=True
        ):
            start, end = int(offsets_item[0]), int(offsets_item[1])
            del start
            if bool(special_item) or int(token_id) in special_ids:
                continue
            if end > boundary:
                boundary = end
        truncated.append(text[:boundary])
    return truncated


def _fit_lexical_classifier(
    fit_texts: list[str],
    fit_labels: list[int],
    eval_texts: list[str],
    *,
    seed: int,
    n_classes: int,
) -> tuple[Any, Any, np.ndarray, np.ndarray, float, np.ndarray]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    started = time.perf_counter()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True,
        lowercase=True,
    )
    fit_matrix = vectorizer.fit_transform(fit_texts)
    eval_matrix = vectorizer.transform(eval_texts)
    classifier = LogisticRegression(
        C=1.0, max_iter=1000, random_state=seed, solver="lbfgs"
    )
    classifier.fit(fit_matrix, fit_labels)
    raw_probabilities = classifier.predict_proba(eval_matrix)
    classes = [int(item) for item in classifier.classes_]
    probabilities = np.zeros((len(eval_texts), n_classes), dtype=np.float64)
    for column, label in enumerate(classes):
        probabilities[:, label] = raw_probabilities[:, column]
    predictions = classifier.predict(eval_matrix).astype(np.int64)
    confidence = probabilities[np.arange(len(eval_texts)), predictions]
    elapsed = time.perf_counter() - started
    return vectorizer, classifier, predictions, confidence, elapsed, probabilities


def _lexical_classification_variant(
    fit_texts: list[str],
    fit_labels: list[int],
    eval_texts: list[str],
    eval_labels: list[int],
    eval_row_ids: list[int],
    eval_group_ids: list[int],
    *,
    seed: int,
    n_classes: int,
    bootstrap_resamples: int,
    truncation_info: str,
) -> dict[str, Any]:
    vectorizer, classifier, predictions, confidence, elapsed, probabilities = (
        _fit_lexical_classifier(
            fit_texts,
            fit_labels,
            eval_texts,
            seed=seed,
            n_classes=n_classes,
        )
    )
    metrics = classification_metrics(eval_labels, predictions, n_classes)
    bootstrap = bootstrap_classification(
        eval_labels,
        predictions,
        None,
        eval_group_ids,
        seed=seed,
        resamples=bootstrap_resamples,
        n_classes=n_classes,
    )
    prediction_rows = [
        {
            "row_id": int(row_id),
            "label": int(label),
            "prediction": int(prediction),
            "score": float(score),
            "probabilities": [float(value) for value in probs],
        }
        for row_id, label, prediction, score, probs in zip(
            eval_row_ids,
            eval_labels,
            predictions,
            confidence,
            probabilities,
            strict=True,
        )
    ]
    return {
        "model": "TF-IDF (word 1-2 grams, min_df=2, sublinear_tf) + logistic regression",
        "truncation": truncation_info,
        "fit_on": "probe_fit rows only; evaluation rows scored once",
        "vectorizer_params": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_features": 200_000,
            "sublinear_tf": True,
            "lowercase": True,
        },
        "classifier_params": {
            "C": 1.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": seed,
        },
        "num_features": int(len(vectorizer.vocabulary_)),
        "fit_seconds": float(elapsed),
        "metrics": metrics,
        "bootstrap": bootstrap,
        "predictions": prediction_rows,
    }


def _order_groups(group_ids: list[Any]) -> list[list[int]]:
    groups: dict[Any, list[int]] = {}
    for index, group in enumerate(group_ids):
        groups.setdefault(group, []).append(index)
    return list(groups.values())


def _bootstrap_indices(
    groups: list[list[int]],
    *,
    seed: int,
    resamples: int,
) -> list[np.ndarray]:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if not groups:
        raise ValueError("bootstrap requires at least one group")
    rng = np.random.default_rng(seed)
    samples: list[np.ndarray] = []
    n_groups = len(groups)
    for _ in range(resamples):
        chosen = rng.integers(0, n_groups, size=n_groups)
        indices = [row for group_index in chosen for row in groups[int(group_index)]]
        samples.append(np.asarray(indices, dtype=np.int64))
    return samples


def _summarize_bootstrap(
    estimate: float | None,
    defined: bool,
    values: list[float],
) -> dict[str, Any]:
    if values:
        array = np.asarray(values, dtype=np.float64)
        ci = [float(np.percentile(array, 2.5)), float(np.percentile(array, 97.5))]
        mean = float(array.mean())
        sd = float(array.std(ddof=0))
        defined_resamples = len(values)
    else:
        ci = None
        mean = None
        sd = None
        defined_resamples = 0
    return {
        "estimate": estimate,
        "defined": bool(defined),
        "ci95": ci,
        "defined_resamples": defined_resamples,
        "undefined_resamples": None,
        "boot_mean": mean,
        "boot_sd": sd,
    }


def _bootstrap_summary_values(
    estimates: dict[str, float | None],
    defined_flags: dict[str, bool],
    samples: dict[str, list[float]],
    total_resamples: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, values in samples.items():
        item = _summarize_bootstrap(estimates[name], defined_flags[name], values)
        item["undefined_resamples"] = int(total_resamples - len(values))
        output[name] = item
    return output


def bootstrap_classification(
    labels: list[int] | np.ndarray,
    predictions: np.ndarray | list[int],
    lexical_predictions: np.ndarray | list[int] | None,
    group_ids: list[Any],
    *,
    seed: int,
    resamples: int,
    n_classes: int,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    y_lex = (
        None
        if lexical_predictions is None
        else np.asarray(lexical_predictions, dtype=np.int64)
    )
    groups = _order_groups(group_ids)
    point = classification_metrics(y_true, y_pred, n_classes)
    accuracy_values: list[float] = []
    f1_values: list[float] = []
    lex_accuracy_values: list[float] = []
    lex_f1_values: list[float] = []
    delta_accuracy_values: list[float] = []
    delta_f1_values: list[float] = []
    for indices in _bootstrap_indices(groups, seed=seed, resamples=resamples):
        student_metrics = classification_metrics(
            y_true[indices], y_pred[indices], n_classes
        )
        accuracy_values.append(student_metrics["accuracy"])
        f1_values.append(student_metrics["macro_f1"])
        if y_lex is not None:
            lex_metrics = classification_metrics(
                y_true[indices], y_lex[indices], n_classes
            )
            lex_accuracy_values.append(lex_metrics["accuracy"])
            lex_f1_values.append(lex_metrics["macro_f1"])
            delta_accuracy_values.append(
                student_metrics["accuracy"] - lex_metrics["accuracy"]
            )
            delta_f1_values.append(
                student_metrics["macro_f1"] - lex_metrics["macro_f1"]
            )
    samples: dict[str, list[float]] = {
        "accuracy": accuracy_values,
        "macro_f1": f1_values,
    }
    estimates: dict[str, float | None] = {
        "accuracy": point["accuracy"],
        "macro_f1": point["macro_f1"],
    }
    defined_flags: dict[str, bool] = {"accuracy": True, "macro_f1": True}
    if y_lex is not None:
        lex_point = classification_metrics(y_true, y_lex, n_classes)
        samples["lexical_matched_128_accuracy"] = lex_accuracy_values
        samples["lexical_matched_128_macro_f1"] = lex_f1_values
        samples["delta_vs_lexical_matched_128_accuracy"] = delta_accuracy_values
        samples["delta_vs_lexical_matched_128_macro_f1"] = delta_f1_values
        estimates["lexical_matched_128_accuracy"] = lex_point["accuracy"]
        estimates["lexical_matched_128_macro_f1"] = lex_point["macro_f1"]
        estimates["delta_vs_lexical_matched_128_accuracy"] = (
            point["accuracy"] - lex_point["accuracy"]
        )
        estimates["delta_vs_lexical_matched_128_macro_f1"] = (
            point["macro_f1"] - lex_point["macro_f1"]
        )
        defined_flags.update({key: True for key in samples if key not in defined_flags})
    return {
        "unit": "article_or_group",
        "n_units": len(groups),
        "resamples": resamples,
        "seed": seed,
        "method": "percentile bootstrap; groups sampled with replacement",
        "metrics": _bootstrap_summary_values(
            estimates, defined_flags, samples, resamples
        ),
    }


def bootstrap_regression(
    labels: list[float] | np.ndarray,
    predictions: np.ndarray | list[float],
    lexical_predictions: np.ndarray | list[float] | None,
    group_ids: list[Any],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.float64)
    y_pred = np.asarray(predictions, dtype=np.float64)
    y_lex = (
        None
        if lexical_predictions is None
        else np.asarray(lexical_predictions, dtype=np.float64)
    )
    groups = _order_groups(group_ids)
    point = regression_metrics(y_true, y_pred)
    samples: dict[str, list[float]] = {"spearman": [], "pearson": []}
    estimates: dict[str, float | None] = {
        "spearman": point["spearman"]["value"],
        "pearson": point["pearson"]["value"],
    }
    defined_flags: dict[str, bool] = {
        "spearman": point["spearman"]["defined"],
        "pearson": point["pearson"]["defined"],
    }
    if y_lex is not None:
        lex_point = regression_metrics(y_true, y_lex)
        samples.update(
            {
                "lexical_matched_128_spearman": [],
                "lexical_matched_128_pearson": [],
                "delta_vs_lexical_matched_128_spearman": [],
                "delta_vs_lexical_matched_128_pearson": [],
            }
        )
        for metric in ("spearman", "pearson"):
            estimates[f"lexical_matched_128_{metric}"] = lex_point[metric]["value"]
            defined_flags[f"lexical_matched_128_{metric}"] = lex_point[metric]["defined"]
            if point[metric]["defined"] and lex_point[metric]["defined"]:
                estimates[f"delta_vs_lexical_matched_128_{metric}"] = (
                    point[metric]["value"] - lex_point[metric]["value"]
                )
                defined_flags[f"delta_vs_lexical_matched_128_{metric}"] = True
            else:
                estimates[f"delta_vs_lexical_matched_128_{metric}"] = None
                defined_flags[f"delta_vs_lexical_matched_128_{metric}"] = False
    for indices in _bootstrap_indices(groups, seed=seed, resamples=resamples):
        metrics = regression_metrics(y_true[indices], y_pred[indices])
        for metric in ("spearman", "pearson"):
            if metrics[metric]["defined"]:
                samples[metric].append(float(metrics[metric]["value"]))
        if y_lex is not None:
            lex_metrics = regression_metrics(y_true[indices], y_lex[indices])
            for metric in ("spearman", "pearson"):
                if lex_metrics[metric]["defined"]:
                    samples[f"lexical_matched_128_{metric}"].append(
                        float(lex_metrics[metric]["value"])
                    )
                if metrics[metric]["defined"] and lex_metrics[metric]["defined"]:
                    samples[f"delta_vs_lexical_matched_128_{metric}"].append(
                        float(metrics[metric]["value"] - lex_metrics[metric]["value"])
                    )
    return {
        "unit": "pair_group",
        "n_units": len(groups),
        "resamples": resamples,
        "seed": seed,
        "method": "percentile bootstrap; groups sampled with replacement",
        "undefined_metric_values_are_skipped_not_zero_filled": True,
        "metrics": _bootstrap_summary_values(
            estimates, defined_flags, samples, resamples
        ),
    }


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------


def extract_embeddings(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
    special_token_ids: list[int] | tuple[int, ...] | None = None,
) -> tuple[np.ndarray, float]:
    """Frozen eval-mode masked-mean embeddings for a nonempty ordered text list."""
    if not texts:
        raise ValueError("empty extraction: at least one text is required")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if special_token_ids is None:
        special_token_ids = list(tokenizer.all_special_ids)
    special = {int(item) for item in special_token_ids}
    model.eval()
    chunks: list[np.ndarray] = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start : start + batch_size])
            encoded = tokenizer(
                chunk,
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_attention_mask=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device).bool()
            if input_ids.shape[0] != len(chunk):
                raise ValueError("tokenizer returned the wrong number of rows")
            output = model(input_ids, attention_mask)
            hidden = output.last_hidden_state
            if hidden.shape[:2] != input_ids.shape:
                raise ValueError("encoder hidden-state shape does not match inputs")
            pooled = masked_mean_pooling(hidden, attention_mask, input_ids, special)
            chunks.append(pooled.detach().to("cpu", dtype=torch.float32).numpy())
    if not chunks:
        raise ValueError("empty extraction: no batches were produced")
    matrix = np.concatenate(chunks, axis=0)
    if matrix.shape[0] != len(texts):
        raise ValueError(
            f"extraction row-count mismatch: {matrix.shape[0]} != {len(texts)}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("extraction produced non-finite embeddings")
    elapsed = time.perf_counter() - started
    return matrix, elapsed


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


def _accuracy_f1_from_probe(
    fit_features: np.ndarray,
    fit_labels: list[int],
    eval_features: np.ndarray,
    eval_labels: list[int],
    *,
    seed: int,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if len(fit_features) != len(fit_labels) or len(eval_features) != len(eval_labels):
        raise ValueError("feature/label length mismatch")
    if len(fit_features) == 0 or len(eval_features) == 0:
        raise ValueError("probe requires nonempty fit and evaluation features")
    # Use one dtype for both the production probe and its independent shared-evaluator check;
    # float32 vs float64 lbfgs paths can make different boundary predictions.
    fit_features = np.asarray(fit_features, dtype=np.float64)
    eval_features = np.asarray(eval_features, dtype=np.float64)
    scaler = StandardScaler()
    fit_scaled = scaler.fit_transform(fit_features)
    eval_scaled = scaler.transform(eval_features)
    classifier = LogisticRegression(
        C=1.0, max_iter=1000, random_state=seed, solver="lbfgs"
    )
    classifier.fit(fit_scaled, fit_labels)
    raw_probabilities = classifier.predict_proba(eval_scaled)
    classes = [int(item) for item in classifier.classes_]
    probabilities = np.zeros((len(eval_labels), n_classes), dtype=np.float64)
    for column, label in enumerate(classes):
        probabilities[:, label] = raw_probabilities[:, column]
    predictions = classifier.predict(eval_scaled).astype(np.int64)
    confidence = probabilities[np.arange(len(eval_labels)), predictions]
    # Cross-check against the shared frozen-probe helper for primary metrics.
    shared = evaluate_frozen_linear_probe(
        np.asarray(fit_features, dtype=np.float64),
        np.asarray(fit_labels, dtype=np.int64),
        np.asarray(eval_features, dtype=np.float64),
        np.asarray(eval_labels, dtype=np.int64),
        seed=seed,
    )
    own = classification_metrics(eval_labels, predictions, n_classes)
    if not np.isclose(shared["accuracy"], own["accuracy"], atol=1e-12):
        raise ValueError("probe accuracy disagrees with shared evaluator")
    if not np.isclose(shared["macro_f1"], own["macro_f1"], atol=1e-12):
        raise ValueError("probe macro F1 disagrees with shared evaluator")
    info = {
        "scaler": "StandardScaler fit on probe_fit rows only",
        "classifier": "LogisticRegression",
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "seed": seed,
        "classes_seen": classes,
    }
    return predictions, confidence, probabilities, info


def evaluate_classification_cell(
    model: torch.nn.Module | None,
    tokenizer: Any,
    *,
    fit_texts: list[str],
    fit_labels: list[int],
    eval_texts: list[str],
    eval_labels: list[int],
    eval_row_ids: list[int],
    eval_group_ids: list[int],
    n_classes: int,
    max_length: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    bootstrap_resamples: int,
    compute_lexical: bool = True,
    special_token_ids: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Score one classification benchmark cell (plus lexical baselines)."""
    if len(fit_texts) != len(fit_labels):
        raise ValueError("fit texts/labels length mismatch")
    if len(eval_texts) != len(eval_labels):
        raise ValueError("eval texts/labels length mismatch")
    if len(eval_row_ids) != len(eval_texts):
        raise ValueError("eval row IDs length mismatch")
    if len(eval_group_ids) != len(eval_texts):
        raise ValueError("eval group IDs length mismatch")
    result: dict[str, Any] = {"student": None}
    if model is not None:
        fit_features, fit_seconds = extract_embeddings(
            model,
            tokenizer,
            fit_texts,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            special_token_ids=special_token_ids,
        )
        eval_features, eval_seconds = extract_embeddings(
            model,
            tokenizer,
            eval_texts,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            special_token_ids=special_token_ids,
        )
        predictions, confidence, probabilities, probe_info = _accuracy_f1_from_probe(
            fit_features,
            fit_labels,
            eval_features,
            eval_labels,
            seed=seed,
            n_classes=n_classes,
        )
        metrics = classification_metrics(eval_labels, predictions, n_classes)
        prediction_rows = [
            {
                "row_id": int(row_id),
                "label": int(label),
                "prediction": int(prediction),
                "score": float(score),
                "probabilities": [float(value) for value in probs],
            }
            for row_id, label, prediction, score, probs in zip(
                eval_row_ids,
                eval_labels,
                predictions,
                confidence,
                probabilities,
                strict=True,
            )
        ]
        result["student"] = {
            "probe": probe_info,
            "pooling": (
                "masked mean over attention_mask=True tokens excluding all special token "
                "ids; final layer; frozen eval mode"
            ),
            "metrics": metrics,
            "bootstrap": bootstrap_classification(
                eval_labels,
                predictions,
                None,
                eval_group_ids,
                seed=seed,
                resamples=bootstrap_resamples,
                n_classes=n_classes,
            ),
            "timing": {
                "fit_encode_seconds": float(fit_seconds),
                "eval_encode_seconds": float(eval_seconds),
                "examples_per_second_eval": (
                    float(len(eval_texts) / eval_seconds) if eval_seconds > 0 else None
                ),
            },
            "predictions": prediction_rows,
        }

    if compute_lexical:
        truncation = (
            "matched_128 uses original_text[:max(end offset of retained non-special tokens)] "
            "from the pinned tokenizer at max_length=128; full_text uses verbatim parquet text"
        )
        matched_fit = truncate_texts_with_tokenizer(
            tokenizer, fit_texts, max_length=max_length
        )
        matched_eval = truncate_texts_with_tokenizer(
            tokenizer, eval_texts, max_length=max_length
        )
        matched_variant = _lexical_classification_variant(
            matched_fit,
            fit_labels,
            matched_eval,
            eval_labels,
            eval_row_ids,
            eval_group_ids,
            seed=seed,
            n_classes=n_classes,
            bootstrap_resamples=bootstrap_resamples,
            truncation_info=truncation,
        )
        full_variant = _lexical_classification_variant(
            fit_texts,
            fit_labels,
            eval_texts,
            eval_labels,
            eval_row_ids,
            eval_group_ids,
            seed=seed,
            n_classes=n_classes,
            bootstrap_resamples=bootstrap_resamples,
            truncation_info="verbatim parquet text; no tokenizer truncation",
        )
        # Add paired deltas to the student bootstrap when a student exists.
        if result["student"] is not None:
            student_preds = np.asarray(
                [row["prediction"] for row in result["student"]["predictions"]],
                dtype=np.int64,
            )
            matched_preds = np.asarray(
                [row["prediction"] for row in matched_variant["predictions"]],
                dtype=np.int64,
            )
            result["student"]["bootstrap"] = bootstrap_classification(
                eval_labels,
                student_preds,
                matched_preds,
                eval_group_ids,
                seed=seed,
                resamples=bootstrap_resamples,
                n_classes=n_classes,
            )
        result["lexical_baseline"] = {
            "model": "TF-IDF (word 1-2 grams, min_df=2, sublinear_tf) + logistic regression",
            "fit_on": "probe_fit rows only; evaluation rows scored once",
            "primary_variant": "matched_128",
            "variants": {
                "matched_128": matched_variant,
                "full_text": full_variant,
            },
        }
    return result


def _fit_lexical_regressor(
    fit_pairs: list[tuple[str, str]],
    fit_scores: list[float],
    eval_pairs: list[tuple[str, str]],
    *,
    seed: int,
) -> tuple[Any, Any, np.ndarray, float, int]:
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    del seed  # Ridge has no random state in this deterministic dense solve.
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True,
        lowercase=True,
    )
    fit_a = [pair[0] for pair in fit_pairs]
    fit_b = [pair[1] for pair in fit_pairs]
    eval_a = [pair[0] for pair in eval_pairs]
    eval_b = [pair[1] for pair in eval_pairs]
    vectorizer.fit(fit_a + fit_b)

    def features(a: list[str], b: list[str]) -> Any:
        left = vectorizer.transform(a)
        right = vectorizer.transform(b)
        diff = abs(left - right)
        product = left.multiply(right)
        return sparse.hstack([diff, product], format="csr")

    fit_matrix = features(fit_a, fit_b)
    eval_matrix = features(eval_a, eval_b)
    regressor = Ridge(alpha=1.0)
    regressor.fit(fit_matrix, fit_scores)
    predictions = regressor.predict(eval_matrix).astype(np.float64)
    elapsed = time.perf_counter() - started
    return vectorizer, regressor, predictions, elapsed, int(len(vectorizer.vocabulary_))


def _lexical_regression_variant(
    fit_pairs: list[tuple[str, str]],
    fit_scores: list[float],
    eval_pairs: list[tuple[str, str]],
    eval_scores: list[float],
    eval_row_ids: list[int],
    eval_group_ids: list[Any],
    *,
    seed: int,
    bootstrap_resamples: int,
    truncation_info: str,
) -> dict[str, Any]:
    vectorizer, regressor, predictions, elapsed, num_features = _fit_lexical_regressor(
        fit_pairs, fit_scores, eval_pairs, seed=seed
    )
    metrics = regression_metrics(eval_scores, predictions)
    bootstrap = bootstrap_regression(
        eval_scores,
        predictions,
        None,
        eval_group_ids,
        seed=seed,
        resamples=bootstrap_resamples,
    )
    prediction_rows = [
        {
            "row_id": int(row_id),
            "label": float(label),
            "prediction": float(prediction),
            "score": float(prediction),
        }
        for row_id, label, prediction in zip(
            eval_row_ids, eval_scores, predictions, strict=True
        )
    ]
    return {
        "model": "TF-IDF pair features + Ridge(alpha=1.0)",
        "truncation": truncation_info,
        "fit_on": "lexical_baseline_fit rows only; evaluation rows scored once",
        "vectorizer_params": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_features": 200_000,
            "sublinear_tf": True,
            "lowercase": True,
        },
        "feature_rule": "hstack([abs(u - v), u.multiply(v)]) per pair",
        "regressor_params": {"alpha": 1.0, "prediction_clip": None},
        "num_features": num_features,
        "fit_seconds": float(elapsed),
        "metrics": metrics,
        "bootstrap": bootstrap,
        "predictions": prediction_rows,
    }


def cosine_scores(
    left: np.ndarray, right: np.ndarray, *, eps: float = 1e-12
) -> tuple[np.ndarray, int]:
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("embedding matrices must be matching [N, D]")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("non-finite embeddings for cosine scoring")
    dot = np.sum(left * right, axis=1)
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    denominator = left_norm * right_norm
    zero_norm = denominator <= eps
    scores = np.zeros(left.shape[0], dtype=np.float64)
    non_zero = ~zero_norm
    scores[non_zero] = dot[non_zero] / denominator[non_zero]
    scores = np.clip(scores, -1.0, 1.0)
    return scores, int(zero_norm.sum())


def evaluate_regression_cell(
    model: torch.nn.Module | None,
    tokenizer: Any,
    *,
    lexical_fit_pairs: list[tuple[str, str]],
    lexical_fit_scores: list[float],
    eval_pairs: list[tuple[str, str]],
    eval_scores: list[float],
    eval_row_ids: list[int],
    eval_group_ids: list[Any],
    max_length: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    bootstrap_resamples: int,
    compute_lexical: bool = True,
    special_token_ids: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Score STS-B: cosine similarities plus lexical baselines."""
    if len(eval_pairs) != len(eval_scores):
        raise ValueError("eval pairs/scores length mismatch")
    if len(eval_row_ids) != len(eval_pairs) or len(eval_group_ids) != len(eval_pairs):
        raise ValueError("eval row/group ID length mismatch")
    result: dict[str, Any] = {"student": None}
    if model is not None:
        left_texts = [pair[0] for pair in eval_pairs]
        right_texts = [pair[1] for pair in eval_pairs]
        left_embeddings, left_seconds = extract_embeddings(
            model,
            tokenizer,
            left_texts,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            special_token_ids=special_token_ids,
        )
        right_embeddings, right_seconds = extract_embeddings(
            model,
            tokenizer,
            right_texts,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            special_token_ids=special_token_ids,
        )
        predictions, zero_norm_pairs = cosine_scores(left_embeddings, right_embeddings)
        metrics = regression_metrics(eval_scores, predictions)
        prediction_rows = [
            {
                "row_id": int(row_id),
                "label": float(label),
                "prediction": float(prediction),
                "score": float(prediction),
            }
            for row_id, label, prediction in zip(
                eval_row_ids, eval_scores, predictions, strict=True
            )
        ]
        result["student"] = {
            "scoring": (
                "cosine similarity between independently encoded sentence1 and sentence2 "
                "vectors; each sentence truncated at max_length=128 with masked mean pooling"
            ),
            "pooling": (
                "masked mean over attention_mask=True tokens excluding all special token "
                "ids; final layer; frozen eval mode"
            ),
            "zero_norm_pairs": zero_norm_pairs,
            "metrics": metrics,
            "bootstrap": bootstrap_regression(
                eval_scores,
                predictions,
                None,
                eval_group_ids,
                seed=seed,
                resamples=bootstrap_resamples,
            ),
            "timing": {
                "left_encode_seconds": float(left_seconds),
                "right_encode_seconds": float(right_seconds),
                "pairs_per_second": (
                    float(len(eval_pairs) / (left_seconds + right_seconds))
                    if left_seconds + right_seconds > 0
                    else None
                ),
            },
            "predictions": prediction_rows,
        }

    if compute_lexical:
        if len(lexical_fit_pairs) != len(lexical_fit_scores):
            raise ValueError("lexical fit pairs/scores length mismatch")
        truncation = (
            "matched_128 applies tokenizer-offset truncation independently to sentence1 and "
            "sentence2; full_text uses verbatim parquet strings"
        )
        matched_fit = [
            (a, b)
            for a, b in zip(
                truncate_texts_with_tokenizer(
                    tokenizer, [pair[0] for pair in lexical_fit_pairs], max_length=max_length
                ),
                truncate_texts_with_tokenizer(
                    tokenizer, [pair[1] for pair in lexical_fit_pairs], max_length=max_length
                ),
                strict=True,
            )
        ]
        matched_eval = [
            (a, b)
            for a, b in zip(
                truncate_texts_with_tokenizer(
                    tokenizer, [pair[0] for pair in eval_pairs], max_length=max_length
                ),
                truncate_texts_with_tokenizer(
                    tokenizer, [pair[1] for pair in eval_pairs], max_length=max_length
                ),
                strict=True,
            )
        ]
        matched_variant = _lexical_regression_variant(
            matched_fit,
            lexical_fit_scores,
            matched_eval,
            eval_scores,
            eval_row_ids,
            eval_group_ids,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            truncation_info=truncation,
        )
        full_variant = _lexical_regression_variant(
            lexical_fit_pairs,
            lexical_fit_scores,
            eval_pairs,
            eval_scores,
            eval_row_ids,
            eval_group_ids,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            truncation_info="verbatim parquet text; no tokenizer truncation",
        )
        if result["student"] is not None:
            student_preds = np.asarray(
                [row["prediction"] for row in result["student"]["predictions"]],
                dtype=np.float64,
            )
            matched_preds = np.asarray(
                [row["prediction"] for row in matched_variant["predictions"]],
                dtype=np.float64,
            )
            result["student"]["bootstrap"] = bootstrap_regression(
                eval_scores,
                student_preds,
                matched_preds,
                eval_group_ids,
                seed=seed,
                resamples=bootstrap_resamples,
            )
        result["lexical_baseline"] = {
            "model": "TF-IDF pair features + Ridge(alpha=1.0)",
            "fit_on": "lexical_baseline_fit rows only; evaluation rows scored once",
            "primary_variant": "matched_128",
            "variants": {
                "matched_128": matched_variant,
                "full_text": full_variant,
            },
        }
    return result


# ---------------------------------------------------------------------------
# Manifest data loading
# ---------------------------------------------------------------------------


def _resolve_parquet(data_root: Path, entry: dict[str, Any]) -> Path:
    path = data_root / entry["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"missing parquet file {path}")
    actual = sha256_file(path)
    if actual != entry["sha256"]:
        raise ValueError(f"parquet checksum mismatch for {path}: {actual}")
    return path


def _load_parquet_rows(
    data_root: Path,
    benchmark: dict[str, Any],
    split_key: str,
    columns: list[str],
) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    entry = benchmark["parquet"][split_key]
    path = _resolve_parquet(data_root, entry)
    table = pq.read_table(path)
    if table.num_rows != int(entry["rows"]):
        raise ValueError(
            f"parquet row count mismatch for {path}: {table.num_rows} != {entry['rows']}"
        )
    missing = [name for name in columns if name not in table.column_names]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return {name: table[name].to_pylist() for name in columns}


def _check_index_subset(meta: dict[str, Any], *, name: str) -> None:
    row_ids = meta.get("row_ids", [])
    if len(set(row_ids)) != len(row_ids):
        raise ValueError(f"{name} row IDs are not unique")
    if "row_ids_sha256" in meta:
        if json_list_digest(list(row_ids)) != meta["row_ids_sha256"]:
            raise ValueError(f"{name} row_ids_sha256 mismatch")
    for key in ("labels", "scores"):
        if key in meta and f"{key}_sha256" in meta:
            if json_list_digest(list(meta[key])) != meta[f"{key}_sha256"]:
                raise ValueError(f"{name} {key}_sha256 mismatch")


def load_benchmark_rows(
    manifest: dict[str, Any],
    benchmark_name: str,
    data_root: Path,
) -> dict[str, Any]:
    """Load and verify manifest-selected rows from local parquet files."""
    benchmark = manifest["benchmarks"][benchmark_name]
    if benchmark["task"] == "classification":
        train_columns = [
            benchmark["label_field"], *benchmark["text_fields"]
        ]
        validation_columns = train_columns
        if benchmark_name == "ag_news":
            train_key = "train"
            eval_key = "test"
        else:
            train_key = "train"
            eval_key = "validation"
        train_rows = _load_parquet_rows(data_root, benchmark, train_key, train_columns)
        eval_rows = _load_parquet_rows(data_root, benchmark, eval_key, validation_columns)
        text_field = benchmark["text_fields"][0]
        label_field = benchmark["label_field"]

        fit_meta = benchmark["probe_fit"]
        _check_index_subset(fit_meta, name=f"{benchmark_name} probe_fit")
        fit_ids = [int(item) for item in fit_meta["row_ids"]]
        if len(fit_ids) != int(fit_meta["used"]):
            raise ValueError(f"{benchmark_name} probe_fit used count mismatch")
        if any(item < 0 or item >= len(train_rows[text_field]) for item in fit_ids):
            raise ValueError(f"{benchmark_name} probe_fit row ID out of range")
        fit_texts = [train_rows[text_field][index] for index in fit_ids]
        fit_labels = [int(train_rows[label_field][index]) for index in fit_ids]
        if fit_labels != [int(item) for item in fit_meta["labels"]]:
            raise ValueError(f"{benchmark_name} probe_fit labels mismatch parquet")
        if text_digest(fit_texts) != fit_meta["texts_sha256"]:
            raise ValueError(f"{benchmark_name} probe_fit text hash mismatch")
        if json_list_digest(fit_labels) != fit_meta["labels_sha256"]:
            raise ValueError(f"{benchmark_name} probe_fit labels hash mismatch")

        tuning_meta = benchmark.get("tuning") or {}
        if tuning_meta.get("row_ids"):
            _check_index_subset(tuning_meta, name=f"{benchmark_name} tuning")
            tuning_ids = [int(item) for item in tuning_meta["row_ids"]]
            if any(item < 0 or item >= len(train_rows[text_field]) for item in tuning_ids):
                raise ValueError(f"{benchmark_name} tuning row ID out of range")
            tuning_texts = [train_rows[text_field][index] for index in tuning_ids]
            tuning_labels = [int(train_rows[label_field][index]) for index in tuning_ids]
            if tuning_labels != [int(item) for item in tuning_meta["labels"]]:
                raise ValueError(f"{benchmark_name} tuning labels mismatch parquet")
            if tuning_texts and text_digest(tuning_texts) != tuning_meta["texts_sha256"]:
                raise ValueError(f"{benchmark_name} tuning text hash mismatch")
            if json_list_digest(tuning_labels) != tuning_meta["labels_sha256"]:
                raise ValueError(f"{benchmark_name} tuning labels hash mismatch")

        eval_meta = benchmark["evaluation"]
        _check_index_subset(eval_meta, name=f"{benchmark_name} evaluation")
        eval_ids = [int(item) for item in eval_meta["row_ids"]]
        if len(eval_ids) != int(eval_meta["used"]):
            raise ValueError(f"{benchmark_name} evaluation used count mismatch")
        if any(item < 0 or item >= len(eval_rows[text_field]) for item in eval_ids):
            raise ValueError(f"{benchmark_name} evaluation row ID out of range")
        eval_texts = [eval_rows[text_field][index] for index in eval_ids]
        eval_labels = [int(eval_rows[label_field][index]) for index in eval_ids]
        if eval_labels != [int(item) for item in eval_meta["labels"]]:
            raise ValueError(f"{benchmark_name} evaluation labels mismatch parquet")
        if text_digest(eval_texts) != eval_meta["texts_sha256"]:
            raise ValueError(f"{benchmark_name} evaluation text hash mismatch")
        if json_list_digest(eval_labels) != eval_meta["labels_sha256"]:
            raise ValueError(f"{benchmark_name} evaluation labels hash mismatch")
        return {
            "fit_row_ids": fit_ids,
            "fit_texts": fit_texts,
            "fit_labels": fit_labels,
            "eval_row_ids": eval_ids,
            "eval_texts": eval_texts,
            "eval_labels": eval_labels,
            "eval_group_ids": [int(item) for item in eval_meta["group_ids"]],
        }

    train_rows = _load_parquet_rows(
        data_root, benchmark, "train", ["sentence1", "sentence2", benchmark["score_field"],
                                       "idx"]
    )
    eval_rows = _load_parquet_rows(
        data_root, benchmark, "validation", ["sentence1", "sentence2",
                                             benchmark["score_field"], "idx"]
    )
    score_field = benchmark["score_field"]
    fit_meta = benchmark["lexical_baseline_fit"]
    _check_index_subset(fit_meta, name="stsb lexical_baseline_fit")
    fit_ids = [int(item) for item in fit_meta["row_ids"]]
    if len(fit_ids) != int(fit_meta["used"]):
        raise ValueError("stsb lexical fit used count mismatch")
    fit_pairs = [
        (train_rows["sentence1"][index], train_rows["sentence2"][index])
        for index in fit_ids
    ]
    fit_scores = [float(train_rows[score_field][index]) for index in fit_ids]
    if fit_scores != [float(item) for item in fit_meta["scores"]]:
        raise ValueError("stsb lexical fit scores mismatch parquet")
    if pair_text_digest(fit_pairs) != fit_meta["pairs_sha256"]:
        raise ValueError("stsb lexical fit pair text hash mismatch")
    if json_list_digest(fit_scores) != fit_meta["scores_sha256"]:
        raise ValueError("stsb lexical fit scores hash mismatch")
    eval_meta = benchmark["evaluation"]
    _check_index_subset(eval_meta, name="stsb evaluation")
    eval_ids = [int(item) for item in eval_meta["row_ids"]]
    if len(eval_ids) != int(eval_meta["used"]):
        raise ValueError("stsb evaluation used count mismatch")
    eval_pairs = [
        (eval_rows["sentence1"][index], eval_rows["sentence2"][index])
        for index in eval_ids
    ]
    eval_scores = [float(eval_rows[score_field][index]) for index in eval_ids]
    if eval_scores != [float(item) for item in eval_meta["scores"]]:
        raise ValueError("stsb evaluation scores mismatch parquet")
    if pair_text_digest(eval_pairs) != eval_meta["pairs_sha256"]:
        raise ValueError("stsb evaluation pair text hash mismatch")
    if json_list_digest(eval_scores) != eval_meta["scores_sha256"]:
        raise ValueError("stsb evaluation scores hash mismatch")
    return {
        "fit_row_ids": fit_ids,
        "fit_pairs": fit_pairs,
        "fit_scores": fit_scores,
        "eval_row_ids": eval_ids,
        "eval_pairs": eval_pairs,
        "eval_scores": eval_scores,
        "eval_group_ids": [str(item) for item in eval_meta["group_ids"]],
    }


# ---------------------------------------------------------------------------
# Verification helpers and orchestration
# ---------------------------------------------------------------------------


def verify_manifest_hashes(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported transfer manifest schema_version")
    if manifest.get("name") != "three-track-transfer-eval-v1":
        raise ValueError("unexpected transfer manifest name")
    tokenizer = manifest["tokenizer"]
    if "sha256" not in tokenizer or len(tokenizer["sha256"]) < 3:
        raise ValueError("manifest tokenizer hashes are missing")
    benchmarks = manifest.get("benchmarks") or {}
    if tuple(benchmarks) != ALL_BENCHMARKS:
        if set(benchmarks) != set(ALL_BENCHMARKS):
            raise ValueError(f"manifest benchmarks must be {ALL_BENCHMARKS}")
    for name in ALL_BENCHMARKS:
        benchmark = benchmarks[name]
        if name in CLASSIFICATION_BENCHMARKS:
            fit = benchmark["probe_fit"]
            eval_meta = benchmark["evaluation"]
            _check_index_subset(fit, name=f"{name} probe_fit")
            _check_index_subset(eval_meta, name=f"{name} evaluation")
            if len(fit["row_ids"]) != len(fit["labels"]):
                raise ValueError(f"{name} probe_fit row/label length mismatch")
            if len(eval_meta["row_ids"]) != len(eval_meta["labels"]):
                raise ValueError(f"{name} evaluation row/label length mismatch")
            if benchmark.get("tuning") and benchmark["tuning"].get("row_ids"):
                _check_index_subset(benchmark["tuning"], name=f"{name} tuning")
            if fit["split"] == eval_meta["split"]:
                raise ValueError(f"{name} probe_fit/evaluation share a split")
            if set(fit["row_ids"]) & set(benchmark.get("tuning", {}).get("row_ids", [])):
                raise ValueError(f"{name} probe_fit/tuning row IDs overlap")
        else:
            eval_meta = benchmark["evaluation"]
            fit = benchmark["lexical_baseline_fit"]
            _check_index_subset(eval_meta, name="stsb evaluation")
            _check_index_subset(fit, name="stsb lexical_baseline_fit")
            if len(eval_meta["row_ids"]) != len(eval_meta["scores"]):
                raise ValueError("stsb evaluation row/score length mismatch")
            if len(fit["row_ids"]) != len(fit["scores"]):
                raise ValueError("stsb lexical_fit row/score length mismatch")
            if fit["split"] == eval_meta["split"]:
                raise ValueError("stsb lexical fit/evaluation share a split")
    if manifest["seeds"]["probe_fit_seed_list"] != [42]:
        raise ValueError("unexpected probe-fit seed list")
    if manifest["seeds"]["bootstrap_seed"] != 42:
        raise ValueError("unexpected bootstrap seed")
    return {
        "tokenizer_hashes": tokenizer["sha256"],
        "expected_counts": manifest["expected_counts"],
    }


def load_tokenizer(
    manifest: dict[str, Any],
    tokenizer_dir: Path | None,
) -> tuple[Any, dict[str, Any]]:
    from transformers import AutoTokenizer, BertTokenizerFast

    tokenizer_meta = manifest["tokenizer"]
    if tokenizer_dir is not None:
        hashes = {}
        for name, expected in tokenizer_meta["sha256"].items():
            path = tokenizer_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"missing tokenizer file {path}")
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"tokenizer checksum mismatch for {name}: {actual}")
            hashes[name] = actual
        tokenizer = BertTokenizerFast.from_pretrained(str(tokenizer_dir))
        tokenizer_info = {
            "name": tokenizer_meta["name"],
            "revision": tokenizer_meta["revision"],
            "sha256": hashes,
            "hash_verified": True,
            "local_dir": str(tokenizer_dir),
        }
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_meta["name"], revision=tokenizer_meta["revision"]
        )
        tokenizer_info = {
            "name": tokenizer_meta["name"],
            "revision": tokenizer_meta["revision"],
            "sha256": tokenizer_meta["sha256"],
            "hash_verified": False,
            "local_dir": None,
        }
    if int(tokenizer.vocab_size) != 30_522 or set(tokenizer.all_special_ids) != {
        0, 100, 101, 102, 103
    }:
        raise ValueError("tokenizer metadata does not match pinned BERT tokenizer")
    return tokenizer, tokenizer_info


def model_summary(
    model: torch.nn.Module,
    *,
    source_path: Path | None,
    role: str,
) -> dict[str, Any]:
    total_params = int(sum(parameter.numel() for parameter in model.parameters()))
    trainable = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    parameter_bytes = int(
        sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    )
    config = getattr(model, "config", None)
    return {
        "role": role,
        "source_path": str(source_path) if source_path else None,
        "source_sha256": sha256_file(source_path) if source_path else None,
        "checkpoint_bytes": source_path.stat().st_size if source_path else None,
        "model_config": (
            asdict(config)
            if config is not None and hasattr(config, "__dataclass_fields__")
            else None
        ),
        "parameters": total_params,
        "trainable_parameters_after_freeze": trainable,
        "parameter_bytes": parameter_bytes,
        "parameter_megabytes": float(parameter_bytes / (1024 ** 2)),
    }


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    verify_manifest_hashes(manifest)
    tokenizer, tokenizer_info = load_tokenizer(manifest, args.tokenizer_dir)
    if not tokenizer_info["hash_verified"]:
        raise ValueError(
            "tokenizer hashes must be verified; pass --tokenizer-dir with pinned files"
        )
    data_root = Path(args.data_root)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    started = time.perf_counter()
    seed = int(args.seed)
    if seed != int(manifest["seeds"]["probe_fit_seed"]):
        raise ValueError("--seed must match manifest probe_fit_seed")
    if int(args.bootstrap_resamples) != int(manifest["seeds"]["bootstrap_resamples"]):
        raise ValueError("--bootstrap-resamples must match manifest bootstrap_resamples")

    student_model = None
    student_info = None
    if args.student:
        student_path = Path(args.student)
        if not student_path.is_file():
            raise FileNotFoundError(f"missing student export {student_path}")
        student_model = load_exported_student(student_path, device=str(device))
        student_model.requires_grad_(False)
        student_model.to(device).eval()
        student_info = model_summary(
            student_model, source_path=student_path, role="frozen student export"
        )
    elif not args.lexical_only and not args.pretrained_bert:
        raise ValueError("pass --student, --pretrained-bert, or --lexical-only")

    pretrained_model = None
    pretrained_info = None
    if args.pretrained_bert:
        from transformers import AutoModel

        pretrained_model = AutoModel.from_pretrained(
            args.pretrained_bert, revision=args.pretrained_revision
        )
        pretrained_model.requires_grad_(False)
        pretrained_model.to(device).eval()
        pretrained_info = {
            "role": "positive control: evaluation instrument only, never a project condition",
            "model": args.pretrained_bert,
            "revision": args.pretrained_revision,
            "parameters": int(
                sum(parameter.numel() for parameter in pretrained_model.parameters())
            ),
        }

    output: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "package": "three-track-transfer-eval",
        "cell_scope": "lexical_only" if args.lexical_only else "full",
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "name": manifest["name"],
            "expected_counts": manifest["expected_counts"],
        },
        "seeds": manifest["seeds"],
        "tokenizer": tokenizer_info,
        "rules": manifest["rules"],
        "optional_baselines": manifest.get("optional_baselines", {}),
        "device": str(device),
        "provenance": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "student": student_info,
        "pretrained_reference": pretrained_info,
        "benchmarks": {},
    }

    for name in ALL_BENCHMARKS:
        benchmark = manifest["benchmarks"][name]
        rows = load_benchmark_rows(manifest, name, data_root)
        benchmark_report: dict[str, Any] = {
            "task": benchmark["task"],
            "dataset": benchmark["dataset"],
            "subset": benchmark.get("subset"),
            "revision": benchmark["revision"],
            "split_names": benchmark["split_names"],
            "parquet_sha256": {
                split: entry["sha256"]
                for split, entry in benchmark["parquet"].items()
            },
            "parquet_rows": {
                split: entry["rows"]
                for split, entry in benchmark["parquet"].items()
            },
        }
        if name in CLASSIFICATION_BENCHMARKS:
            benchmark_report["probe_fit"] = {
                "split": benchmark["probe_fit"]["split"],
                "used": benchmark["probe_fit"]["used"],
                "row_ids_sha256": benchmark["probe_fit"]["row_ids_sha256"],
                "labels_sha256": benchmark["probe_fit"]["labels_sha256"],
                "texts_sha256": benchmark["probe_fit"]["texts_sha256"],
                "class_counts": benchmark["probe_fit"]["class_counts"],
                "sampling_seed": benchmark["probe_fit"]["sampling_seed"],
            }
            benchmark_report["evaluation"] = {
                "split": benchmark["evaluation"]["split"],
                "used": benchmark["evaluation"]["used"],
                "row_ids": rows["eval_row_ids"],
                "labels": rows["eval_labels"],
                "group_ids": rows["eval_group_ids"],
                "row_ids_sha256": benchmark["evaluation"]["row_ids_sha256"],
                "labels_sha256": benchmark["evaluation"]["labels_sha256"],
                "texts_sha256": benchmark["evaluation"]["texts_sha256"],
                "class_counts": benchmark["evaluation"]["class_counts"],
            }
            cell = evaluate_classification_cell(
                None if args.lexical_only else student_model,
                tokenizer,
                fit_texts=rows["fit_texts"],
                fit_labels=rows["fit_labels"],
                eval_texts=rows["eval_texts"],
                eval_labels=rows["eval_labels"],
                eval_row_ids=rows["eval_row_ids"],
                eval_group_ids=rows["eval_group_ids"],
                n_classes=len(benchmark["label_names"]),
                max_length=int(manifest["tokenizer"]["max_length"]),
                batch_size=int(args.batch_size),
                device=device,
                seed=seed,
                bootstrap_resamples=int(args.bootstrap_resamples),
                compute_lexical=not args.skip_lexical,
            )
            if pretrained_model is not None:
                pretrained_cell = evaluate_classification_cell(
                    pretrained_model,
                    tokenizer,
                    fit_texts=rows["fit_texts"],
                    fit_labels=rows["fit_labels"],
                    eval_texts=rows["eval_texts"],
                    eval_labels=rows["eval_labels"],
                    eval_row_ids=rows["eval_row_ids"],
                    eval_group_ids=rows["eval_group_ids"],
                    n_classes=len(benchmark["label_names"]),
                    max_length=int(manifest["tokenizer"]["max_length"]),
                    batch_size=int(args.batch_size),
                    device=device,
                    seed=seed,
                    bootstrap_resamples=int(args.bootstrap_resamples),
                    compute_lexical=False,
                )
                benchmark_report["pretrained_reference"] = pretrained_cell["student"]
            benchmark_report.update(
                {
                    "student": cell["student"],
                    "lexical_baseline": cell.get("lexical_baseline"),
                }
            )
        else:
            benchmark_report["lexical_baseline_fit"] = {
                "split": benchmark["lexical_baseline_fit"]["split"],
                "used": benchmark["lexical_baseline_fit"]["used"],
                "excluded_rows": benchmark["lexical_baseline_fit"]["excluded_rows"],
                "row_ids_sha256": benchmark["lexical_baseline_fit"]["row_ids_sha256"],
                "scores_sha256": benchmark["lexical_baseline_fit"]["scores_sha256"],
                "pairs_sha256": benchmark["lexical_baseline_fit"]["pairs_sha256"],
            }
            benchmark_report["evaluation"] = {
                "split": benchmark["evaluation"]["split"],
                "used": benchmark["evaluation"]["used"],
                "row_ids": rows["eval_row_ids"],
                "scores": rows["eval_scores"],
                "group_ids": rows["eval_group_ids"],
                "n_groups": benchmark["evaluation"]["n_groups"],
                "row_ids_sha256": benchmark["evaluation"]["row_ids_sha256"],
                "scores_sha256": benchmark["evaluation"]["scores_sha256"],
                "pairs_sha256": benchmark["evaluation"]["pairs_sha256"],
            }
            cell = evaluate_regression_cell(
                None if args.lexical_only else student_model,
                tokenizer,
                lexical_fit_pairs=rows["fit_pairs"],
                lexical_fit_scores=rows["fit_scores"],
                eval_pairs=rows["eval_pairs"],
                eval_scores=rows["eval_scores"],
                eval_row_ids=rows["eval_row_ids"],
                eval_group_ids=rows["eval_group_ids"],
                max_length=int(manifest["tokenizer"]["max_length"]),
                batch_size=int(args.batch_size),
                device=device,
                seed=seed,
                bootstrap_resamples=int(args.bootstrap_resamples),
                compute_lexical=not args.skip_lexical,
            )
            if pretrained_model is not None:
                pretrained_cell = evaluate_regression_cell(
                    pretrained_model,
                    tokenizer,
                    lexical_fit_pairs=rows["fit_pairs"],
                    lexical_fit_scores=rows["fit_scores"],
                    eval_pairs=rows["eval_pairs"],
                    eval_scores=rows["eval_scores"],
                    eval_row_ids=rows["eval_row_ids"],
                    eval_group_ids=rows["eval_group_ids"],
                    max_length=int(manifest["tokenizer"]["max_length"]),
                    batch_size=int(args.batch_size),
                    device=device,
                    seed=seed,
                    bootstrap_resamples=int(args.bootstrap_resamples),
                    compute_lexical=False,
                )
                benchmark_report["pretrained_reference"] = pretrained_cell["student"]
            benchmark_report["external_sentence_encoder_baseline"] = manifest.get(
                "optional_baselines", {}
            ).get(
                "stsb_external_sentence_encoder",
                {"status": "not_run", "reason": "optional external baseline not configured"},
            )
            benchmark_report.update(
                {
                    "student": cell["student"],
                    "lexical_baseline": cell.get("lexical_baseline"),
                }
            )
        output["benchmarks"][name] = benchmark_report

    output["wall_seconds"] = float(time.perf_counter() - started)
    output["status"] = "completed"
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(
        "results/person1/transfer_eval_manifest.json"
    ))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--pretrained-bert")
    parser.add_argument("--pretrained-revision")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--skip-lexical", action="store_true")
    parser.add_argument("--lexical-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.skip_lexical and args.lexical_only:
        raise SystemExit("--skip-lexical and --lexical-only conflict")
    if args.lexical_only and args.student:
        raise SystemExit("--lexical-only cannot be combined with --student")
    report = run_evaluation(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    summary: dict[str, Any] = {
        "out": str(args.out),
        "sha256": digest,
        "cell_scope": report["cell_scope"],
        "benchmarks": {},
    }
    for name, benchmark in report["benchmarks"].items():
        entry: dict[str, Any] = {}
        if benchmark.get("student"):
            entry["student"] = benchmark["student"]["metrics"]
        if benchmark.get("lexical_baseline"):
            entry["lexical_matched_128"] = benchmark["lexical_baseline"]["variants"][
                "matched_128"
            ]["metrics"]
            entry["lexical_full_text"] = benchmark["lexical_baseline"]["variants"][
                "full_text"
            ]["metrics"]
        summary["benchmarks"][name] = entry
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
