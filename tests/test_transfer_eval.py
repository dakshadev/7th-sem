"""Offline deterministic tests for the locked three-benchmark transfer evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import evaluate_transfer as evaluation
from scripts import verify_transfer_scores as verifier
from src.config import ModelConfig
from src.model import SmallEncoder
from src.train import load_exported_student

TINY = ModelConfig(
    vocab_size=16,
    max_length=128,
    width=8,
    layers=1,
    heads=2,
    ffn_width=16,
    dropout=0.0,
    pad_token_id=0,
    special_token_ids=(0, 1, 2, 3),
)


class TinyTokenizer:
    """Character/word-offset tokenizer covering both extraction and truncation calls."""

    all_special_ids = [0, 1, 2, 3]

    def __call__(
        self,
        texts: str | list[str],
        max_length: int = 128,
        truncation: bool = True,
        padding: str | bool = "max_length",
        return_attention_mask: bool = True,
        return_tensors: str | None = None,
        return_offsets_mapping: bool = False,
        return_special_tokens_mask: bool = False,
        add_special_tokens: bool = True,
    ) -> dict[str, object]:
        del return_attention_mask
        items = [texts] if isinstance(texts, str) else list(texts)
        if add_special_tokens:
            budget = max(0, max_length - 2)
        else:
            budget = max_length
        encoded_items = []
        for text in items:
            matches = list(re.finditer(r"\S+", text))
            if truncation:
                matches = matches[:budget]
            words = [match.group(0) for match in matches]
            offsets = [(match.start(), match.end()) for match in matches]
            ids = [1] + [4 + (sum(ord(char) for char in word) % 8) for word in words]
            specials = [1] + [0] * len(words)
            if add_special_tokens:
                ids.append(2)
                specials.append(1)
            if return_offsets_mapping or return_special_tokens_mask:
                full_offsets = [(0, 0)] + offsets + ([(0, 0)] if add_special_tokens else [])
                full_specials = [1] + [0] * len(words) + ([1] if add_special_tokens else [])
                encoded = {"input_ids": ids}
                if return_offsets_mapping:
                    encoded["offset_mapping"] = full_offsets
                if return_special_tokens_mask:
                    encoded["special_tokens_mask"] = full_specials
                encoded_items.append(encoded)
                continue
            encoded_items.append({"input_ids": ids, "special_tokens_mask": specials})
        if return_offsets_mapping or return_special_tokens_mask:
            # Match the batch API expected by truncate_texts_with_tokenizer.
            return {
                "input_ids": [item["input_ids"] for item in encoded_items],
                **(
                    {
                        "offset_mapping": [
                            item["offset_mapping"] for item in encoded_items
                        ]
                    }
                    if return_offsets_mapping
                    else {}
                ),
                **(
                    {
                        "special_tokens_mask": [
                            item["special_tokens_mask"] for item in encoded_items
                        ]
                    }
                    if return_special_tokens_mask
                    else {}
                ),
            }
        width = max_length if padding == "max_length" else max(
            len(item["input_ids"]) for item in encoded_items
        )
        rows = []
        masks = []
        for item in encoded_items:
            ids = item["input_ids"]
            mask = [1] * len(ids) + [0] * (width - len(ids))
            rows.append(ids + [0] * (width - len(ids)))
            masks.append(mask)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(rows, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        return {"input_ids": rows, "attention_mask": masks}


def _tiny_model(seed: int = 7) -> SmallEncoder:
    torch.manual_seed(seed)
    return SmallEncoder(TINY).eval()


def _save_student(path: Path, model: SmallEncoder) -> Path:
    torch.save(
        {
            "schema_version": 1,
            "model_config": asdict(TINY),
            "student": model.state_dict(),
        },
        path,
    )
    return path


# ---------------------------------------------------------------------------
# Metric and truncation unit tests
# ---------------------------------------------------------------------------


def test_classification_metrics_hand_values() -> None:
    labels = [0, 0, 0, 1, 1, 1]
    predictions = [0, 0, 1, 1, 1, 0]
    metrics = evaluation.classification_metrics(labels, predictions, 2)
    assert metrics["n"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["macro_f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"][0]["support"] == 3
    assert metrics["per_class"][1]["support"] == 3
    assert metrics["per_class"][0]["f1"] == pytest.approx(2 / 3)
    assert metrics["confusion_matrix"] == [[2, 1], [1, 2]]
    assert metrics["majority_baseline"] == pytest.approx(0.5)


def test_classification_metrics_perfect_and_invalid_shapes() -> None:
    metrics = evaluation.classification_metrics([0, 1, 1], [0, 1, 1], 2)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    with pytest.raises(ValueError, match="empty"):
        evaluation.classification_metrics([], [], 2)
    with pytest.raises(ValueError, match="matching"):
        evaluation.classification_metrics([0, 1], [0], 2)
    with pytest.raises(ValueError, match="outside"):
        evaluation.classification_metrics([0, 1], [0, 2], 2)


def test_regression_metrics_spearman_and_pearson_hand_values() -> None:
    labels = [1.0, 2.0, 3.0, 4.0, 5.0]
    predictions = [1.0, 2.0, 10.0, 4.0, 5.0]
    metrics = evaluation.regression_metrics(labels, predictions)
    assert metrics["n"] == 5
    assert metrics["spearman"]["defined"] is True
    assert metrics["pearson"]["defined"] is True
    # Ranks of predictions are [1, 2, 5, 3, 4]; sum(d^2)=6.
    assert metrics["spearman"]["value"] == pytest.approx(0.7)
    assert metrics["pearson"]["value"] == pytest.approx(10.0 / np.sqrt(492.0))

    perfect = evaluation.regression_metrics([1, 2, 3], [1, 2, 3])
    assert perfect["spearman"]["value"] == pytest.approx(1.0)
    assert perfect["pearson"]["value"] == pytest.approx(1.0)


def test_regression_undefined_correlations_are_flagged_not_zero() -> None:
    constant_predictions = evaluation.regression_metrics([1, 2, 3], [2, 2, 2])
    for key in ("spearman", "pearson"):
        assert constant_predictions[key]["defined"] is False
        assert constant_predictions[key]["value"] is None
        assert constant_predictions[key]["reason"] == "constant_predictions"

    constant_labels = evaluation.regression_metrics([2, 2, 2], [1, 2, 3])
    for key in ("spearman", "pearson"):
        assert constant_labels[key]["defined"] is False
        assert constant_labels[key]["value"] is None
        assert constant_labels[key]["reason"] == "constant_true_scores"

    both_constant = evaluation.regression_metrics([2, 2], [3, 3])
    assert both_constant["spearman"]["reason"] == (
        "constant_true_scores_and_constant_predictions"
    )

    one_sample = evaluation.regression_metrics([1], [2])
    assert one_sample["spearman"]["defined"] is False
    assert one_sample["spearman"]["reason"] == "insufficient_samples"

    # The independent verifier must agree with the same undefined semantics.
    verifier_constant = verifier.reg_metrics([1, 2, 3], [2, 2, 2])
    assert verifier_constant["spearman"]["defined"] is False
    assert verifier_constant["spearman"]["value"] is None
    assert verifier_constant["spearman"]["reason"] == "constant_predictions"


def test_truncate_texts_uses_tokenizer_offsets() -> None:
    tokenizer = TinyTokenizer()
    text = "one two three four five six"
    truncated = evaluation.truncate_texts_with_tokenizer(
        tokenizer, [text], max_length=6
    )
    assert truncated == ["one two three four"]
    short = "one two"
    assert evaluation.truncate_texts_with_tokenizer(
        tokenizer, [short], max_length=6
    ) == [short]
    long_batch = evaluation.truncate_texts_with_tokenizer(
        tokenizer, [text, "alpha beta gamma delta epsilon"], max_length=6
    )
    assert long_batch == ["one two three four", "alpha beta gamma delta"]


def test_truncated_lexical_check_uses_truncated_fit_and_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[list[str], list[str]]] = []

    def fake_fit(fit_texts, fit_labels, eval_texts, *, seed, n_classes):
        del seed
        captured.append((list(fit_texts), list(eval_texts)))
        predictions = np.zeros(len(eval_texts), dtype=np.int64)
        confidence = np.full(len(eval_texts), 0.5)
        probabilities = np.zeros((len(eval_texts), n_classes))
        probabilities[:, 0] = 0.5
        probabilities[:, 1] = 0.5
        return (
            SimpleNamespace(vocabulary_={"x": 1}),
            None,
            predictions,
            confidence,
            0.01,
            probabilities,
        )

    monkeypatch.setattr(evaluation, "_fit_lexical_classifier", fake_fit)
    tokenizer = TinyTokenizer()
    model = _tiny_model()
    fit_texts = ["one two three four five six seven", "alpha beta gamma delta epsilon zeta"]
    eval_texts = ["one two three four five six seven", "alpha beta gamma delta epsilon zeta"]
    cell = evaluation.evaluate_classification_cell(
        model,
        tokenizer,
        fit_texts=fit_texts,
        fit_labels=[0, 1],
        eval_texts=eval_texts,
        eval_labels=[0, 1],
        eval_row_ids=[0, 1],
        eval_group_ids=[0, 1],
        n_classes=2,
        max_length=8,
        batch_size=2,
        device=torch.device("cpu"),
        seed=42,
        bootstrap_resamples=5,
    )
    assert len(captured) == 2
    matched_fit, matched_eval = captured[0]
    full_fit, full_eval = captured[1]
    assert matched_fit == [
        "one two three four five six",
        "alpha beta gamma delta epsilon zeta",
    ]
    assert matched_eval == matched_fit
    assert full_fit == fit_texts and full_eval == eval_texts
    assert cell["lexical_baseline"]["variants"]["matched_128"]["predictions"][0][
        "row_id"
    ] == 0


def test_artifact_count_guard_empty_extraction_fails() -> None:
    model = _tiny_model()
    tokenizer = TinyTokenizer()
    with pytest.raises(ValueError, match="empty extraction"):
        evaluation.extract_embeddings(
            model,
            tokenizer,
            [],
            max_length=128,
            batch_size=2,
            device=torch.device("cpu"),
        )


def test_extraction_matches_masked_mean_and_is_deterministic() -> None:
    model = _tiny_model()
    tokenizer = TinyTokenizer()
    texts = ["cat sits", "dog runs fast"]
    first, _ = evaluation.extract_embeddings(
        model,
        tokenizer,
        texts,
        max_length=128,
        batch_size=1,
        device=torch.device("cpu"),
    )
    second, _ = evaluation.extract_embeddings(
        model,
        tokenizer,
        texts,
        max_length=128,
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert first.shape == (2, TINY.width)
    assert np.allclose(first, second)
    assert np.isfinite(first).all()


# ---------------------------------------------------------------------------
# Synthetic manifest/doc helpers for verifier tests
# ---------------------------------------------------------------------------


def _digest(values: list[object]) -> str:
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def _tiny_rules() -> dict[str, object]:
    return {
        "text_normalization": "verbatim",
        "matched_lexical_truncation": "tokenizer offsets max_length=128",
        "probe_head": {
            "scaler": "StandardScaler",
            "classifier": "LogisticRegression",
            "C": 1.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "seed": 42,
        },
        "lexical_classifier": {"vectorizer": "TF-IDF"},
        "lexical_regressor": {"regressor": "Ridge(alpha=1.0)"},
        "sts_b_scoring": "cosine + Spearman/Pearson",
        "bootstrap": "percentile by groups",
    }


def _parquet_entry(filename: str, sha: str, rows: int) -> dict[str, object]:
    return {"filename": filename, "sha256": sha, "rows": rows, "url": "https://example.invalid"}


def _classification_manifest(
    name: str,
    *,
    dataset: str,
    subset: str | None,
    revision: str,
    label_names: list[str],
    fit_texts: list[str],
    fit_labels: list[int],
    eval_texts: list[str],
    eval_labels: list[int],
    tuning_texts: list[str] | None = None,
    tuning_labels: list[int] | None = None,
) -> dict[str, object]:
    fit_ids = list(range(len(fit_texts)))
    eval_ids = list(range(1_000, 1_000 + len(eval_texts)))
    tuning_ids = list(range(2_000, 2_000 + len(tuning_texts or [])))
    tuning_split = "train" if tuning_texts else None
    parquet = {
        "train": _parquet_entry(f"{name}/train.parquet", "a" * 64, 100),
        "validation" if name == "sst2" else "test": _parquet_entry(
            f"{name}/eval.parquet", "b" * 64, 100
        ),
    }
    tuning = {
        "split": tuning_split,
        "used": False,
        "excluded_from_probe_fit": True,
        "row_ids": tuning_ids,
        "labels": tuning_labels or [],
        "row_ids_sha256": _digest(tuning_ids),
        "labels_sha256": _digest(tuning_labels or []),
        "texts_sha256": _digest(tuning_texts or []),
    }
    benchmark = {
        "task": "classification",
        "dataset": dataset,
        "subset": subset,
        "revision": revision,
        "split_names": {
            "probe_fit": "train",
            "tuning": tuning_split,
            "evaluation": "validation" if name == "sst2" else "test",
        },
        "parquet": parquet,
        "text_fields": ["text" if name == "ag_news" else "sentence"],
        "label_field": "label",
        "label_names": label_names,
        "probe_fit": {
            "split": "train",
            "pool_size": 100,
            "requested": len(fit_ids),
            "used": len(fit_ids),
            "sampler": "test",
            "sampling_seed": 42,
            "row_ids": fit_ids,
            "labels": fit_labels,
            "row_ids_sha256": _digest(fit_ids),
            "labels_sha256": _digest(fit_labels),
            "texts_sha256": _digest(fit_texts),
            "class_counts": {},
        },
        "tuning": tuning,
        "evaluation": {
            "split": "validation" if name == "sst2" else "test",
            "pool_size": 100,
            "used": len(eval_ids),
            "row_ids": eval_ids,
            "labels": eval_labels,
            "group_ids": eval_ids,
            "row_ids_sha256": _digest(eval_ids),
            "labels_sha256": _digest(eval_labels),
            "texts_sha256": _digest(eval_texts),
            "class_counts": {},
        },
        "disjointness": {
            "probe_fit_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": True,
                "composite_split_row_intersection": 0,
                "exact_text_intersection": 0,
            },
            "probe_fit_vs_tuning": {
                "row_id_namespace": "same official split (train)",
                "row_id_intersection": 0,
                "exact_text_intersection": 0,
            },
            "tuning_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": True,
                "composite_split_row_intersection": 0,
                "exact_text_intersection": 0,
            },
        },
    }
    return benchmark


def _stsb_manifest(
    fit_pairs: list[tuple[str, str]],
    fit_scores: list[float],
    eval_pairs: list[tuple[str, str]],
    eval_scores: list[float],
) -> dict[str, object]:
    fit_ids = list(range(len(fit_pairs)))
    eval_ids = list(range(1_000, 1_000 + len(eval_pairs)))
    group_ids = [f"p{row_id}" for row_id in eval_ids]
    return {
        "task": "regression_similarity",
        "dataset": "nyu-mll/glue",
        "subset": "stsb",
        "revision": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
        "split_names": {
            "probe_fit": None,
            "lexical_baseline_fit": "train",
            "evaluation": "validation",
        },
        "parquet": {
            "train": _parquet_entry("stsb/train.parquet", "c" * 64, 100),
            "validation": _parquet_entry("stsb/validation.parquet", "d" * 64, 100),
        },
        "text_fields": ["sentence1", "sentence2"],
        "score_field": "label",
        "score_range": [0.0, 5.0],
        "probe_fit": {"split": None, "used": 0, "row_ids": []},
        "tuning": {"split": None, "used": False, "row_ids": []},
        "lexical_baseline_fit": {
            "split": "train",
            "pool_size": 100,
            "used": len(fit_ids),
            "excluded_rows": 0,
            "row_ids": fit_ids,
            "scores": fit_scores,
            "row_ids_sha256": _digest(fit_ids),
            "scores_sha256": _digest(fit_scores),
            "pairs_sha256": _digest([[a, b] for a, b in fit_pairs]),
        },
        "evaluation": {
            "split": "validation",
            "pool_size": 100,
            "used": len(eval_ids),
            "row_ids": eval_ids,
            "scores": eval_scores,
            "group_ids": group_ids,
            "n_groups": len(set(group_ids)),
            "row_ids_sha256": _digest(eval_ids),
            "scores_sha256": _digest(eval_scores),
            "pairs_sha256": _digest([[a, b] for a, b in eval_pairs]),
        },
        "disjointness": {
            "probe_fit_vs_evaluation": {"composite_split_row_intersection": 0},
            "lexical_baseline_fit_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": True,
                "composite_split_row_intersection": 0,
                "exact_pair_intersection": 0,
                "unordered_pair_intersection": 0,
            },
            "official_train_validation_overlap_before_exclusion": {
                "exact_pair_train_row_ids": [],
                "unordered_pair_train_row_ids": [],
            },
        },
    }


def _tiny_data() -> dict[str, object]:
    ag_topics = ["world", "sports", "business", "tech"]
    ag_fit = [
        f"{topic} story film {index}"
        for index, topic in enumerate(ag_topics * 2)
    ]
    ag_fit_labels = [index % 4 for index in range(len(ag_fit))]
    ag_eval = [
        f"{topic} report film {index}"
        for index, topic in enumerate(ag_topics * 2)
    ]
    ag_eval_labels = [index % 4 for index in range(len(ag_eval))]
    sst_fit = ["good film", "great film", "bad film", "awful film"]
    sst_fit_labels = [1, 1, 0, 0]
    sst_eval = ["good film now", "great film today", "bad film now", "awful film today"]
    sst_eval_labels = [1, 1, 0, 0]
    sst_tuning = ["good film extra", "great film extra", "bad film extra", "awful film extra"]
    sst_tuning_labels = [1, 1, 0, 0]
    stsb_fit = [
        ("a cat sits", "a cat runs"),
        ("a dog sits", "a dog runs"),
        ("a cat sits", "a dog runs"),
        ("a dog sits", "a cat runs"),
    ]
    stsb_fit_scores = [4.0, 3.0, 2.0, 1.0]
    stsb_eval = [
        ("a cat sits", "a cat runs"),
        ("a dog sits", "a dog runs"),
        ("a cat runs", "a dog sits"),
        ("a dog runs", "a cat sits"),
    ]
    stsb_eval_scores = [5.0, 4.0, 2.5, 1.0]
    return {
        "ag_news": (ag_fit, ag_fit_labels, ag_eval, ag_eval_labels),
        "sst2": (
            sst_fit,
            sst_fit_labels,
            sst_eval,
            sst_eval_labels,
            sst_tuning,
            sst_tuning_labels,
        ),
        "stsb": (stsb_fit, stsb_fit_scores, stsb_eval, stsb_eval_scores),
    }


def _tiny_manifest() -> dict[str, object]:
    data = _tiny_data()
    ag_fit, ag_fit_labels, ag_eval, ag_eval_labels = data["ag_news"]
    sst_fit, sst_fit_labels, sst_eval, sst_eval_labels, sst_tuning, sst_tuning_labels = (
        data["sst2"]
    )
    stsb_fit, stsb_fit_scores, stsb_eval, stsb_eval_scores = data["stsb"]
    tokenizer_hashes = {
        "config.json": "1" * 64,
        "tokenizer.json": "2" * 64,
        "tokenizer_config.json": "3" * 64,
        "vocab.txt": "4" * 64,
    }
    manifest = {
        "schema_version": 1,
        "name": "three-track-transfer-eval-v1",
        "seeds": {
            "split_sampling": {
                "ag_news": 42,
                "sst2_probe_fit": 42,
                "sst2_tuning_reserved": 43,
            },
            "probe_fit_seed": 42,
            "probe_fit_seed_list": [42],
            "lexical_fit_seed": 42,
            "bootstrap_seed": 42,
            "bootstrap_resamples": 1000,
            "student_init_reference_seeds": [17, 43, 59],
        },
        "tokenizer": {
            "name": "google-bert/bert-base-uncased",
            "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
            "sha256": tokenizer_hashes,
            "max_length": 128,
            "truncation": "right",
            "padding": "max_length",
            "pooling": "masked mean excluding specials",
        },
        "rules": _tiny_rules(),
        "expected_counts": {
            "ag_news": {"probe_fit": 8, "evaluation": 8, "tuning": 0},
            "sst2": {"probe_fit": 4, "evaluation": 4, "tuning": 4},
            "stsb": {"lexical_baseline_fit": 4, "evaluation": 4, "probe_fit": 0},
        },
        "benchmarks": {
            "ag_news": _classification_manifest(
                "ag_news",
                dataset="fancyzhx/ag_news",
                subset="default",
                revision="eb185aade064a813bc0b7f42de02595523103ca4",
                label_names=["World", "Sports", "Business", "Sci/Tech"],
                fit_texts=ag_fit,
                fit_labels=ag_fit_labels,
                eval_texts=ag_eval,
                eval_labels=ag_eval_labels,
            ),
            "sst2": _classification_manifest(
                "sst2",
                dataset="nyu-mll/glue",
                subset="sst2",
                revision="bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
                label_names=["negative", "positive"],
                fit_texts=sst_fit,
                fit_labels=sst_fit_labels,
                eval_texts=sst_eval,
                eval_labels=sst_eval_labels,
                tuning_texts=sst_tuning,
                tuning_labels=sst_tuning_labels,
            ),
            "stsb": _stsb_manifest(stsb_fit, stsb_fit_scores, stsb_eval, stsb_eval_scores),
        },
    }
    return manifest


def _build_doc(
    manifest: dict[str, object], model: SmallEncoder, tokenizer: TinyTokenizer
) -> dict[str, object]:
    data = _tiny_data()
    benchmarks: dict[str, object] = {}
    for name in ("ag_news", "sst2", "stsb"):
        bench = manifest["benchmarks"][name]
        if name == "ag_news":
            fit_texts, fit_labels, eval_texts, eval_labels = data[name]
            cell = evaluation.evaluate_classification_cell(
                model,
                tokenizer,
                fit_texts=fit_texts,
                fit_labels=fit_labels,
                eval_texts=eval_texts,
                eval_labels=eval_labels,
                eval_row_ids=bench["evaluation"]["row_ids"],
                eval_group_ids=bench["evaluation"]["group_ids"],
                n_classes=4,
                max_length=128,
                batch_size=2,
                device=torch.device("cpu"),
                seed=42,
                bootstrap_resamples=1000,
            )
            benchmarks[name] = {
                "task": "classification",
                "dataset": bench["dataset"],
                "subset": bench["subset"],
                "revision": bench["revision"],
                "split_names": bench["split_names"],
                "parquet_sha256": {
                    split: entry["sha256"] for split, entry in bench["parquet"].items()
                },
                "probe_fit": {
                    "split": bench["probe_fit"]["split"],
                    "used": bench["probe_fit"]["used"],
                    "row_ids_sha256": bench["probe_fit"]["row_ids_sha256"],
                    "labels_sha256": bench["probe_fit"]["labels_sha256"],
                    "texts_sha256": bench["probe_fit"]["texts_sha256"],
                    "class_counts": bench["probe_fit"]["class_counts"],
                    "sampling_seed": bench["probe_fit"]["sampling_seed"],
                },
                "evaluation": {
                    "split": bench["evaluation"]["split"],
                    "used": bench["evaluation"]["used"],
                    "row_ids": bench["evaluation"]["row_ids"],
                    "labels": bench["evaluation"]["labels"],
                    "group_ids": bench["evaluation"]["group_ids"],
                    "row_ids_sha256": bench["evaluation"]["row_ids_sha256"],
                    "labels_sha256": bench["evaluation"]["labels_sha256"],
                    "texts_sha256": bench["evaluation"]["texts_sha256"],
                    "class_counts": bench["evaluation"]["class_counts"],
                },
                "student": cell["student"],
                "lexical_baseline": cell["lexical_baseline"],
            }
        elif name == "sst2":
            fit_texts, fit_labels, eval_texts, eval_labels, _, _ = data[name]
            cell = evaluation.evaluate_classification_cell(
                model,
                tokenizer,
                fit_texts=fit_texts,
                fit_labels=fit_labels,
                eval_texts=eval_texts,
                eval_labels=eval_labels,
                eval_row_ids=bench["evaluation"]["row_ids"],
                eval_group_ids=bench["evaluation"]["group_ids"],
                n_classes=2,
                max_length=128,
                batch_size=2,
                device=torch.device("cpu"),
                seed=42,
                bootstrap_resamples=1000,
            )
            benchmarks[name] = {
                "task": "classification",
                "dataset": bench["dataset"],
                "subset": bench["subset"],
                "revision": bench["revision"],
                "split_names": bench["split_names"],
                "parquet_sha256": {
                    split: entry["sha256"] for split, entry in bench["parquet"].items()
                },
                "probe_fit": {
                    "split": bench["probe_fit"]["split"],
                    "used": bench["probe_fit"]["used"],
                    "row_ids_sha256": bench["probe_fit"]["row_ids_sha256"],
                    "labels_sha256": bench["probe_fit"]["labels_sha256"],
                    "texts_sha256": bench["probe_fit"]["texts_sha256"],
                    "class_counts": bench["probe_fit"]["class_counts"],
                    "sampling_seed": bench["probe_fit"]["sampling_seed"],
                },
                "evaluation": {
                    "split": bench["evaluation"]["split"],
                    "used": bench["evaluation"]["used"],
                    "row_ids": bench["evaluation"]["row_ids"],
                    "labels": bench["evaluation"]["labels"],
                    "group_ids": bench["evaluation"]["group_ids"],
                    "row_ids_sha256": bench["evaluation"]["row_ids_sha256"],
                    "labels_sha256": bench["evaluation"]["labels_sha256"],
                    "texts_sha256": bench["evaluation"]["texts_sha256"],
                    "class_counts": bench["evaluation"]["class_counts"],
                },
                "student": cell["student"],
                "lexical_baseline": cell["lexical_baseline"],
            }
        else:
            fit_pairs, fit_scores, eval_pairs, eval_scores = data[name]
            cell = evaluation.evaluate_regression_cell(
                model,
                tokenizer,
                lexical_fit_pairs=fit_pairs,
                lexical_fit_scores=fit_scores,
                eval_pairs=eval_pairs,
                eval_scores=eval_scores,
                eval_row_ids=bench["evaluation"]["row_ids"],
                eval_group_ids=bench["evaluation"]["group_ids"],
                max_length=128,
                batch_size=2,
                device=torch.device("cpu"),
                seed=42,
                bootstrap_resamples=1000,
            )
            benchmarks[name] = {
                "task": "regression_similarity",
                "dataset": bench["dataset"],
                "subset": bench["subset"],
                "revision": bench["revision"],
                "split_names": bench["split_names"],
                "parquet_sha256": {
                    split: entry["sha256"] for split, entry in bench["parquet"].items()
                },
                "lexical_baseline_fit": {
                    "split": bench["lexical_baseline_fit"]["split"],
                    "used": bench["lexical_baseline_fit"]["used"],
                    "excluded_rows": bench["lexical_baseline_fit"]["excluded_rows"],
                    "row_ids_sha256": bench["lexical_baseline_fit"]["row_ids_sha256"],
                    "scores_sha256": bench["lexical_baseline_fit"]["scores_sha256"],
                    "pairs_sha256": bench["lexical_baseline_fit"]["pairs_sha256"],
                },
                "evaluation": {
                    "split": bench["evaluation"]["split"],
                    "used": bench["evaluation"]["used"],
                    "row_ids": bench["evaluation"]["row_ids"],
                    "scores": bench["evaluation"]["scores"],
                    "group_ids": bench["evaluation"]["group_ids"],
                    "n_groups": bench["evaluation"]["n_groups"],
                    "row_ids_sha256": bench["evaluation"]["row_ids_sha256"],
                    "scores_sha256": bench["evaluation"]["scores_sha256"],
                    "pairs_sha256": bench["evaluation"]["pairs_sha256"],
                },
                "student": cell["student"],
                "lexical_baseline": cell["lexical_baseline"],
            }
    tokenizer_meta = dict(manifest["tokenizer"])
    tokenizer_meta["hash_verified"] = True
    tokenizer_meta["local_dir"] = None
    return {
        "schema_version": 1,
        "package": "three-track-transfer-eval",
        "cell_scope": "full",
        "manifest": {"sha256": "", "name": manifest["name"]},
        "seeds": manifest["seeds"],
        "tokenizer": tokenizer_meta,
        "rules": manifest["rules"],
        "student": {"source_sha256": "e" * 64},
        "pretrained_reference": None,
        "benchmarks": benchmarks,
    }


def test_verify_manifest_disjointness_rejects_overlap() -> None:
    manifest = _tiny_manifest()
    evaluation.verify_manifest_hashes(manifest)
    tampered = copy.deepcopy(manifest)
    tampered["benchmarks"]["sst2"]["tuning"]["row_ids"] = [0, 1, 2, 3]
    tampered["benchmarks"]["sst2"]["tuning"]["row_ids_sha256"] = _digest([0, 1, 2, 3])
    with pytest.raises(ValueError, match="overlap"):
        evaluation.verify_manifest_hashes(tampered)

    same_split = copy.deepcopy(manifest)
    same_split["benchmarks"]["ag_news"]["evaluation"]["split"] = "train"
    with pytest.raises(ValueError, match="share a split"):
        evaluation.verify_manifest_hashes(same_split)


def test_verify_recomputation_passes_and_detects_tampered_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        verifier,
        "EXPECTED_COUNTS",
        {
            "ag_news": {"probe_fit": 8, "evaluation": 8, "tuning": 0},
            "sst2": {"probe_fit": 4, "evaluation": 4, "tuning": 4},
            "stsb": {"lexical_baseline_fit": 4, "evaluation": 4, "probe_fit": 0},
        },
    )
    manifest = _tiny_manifest()
    model = _tiny_model()
    tokenizer = TinyTokenizer()
    doc = _build_doc(manifest, model, tokenizer)
    manifest_path = tmp_path / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2).encode()
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    doc["manifest"]["sha256"] = manifest_sha
    predictions_bytes = json.dumps(doc, indent=2).encode()
    predictions_sha = hashlib.sha256(predictions_bytes).hexdigest()

    report = verifier.verify_document(
        manifest,
        doc,
        manifest_sha=manifest_sha,
        predictions_sha=predictions_sha,
        scope="full",
        manifest_path=manifest_path,
        verify_bootstrap=True,
    )
    assert report["status"] == "passed", report["failures"][:5]
    assert report["checks_failed"] == 0
    assert report["checks_passed"] == report["checks_run"] > 0

    tampered = copy.deepcopy(doc)
    first = tampered["benchmarks"]["ag_news"]["student"]["predictions"][0]
    first["prediction"] = (int(first["prediction"]) + 1) % 4
    tampered_bytes = json.dumps(tampered, indent=2).encode()
    report_tampered = verifier.verify_document(
        manifest,
        tampered,
        manifest_sha=manifest_sha,
        predictions_sha=hashlib.sha256(tampered_bytes).hexdigest(),
        scope="full",
        manifest_path=manifest_path,
        verify_bootstrap=False,
    )
    assert report_tampered["status"] == "failed"
    assert any("metrics" in failure["name"] for failure in report_tampered["failures"])


def test_lexical_only_scope_verifier_accepts_documented_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        verifier,
        "EXPECTED_COUNTS",
        {
            "ag_news": {"probe_fit": 8, "evaluation": 8, "tuning": 0},
            "sst2": {"probe_fit": 4, "evaluation": 4, "tuning": 4},
            "stsb": {"lexical_baseline_fit": 4, "evaluation": 4, "probe_fit": 0},
        },
    )
    manifest = _tiny_manifest()
    model = _tiny_model()
    tokenizer = TinyTokenizer()
    doc = _build_doc(manifest, model, tokenizer)
    doc["cell_scope"] = "lexical_only"
    doc["student"] = None
    for bench in doc["benchmarks"].values():
        bench["student"] = None
    manifest_path = tmp_path / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2).encode()
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    doc["manifest"]["sha256"] = manifest_sha
    report = verifier.verify_document(
        manifest,
        doc,
        manifest_sha=manifest_sha,
        predictions_sha="0" * 64,
        scope="lexical",
        manifest_path=manifest_path,
        verify_bootstrap=False,
    )
    assert report["status"] == "passed", report["failures"][:5]


def test_saved_tiny_student_fixture_and_regression_cell(tmp_path: Path) -> None:
    model = _tiny_model(seed=11)
    path = _save_student(tmp_path / "student.pt", model)
    loaded = load_exported_student(path, device="cpu")
    loaded.requires_grad_(False)
    tokenizer = TinyTokenizer()
    data = _tiny_data()
    fit_pairs, fit_scores, eval_pairs, eval_scores = data["stsb"]
    cell = evaluation.evaluate_regression_cell(
        loaded,
        tokenizer,
        lexical_fit_pairs=fit_pairs,
        lexical_fit_scores=fit_scores,
        eval_pairs=eval_pairs,
        eval_scores=eval_scores,
        eval_row_ids=[0, 1, 2, 3],
        eval_group_ids=["p0", "p1", "p2", "p3"],
        max_length=128,
        batch_size=2,
        device=torch.device("cpu"),
        seed=42,
        bootstrap_resamples=20,
    )
    assert len(cell["student"]["predictions"]) == 4
    assert set(cell["lexical_baseline"]["variants"]) == {"matched_128", "full_text"}
    assert cell["student"]["metrics"]["n"] == 4
    assert "spearman" in cell["student"]["metrics"]
    assert cell["student"]["metrics"]["spearman"]["defined"] in (True, False)

    constant_cosine, zero_pairs = evaluation.cosine_scores(
        np.ones((3, 4), dtype=np.float32), np.ones((3, 4), dtype=np.float32)
    )
    assert zero_pairs == 0
    assert np.allclose(constant_cosine, 1.0)
    undefined = evaluation.regression_metrics([1, 2, 3], constant_cosine)
    assert undefined["spearman"]["defined"] is False
    assert undefined["spearman"]["value"] is None


def test_model_summary_and_probe_metrics_recompute(tmp_path: Path) -> None:
    model = _tiny_model(seed=5)
    model.requires_grad_(False)
    path = _save_student(tmp_path / "student.pt", model)
    loaded = load_exported_student(path, device="cpu")
    loaded.requires_grad_(False)
    summary = evaluation.model_summary(
        loaded, source_path=path, role="frozen student export"
    )
    assert summary["parameters"] > 0
    assert summary["trainable_parameters_after_freeze"] == 0
    assert summary["source_sha256"] == verifier.sha256_file(path)
    assert summary["parameter_megabytes"] > 0

    data = _tiny_data()
    fit_texts, fit_labels, eval_texts, eval_labels = data["ag_news"]
    cell = evaluation.evaluate_classification_cell(
        loaded,
        TinyTokenizer(),
        fit_texts=fit_texts,
        fit_labels=fit_labels,
        eval_texts=eval_texts,
        eval_labels=eval_labels,
        eval_row_ids=list(range(8)),
        eval_group_ids=list(range(8)),
        n_classes=4,
        max_length=128,
        batch_size=2,
        device=torch.device("cpu"),
        seed=42,
        bootstrap_resamples=20,
    )
    stored = cell["student"]["predictions"]
    predictions = [row["prediction"] for row in stored]
    recomputed = evaluation.classification_metrics(eval_labels, predictions, 4)
    assert cell["student"]["metrics"]["accuracy"] == pytest.approx(
        recomputed["accuracy"]
    )
    assert cell["student"]["metrics"]["macro_f1"] == pytest.approx(
        recomputed["macro_f1"]
    )
