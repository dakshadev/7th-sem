"""Independent verifier for three-benchmark transfer-evaluation JSON.

Recomputes every reported metric and grouped bootstrap interval from the stored
per-prediction rows and the locked manifest labels/scores. It never imports the evaluator;
metric formulas, bootstrap resampling and manifest checks are re-implemented here. The
report lists every check and exits nonzero when any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

EXPECTED_COUNTS = {
    "ag_news": {"probe_fit": 6_000, "evaluation": 2_000, "tuning": 0},
    "sst2": {"probe_fit": 2_000, "evaluation": 872, "tuning": 2_000},
    "stsb": {"lexical_baseline_fit": 5_738, "evaluation": 1_500, "probe_fit": 0},
}
EXPECTED_BENCHMARKS = {"ag_news", "sst2", "stsb"}
CLASSIFICATION = {"ag_news", "sst2"}
REGRESSION = {"stsb"}
ATOL = 1e-9
BOOTSTRAP_ATOL = 1e-6


class Checker:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        record = {"name": name, "passed": bool(condition), "detail": detail}
        self.checks.append(record)
        if not condition:
            self.failures.append(record)
        return bool(condition)

    def close(
        self,
        name: str,
        actual: Any,
        expected: Any,
        *,
        atol: float = ATOL,
        detail: str = "",
    ) -> bool:
        if actual is None or expected is None:
            return self.check(
                name, actual is None and expected is None, f"{detail} {actual!r} vs {expected!r}"
            )
        if isinstance(actual, bool) or isinstance(expected, bool):
            return self.check(name, actual == expected, detail)
        try:
            actual_float, expected_float = float(actual), float(expected)
        except (TypeError, ValueError):
            return self.check(name, actual == expected, f"{detail} {actual!r} vs {expected!r}")
        difference = abs(actual_float - expected_float)
        passed = math.isfinite(actual_float) and math.isfinite(expected_float) and (
            difference <= atol
        )
        return self.check(
            name,
            passed,
            f"{detail} actual={actual_float!r} expected={expected_float!r} "
            f"absdiff={difference:.3g}",
        )

    def warn(self, name: str, detail: str) -> None:
        self.warnings.append({"name": name, "detail": detail})


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_list_digest(values: list[Any]) -> str:
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Independent metric implementations
# ---------------------------------------------------------------------------


def class_metrics(labels: Any, predictions: Any, n_classes: int) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("bad label/prediction shapes")
    flat = y_true * n_classes + y_pred
    confusion = np.bincount(flat, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    per_class = []
    f1_values = []
    for label in range(n_classes):
        tp = int(confusion[label, label])
        fp = int(confusion[:, label].sum() - tp)
        fn = int(confusion[label, :].sum() - tp)
        support = int(confusion[label, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per_class.append(
            {
                "label": label,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": support,
            }
        )
        f1_values.append(f1)
    return {
        "n": int(y_true.size),
        "num_classes": int(n_classes),
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean(f1_values)),
        "majority_baseline": float(confusion.sum(axis=1).max() / y_true.size),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = math.sqrt(
        float(np.dot(x_centered, x_centered)) * float(np.dot(y_centered, y_centered))
    )
    if denominator <= 1e-30:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    return _pearson(rankdata(x, method="average"), rankdata(y, method="average"))


def reg_metrics(labels: Any, predictions: Any) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.float64)
    y_pred = np.asarray(predictions, dtype=np.float64)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("bad score/prediction shapes")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("non-finite scores")
    reason = None
    if y_true.size < 2:
        reason = "insufficient_samples"
    else:
        true_constant = bool(np.all(y_true == y_true[0]))
        pred_constant = bool(np.all(y_pred == y_pred[0]))
        if true_constant and pred_constant:
            reason = "constant_true_scores_and_constant_predictions"
        elif true_constant:
            reason = "constant_true_scores"
        elif pred_constant:
            reason = "constant_predictions"

    def item(value: float | None) -> dict[str, Any]:
        defined = value is not None and math.isfinite(value)
        return {
            "value": float(value) if defined else None,
            "defined": bool(defined),
            "reason": reason,
        }

    if reason is not None:
        return {"n": int(y_true.size), "spearman": item(None), "pearson": item(None)}
    return {
        "n": int(y_true.size),
        "spearman": item(_spearman(y_true, y_pred)),
        "pearson": item(_pearson(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------


def check_manifest(manifest: dict[str, Any], checker: Checker, manifest_path: Path) -> None:
    checker.check("manifest.schema_version", manifest.get("schema_version") == 1)
    checker.check("manifest.name", manifest.get("name") == "three-track-transfer-eval-v1")
    benchmarks = manifest.get("benchmarks") or {}
    checker.check(
        "manifest.benchmarks_exact", set(benchmarks) == EXPECTED_BENCHMARKS,
        f"got {sorted(benchmarks)}",
    )
    seeds = manifest.get("seeds") or {}
    checker.check("seeds.probe_fit_seed_list", seeds.get("probe_fit_seed_list") == [42])
    checker.check("seeds.probe_fit_seed", seeds.get("probe_fit_seed") == 42)
    checker.check("seeds.lexical_fit_seed", seeds.get("lexical_fit_seed") == 42)
    checker.check("seeds.bootstrap_seed", seeds.get("bootstrap_seed") == 42)
    checker.check("seeds.bootstrap_resamples", seeds.get("bootstrap_resamples") == 1000)
    checker.check(
        "seeds.student_init_reference_seeds",
        seeds.get("student_init_reference_seeds") == [17, 43, 59],
    )
    split_sampling = seeds.get("split_sampling") or {}
    checker.check("seeds.split_sampling.ag_news", split_sampling.get("ag_news") == 42)
    checker.check(
        "seeds.split_sampling.sst2_probe_fit", split_sampling.get("sst2_probe_fit") == 42
    )
    checker.check(
        "seeds.split_sampling.sst2_tuning_reserved",
        split_sampling.get("sst2_tuning_reserved") == 43,
    )
    checker.check(
        "manifest.expected_counts", manifest.get("expected_counts") == EXPECTED_COUNTS,
        f"got {manifest.get('expected_counts')}",
    )

    tokenizer = manifest.get("tokenizer") or {}
    checker.check("tokenizer.name", tokenizer.get("name") == "google-bert/bert-base-uncased")
    checker.check(
        "tokenizer.revision",
        tokenizer.get("revision") == "86b5e0934494bd15c9632b12f734a8a67f723594",
    )
    hashes = tokenizer.get("sha256") or {}
    checker.check(
        "tokenizer.files",
        set(hashes) == {"config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"},
        f"got {sorted(hashes)}",
    )
    checker.check(
        "tokenizer.hashes_well_formed",
        all(isinstance(value, str) and len(value) == 64 for value in hashes.values()),
    )
    checker.check("tokenizer.max_length", tokenizer.get("max_length") == 128)
    for key in ("truncation", "padding", "pooling"):
        checker.check(f"tokenizer.{key}_present", bool(tokenizer.get(key)))

    rules = manifest.get("rules") or {}
    for key in (
        "text_normalization",
        "matched_lexical_truncation",
        "probe_head",
        "lexical_classifier",
        "lexical_regressor",
        "sts_b_scoring",
        "bootstrap",
    ):
        checker.check(f"rules.{key}_present", key in rules, f"missing {key}")
    probe_head = rules.get("probe_head") or {}
    checker.check("rules.probe_head.C", probe_head.get("C") == 1.0)
    checker.check("rules.probe_head.max_iter", probe_head.get("max_iter") == 1000)
    checker.check("rules.probe_head.seed", probe_head.get("seed") == 42)

    source_path = None
    if "source_manifest" in benchmarks.get("ag_news", {}):
        source_path = benchmarks["ag_news"].get("source_manifest")
        repo_root = manifest_path.resolve().parents[2]
        candidate = repo_root / str(source_path)
        if candidate.is_file():
            actual = sha256_file(candidate)
            checker.check(
                "ag_news.source_manifest_sha256",
                actual == benchmarks["ag_news"].get("source_manifest_sha256"),
                f"actual={actual}",
            )
            archived = json.loads(candidate.read_text(encoding="utf-8"))
            fit = benchmarks["ag_news"]["probe_fit"]
            evaluation = benchmarks["ag_news"]["evaluation"]
            checker.check(
                "ag_news.reuses_archived_train_row_ids",
                fit.get("row_ids") == archived["splits"]["train"]["row_ids"],
            )
            checker.check(
                "ag_news.reuses_archived_train_labels",
                fit.get("labels") == archived["splits"]["train"]["labels"],
            )
            checker.check(
                "ag_news.reuses_archived_test_row_ids",
                evaluation.get("row_ids") == archived["splits"]["test"]["row_ids"],
            )
            checker.check(
                "ag_news.reuses_archived_test_labels",
                evaluation.get("labels") == archived["splits"]["test"]["labels"],
            )
        else:
            checker.warn("ag_news.source_manifest_file", f"not found at {candidate}")

    for name in ("ag_news", "sst2", "stsb"):
        bench = benchmarks.get(name)
        if not isinstance(bench, dict):
            continue
        parquet = bench.get("parquet") or {}
        checker.check(f"{name}.parquet_entries", bool(parquet))
        checker.check(
            f"{name}.parquet_hashes_well_formed",
            all(
                isinstance(entry.get("sha256"), str) and len(entry["sha256"]) == 64
                for entry in parquet.values()
            ),
        )
        if name in CLASSIFICATION:
            fit = bench.get("probe_fit") or {}
            evaluation = bench.get("evaluation") or {}
            tuning = bench.get("tuning") or {}
            _check_index_set(checker, f"{name}.probe_fit", fit, "labels")
            _check_index_set(checker, f"{name}.evaluation", evaluation, "labels")
            checker.check(
                f"{name}.probe_fit.count",
                len(fit.get("row_ids", [])) == EXPECTED_COUNTS[name]["probe_fit"]
                == fit.get("used"),
            )
            checker.check(
                f"{name}.evaluation.count",
                len(evaluation.get("row_ids", []))
                == EXPECTED_COUNTS[name]["evaluation"]
                == evaluation.get("used"),
            )
            checker.check(
                f"{name}.labels_length",
                len(fit.get("row_ids", [])) == len(fit.get("labels", []))
                and len(evaluation.get("row_ids", [])) == len(evaluation.get("labels", [])),
            )
            checker.check(
                f"{name}.group_ids_length",
                len(evaluation.get("group_ids", [])) == len(evaluation.get("row_ids", [])),
            )
            checker.check(
                f"{name}.split_names_disjoint",
                fit.get("split") != evaluation.get("split"),
                f"fit={fit.get('split')} eval={evaluation.get('split')}",
            )
            if fit.get("split") == evaluation.get("split"):
                checker.check(
                    f"{name}.same_split_row_ids_disjoint",
                    not (set(fit.get("row_ids", [])) & set(evaluation.get("row_ids", []))),
                )
            tuning_ids = tuning.get("row_ids", [])
            checker.check(
                f"{name}.tuning.count",
                len(tuning_ids) == EXPECTED_COUNTS[name]["tuning"],
            )
            if tuning_ids:
                _check_index_set(checker, f"{name}.tuning", tuning, "labels")
                checker.check(
                    f"{name}.probe_fit_tuning_disjoint",
                    not (set(fit.get("row_ids", [])) & set(tuning_ids)),
                )
                checker.check(
                    f"{name}.tuning_not_used_in_fit",
                    tuning.get("used") is False and tuning.get("excluded_from_probe_fit") is True,
                )
            disjoint = bench.get("disjointness") or {}
            fit_eval = disjoint.get("probe_fit_vs_evaluation") or {}
            checker.check(
                f"{name}.disjointness_text_intersection",
                fit_eval.get("exact_text_intersection") == 0,
            )
            checker.check(
                f"{name}.disjointness_split_flag", fit_eval.get("split_names_disjoint") is True
            )
            if name == "sst2":
                fit_tuning = disjoint.get("probe_fit_vs_tuning") or {}
                checker.check(
                    "sst2.disjointness_fit_tuning_text",
                    fit_tuning.get("exact_text_intersection") == 0
                    and fit_tuning.get("row_id_intersection") == 0,
                )
                tuning_eval = disjoint.get("tuning_vs_evaluation") or {}
                checker.check(
                    "sst2.disjointness_tuning_eval",
                    tuning_eval.get("exact_text_intersection") == 0
                    and tuning_eval.get("split_names_disjoint") is True,
                )
        else:
            fit = bench.get("lexical_baseline_fit") or {}
            evaluation = bench.get("evaluation") or {}
            _check_index_set(checker, "stsb.lexical_baseline_fit", fit, "scores")
            _check_index_set(checker, "stsb.evaluation", evaluation, "scores")
            checker.check(
                "stsb.lexical_fit.count",
                len(fit.get("row_ids", [])) == EXPECTED_COUNTS["stsb"]["lexical_baseline_fit"]
                == fit.get("used"),
            )
            checker.check(
                "stsb.evaluation.count",
                len(evaluation.get("row_ids", []))
                == EXPECTED_COUNTS["stsb"]["evaluation"]
                == evaluation.get("used"),
            )
            checker.check(
                "stsb.scores_length",
                len(fit.get("row_ids", [])) == len(fit.get("scores", []))
                and len(evaluation.get("row_ids", [])) == len(evaluation.get("scores", [])),
            )
            checker.check(
                "stsb.group_ids_length",
                len(evaluation.get("group_ids", [])) == len(evaluation.get("row_ids", [])),
            )
            checker.check(
                "stsb.group_count",
                len(set(evaluation.get("group_ids", []))) == evaluation.get("n_groups"),
            )
            checker.check(
                "stsb.split_names_disjoint", fit.get("split") != evaluation.get("split")
            )
            disjoint = bench.get("disjointness") or {}
            fit_eval = disjoint.get("lexical_baseline_fit_vs_evaluation") or {}
            checker.check(
                "stsb.disjointness_pair_intersections",
                fit_eval.get("exact_pair_intersection") == 0
                and fit_eval.get("unordered_pair_intersection") == 0,
            )
            overlap = disjoint.get("official_train_validation_overlap_before_exclusion") or {}
            excluded = set(overlap.get("exact_pair_train_row_ids", [])) | set(
                overlap.get("unordered_pair_train_row_ids", [])
            )
            checker.check(
                "stsb.overlap_rows_excluded_from_fit",
                not (excluded & set(fit.get("row_ids", []))),
            )


def _check_index_set(
    checker: Checker, name: str, meta: dict[str, Any], value_key: str
) -> None:
    row_ids = list(meta.get("row_ids", []))
    values = list(meta.get(value_key, []))
    checker.check(f"{name}.row_ids_unique", len(set(row_ids)) == len(row_ids))
    checker.check(
        f"{name}.row_ids_sha256",
        meta.get("row_ids_sha256") == json_list_digest(row_ids),
        f"stored={meta.get('row_ids_sha256')}",
    )
    checker.check(
        f"{name}.values_length", len(row_ids) == len(values),
        f"rows={len(row_ids)} values={len(values)}",
    )
    hash_key = f"{value_key}_sha256"
    if hash_key in meta:
        checker.check(
            f"{name}.{hash_key}",
            meta.get(hash_key) == json_list_digest(values),
            f"stored={meta.get(hash_key)}",
        )


# ---------------------------------------------------------------------------
# Prediction cell verification and recomputation
# ---------------------------------------------------------------------------


def _validate_prediction_rows(
    checker: Checker,
    prefix: str,
    cell: dict[str, Any],
    row_ids: list[int],
    labels: list[Any],
    *,
    regression: bool,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    predictions = cell.get("predictions")
    if not isinstance(predictions, list):
        checker.check(f"{prefix}.predictions_is_list", False, "missing predictions list")
        return np.asarray([]), np.asarray([]), np.asarray([])
    checker.check(
        f"{prefix}.prediction_count",
        len(predictions) == len(row_ids),
        f"{len(predictions)} vs {len(row_ids)}",
    )
    observed_ids = [row.get("row_id") for row in predictions]
    checker.check(f"{prefix}.row_ids_exact_order", observed_ids == list(row_ids))
    observed_labels = [row.get("label") for row in predictions]
    if regression:
        labels_match = len(observed_labels) == len(labels) and all(
            isinstance(a, (int, float))
            and abs(float(a) - float(b)) <= 1e-12
            for a, b in zip(observed_labels, labels, strict=True)
        )
    else:
        labels_match = observed_labels == [int(item) for item in labels]
    checker.check(f"{prefix}.labels_match_manifest", labels_match)
    prediction_values = []
    score_values = []
    probability_rows = []
    malformed = False
    for row in predictions:
        pred = row.get("prediction")
        score = row.get("score")
        if not isinstance(pred, (int, float)) or not isinstance(score, (int, float)):
            malformed = True
            continue
        if regression:
            if not (math.isfinite(float(pred)) and math.isfinite(float(score))):
                malformed = True
            prediction_values.append(float(pred))
            score_values.append(float(score))
        else:
            if not (0 <= int(pred) < n_classes) or not math.isfinite(float(score)):
                malformed = True
            if not 0.0 <= float(score) <= 1.0 + 1e-6:
                malformed = True
            prediction_values.append(int(pred))
            score_values.append(float(score))
            probabilities = row.get("probabilities")
            if probabilities is not None:
                probability_rows.append(probabilities)
    checker.check(f"{prefix}.prediction_fields_valid", not malformed)
    if regression:
        checker.check(
            f"{prefix}.score_equals_prediction",
            len(prediction_values) == len(score_values)
            and all(
                abs(a - b) <= 1e-12
                for a, b in zip(prediction_values, score_values, strict=True)
            ),
        )
    elif probability_rows:
        probabilities_ok = True
        score_ok = True
        if len(probability_rows) != len(predictions):
            probabilities_ok = False
        else:
            for row, probabilities in zip(predictions, probability_rows, strict=True):
                if not isinstance(probabilities, list) or len(probabilities) != n_classes:
                    probabilities_ok = False
                    continue
                if any(not isinstance(value, (int, float)) or not math.isfinite(float(value))
                       for value in probabilities):
                    probabilities_ok = False
                    continue
                if abs(sum(float(value) for value in probabilities) - 1.0) > 1e-6:
                    probabilities_ok = False
                prediction = int(row["prediction"])
                if not (0 <= prediction < n_classes):
                    probabilities_ok = False
                    continue
                if abs(float(probabilities[prediction]) - float(row["score"])) > 1e-7:
                    score_ok = False
        checker.check(f"{prefix}.probabilities_valid", probabilities_ok)
        checker.check(f"{prefix}.score_matches_predicted_class_prob", score_ok)
    return (
        np.asarray(prediction_values, dtype=np.float64 if regression else np.int64),
        np.asarray(labels, dtype=np.float64 if regression else np.int64),
        np.asarray(score_values, dtype=np.float64),
    )


def _compare_classification_metrics(
    checker: Checker,
    prefix: str,
    stored: dict[str, Any],
    labels: np.ndarray,
    predictions: np.ndarray,
    n_classes: int,
) -> None:
    recomputed = class_metrics(labels, predictions, n_classes)
    checker.check(f"{prefix}.metrics.n", stored.get("n") == recomputed["n"])
    checker.check(
        f"{prefix}.metrics.num_classes", stored.get("num_classes") == recomputed["num_classes"]
    )
    for key in ("accuracy", "macro_f1", "majority_baseline"):
        checker.close(
            f"{prefix}.metrics.{key}", stored.get(key), recomputed[key]
        )
    stored_per_class = stored.get("per_class")
    checker.check(
        f"{prefix}.metrics.per_class_present",
        isinstance(stored_per_class, list)
        and len(stored_per_class) == len(recomputed["per_class"]),
    )
    if isinstance(stored_per_class, list) and len(stored_per_class) == len(
        recomputed["per_class"]
    ):
        for stored_item, expected_item in zip(
            stored_per_class, recomputed["per_class"], strict=True
        ):
            label = expected_item["label"]
            for key in ("precision", "recall", "f1", "support"):
                checker.close(
                    f"{prefix}.metrics.per_class[{label}].{key}",
                    stored_item.get(key),
                    expected_item[key],
                )
    checker.check(
        f"{prefix}.metrics.confusion_matrix",
        stored.get("confusion_matrix") == recomputed["confusion_matrix"],
        f"stored={stored.get('confusion_matrix')} expected={recomputed['confusion_matrix']}",
    )


def _compare_regression_metrics(
    checker: Checker,
    prefix: str,
    stored: dict[str, Any],
    labels: np.ndarray,
    predictions: np.ndarray,
) -> None:
    recomputed = reg_metrics(labels, predictions)
    checker.check(f"{prefix}.metrics.n", stored.get("n") == recomputed["n"])
    for metric in ("spearman", "pearson"):
        stored_metric = stored.get(metric) or {}
        expected_metric = recomputed[metric]
        checker.check(
            f"{prefix}.metrics.{metric}.defined",
            stored_metric.get("defined") is expected_metric["defined"],
            f"stored={stored_metric.get('defined')} expected={expected_metric['defined']}",
        )
        checker.check(
            f"{prefix}.metrics.{metric}.reason",
            stored_metric.get("reason") == expected_metric["reason"],
        )
        checker.close(
            f"{prefix}.metrics.{metric}.value",
            stored_metric.get("value"),
            expected_metric["value"],
        )


def _order_groups(group_ids: list[Any]) -> list[list[int]]:
    groups: dict[Any, list[int]] = {}
    for index, group in enumerate(group_ids):
        groups.setdefault(group, []).append(index)
    return list(groups.values())


def _samples(groups: list[list[int]], seed: int, resamples: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    output = []
    for _ in range(resamples):
        chosen = rng.integers(0, len(groups), size=len(groups))
        output.append(
            np.asarray([row for group in chosen for row in groups[int(group)]], dtype=np.int64)
        )
    return output


def _summary(
    estimate: float | None, defined: bool, values: list[float], resamples: int
) -> dict[str, Any]:
    if values:
        array = np.asarray(values, dtype=np.float64)
        return {
            "estimate": estimate,
            "defined": bool(defined),
            "ci95": [
                float(np.percentile(array, 2.5)),
                float(np.percentile(array, 97.5)),
            ],
            "defined_resamples": len(values),
            "undefined_resamples": int(resamples - len(values)),
            "boot_mean": float(array.mean()),
            "boot_sd": float(array.std(ddof=0)),
        }
    return {
        "estimate": estimate,
        "defined": bool(defined),
        "ci95": None,
        "defined_resamples": 0,
        "undefined_resamples": int(resamples),
        "boot_mean": None,
        "boot_sd": None,
    }


def _recompute_bootstrap_classification(
    labels: np.ndarray,
    predictions: np.ndarray,
    lexical_predictions: np.ndarray | None,
    group_ids: list[Any],
    seed: int,
    resamples: int,
    n_classes: int,
) -> dict[str, dict[str, Any]]:
    groups = _order_groups(group_ids)
    point = class_metrics(labels, predictions, n_classes)
    estimates: dict[str, float | None] = {
        "accuracy": point["accuracy"],
        "macro_f1": point["macro_f1"],
    }
    flags = {"accuracy": True, "macro_f1": True}
    values: dict[str, list[float]] = {"accuracy": [], "macro_f1": []}
    if lexical_predictions is not None:
        lex_point = class_metrics(labels, lexical_predictions, n_classes)
        for key, value in (
            ("lexical_matched_128_accuracy", lex_point["accuracy"]),
            ("lexical_matched_128_macro_f1", lex_point["macro_f1"]),
            (
                "delta_vs_lexical_matched_128_accuracy",
                point["accuracy"] - lex_point["accuracy"],
            ),
            (
                "delta_vs_lexical_matched_128_macro_f1",
                point["macro_f1"] - lex_point["macro_f1"],
            ),
        ):
            estimates[key] = value
            flags[key] = True
            values[key] = []
    for indices in _samples(groups, seed, resamples):
        student = class_metrics(labels[indices], predictions[indices], n_classes)
        values["accuracy"].append(student["accuracy"])
        values["macro_f1"].append(student["macro_f1"])
        if lexical_predictions is not None:
            lex = class_metrics(labels[indices], lexical_predictions[indices], n_classes)
            values["lexical_matched_128_accuracy"].append(lex["accuracy"])
            values["lexical_matched_128_macro_f1"].append(lex["macro_f1"])
            values["delta_vs_lexical_matched_128_accuracy"].append(
                student["accuracy"] - lex["accuracy"]
            )
            values["delta_vs_lexical_matched_128_macro_f1"].append(
                student["macro_f1"] - lex["macro_f1"]
            )
    return {
        key: _summary(estimates[key], flags[key], values[key], resamples)
        for key in values
    }


def _recompute_bootstrap_regression(
    labels: np.ndarray,
    predictions: np.ndarray,
    lexical_predictions: np.ndarray | None,
    group_ids: list[Any],
    seed: int,
    resamples: int,
) -> dict[str, dict[str, Any]]:
    groups = _order_groups(group_ids)
    point = reg_metrics(labels, predictions)
    estimates: dict[str, float | None] = {
        "spearman": point["spearman"]["value"],
        "pearson": point["pearson"]["value"],
    }
    flags = {
        "spearman": point["spearman"]["defined"],
        "pearson": point["pearson"]["defined"],
    }
    values: dict[str, list[float]] = {"spearman": [], "pearson": []}
    if lexical_predictions is not None:
        lex_point = reg_metrics(labels, lexical_predictions)
        for metric in ("spearman", "pearson"):
            estimates[f"lexical_matched_128_{metric}"] = lex_point[metric]["value"]
            flags[f"lexical_matched_128_{metric}"] = lex_point[metric]["defined"]
            values[f"lexical_matched_128_{metric}"] = []
            if point[metric]["defined"] and lex_point[metric]["defined"]:
                estimates[f"delta_vs_lexical_matched_128_{metric}"] = (
                    point[metric]["value"] - lex_point[metric]["value"]
                )
                flags[f"delta_vs_lexical_matched_128_{metric}"] = True
            else:
                estimates[f"delta_vs_lexical_matched_128_{metric}"] = None
                flags[f"delta_vs_lexical_matched_128_{metric}"] = False
            values[f"delta_vs_lexical_matched_128_{metric}"] = []
    for indices in _samples(groups, seed, resamples):
        student = reg_metrics(labels[indices], predictions[indices])
        for metric in ("spearman", "pearson"):
            if student[metric]["defined"]:
                values[metric].append(float(student[metric]["value"]))
        if lexical_predictions is not None:
            lex = reg_metrics(labels[indices], lexical_predictions[indices])
            for metric in ("spearman", "pearson"):
                if lex[metric]["defined"]:
                    values[f"lexical_matched_128_{metric}"].append(
                        float(lex[metric]["value"])
                    )
                if student[metric]["defined"] and lex[metric]["defined"]:
                    values[f"delta_vs_lexical_matched_128_{metric}"].append(
                        float(student[metric]["value"] - lex[metric]["value"])
                    )
    return {
        key: _summary(estimates[key], flags[key], values[key], resamples)
        for key in values
    }


def _compare_bootstrap(
    checker: Checker,
    prefix: str,
    stored: dict[str, Any],
    recomputed: dict[str, dict[str, Any]],
    *,
    seed: int,
    resamples: int,
    unit: str,
) -> None:
    checker.check(f"{prefix}.seed", stored.get("seed") == seed)
    checker.check(f"{prefix}.resamples", stored.get("resamples") == resamples)
    checker.check(f"{prefix}.unit", stored.get("unit") == unit)
    stored_metrics = stored.get("metrics") or {}
    checker.check(
        f"{prefix}.metric_keys",
        set(stored_metrics) == set(recomputed),
        f"stored={sorted(stored_metrics)} expected={sorted(recomputed)}",
    )
    for key, expected in recomputed.items():
        if key not in stored_metrics:
            continue
        actual = stored_metrics[key] or {}
        checker.check(
            f"{prefix}.{key}.defined",
            actual.get("defined") is expected["defined"],
            f"stored={actual.get('defined')} expected={expected['defined']}",
        )
        checker.check(
            f"{prefix}.{key}.defined_resamples",
            actual.get("defined_resamples") == expected["defined_resamples"],
            f"stored={actual.get('defined_resamples')} expected={expected['defined_resamples']}",
        )
        checker.check(
            f"{prefix}.{key}.undefined_resamples",
            actual.get("undefined_resamples") == expected["undefined_resamples"],
        )
        checker.close(
            f"{prefix}.{key}.estimate",
            actual.get("estimate"),
            expected["estimate"],
            atol=BOOTSTRAP_ATOL,
        )
        stored_ci = actual.get("ci95")
        expected_ci = expected["ci95"]
        if stored_ci is None or expected_ci is None:
            checker.check(
                f"{prefix}.{key}.ci95_null", stored_ci is None and expected_ci is None
            )
        else:
            checker.check(
                f"{prefix}.{key}.ci95_length",
                isinstance(stored_ci, list) and len(stored_ci) == 2,
            )
            if isinstance(stored_ci, list) and len(stored_ci) == 2:
                for index in range(2):
                    checker.close(
                        f"{prefix}.{key}.ci95[{index}]",
                        stored_ci[index],
                        expected_ci[index],
                        atol=BOOTSTRAP_ATOL,
                    )
        for field in ("boot_mean", "boot_sd"):
            checker.close(
                f"{prefix}.{key}.{field}",
                actual.get(field),
                expected[field],
                atol=BOOTSTRAP_ATOL,
            )


def verify_prediction_cell(
    checker: Checker,
    *,
    prefix: str,
    cell: dict[str, Any],
    row_ids: list[int],
    labels: list[Any],
    group_ids: list[Any],
    regression: bool,
    n_classes: int,
    seed: int,
    resamples: int,
    lexical_predictions: np.ndarray | None = None,
    verify_bootstrap: bool = True,
) -> np.ndarray:
    predictions, y, _scores = _validate_prediction_rows(
        checker,
        prefix,
        cell,
        row_ids,
        labels,
        regression=regression,
        n_classes=n_classes,
    )
    checker.check(
        f"{prefix}.prediction_count_nonzero",
        predictions.size == len(row_ids) and len(row_ids) > 0,
        f"{predictions.size} predictions for {len(row_ids)} rows",
    )
    if predictions.size != len(row_ids) or y.size != len(row_ids):
        return predictions
    metrics = cell.get("metrics") or {}
    if regression:
        _compare_regression_metrics(checker, prefix, metrics, y, predictions)
    else:
        _compare_classification_metrics(
            checker, prefix, metrics, y, predictions, n_classes
        )
    if verify_bootstrap:
        if "bootstrap" not in cell:
            checker.check(f"{prefix}.bootstrap_present", False)
        else:
            stored_bootstrap = cell["bootstrap"]
            if regression:
                recomputed = _recompute_bootstrap_regression(
                    y, predictions, lexical_predictions, group_ids, seed, resamples
                )
                unit = "pair_group"
            else:
                recomputed = _recompute_bootstrap_classification(
                    y, predictions, lexical_predictions, group_ids, seed, resamples,
                    n_classes
                )
                unit = "article_or_group"
            _compare_bootstrap(
                checker,
                f"{prefix}.bootstrap",
                stored_bootstrap,
                recomputed,
                seed=seed,
                resamples=resamples,
                unit=unit,
            )
    return predictions


def verify_document(
    manifest: dict[str, Any],
    predictions_doc: dict[str, Any],
    *,
    manifest_sha: str,
    predictions_sha: str,
    scope: str = "auto",
    manifest_path: Path,
    verify_bootstrap: bool = True,
) -> dict[str, Any]:
    checker = Checker()
    try:
        _verify_document_inner(
            checker,
            manifest,
            predictions_doc,
            manifest_sha=manifest_sha,
            scope=scope,
            manifest_path=manifest_path,
            verify_bootstrap=verify_bootstrap,
        )
    except Exception as error:  # noqa: BLE001 - report every failure instead of crashing
        checker.check(
            "verifier.unexpected_exception",
            False,
            f"{type(error).__name__}: {error}\n{traceback.format_exc()}",
        )
    passed = not checker.failures
    return {
        "schema_version": 1,
        "status": "passed" if passed else "failed",
        "checks_run": len(checker.checks),
        "checks_passed": len(checker.checks) - len(checker.failures),
        "checks_failed": len(checker.failures),
        "failures": checker.failures,
        "warnings": checker.warnings,
        "inputs": {
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha,
            "predictions_sha256": predictions_sha,
            "scope": scope,
            "verify_bootstrap": verify_bootstrap,
        },
    }


def _verify_document_inner(
    checker: Checker,
    manifest: dict[str, Any],
    doc: dict[str, Any],
    *,
    manifest_sha: str,
    scope: str,
    manifest_path: Path,
    verify_bootstrap: bool,
) -> None:
    checker.check("doc.schema_version", doc.get("schema_version") == 1)
    checker.check("doc.package", doc.get("package") == "three-track-transfer-eval")
    checker.check(
        "doc.manifest_sha256", (doc.get("manifest") or {}).get("sha256") == manifest_sha,
        f"stored={(doc.get('manifest') or {}).get('sha256')} actual={manifest_sha}",
    )
    checker.check(
        "doc.manifest_name", (doc.get("manifest") or {}).get("name") == manifest.get("name")
    )
    checker.check("doc.seeds_match_manifest", doc.get("seeds") == manifest.get("seeds"))
    checker.check("doc.rules_match_manifest", doc.get("rules") == manifest.get("rules"))
    doc_tokenizer = doc.get("tokenizer") or {}
    manifest_tokenizer = manifest.get("tokenizer") or {}
    checker.check(
        "doc.tokenizer.hash_verified", doc_tokenizer.get("hash_verified") is True
    )
    checker.check(
        "doc.tokenizer.sha256_match",
        doc_tokenizer.get("sha256") == manifest_tokenizer.get("sha256"),
    )
    checker.check(
        "doc.tokenizer.revision",
        doc_tokenizer.get("revision") == manifest_tokenizer.get("revision"),
    )

    check_manifest(manifest, checker, manifest_path)

    cell_scope = doc.get("cell_scope")
    checker.check("doc.cell_scope_known", cell_scope in {"full", "lexical_only"})
    if scope == "auto":
        effective_scope = "full" if cell_scope == "full" else "lexical"
    elif scope == "full":
        checker.check("doc.scope_requested_full", cell_scope == "full", f"got {cell_scope}")
        effective_scope = "full"
    else:
        checker.check(
            "doc.scope_requested_lexical", cell_scope == "lexical_only", f"got {cell_scope}"
        )
        effective_scope = "lexical"
    checker.check(
        "doc.student_present_for_full_scope",
        effective_scope != "full" or doc.get("student") is not None,
    )
    checker.check(
        "doc.student_absent_for_lexical_scope",
        effective_scope != "lexical" or doc.get("student") is None,
    )
    if doc.get("student") is not None:
        student = doc["student"]
        checker.check(
            "student.source_sha256_well_formed",
            isinstance(student.get("source_sha256"), str)
            and len(student["source_sha256"]) == 64,
        )

    doc_benchmarks = doc.get("benchmarks") or {}
    checker.check(
        "doc.benchmarks_exact", set(doc_benchmarks) == EXPECTED_BENCHMARKS,
        f"got {sorted(doc_benchmarks)}",
    )
    manifest_benchmarks = manifest["benchmarks"]
    seeds = manifest["seeds"]
    seed = int(seeds["bootstrap_seed"])
    resamples = int(seeds["bootstrap_resamples"])
    expected_cells: list[str] = []

    for name in ("ag_news", "sst2", "stsb"):
        prefix = name
        bench = manifest_benchmarks.get(name)
        report = doc_benchmarks.get(name)
        if not isinstance(bench, dict) or not isinstance(report, dict):
            checker.check(f"{prefix}.report_present", False)
            continue
        checker.check(
            f"{prefix}.dataset", report.get("dataset") == bench.get("dataset")
        )
        checker.check(
            f"{prefix}.revision", report.get("revision") == bench.get("revision")
        )
        checker.check(
            f"{prefix}.split_names", report.get("split_names") == bench.get("split_names")
        )
        expected_parquet_hashes = {
            split: entry["sha256"] for split, entry in bench["parquet"].items()
        }
        checker.check(
            f"{prefix}.parquet_sha256",
            report.get("parquet_sha256") == expected_parquet_hashes,
        )
        eval_meta = bench["evaluation"]
        report_eval = report.get("evaluation") or {}
        checker.check(
            f"{prefix}.eval.row_ids_exact_manifest",
            report_eval.get("row_ids") == eval_meta.get("row_ids"),
        )
        checker.check(
            f"{prefix}.eval.group_ids_exact_manifest",
            report_eval.get("group_ids") == eval_meta.get("group_ids"),
        )
        checker.check(
            f"{prefix}.eval.used_count",
            report_eval.get("used") == eval_meta.get("used")
            == EXPECTED_COUNTS[name]["evaluation"],
        )
        checker.check(
            f"{prefix}.eval.row_ids_sha256",
            report_eval.get("row_ids_sha256") == eval_meta.get("row_ids_sha256"),
        )
        checker.check(
            f"{prefix}.eval.n_groups_count",
            len(set(eval_meta.get("group_ids", [])))
            == len(set(report_eval.get("group_ids", []))),
        )
        row_ids = [int(item) for item in eval_meta.get("row_ids", [])]
        group_ids = list(eval_meta.get("group_ids", []))

        if name in CLASSIFICATION:
            value_key = "labels"
            regression = False
            n_classes = len(bench.get("label_names", []))
            checker.check(f"{prefix}.n_classes", n_classes >= 2)
            labels = list(eval_meta.get(value_key, []))
            checker.check(
                f"{prefix}.eval.labels_exact_manifest",
                report_eval.get("labels") == labels,
            )
            report_fit = report.get("probe_fit") or {}
            manifest_fit = bench["probe_fit"]
            for key in (
                "split",
                "used",
                "row_ids_sha256",
                "labels_sha256",
                "texts_sha256",
                "class_counts",
                "sampling_seed",
            ):
                checker.check(
                    f"{prefix}.probe_fit.{key}",
                    report_fit.get(key) == manifest_fit.get(key),
                    f"stored={report_fit.get(key)} manifest={manifest_fit.get(key)}",
                )
            checker.check(
                f"{prefix}.probe_fit.used_count",
                manifest_fit.get("used") == EXPECTED_COUNTS[name]["probe_fit"],
            )
        else:
            value_key = "scores"
            regression = True
            n_classes = 0
            labels = list(eval_meta.get("scores", []))
            report_scores = report_eval.get("scores") or []
            checker.check(
                f"{prefix}.eval.scores_exact_manifest",
                len(report_scores) == len(labels)
                and all(
                    isinstance(a, (int, float))
                    and abs(float(a) - float(b)) <= 1e-12
                    for a, b in zip(report_scores, labels, strict=True)
                ),
            )
            report_fit = report.get("lexical_baseline_fit") or {}
            manifest_fit = bench["lexical_baseline_fit"]
            for key in ("split", "used", "excluded_rows", "row_ids_sha256",
                        "scores_sha256", "pairs_sha256"):
                checker.check(
                    f"{prefix}.lexical_baseline_fit.{key}",
                    report_fit.get(key) == manifest_fit.get(key),
                )
            checker.check(
                f"{prefix}.lexical_baseline_fit.used_count",
                manifest_fit.get("used") == EXPECTED_COUNTS[name]["lexical_baseline_fit"],
            )

        student = report.get("student")
        lexical = report.get("lexical_baseline")
        checker.check(f"{prefix}.lexical_baseline_present", isinstance(lexical, dict))
        if not isinstance(lexical, dict):
            continue
        checker.check(
            f"{prefix}.lexical.primary_variant",
            lexical.get("primary_variant") == "matched_128",
        )
        variants = lexical.get("variants") or {}
        checker.check(
            f"{prefix}.lexical.variants_exact",
            set(variants) == {"matched_128", "full_text"},
            f"got {sorted(variants)}",
        )

        matched_predictions: np.ndarray | None = None
        for variant_name in ("matched_128", "full_text"):
            variant = variants.get(variant_name)
            if not isinstance(variant, dict):
                checker.check(f"{prefix}.lexical.{variant_name}.present", False)
                continue
            expected_cells.append(f"{prefix}.lexical_baseline.{variant_name}")
            cell_prefix = f"{prefix}.lexical_baseline.{variant_name}"
            observed = verify_prediction_cell(
                checker,
                prefix=cell_prefix,
                cell=variant,
                row_ids=row_ids,
                labels=labels,
                group_ids=group_ids,
                regression=regression,
                n_classes=n_classes,
                seed=seed,
                resamples=resamples,
                verify_bootstrap=verify_bootstrap,
            )
            if variant_name == "matched_128":
                matched_predictions = observed

        if effective_scope == "full":
            if not isinstance(student, dict):
                checker.check(f"{prefix}.student.present", False)
            else:
                expected_cells.append(f"{prefix}.student")
                verify_prediction_cell(
                    checker,
                    prefix=f"{prefix}.student",
                    cell=student,
                    row_ids=row_ids,
                    labels=labels,
                    group_ids=group_ids,
                    regression=regression,
                    n_classes=n_classes,
                    seed=seed,
                    resamples=resamples,
                    lexical_predictions=matched_predictions,
                    verify_bootstrap=verify_bootstrap,
                )
                if not regression:
                    checker.check(
                        f"{prefix}.student.probe_present",
                        isinstance(student.get("probe"), dict),
                    )
        elif student is not None:
            checker.check(f"{prefix}.student_must_be_null_in_lexical_scope", False)

        pretrained = report.get("pretrained_reference")
        if pretrained is not None:
            expected_cells.append(f"{prefix}.pretrained_reference")
            verify_prediction_cell(
                checker,
                prefix=f"{prefix}.pretrained_reference",
                cell=pretrained,
                row_ids=row_ids,
                labels=labels,
                group_ids=group_ids,
                regression=regression,
                n_classes=n_classes,
                seed=seed,
                resamples=resamples,
                verify_bootstrap=verify_bootstrap,
            )

    checker.check(
        "cells.expected_nonempty", len(expected_cells) >= 6, f"cells={expected_cells}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scope", choices=("auto", "full", "lexical"), default="auto")
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()
    manifest_bytes = args.manifest.read_bytes()
    predictions_bytes = args.predictions.read_bytes()
    manifest = json.loads(manifest_bytes)
    doc = json.loads(predictions_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    predictions_sha = hashlib.sha256(predictions_bytes).hexdigest()
    report = verify_document(
        manifest,
        doc,
        manifest_sha=manifest_sha,
        predictions_sha=predictions_sha,
        scope=args.scope,
        manifest_path=args.manifest,
        verify_bootstrap=not args.skip_bootstrap,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "status": report["status"],
                "checks_run": report["checks_run"],
                "checks_failed": report["checks_failed"],
                "failures": report["failures"][:5],
                "out": str(args.out) if args.out else None,
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
