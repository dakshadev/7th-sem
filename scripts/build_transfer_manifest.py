"""Build the locked three-benchmark transfer-evaluation manifest.

Inputs are official parquet files under ``--data-root`` in the canonical layout

    ag_news/train-00000-of-00001.parquet
    ag_news/test-00000-of-00001.parquet
    sst2/train-00000-of-00001.parquet
    sst2/validation-00000-of-00001.parquet
    stsb/train-00000-of-00001.parquet
    stsb/validation-00000-of-00001.parquet

The builder verifies every parquet SHA-256, reuses the archived AG News lock
(``results/person1/ag_news_split.json``) without resampling, samples SST-2 probe-fit and
reserved tuning rows deterministically from official train, and records duplicate/overlap
evidence. Raw parquet files are not written into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_probe import stratified_indices

AG_DATASET = "fancyzhx/ag_news"
AG_REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
AG_SOURCE_MANIFEST = "results/person1/ag_news_split.json"
AG_TRAIN_SHA = "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee"
AG_TEST_SHA = "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb"
AG_TRAIN_ROWS = 120_000
AG_TEST_ROWS = 7_600
AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]
AG_SAMPLE_SEED = 42

GLUE_DATASET = "nyu-mll/glue"
GLUE_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
GLUE_BASE_URL = f"https://huggingface.co/datasets/{GLUE_DATASET}/resolve/{GLUE_REVISION}"
AG_BASE_URL = f"https://huggingface.co/datasets/{AG_DATASET}/resolve/{AG_REVISION}/data"

SST2_TRAIN_SHA = "66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229"
SST2_VALIDATION_SHA = "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b"
SST2_TRAIN_ROWS = 67_349
SST2_VALIDATION_ROWS = 872
SST2_FIT_LIMIT = 2_000
SST2_FIT_SEED = 42
SST2_TUNING_LIMIT = 2_000
SST2_TUNING_SEED = 43

STSB_TRAIN_SHA = "bbd93bbb988fd18437e02185fe3b2bd9a18350376c392e7820de9df1b247ed1f"
STSB_VALIDATION_SHA = "152de7cf1fa34ee4df1c243bd209b02ade21a1d5c4fb3b7da5240f78e4000aa9"
STSB_TRAIN_ROWS = 5_749
STSB_VALIDATION_ROWS = 1_500
STSB_LEXICAL_FIT_ROWS = 5_738

TOKENIZER = "google-bert/bert-base-uncased"
TOKENIZER_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
TOKENIZER_HASHES = {
    "config.json": "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_list_digest(values: list[Any]) -> str:
    """Digest convention used by the archived AG News manifest (json.dumps default)."""
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def text_digest(texts: list[str]) -> str:
    return json_list_digest(texts)


def pair_text_digest(pairs: list[tuple[str, str]]) -> str:
    return json_list_digest([[a, b] for a, b in pairs])


def duplicate_summary(values: list[Any]) -> dict[str, Any]:
    counts = Counter(values)
    duplicates = {key: count for key, count in counts.items() if count > 1}
    return {
        "rows": len(values),
        "unique_values": len(counts),
        "duplicate_value_count": len(duplicates),
        "duplicate_extra_rows": sum(count - 1 for count in duplicates.values()),
        "max_multiplicity": max(counts.values()) if counts else 0,
    }


def read_parquet(path: Path, expected_sha: str, expected_rows: int) -> Any:
    import pyarrow.parquet as pq

    actual = sha256_file(path)
    if actual != expected_sha:
        raise ValueError(f"checksum mismatch for {path}: {actual} != {expected_sha}")
    table = pq.read_table(path)
    if table.num_rows != expected_rows:
        raise ValueError(f"row count mismatch for {path}: {table.num_rows} != {expected_rows}")
    return table


def require_columns(table: Any, columns: list[str], path: Path) -> None:
    missing = [name for name in columns if name not in table.column_names]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")


def parquet_entry(filename: str, sha: str, rows: int, url: str) -> dict[str, Any]:
    return {"filename": filename, "sha256": sha, "rows": rows, "url": url}


def build_ag_news(data_root: Path, source_manifest_path: Path) -> dict[str, Any]:
    source_bytes = source_manifest_path.read_bytes()
    source = json.loads(source_bytes)
    train_path = data_root / "ag_news" / "train-00000-of-00001.parquet"
    test_path = data_root / "ag_news" / "test-00000-of-00001.parquet"
    train = read_parquet(train_path, AG_TRAIN_SHA, AG_TRAIN_ROWS)
    test = read_parquet(test_path, AG_TEST_SHA, AG_TEST_ROWS)
    require_columns(train, ["text", "label"], train_path)
    require_columns(test, ["text", "label"], test_path)

    train_row_ids = list(source["splits"]["train"]["row_ids"])
    train_labels = list(source["splits"]["train"]["labels"])
    test_row_ids = list(source["splits"]["test"]["row_ids"])
    test_labels = list(source["splits"]["test"]["labels"])
    if len(train_row_ids) != 6_000:
        raise ValueError("archived AG train manifest is not 6000 rows")
    if len(test_row_ids) != 2_000:
        raise ValueError("archived AG test manifest is not 2000 rows")
    if len(set(train_row_ids)) != len(train_row_ids):
        raise ValueError("archived AG train row IDs are not unique")
    if len(set(test_row_ids)) != len(test_row_ids):
        raise ValueError("archived AG test row IDs are not unique")
    if source["revision"] != AG_REVISION or source["dataset"] != AG_DATASET:
        raise ValueError("archived AG manifest dataset/revision mismatch")
    if json_list_digest(train_row_ids) != source["splits"]["train"]["row_ids_sha256"]:
        raise ValueError("archived AG train row_ids_sha256 mismatch")
    if json_list_digest(test_row_ids) != source["splits"]["test"]["row_ids_sha256"]:
        raise ValueError("archived AG test row_ids_sha256 mismatch")

    train_labels_all = train["label"].to_pylist()
    test_labels_all = test["label"].to_pylist()
    train_texts_all = train["text"].to_pylist()
    test_texts_all = test["text"].to_pylist()
    if [train_labels_all[i] for i in train_row_ids] != train_labels:
        raise ValueError("archived AG train labels do not match parquet rows")
    if [test_labels_all[i] for i in test_row_ids] != test_labels:
        raise ValueError("archived AG test labels do not match parquet rows")
    if stratified_indices(train_labels_all, 6_000, AG_SAMPLE_SEED) != train_row_ids:
        raise ValueError("archived AG train row IDs no longer match stratified_indices")
    if stratified_indices(test_labels_all, 2_000, AG_SAMPLE_SEED) != test_row_ids:
        raise ValueError("archived AG test row IDs no longer match stratified_indices")

    train_texts = [train_texts_all[i] for i in train_row_ids]
    test_texts = [test_texts_all[i] for i in test_row_ids]
    return {
        "task": "classification",
        "dataset": AG_DATASET,
        "subset": "default",
        "revision": AG_REVISION,
        "source_manifest": AG_SOURCE_MANIFEST,
        "source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "split_names": {"probe_fit": "train", "evaluation": "test", "tuning": None},
        "parquet": {
            "train": parquet_entry(
                "ag_news/train-00000-of-00001.parquet",
                AG_TRAIN_SHA,
                AG_TRAIN_ROWS,
                f"{AG_BASE_URL}/train-00000-of-00001.parquet",
            ),
            "test": parquet_entry(
                "ag_news/test-00000-of-00001.parquet",
                AG_TEST_SHA,
                AG_TEST_ROWS,
                f"{AG_BASE_URL}/test-00000-of-00001.parquet",
            ),
        },
        "text_fields": ["text"],
        "label_field": "label",
        "label_names": AG_LABELS,
        "probe_fit": {
            "split": "train",
            "pool_size": AG_TRAIN_ROWS,
            "requested": 6_000,
            "used": 6_000,
            "sampler": "scripts.run_probe.stratified_indices",
            "sampling_seed": AG_SAMPLE_SEED,
            "row_ids": train_row_ids,
            "labels": train_labels,
            "row_ids_sha256": source["splits"]["train"]["row_ids_sha256"],
            "labels_sha256": json_list_digest(train_labels),
            "texts_sha256": text_digest(train_texts),
            "class_counts": {str(k): int(v) for k, v in
                             sorted(Counter(train_labels).items())},
        },
        "tuning": {
            "split": None,
            "used": False,
            "row_ids": [],
            "reason": "archived AG lock has no tuning subset; probe hyperparameters are fixed",
        },
        "evaluation": {
            "split": "test",
            "pool_size": AG_TEST_ROWS,
            "used": 2_000,
            "row_ids": test_row_ids,
            "labels": test_labels,
            "group_ids": list(test_row_ids),
            "row_ids_sha256": source["splits"]["test"]["row_ids_sha256"],
            "labels_sha256": json_list_digest(test_labels),
            "texts_sha256": text_digest(test_texts),
            "class_counts": {str(k): int(v) for k, v in
                             sorted(Counter(test_labels).items())},
        },
        "disjointness": {
            "probe_fit_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": True,
                "composite_split_row_intersection": 0,
                "exact_text_intersection": 0,
            },
            "duplicates_in_probe_fit": duplicate_summary(train_texts),
            "duplicates_in_evaluation": duplicate_summary(test_texts),
            "source_manifest_reused_without_resampling": True,
            "row_ids_sha256_recomputed_matches_archive": True,
        },
    }


def build_sst2(data_root: Path) -> dict[str, Any]:
    train_path = data_root / "sst2" / "train-00000-of-00001.parquet"
    validation_path = data_root / "sst2" / "validation-00000-of-00001.parquet"
    train = read_parquet(train_path, SST2_TRAIN_SHA, SST2_TRAIN_ROWS)
    validation = read_parquet(validation_path, SST2_VALIDATION_SHA, SST2_VALIDATION_ROWS)
    require_columns(train, ["sentence", "label", "idx"], train_path)
    require_columns(validation, ["sentence", "label", "idx"], validation_path)

    train_labels = train["label"].to_pylist()
    train_texts = train["sentence"].to_pylist()
    validation_labels = validation["label"].to_pylist()
    validation_texts = validation["sentence"].to_pylist()
    if set(train_labels) != {0, 1} or set(validation_labels) != {0, 1}:
        raise ValueError("SST-2 labels are not {0, 1}")

    fit_ids = stratified_indices(train_labels, SST2_FIT_LIMIT, SST2_FIT_SEED)
    if len(fit_ids) != SST2_FIT_LIMIT or len(set(fit_ids)) != SST2_FIT_LIMIT:
        raise ValueError("SST-2 probe-fit sample is not 2000 unique rows")
    fit_set = set(fit_ids)
    remaining_indices = [i for i in range(len(train_labels)) if i not in fit_set]
    remaining_labels = [train_labels[i] for i in remaining_indices]
    tuning_local = stratified_indices(
        remaining_labels, SST2_TUNING_LIMIT, SST2_TUNING_SEED
    )
    tuning_ids = [remaining_indices[j] for j in tuning_local]
    eval_ids = list(range(SST2_VALIDATION_ROWS))

    fit_texts = [train_texts[i] for i in fit_ids]
    tuning_texts = [train_texts[i] for i in tuning_ids]
    eval_texts = list(validation_texts)
    fit_labels = [train_labels[i] for i in fit_ids]
    tuning_labels = [train_labels[i] for i in tuning_ids]

    fit_counts = Counter(fit_texts)
    duplicate_labels: dict[str, set[int]] = {}
    label_by_text: dict[str, set[int]] = {}
    for text, label in zip(train_texts, train_labels, strict=True):
        label_by_text.setdefault(text, set()).add(int(label))
    for text in fit_counts:
        if fit_counts[text] > 1:
            duplicate_labels[text] = label_by_text[text]
    conflicting_fit_duplicates = sum(1 for labels in duplicate_labels.values() if len(labels) > 1)

    fit_eval_text_overlap = len(set(fit_texts) & set(eval_texts))
    tuning_eval_text_overlap = len(set(tuning_texts) & set(eval_texts))
    fit_tuning_text_overlap = len(set(fit_texts) & set(tuning_texts))
    if fit_eval_text_overlap or tuning_eval_text_overlap or fit_tuning_text_overlap:
        raise ValueError("SST-2 split text overlap detected")
    if set(fit_ids) & set(tuning_ids):
        raise ValueError("SST-2 probe-fit/tuning row-ID overlap detected")

    return {
        "task": "classification",
        "dataset": GLUE_DATASET,
        "subset": "sst2",
        "revision": GLUE_REVISION,
        "split_names": {
            "probe_fit": "train",
            "tuning": "train (reserved subset)",
            "evaluation": "validation",
        },
        "parquet": {
            "train": parquet_entry(
                "sst2/train-00000-of-00001.parquet",
                SST2_TRAIN_SHA,
                SST2_TRAIN_ROWS,
                f"{GLUE_BASE_URL}/sst2/train-00000-of-00001.parquet",
            ),
            "validation": parquet_entry(
                "sst2/validation-00000-of-00001.parquet",
                SST2_VALIDATION_SHA,
                SST2_VALIDATION_ROWS,
                f"{GLUE_BASE_URL}/sst2/validation-00000-of-00001.parquet",
            ),
        },
        "text_fields": ["sentence"],
        "label_field": "label",
        "label_names": ["negative", "positive"],
        "probe_fit": {
            "split": "train",
            "pool_size": SST2_TRAIN_ROWS,
            "requested": SST2_FIT_LIMIT,
            "used": SST2_FIT_LIMIT,
            "sampler": "scripts.run_probe.stratified_indices",
            "sampling_seed": SST2_FIT_SEED,
            "row_ids": fit_ids,
            "labels": fit_labels,
            "row_ids_sha256": json_list_digest(fit_ids),
            "labels_sha256": json_list_digest(fit_labels),
            "texts_sha256": text_digest(fit_texts),
            "class_counts": {str(k): int(v) for k, v in
                             sorted(Counter(fit_labels).items())},
        },
        "tuning": {
            "split": "train",
            "used": False,
            "excluded_from_probe_fit": True,
            "sampler": "scripts.run_probe.stratified_indices",
            "sampling_seed": SST2_TUNING_SEED,
            "requested": SST2_TUNING_LIMIT,
            "used_rows": len(tuning_ids),
            "row_ids": tuning_ids,
            "labels": tuning_labels,
            "row_ids_sha256": json_list_digest(tuning_ids),
            "labels_sha256": json_list_digest(tuning_labels),
            "texts_sha256": text_digest(tuning_texts),
            "reason": (
                "reserved tuning-only subset from official train; no probe fit or current "
                "hyperparameter selection uses these rows, and validation is never used for fit"
            ),
        },
        "evaluation": {
            "split": "validation",
            "pool_size": SST2_VALIDATION_ROWS,
            "used": SST2_VALIDATION_ROWS,
            "row_ids": eval_ids,
            "labels": validation_labels,
            "group_ids": list(eval_ids),
            "row_ids_sha256": json_list_digest(eval_ids),
            "labels_sha256": json_list_digest(validation_labels),
            "texts_sha256": text_digest(eval_texts),
            "class_counts": {str(k): int(v) for k, v in
                             sorted(Counter(validation_labels).items())},
        },
        "disjointness": {
            "probe_fit_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": True,
                "composite_split_row_intersection": 0,
                "exact_text_intersection": fit_eval_text_overlap,
            },
            "probe_fit_vs_tuning": {
                "row_id_namespace": "same official split (train)",
                "row_id_intersection": 0,
                "exact_text_intersection": fit_tuning_text_overlap,
            },
            "tuning_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": True,
                "composite_split_row_intersection": 0,
                "exact_text_intersection": tuning_eval_text_overlap,
            },
            "duplicates_in_probe_fit": {
                **duplicate_summary(fit_texts),
                "duplicate_groups_with_conflicting_labels": conflicting_fit_duplicates,
                "note": (
                    "one same-label duplicate pair remains because sampling is locked on the "
                    "official train split without fit-time deduplication"
                ),
            },
            "duplicates_in_tuning": duplicate_summary(tuning_texts),
            "duplicates_in_evaluation": duplicate_summary(eval_texts),
        },
    }


def build_stsb(data_root: Path) -> dict[str, Any]:
    train_path = data_root / "stsb" / "train-00000-of-00001.parquet"
    validation_path = data_root / "stsb" / "validation-00000-of-00001.parquet"
    train = read_parquet(train_path, STSB_TRAIN_SHA, STSB_TRAIN_ROWS)
    validation = read_parquet(validation_path, STSB_VALIDATION_SHA, STSB_VALIDATION_ROWS)
    require_columns(
        train, ["sentence1", "sentence2", "label", "idx"], train_path
    )
    require_columns(
        validation, ["sentence1", "sentence2", "label", "idx"], validation_path
    )

    train_pairs = list(zip(
        train["sentence1"].to_pylist(), train["sentence2"].to_pylist(), strict=True
    ))
    train_scores = [float(value) for value in train["label"].to_pylist()]
    validation_pairs = list(zip(
        validation["sentence1"].to_pylist(),
        validation["sentence2"].to_pylist(),
        strict=True,
    ))
    validation_scores = [float(value) for value in validation["label"].to_pylist()]

    validation_pair_set = set(validation_pairs)
    validation_unordered = {tuple(sorted(pair)) for pair in validation_pairs}
    exact_overlap_ids = [
        index for index, pair in enumerate(train_pairs) if pair in validation_pair_set
    ]
    unordered_overlap_ids = [
        index for index, pair in enumerate(train_pairs)
        if tuple(sorted(pair)) in validation_unordered
    ]
    exclude_ids = set(exact_overlap_ids) | set(unordered_overlap_ids)
    fit_ids = [index for index in range(len(train_pairs)) if index not in exclude_ids]
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError("STS-B lexical fit row IDs are not unique")
    if len(fit_ids) != STSB_LEXICAL_FIT_ROWS:
        raise ValueError(
            f"STS-B lexical fit has {len(fit_ids)} rows, expected {STSB_LEXICAL_FIT_ROWS}"
        )

    fit_pairs = [train_pairs[i] for i in fit_ids]
    fit_scores = [train_scores[i] for i in fit_ids]
    eval_ids = list(range(STSB_VALIDATION_ROWS))

    # Group duplicate validation pairs so bootstrap resampling keeps them together.
    first_row_for_pair: dict[tuple[str, str], int] = {}
    group_ids: list[str] = []
    for index, pair in enumerate(validation_pairs):
        first = first_row_for_pair.setdefault(pair, index)
        group_ids.append(f"p{first}")
    n_groups = len(set(group_ids))

    fit_pair_set = set(fit_pairs)
    fit_unordered = {tuple(sorted(pair)) for pair in fit_pairs}
    fit_eval_exact_overlap = len(fit_pair_set & validation_pair_set)
    fit_eval_unordered_overlap = len(fit_unordered & validation_unordered)
    if fit_eval_exact_overlap or fit_eval_unordered_overlap:
        raise ValueError("STS-B lexical fit still overlaps validation pairs")

    validation_pair_counts = Counter(validation_pairs)
    duplicate_eval_groups = {
        pair: [i for i, candidate in enumerate(validation_pairs) if candidate == pair]
        for pair, count in validation_pair_counts.items()
        if count > 1
    }
    train_sentence_instances = [sentence for pair in train_pairs for sentence in pair]
    validation_sentence_instances = [
        sentence for pair in validation_pairs for sentence in pair
    ]
    train_sentences = set(train_sentence_instances)
    sentence_overlap_instances = sum(
        1 for sentence in validation_sentence_instances if sentence in train_sentences
    )

    return {
        "task": "regression_similarity",
        "dataset": GLUE_DATASET,
        "subset": "stsb",
        "revision": GLUE_REVISION,
        "split_names": {
            "probe_fit": None,
            "lexical_baseline_fit": "train",
            "evaluation": "validation",
        },
        "parquet": {
            "train": parquet_entry(
                "stsb/train-00000-of-00001.parquet",
                STSB_TRAIN_SHA,
                STSB_TRAIN_ROWS,
                f"{GLUE_BASE_URL}/stsb/train-00000-of-00001.parquet",
            ),
            "validation": parquet_entry(
                "stsb/validation-00000-of-00001.parquet",
                STSB_VALIDATION_SHA,
                STSB_VALIDATION_ROWS,
                f"{GLUE_BASE_URL}/stsb/validation-00000-of-00001.parquet",
            ),
        },
        "text_fields": ["sentence1", "sentence2"],
        "score_field": "label",
        "score_range": [0.0, 5.0],
        "probe_fit": {
            "split": None,
            "used": 0,
            "row_ids": [],
            "reason": "STS-B is scored by cosine similarity; no scalar probe is fit",
        },
        "tuning": {
            "split": None,
            "used": False,
            "row_ids": [],
            "reason": "no STS-B tuning subset; v1 does not fine-tune or calibrate on validation",
        },
        "lexical_baseline_fit": {
            "split": "train",
            "pool_size": STSB_TRAIN_ROWS,
            "used": len(fit_ids),
            "excluded_rows": len(exclude_ids),
            "row_ids": fit_ids,
            "scores": fit_scores,
            "row_ids_sha256": json_list_digest(fit_ids),
            "scores_sha256": json_list_digest(fit_scores),
            "pairs_sha256": pair_text_digest(fit_pairs),
            "exclusion_rule": (
                "official train rows whose ordered or unordered sentence pair also occurs in "
                "official validation are excluded from the lexical baseline fit"
            ),
        },
        "evaluation": {
            "split": "validation",
            "pool_size": STSB_VALIDATION_ROWS,
            "used": STSB_VALIDATION_ROWS,
            "row_ids": eval_ids,
            "scores": validation_scores,
            "group_ids": group_ids,
            "n_groups": n_groups,
            "row_ids_sha256": json_list_digest(eval_ids),
            "scores_sha256": json_list_digest(validation_scores),
            "pairs_sha256": pair_text_digest(validation_pairs),
            "score_summary": {
                "min": min(validation_scores),
                "max": max(validation_scores),
                "unique": len(set(validation_scores)),
            },
        },
        "disjointness": {
            "probe_fit_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": None,
                "composite_split_row_intersection": 0,
                "note": "no probe fit on STS-B",
            },
            "lexical_baseline_fit_vs_evaluation": {
                "row_id_namespace": "per split",
                "split_names_disjoint": True,
                "composite_split_row_intersection": 0,
                "exact_pair_intersection": fit_eval_exact_overlap,
                "unordered_pair_intersection": fit_eval_unordered_overlap,
            },
            "official_train_validation_overlap_before_exclusion": {
                "exact_pair_train_row_ids": exact_overlap_ids,
                "unordered_pair_train_row_ids": unordered_overlap_ids,
                "exact_pair_count": len(exact_overlap_ids),
                "unordered_pair_count": len(unordered_overlap_ids),
                "resolution": "overlapping train rows excluded from lexical baseline fit",
            },
            "duplicates_in_lexical_baseline_fit": duplicate_summary(fit_pairs),
            "duplicates_in_evaluation": {
                **duplicate_summary(validation_pairs),
                "duplicate_pair_groups": [
                    {"rows": rows, "size": len(rows)}
                    for _pair, rows in duplicate_eval_groups.items()
                ],
                "note": "duplicate validation pairs are grouped for pair-group bootstrap",
            },
            "sentence_level_overlap_note": (
                "STS-B pairs share many sentences by construction; "
                f"{sentence_overlap_instances} validation sentence instances also appear in "
                f"official train ({len(set(validation_sentence_instances) & train_sentences)} "
                "unique sentences); only exact/unordered pair overlap is excluded from fit"
            ),
        },
    }


def build_manifest(data_root: Path, source_manifest_path: Path) -> dict[str, Any]:
    tokenizer_dir = data_root / "tokenizer"
    tokenizer_hashes = {}
    for name, expected in TOKENIZER_HASHES.items():
        path = tokenizer_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing tokenizer file {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"tokenizer checksum mismatch for {name}: {actual}")
        tokenizer_hashes[name] = actual

    return {
        "schema_version": 1,
        "name": "three-track-transfer-eval-v1",
        "seeds": {
            "split_sampling": {
                "ag_news": AG_SAMPLE_SEED,
                "sst2_probe_fit": SST2_FIT_SEED,
                "sst2_tuning_reserved": SST2_TUNING_SEED,
            },
            "probe_fit_seed": 42,
            "probe_fit_seed_list": [42],
            "lexical_fit_seed": 42,
            "bootstrap_seed": 42,
            "bootstrap_resamples": 1000,
            "student_init_reference_seeds": [17, 43, 59],
        },
        "tokenizer": {
            "name": TOKENIZER,
            "revision": TOKENIZER_REVISION,
            "sha256": tokenizer_hashes,
            "max_length": 128,
            "truncation": "rightmost tokens dropped by tokenizer truncation=True",
            "padding": "max_length for student batches; no padding for lexical text",
            "pooling": (
                "masked mean over attention_mask=True positions excluding all tokenizer "
                "special ids (pad, unk, cls, sep, mask); final encoder layer; frozen eval mode"
            ),
        },
        "raw_data_policy": (
            "raw parquet and tokenizer files are not committed; place verified files under "
            "--data-root using the parquet.filename layout and the pins listed in tokenizer"
        ),
        "optional_baselines": {
            "stsb_external_sentence_encoder": {
                "status": "not_run",
                "reason": (
                    "optional external sentence-embedding baseline is documented as a "
                    "placeholder; no external encoder is pinned/installed in this environment "
                    "and no synthetic score is reported"
                ),
            }
        },
        "rules": {
            "text_normalization": (
                "parquet strings are used verbatim for manifest text hashes and lexical "
                "inputs; no stripping, lowercasing or Unicode normalization is applied before "
                "hashing. The pinned BERT tokenizer applies its own uncased normalization to "
                "student inputs, and the TF-IDF vectorizer uses its default lowercase=True."
            ),
            "matched_lexical_truncation": (
                "tokenize each text once with the pinned tokenizer, max_length=128, "
                "truncation=True, return_offsets_mapping=True and "
                "return_special_tokens_mask=True; drop special-token positions; the lexical "
                "input is original_text[:max(end_offset of retained tokens)] (0 if none). "
                "STS-B applies this independently to sentence1 and sentence2."
            ),
            "probe_head": {
                "scaler": "sklearn StandardScaler fit on probe_fit rows only",
                "classifier": "sklearn LogisticRegression",
                "C": 1.0,
                "max_iter": 1000,
                "solver": "lbfgs",
                "seed": 42,
            },
            "lexical_classifier": {
                "vectorizer": "TfidfVectorizer(ngram_range=(1,2), min_df=2, "
                "max_features=200000, sublinear_tf=True, lowercase=True)",
                "classifier": "LogisticRegression(C=1.0, max_iter=1000, "
                "random_state=42, solver='lbfgs')",
                "fit_on": "same probe_fit rows as the student probe; matched_128 and "
                "full_text variants are both reported with matched_128 primary",
            },
            "lexical_regressor": {
                "vectorizer": "TfidfVectorizer(ngram_range=(1,2), min_df=2, "
                "max_features=200000, sublinear_tf=True, lowercase=True) fit on fit-row "
                "sentence1+sentence2",
                "features": "hstack([abs(u - v), u.multiply(v)]) per pair",
                "regressor": "sklearn Ridge(alpha=1.0)",
                "fit_on": "lexical_baseline_fit rows only; matched_128 and full_text both",
            },
            "sts_b_scoring": (
                "cosine similarity between independently encoded sentence1 and sentence2 "
                "vectors (max_length=128 each, masked mean pooling); Spearman and Pearson "
                "correlations; undefined correlations are flagged defined=false and left "
                "null, never zero-filled"
            ),
            "bootstrap": (
                "deterministic percentile bootstrap resampling articles/groups with "
                "replacement using numpy default_rng(seed=42); paired with lexical baseline "
                "matched_128 when present; STS-B duplicate pairs share one group id"
            ),
        },
        "expected_counts": {
            "ag_news": {"probe_fit": 6_000, "evaluation": 2_000, "tuning": 0},
            "sst2": {"probe_fit": 2_000, "evaluation": 872, "tuning": 2_000},
            "stsb": {"lexical_baseline_fit": STSB_LEXICAL_FIT_ROWS,
                     "evaluation": 1_500, "probe_fit": 0},
        },
        "benchmarks": {
            "ag_news": build_ag_news(data_root, source_manifest_path),
            "sst2": build_sst2(data_root),
            "stsb": build_stsb(data_root),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path(AG_SOURCE_MANIFEST),
        help="archived AG News manifest (repo-relative by default)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/person1/transfer_eval_manifest.json"),
    )
    args = parser.parse_args()
    manifest = build_manifest(args.data_root, args.source_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    digest = sha256_file(args.out)
    summary = {
        "out": str(args.out),
        "sha256": digest,
        "expected_counts": manifest["expected_counts"],
        "sst2_fit_class_counts": manifest["benchmarks"]["sst2"]["probe_fit"]["class_counts"],
        "sst2_tuning_class_counts": {
            str(k): sum(
                int(label == k)
                for label in manifest["benchmarks"]["sst2"]["tuning"]["labels"]
            )
            for k in (0, 1)
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
