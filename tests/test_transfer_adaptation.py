"""Offline deterministic tests for the locked low-label transfer adaptation runner."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts import run_transfer_adaptation as adaptation
from src.config import ModelConfig
from src.model import SmallEncoder
from src.train import load_exported_student

TINY = ModelConfig(
    vocab_size=16,
    max_length=16,
    width=8,
    layers=1,
    heads=2,
    ffn_width=16,
    dropout=0.0,
    norm_first=True,
    pad_token_id=0,
    special_token_ids=(0, 1, 2, 3),
)
OTHER = ModelConfig(
    vocab_size=16,
    max_length=16,
    width=16,
    layers=1,
    heads=2,
    ffn_width=32,
    dropout=0.0,
    norm_first=True,
    pad_token_id=0,
    special_token_ids=(0, 1, 2, 3),
)


class TinyTokenizer:
    all_special_ids = [0, 1, 2, 3]
    pad_token_id = 0
    vocab_size = 16

    def __len__(self) -> int:
        return 16

    def __call__(
        self,
        texts: str | list[str],
        *,
        max_length: int = 16,
        truncation: bool = True,
        padding: str = "max_length",
        return_attention_mask: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del truncation, padding, return_attention_mask, return_tensors
        items = [texts] if isinstance(texts, str) else list(texts)
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        for text in items:
            words = text.split()[: max(0, max_length - 2)]
            ids = [1] + [4 + (sum(ord(char) for char in word) % 8) for word in words] + [2]
            ids = ids[:max_length]
            masks.append([1] * len(ids) + [0] * (max_length - len(ids)))
            rows.append(ids + [0] * (max_length - len(ids)))
        return {
            "input_ids": torch.tensor(rows, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class BadVocabTokenizer(TinyTokenizer):
    def __len__(self) -> int:
        return 17


class BadPadTokenizer(TinyTokenizer):
    pad_token_id = 1


class BadSpecialTokenizer(TinyTokenizer):
    all_special_ids = [0, 1, 2]


@dataclass(frozen=True)
class Fixture:
    manifest: dict[str, Any]
    manifest_path: Path
    data_root: Path
    tokenizer_dir: Path
    fit_row_ids: list[int]
    fit_labels: list[int]
    fit_texts: list[str]
    eval_row_ids: list[int]
    eval_labels: list[int]
    eval_texts: list[str]


def _digest(values: Any) -> str:
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_student(path: Path, model: SmallEncoder | None = None, *, config: ModelConfig = TINY,
                  seed: int = 5) -> Path:
    if model is None:
        torch.manual_seed(seed)
        model = SmallEncoder(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"schema_version": 1, "model_config": asdict(config), "student": model.state_dict()},
        path,
    )
    return path


def _write_tokenizer_files(tokenizer_dir: Path) -> dict[str, str]:
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    contents = {
        "config.json": '{"vocab_size": 16}',
        "tokenizer.json": '{"version": "tiny"}',
        "tokenizer_config.json": '{"do_lower_case": true}',
        "vocab.txt": "tiny\n",
    }
    hashes = {}
    for name, text in contents.items():
        path = tokenizer_dir / name
        path.write_text(text, encoding="utf-8")
        hashes[name] = _sha256(path)
    return hashes


def _build_fixture(
    root: Path,
    task: str,
    *,
    fit_per_class: int | None = None,
    eval_per_class: int = 2,
    duplicate_eval_text: bool = False,
    shared_split: bool = False,
    manifest_name: str = "three-track-transfer-eval-v1",
) -> Fixture:
    num_classes = 4 if task == "ag_news" else 2
    if fit_per_class is None:
        fit_per_class = 150 if task == "ag_news" else 200
    fit_labels = [index % num_classes for index in range(fit_per_class * num_classes)]
    fit_texts = [f"{task} train example {index} label {index % num_classes}"
                 for index in range(len(fit_labels))]
    eval_labels = [index % num_classes for index in range(eval_per_class * num_classes)]
    eval_texts = [f"{task} eval example {index} label {index % num_classes}"
                  for index in range(len(eval_labels))]
    if duplicate_eval_text:
        eval_texts = list(eval_texts)
        eval_texts[0] = fit_texts[0]
    fit_row_ids = list(range(len(fit_labels)))
    eval_row_ids = list(range(len(eval_labels)))
    text_field = "sentence" if task == "sst2" else "text"
    eval_split = "validation" if task == "sst2" else "test"
    data_root = root / "data"
    task_dir = data_root / task
    task_dir.mkdir(parents=True, exist_ok=True)
    train_path = task_dir / "train.parquet"
    eval_path = task_dir / f"{eval_split}.parquet"
    pq.write_table(pa.table({text_field: fit_texts, "label": fit_labels}), train_path)
    pq.write_table(pa.table({text_field: eval_texts, "label": eval_labels}), eval_path)
    tokenizer_dir = data_root / "tokenizer"
    tokenizer_hashes = _write_tokenizer_files(tokenizer_dir)
    manifest_eval_split = "train" if shared_split else eval_split
    tuning_ids = [9_000, 9_001]
    tuning_labels = [0, 0]
    manifest = {
        "schema_version": 1,
        "name": manifest_name,
        "seeds": {"probe_fit_seed": 42, "student_init_reference_seeds": [17, 43, 59]},
        "tokenizer": {
            "name": "google-bert/bert-base-uncased",
            "revision": "test-revision",
            "sha256": tokenizer_hashes,
            "max_length": TINY.max_length,
            "truncation": "right",
            "padding": "max_length",
            "pooling": "masked mean excluding specials",
        },
        "rules": {},
        "expected_counts": {
            task: {"probe_fit": len(fit_row_ids), "evaluation": len(eval_row_ids)},
        },
        "benchmarks": {
            task: {
                "task": "classification",
                "dataset": "test/dataset",
                "subset": task,
                "revision": "test-revision",
                "split_names": {"probe_fit": "train", "evaluation": manifest_eval_split},
                "parquet": {
                    "train": {
                        "filename": f"{task}/train.parquet",
                        "sha256": _sha256(train_path),
                        "rows": len(fit_row_ids),
                        "url": "https://example.invalid/train",
                    },
                    eval_split: {
                        "filename": f"{task}/{eval_split}.parquet",
                        "sha256": _sha256(eval_path),
                        "rows": len(eval_row_ids),
                        "url": "https://example.invalid/eval",
                    },
                },
                "text_fields": [text_field],
                "label_field": "label",
                "label_names": [f"class{index}" for index in range(num_classes)],
                "probe_fit": {
                    "split": "train",
                    "used": len(fit_row_ids),
                    "row_ids": fit_row_ids,
                    "labels": fit_labels,
                    "row_ids_sha256": _digest(fit_row_ids),
                    "labels_sha256": _digest(fit_labels),
                    "texts_sha256": _digest(fit_texts),
                    "class_counts": {str(label): fit_per_class for label in range(num_classes)},
                },
                "tuning": {
                    "split": "train",
                    "used": False,
                    "row_ids": tuning_ids,
                    "labels": tuning_labels,
                    "row_ids_sha256": _digest(tuning_ids),
                    "labels_sha256": _digest(tuning_labels),
                    "texts_sha256": _digest(["tuning-only text"]),
                },
                "evaluation": {
                    "split": manifest_eval_split,
                    "used": len(eval_row_ids),
                    "row_ids": eval_row_ids,
                    "labels": eval_labels,
                    "group_ids": eval_row_ids,
                    "row_ids_sha256": _digest(eval_row_ids),
                    "labels_sha256": _digest(eval_labels),
                    "texts_sha256": _digest(eval_texts),
                    "class_counts": {str(label): eval_per_class for label in range(num_classes)},
                },
                "disjointness": {
                    "probe_fit_vs_evaluation": {
                        "split_names_disjoint": True,
                        "exact_text_intersection": 0,
                    },
                },
            },
        },
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return Fixture(
        manifest=manifest,
        manifest_path=manifest_path,
        data_root=data_root,
        tokenizer_dir=tokenizer_dir,
        fit_row_ids=fit_row_ids,
        fit_labels=fit_labels,
        fit_texts=fit_texts,
        eval_row_ids=eval_row_ids,
        eval_labels=eval_labels,
        eval_texts=eval_texts,
    )


def _args(
    fixture: Fixture,
    out: Path,
    *,
    task: str = "sst2",
    label_budget: int = 100,
    seed: list[int] | None = None,
    start: list[str] | None = None,
    **overrides: Any,
) -> SimpleNamespace:
    values = {
        "manifest": fixture.manifest_path,
        "data_root": fixture.data_root,
        "tokenizer_dir": fixture.tokenizer_dir,
        "out": out,
        "task": task,
        "label_budget": label_budget,
        "seed": seed if seed is not None else [17],
        "start": start if start is not None else ["init=untrained"],
        "device": "cpu",
        "smoke": False,
        "resume": False,
        "save_checkpoints": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _head_hash(seed: int, num_classes: int) -> str:
    head = adaptation.make_head(TINY.width, num_classes, seed)
    return adaptation.tensor_hash(list(head.state_dict().values()))


def _encoder_hash(model: SmallEncoder) -> str:
    return adaptation.tensor_hash(list(model.state_dict().values()))


@pytest.fixture
def tiny_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        adaptation, "_load_tokenizer_from_dir", lambda _tokenizer_dir: TinyTokenizer()
    )


# ---------------------------------------------------------------------------
# Label selection and budget tests
# ---------------------------------------------------------------------------


def test_labels_per_class_locked_mapping_and_rejections() -> None:
    assert adaptation.labels_per_class("ag_news", 400) == 100
    assert adaptation.labels_per_class("sst2", 100) == 50
    assert adaptation.labels_per_class("sst2", 400) == 200
    with pytest.raises(ValueError, match="does not allow label budget 100"):
        adaptation.labels_per_class("ag_news", 100)
    with pytest.raises(ValueError, match="does not allow label budget 200"):
        adaptation.labels_per_class("sst2", 200)
    with pytest.raises(ValueError, match="unsupported task"):
        adaptation.labels_per_class("stsb", 400)


def test_low_label_rows_takes_first_rows_per_class_in_locked_order() -> None:
    ordered = [8, 14, 2, 5, 11, 4, 7, 3, 1, 0, 13, 12]
    labels = [2, 1, 2, 0, 1, 3, 1, 0, 2, 3, 0, 3]
    selected = adaptation.low_label_rows(ordered, labels, per_class=2, num_classes=4)
    assert selected == [8, 14, 2, 5, 11, 4, 3, 0]
    lookup = dict(zip(ordered, labels, strict=True))
    assert Counter(lookup[row] for row in selected) == {0: 2, 1: 2, 2: 2, 3: 2}
    with pytest.raises(ValueError, match="Unexpected label"):
        adaptation.low_label_rows([0, 1], [0, 4], per_class=1, num_classes=4)
    with pytest.raises(ValueError, match="unique train row IDs"):
        adaptation.low_label_rows([0, 0], [0, 1], per_class=1, num_classes=2)
    with pytest.raises(ValueError, match="Cannot meet per-class quota"):
        adaptation.low_label_rows([0, 1, 2], [0, 1, 0], per_class=2, num_classes=2)


def test_sst2_label_budgets_are_nested_and_balanced(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, "sst2", fit_per_class=200)
    task_data = adaptation.load_task_data(fixture.manifest, fixture.data_root, "sst2")
    selected100 = adaptation.select_low_label_rows(task_data.probe_fit, 50, 2)
    selected400 = adaptation.select_low_label_rows(task_data.probe_fit, 200, 2)
    seen: Counter[int] = Counter()
    expected100: list[int] = []
    for row_id, label in zip(fixture.fit_row_ids, fixture.fit_labels, strict=True):
        if seen[label] < 50:
            expected100.append(row_id)
            seen[label] += 1
    assert selected100.row_ids == expected100
    assert len(selected100.row_ids) == 100
    assert Counter(selected100.labels) == {0: 50, 1: 50}
    assert len(selected400.row_ids) == 400
    assert Counter(selected400.labels) == {0: 200, 1: 200}
    assert set(selected100.row_ids) <= set(selected400.row_ids)
    assert selected100.row_ids == [
        row for row in selected400.row_ids if row in set(selected100.row_ids)
    ]
    assert set(selected100.texts) <= set(selected400.texts)


def test_ag_news_balanced_quota_and_insufficient_quota(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path / "ok", "ag_news", fit_per_class=150)
    task_data = adaptation.load_task_data(fixture.manifest, fixture.data_root, "ag_news")
    selected = adaptation.select_low_label_rows(task_data.probe_fit, 100, 4)
    assert len(selected.row_ids) == 400
    assert Counter(selected.labels) == {0: 100, 1: 100, 2: 100, 3: 100}
    short = _build_fixture(tmp_path / "short", "ag_news", fit_per_class=75)
    short_data = adaptation.load_task_data(short.manifest, short.data_root, "ag_news")
    with pytest.raises(ValueError, match="Cannot meet per-class quota"):
        adaptation.select_low_label_rows(short_data.probe_fit, 100, 4)


# ---------------------------------------------------------------------------
# Manifest, data-root, evaluation disjointness and no-leakage loading
# ---------------------------------------------------------------------------


def test_load_task_data_verifies_rows_labels_texts_and_disjointness(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, "sst2")
    task_data = adaptation.load_task_data(fixture.manifest, fixture.data_root, "sst2")
    assert task_data.num_classes == 2
    assert task_data.probe_fit.split == "train"
    assert task_data.evaluation.split == "validation"
    assert task_data.probe_fit.row_ids == fixture.fit_row_ids
    assert task_data.probe_fit.labels == fixture.fit_labels
    assert task_data.probe_fit.texts == fixture.fit_texts
    assert task_data.evaluation.row_ids == fixture.eval_row_ids
    assert task_data.evaluation.labels == fixture.eval_labels
    assert task_data.evaluation.texts == fixture.eval_texts
    assert set(task_data.probe_fit.texts).isdisjoint(task_data.evaluation.texts)
    assert (
        task_data.parquet_files["train"]["sha256"]
        == fixture.manifest["benchmarks"]["sst2"]["parquet"]["train"]["sha256"]
    )


def test_load_task_data_rejects_evaluation_text_overlap(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, "sst2", duplicate_eval_text=True)
    with pytest.raises(ValueError, match="texts overlap"):
        adaptation.load_task_data(fixture.manifest, fixture.data_root, "sst2")


def test_load_task_data_rejects_shared_split_name(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, "ag_news", shared_split=True)
    with pytest.raises(ValueError, match="share a split"):
        adaptation.load_task_data(fixture.manifest, fixture.data_root, "ag_news")


def test_load_task_data_rejects_hash_mismatches(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, "sst2")
    bad_labels = copy.deepcopy(fixture.manifest)
    bad_labels["benchmarks"]["sst2"]["probe_fit"]["labels_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="labels_sha256 mismatch"):
        adaptation.load_task_data(bad_labels, fixture.data_root, "sst2")
    bad_parquet = copy.deepcopy(fixture.manifest)
    bad_parquet["benchmarks"]["sst2"]["parquet"]["train"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="parquet checksum mismatch"):
        adaptation.load_task_data(bad_parquet, fixture.data_root, "sst2")
    bad_text = copy.deepcopy(fixture.manifest)
    bad_text["benchmarks"]["sst2"]["evaluation"]["texts_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="texts_sha256 mismatch"):
        adaptation.load_task_data(bad_text, fixture.data_root, "sst2")


def test_tuning_rows_are_never_part_of_selected_training_rows(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, "sst2")
    task_data = adaptation.load_task_data(fixture.manifest, fixture.data_root, "sst2")
    selected = adaptation.select_low_label_rows(task_data.probe_fit, 50, 2)
    tuning_ids = set(fixture.manifest["benchmarks"]["sst2"]["tuning"]["row_ids"])
    eval_keys = {(task_data.evaluation.split, row) for row in fixture.eval_row_ids}
    assert set(selected.row_ids) <= set(task_data.probe_fit.row_ids)
    assert {
        (task_data.probe_fit.split, row) for row in selected.row_ids
    }.isdisjoint(eval_keys)
    assert set(selected.row_ids).isdisjoint(tuning_ids)
    assert set(selected.texts).isdisjoint(fixture.eval_texts)
    assert set(selected.texts).isdisjoint({"tuning-only text"})


# ---------------------------------------------------------------------------
# Tokenizer/config verification, head and encoder initialization, ordering
# ---------------------------------------------------------------------------


def test_manifest_and_tokenizer_metadata_are_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_fixture(tmp_path, "sst2")
    monkeypatch.setattr(
        adaptation, "_load_tokenizer_from_dir", lambda _tokenizer_dir: TinyTokenizer()
    )
    adaptation.verify_manifest(fixture.manifest)
    tokenizer, info = adaptation.load_verified_tokenizer(
        fixture.manifest, fixture.tokenizer_dir
    )
    assert isinstance(tokenizer, TinyTokenizer)
    assert info["hash_verified"] is True
    assert info["sha256"] == fixture.manifest["tokenizer"]["sha256"]
    adaptation.assert_tokenizer_matches(tokenizer, TINY, fixture.manifest["tokenizer"])
    with pytest.raises(ValueError, match="vocabulary size"):
        adaptation.assert_tokenizer_matches(
            BadVocabTokenizer(), TINY, fixture.manifest["tokenizer"]
        )
    with pytest.raises(ValueError, match="pad_token_id"):
        adaptation.assert_tokenizer_matches(
            BadPadTokenizer(), TINY, fixture.manifest["tokenizer"]
        )
    with pytest.raises(ValueError, match="special ids"):
        adaptation.assert_tokenizer_matches(
            BadSpecialTokenizer(), TINY, fixture.manifest["tokenizer"]
        )
    bad_max = copy.deepcopy(fixture.manifest["tokenizer"])
    bad_max["max_length"] = 8
    with pytest.raises(ValueError, match="max_length"):
        adaptation.assert_tokenizer_matches(TinyTokenizer(), TINY, bad_max)

    bad_hash = copy.deepcopy(fixture.manifest)
    bad_hash["tokenizer"]["sha256"]["vocab.txt"] = "0" * 64
    with pytest.raises(ValueError, match="tokenizer checksum mismatch"):
        adaptation.load_verified_tokenizer(bad_hash, fixture.tokenizer_dir)


def test_make_head_is_isolated_and_matched_by_seed() -> None:
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    head17 = adaptation.make_head(TINY.width, 2, 17)
    assert torch.equal(before, torch.get_rng_state())
    head17_again = adaptation.make_head(TINY.width, 2, 17)
    head43 = adaptation.make_head(TINY.width, 2, 43)
    assert _encoder_hash(head17) == _encoder_hash(head17_again)
    assert _encoder_hash(head17) != _encoder_hash(head43)
    assert head17.in_features == TINY.width
    assert head17.out_features == 2


def test_untrained_encoder_init_is_seed_matched_and_export_roundtrips(tmp_path: Path) -> None:
    encoder17a = adaptation.build_untrained_encoder(TINY, 17)
    encoder17b = adaptation.build_untrained_encoder(TINY, 17)
    encoder43 = adaptation.build_untrained_encoder(TINY, 43)
    hash17 = _encoder_hash(encoder17a)
    assert hash17 == _encoder_hash(encoder17b)
    assert hash17 != _encoder_hash(encoder43)
    export = _save_student(tmp_path / "init_s17.pt", encoder17a)
    loaded = load_exported_student(export)
    assert loaded.config == TINY
    assert _encoder_hash(loaded) == hash17


def test_make_batch_order_is_seeded_and_covers_each_epoch() -> None:
    order = adaptation.make_batch_order(70, epochs=5, seed=17)
    assert len(order) == 15
    for epoch in range(5):
        batches = order[epoch * 3 : (epoch + 1) * 3]
        assert [batch.numel() for batch in batches] == [32, 32, 6]
        assert sorted(torch.cat(batches).tolist()) == list(range(70))
    again = adaptation.make_batch_order(70, epochs=5, seed=17)
    other = adaptation.make_batch_order(70, epochs=5, seed=43)
    assert [batch.tolist() for batch in order] == [batch.tolist() for batch in again]
    assert [batch.tolist() for batch in order] != [batch.tolist() for batch in other]


def test_classification_metrics_hand_values_and_errors() -> None:
    metrics = adaptation.classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)
    assert metrics["n"] == 4
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(11 / 15)
    four = adaptation.classification_metrics([0, 1, 2, 3], [0, 0, 2, 3], 4)
    assert four["accuracy"] == pytest.approx(0.75)
    assert four["macro_f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="same length"):
        adaptation.classification_metrics([0, 1], [0], 2)
    with pytest.raises(ValueError, match="empty"):
        adaptation.classification_metrics([], [], 2)
    with pytest.raises(ValueError, match="labels outside"):
        adaptation.classification_metrics([0, 2], [0, 1], 2)
    with pytest.raises(ValueError, match="predictions outside"):
        adaptation.classification_metrics([0, 1], [0, 2], 2)


def test_start_cli_helpers_and_output_paths(tmp_path: Path) -> None:
    spec = adaptation.parse_start("init=init_s17.pt")
    assert spec == adaptation.StartSpec("init", "init_s17.pt")
    assert adaptation.parse_start("scratch=untrained") == adaptation.StartSpec("scratch", None)
    assert adaptation.parse_start("scratch") == adaptation.StartSpec("scratch", None)
    with pytest.raises(ValueError, match="unique"):
        adaptation.parse_starts(["init=a.pt", "init=b.pt"])
    with pytest.raises(ValueError, match="nonempty"):
        adaptation.parse_start("=a.pt")
    export = _save_student(tmp_path / "init_s43.pt")
    resolved = adaptation.expand_start(
        adaptation.StartSpec("init", str(tmp_path / "init_s{seed}.pt")), 43
    )
    assert resolved.kind == "export"
    assert resolved.path == str(export.resolve())
    assert resolved.sha256 == _sha256(export)
    with pytest.raises(FileNotFoundError, match="missing start export"):
        adaptation.expand_start(adaptation.StartSpec("init", str(tmp_path / "missing.pt")), 17)
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    assert adaptation.output_paths(out_dir) == (out_dir, out_dir / "transfer_adaptation.json")
    assert adaptation.output_paths(tmp_path / "r.json") == (
        tmp_path,
        tmp_path / "r.json",
    )
    assert adaptation.output_paths(tmp_path / "new_dir") == (
        tmp_path / "new_dir",
        tmp_path / "new_dir" / "transfer_adaptation.json",
    )
    args = adaptation.build_parser().parse_args(
        [
            "--data-root",
            str(tmp_path),
            "--out",
            str(tmp_path / "out"),
            "--task",
            "sst2",
            "--label-budget",
            "100",
            "--seed",
            "17",
            "--seed",
            "43",
            "--start",
            "init=a.pt",
            "--start",
            "scratch=untrained",
            "--device",
            "cpu",
        ]
    )
    assert args.seed == [17, 43]
    assert args.start == ["init=a.pt", "scratch=untrained"]
    assert args.tokenizer_dir is None
    assert args.smoke is False and args.resume is False and args.save_checkpoints is False


# ---------------------------------------------------------------------------
# End-to-end runner tests on tiny offline fixtures
# ---------------------------------------------------------------------------


def test_run_adaptation_sst2_100_end_to_end_records_full_evidence(
    tmp_path: Path,
    tiny_tokenizer: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _build_fixture(tmp_path, "sst2", fit_per_class=200, eval_per_class=4)
    task_data = adaptation.load_task_data(fixture.manifest, fixture.data_root, "sst2")
    expected_train = adaptation.select_low_label_rows(task_data.probe_fit, 50, 2)
    export = _save_student(tmp_path / "exports" / "init_s17.pt")
    out = tmp_path / "out"
    args = _args(fixture, out, seed=[17], start=[f"init={export}"], label_budget=100)

    fit_calls: list[list[int]] = []
    original_fit = adaptation.fit

    def spy_fit(model, train, order):
        fit_calls.append([int(label) for label in train.labels.detach().cpu().tolist()])
        return original_fit(model, train, order)

    monkeypatch.setattr(adaptation, "fit", spy_fit)
    report = adaptation.run_adaptation(args)

    assert len(fit_calls) == 1
    assert fit_calls[0] == expected_train.labels
    assert report["status"] == "completed"
    assert report["smoke_only"] is False
    assert report["task"] == "sst2"
    assert report["label_budget"] == 100
    assert report["labels_per_class"] == 50
    assert report["labels_used"] == 100
    assert report["num_classes"] == 2
    assert report["device"] == "cpu"
    assert report["manifest"]["sha256"] == _sha256(fixture.manifest_path)
    assert report["data_root"]["sha256"]
    assert report["data_root"]["sha256"] == adaptation.canonical_digest(
        {
            "parquet": {
                split: {"filename": entry["filename"], "sha256": entry["sha256"]}
                for split, entry in task_data.parquet_files.items()
            },
            "tokenizer": fixture.manifest["tokenizer"]["sha256"],
        }
    )
    assert report["model_config"]["sha256"] == adaptation.config_digest(TINY)
    adaptation_rows = report["adaptation_train"]
    assert adaptation_rows["row_ids"] == expected_train.row_ids
    assert adaptation_rows["labels"] == expected_train.labels
    assert adaptation_rows["texts_sha256"] == _digest(expected_train.texts)
    assert adaptation_rows["class_counts"] == {"0": 50, "1": 50}
    assert report["splits"]["evaluation"]["row_ids"] == fixture.eval_row_ids
    assert report["splits"]["evaluation"]["labels"] == fixture.eval_labels
    assert report["splits"]["disjointness"]["split_names_disjoint"] is True
    assert report["splits"]["disjointness"]["exact_text_intersection"] == 0
    assert report["splits"]["disjointness"]["composite_split_row_intersection"] == 0

    run = report["runs"][0]
    assert run["seed"] == 17
    assert run["start_label"] == "init"
    assert run["start_kind"] == "export"
    assert run["start_path"] == str(export.resolve())
    assert run["start_sha256"] == _sha256(export)
    assert run["config_sha256"] == adaptation.config_digest(TINY)
    assert run["manifest_sha256"] == report["manifest"]["sha256"]
    assert run["data_root_sha256"] == report["data_root"]["sha256"]
    assert run["device"] == "cpu"
    assert run["updates"] == 20
    assert run["train_label_presentations"] == 500
    expected_order = adaptation.make_batch_order(100, epochs=5, seed=17)
    assert run["batch_order_sha256"] == report["batch_orders"]["17"]["batches_sha256"]
    assert report["batch_orders"]["17"]["batches"] == adaptation.describe_order(
        expected_train.row_ids, expected_order
    )["batches"]
    assert run["ordered_train_row_ids"] == [
        row_id
        for batch in report["batch_orders"]["17"]["batches"]
        for row_id in batch
    ]
    assert len(run["ordered_train_row_ids"]) == 500
    assert set(run["ordered_train_row_ids"]) == set(expected_train.row_ids)
    for epoch in range(5):
        epoch_batches = report["batch_orders"]["17"]["batches"][epoch * 4 : (epoch + 1) * 4]
        assert sorted(row for batch in epoch_batches for row in batch) == sorted(
            expected_train.row_ids
        )
    assert run["train_row_ids"] == expected_train.row_ids
    assert run["head_initial_sha256"] == _head_hash(17, 2)
    assert run["encoder_initial_sha256"] == _encoder_hash(load_exported_student(export))
    assert run["trainable_parameters"] == run["total_parameters"]
    assert run["trainable_parameters"] > 0

    train_token = TinyTokenizer()
    encoded = adaptation.encode_rows(
        train_token, expected_train, max_length=TINY.max_length, device=torch.device("cpu")
    )
    assert run["train_nonpadding_tokens"] == int(encoded.mask.sum().item()) * 5
    predictions = run["predictions"]
    assert len(predictions) == len(fixture.eval_row_ids)
    assert all(prediction in (0, 1) for prediction in predictions)
    metrics = adaptation.classification_metrics(fixture.eval_labels, predictions, 2)
    assert run["n"] == len(fixture.eval_row_ids)
    assert run["accuracy"] == pytest.approx(metrics["accuracy"])
    assert run["macro_f1"] == pytest.approx(metrics["macro_f1"])
    assert run["predictions_sha256"] == _digest(predictions)
    assert run["evaluation_row_ids_sha256"] == _digest(fixture.eval_row_ids)
    assert run["evaluation_labels_sha256"] == _digest(fixture.eval_labels)
    assert run["wall_seconds"] >= run["train_seconds"] >= 0.0
    assert run["evaluation_seconds"] >= 0.0
    assert report["wall_seconds"] >= 0.0

    report_path = out / "transfer_adaptation.json"
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == json.loads(json.dumps(report))


def test_run_adaptation_smoke_untrained_start_checkpoint_and_resume(
    tmp_path: Path,
    tiny_tokenizer: None,
) -> None:
    fixture = _build_fixture(tmp_path, "sst2", fit_per_class=200, eval_per_class=4)
    task_data = adaptation.load_task_data(fixture.manifest, fixture.data_root, "sst2")
    expected_train = adaptation.select_low_label_rows(task_data.probe_fit, 2, 2)
    export = _save_student(tmp_path / "exports" / "init_s17.pt")
    out = tmp_path / "smoke"
    args = _args(
        fixture,
        out,
        seed=[17],
        start=[f"init={export}", "scratch=untrained"],
        label_budget=100,
        smoke=True,
        save_checkpoints=True,
    )
    report = adaptation.run_adaptation(args)
    assert report["status"] == "smoke-only"
    assert report["smoke_only"] is True
    assert report["not_a_research_result"] is True
    assert report["labels_per_class"] == 2
    assert report["labels_used"] == 4
    assert report["protocol"]["epochs"] == 1
    assert report["adaptation_train"]["row_ids"] == expected_train.row_ids
    assert report["adaptation_train"]["labels"] == expected_train.labels
    assert len(report["runs"]) == 2
    runs = {run["start_label"]: run for run in report["runs"]}
    assert runs["init"]["head_initial_sha256"] == runs["scratch"]["head_initial_sha256"]
    assert runs["init"]["head_initial_sha256"] == _head_hash(17, 2)
    assert runs["init"]["encoder_initial_sha256"] == _encoder_hash(load_exported_student(export))
    assert runs["scratch"]["start_kind"] == "untrained"
    assert runs["scratch"]["start_path"] is None
    assert runs["scratch"]["start_sha256"] is None
    assert runs["scratch"]["encoder_initial_sha256"] == _encoder_hash(
        adaptation.build_untrained_encoder(TINY, 17)
    )
    assert runs["scratch"]["encoder_initial_sha256"] != runs["init"]["encoder_initial_sha256"]
    for run in runs.values():
        assert run["updates"] == 1
        assert run["train_label_presentations"] == 4
        assert len(run["predictions"]) == len(fixture.eval_row_ids)
        assert run["checkpoint"] is not None
        checkpoint = Path(run["checkpoint"])
        assert checkpoint.is_file()
        assert run["checkpoint_sha256"] == _sha256(checkpoint)
        assert load_exported_student(checkpoint).config == TINY
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert payload["schema_version"] == 1
        assert set(payload["classifier"]) == {"weight", "bias"}
    assert runs["init"]["ordered_train_row_ids_sha256"] == (
        runs["scratch"]["ordered_train_row_ids_sha256"]
    )

    resumed = adaptation.run_adaptation(
        _args(
            fixture,
            out,
            seed=[17],
            start=[f"init={export}", "scratch=untrained"],
            label_budget=100,
            smoke=True,
            save_checkpoints=True,
            resume=True,
        )
    )
    assert resumed["status"] == "smoke-only"
    assert len(resumed["runs"]) == 2
    assert [run["start_label"] for run in resumed["runs"]] == ["init", "scratch"]
    assert [run["predictions"] for run in resumed["runs"]] == [
        run["predictions"] for run in report["runs"]
    ]
    assert [run["head_initial_sha256"] for run in resumed["runs"]] == [
        run["head_initial_sha256"] for run in report["runs"]
    ]

    with pytest.raises(ValueError, match="incompatible"):
        adaptation.run_adaptation(
            _args(
                fixture,
                out,
                seed=[43],
                start=[f"init={export}", "scratch=untrained"],
                label_budget=100,
                smoke=True,
                resume=True,
            )
        )


def test_run_adaptation_rejects_mismatched_architecture_and_tokenizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _build_fixture(tmp_path, "sst2", fit_per_class=200, eval_per_class=4)
    tiny_export = _save_student(tmp_path / "exports" / "tiny.pt")
    other_export = _save_student(tmp_path / "exports" / "other.pt", config=OTHER)
    monkeypatch.setattr(
        adaptation, "_load_tokenizer_from_dir", lambda _tokenizer_dir: TinyTokenizer()
    )
    with pytest.raises(ValueError, match="architecture mismatch"):
        adaptation.run_adaptation(
            _args(
                fixture,
                tmp_path / "out1",
                seed=[17],
                start=[f"init={tiny_export}", f"other={other_export}"],
                label_budget=100,
                smoke=True,
            )
        )
    monkeypatch.setattr(
        adaptation, "_load_tokenizer_from_dir", lambda _tokenizer_dir: BadVocabTokenizer()
    )
    with pytest.raises(ValueError, match="vocabulary size"):
        adaptation.run_adaptation(
            _args(
                fixture,
                tmp_path / "out2",
                seed=[17],
                start=[f"init={tiny_export}"],
                label_budget=100,
                smoke=True,
            )
        )


def test_run_adaptation_is_deterministic_for_fixed_seed_and_start(
    tmp_path: Path,
    tiny_tokenizer: None,
) -> None:
    fixture = _build_fixture(tmp_path, "sst2", fit_per_class=200, eval_per_class=4)
    export = _save_student(tmp_path / "exports" / "init_s17.pt")
    first = adaptation.run_adaptation(
        _args(
            fixture,
            tmp_path / "first",
            seed=[17],
            start=[f"init={export}"],
            label_budget=100,
            smoke=True,
        )
    )
    second = adaptation.run_adaptation(
        _args(
            fixture,
            tmp_path / "second.json",
            seed=[17],
            start=[f"init={export}"],
            label_budget=100,
            smoke=True,
        )
    )
    first_run = first["runs"][0]
    second_run = second["runs"][0]
    for key in (
        "head_initial_sha256",
        "encoder_initial_sha256",
        "encoder_final_sha256",
        "head_final_sha256",
        "predictions",
        "ordered_train_row_ids_sha256",
        "batch_order_sha256",
        "accuracy",
        "macro_f1",
    ):
        assert first_run[key] == second_run[key]
    assert (tmp_path / "second.json").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_device_moves_tiny_model_and_batch(tmp_path: Path) -> None:
    device = adaptation.resolve_device("cuda")
    assert device.type == "cuda"
    torch.manual_seed(17)
    encoder = SmallEncoder(TINY).to(device)
    head = adaptation.make_head(TINY.width, 2, 17).to(device)
    model = adaptation.TransferClassifier(encoder, head, [0, 1, 2, 3]).to(device)
    rows = adaptation.RowSplit(
        split="train",
        row_ids=[0, 1],
        labels=[0, 1],
        texts=["good film", "bad film"],
        parquet_filename="train.parquet",
        parquet_sha256="0" * 64,
    )
    batch = adaptation.encode_rows(
        TinyTokenizer(), rows, max_length=TINY.max_length, device=device
    )
    assert batch.ids.device.type == "cuda"
    assert batch.mask.device.type == "cuda"
    assert batch.labels.device.type == "cuda"
    before = _encoder_hash(model.encoder)
    counts = adaptation.fit(model, batch, [torch.tensor([0, 1])])
    assert counts["updates"] == 1
    assert counts["train_label_presentations"] == 2
    assert _encoder_hash(model.encoder) != before
    predictions = adaptation.predict(model, batch)
    assert len(predictions) == 2


def test_resolve_device_rejects_unavailable_or_unknown() -> None:
    assert adaptation.resolve_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA requested but unavailable"):
            adaptation.resolve_device("cuda")
    with pytest.raises(ValueError, match="unsupported device"):
        adaptation.resolve_device("mps")
