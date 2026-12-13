"""Unit tests for the SST-2 task: dispatch, split integrity and metadata.

All Hub access is mocked; these tests must never download a dataset or touch a GPU.
"""

from __future__ import annotations

import pytest

from scripts.run_degradation_series import (
    NEWS_REVISION,
    SST2_REVISION,
    build_parser,
    read_news,
    read_sst2,
)

ROWS = 12_000


class FakeDataset:
    def __init__(self, texts: list[str], labels: list[int], key: str) -> None:
        self._texts = texts
        self._labels = labels
        self._key = key

    def __getitem__(self, key: str):
        if key == self._key:
            return list(self._texts)
        if key == "label":
            return list(self._labels)
        raise KeyError(key)

    def select(self, indices) -> FakeDataset:
        return FakeDataset(
            [self._texts[index] for index in indices],
            [self._labels[index] for index in indices],
            self._key,
        )


@pytest.fixture
def fake_hub(monkeypatch):
    import datasets

    calls: dict[str, object] = {}

    def fake_load_dataset(path, name=None, split=None, revision=None, **kwargs):
        calls.update(path=path, name=name, split=split, revision=revision)
        texts = [f"text number {index}" for index in range(ROWS)]
        classes = 4 if path == "fancyzhx/ag_news" else 2
        labels = [index % classes for index in range(ROWS)]
        key = "sentence" if path == "nyu-mll/glue" else "text"
        return FakeDataset(texts, labels, key)

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    return calls


def test_sst2_split_sizes_classes_and_disjointness(fake_hub) -> None:
    train_texts, train_labels, test_texts, test_labels, train_meta, test_meta = read_sst2(400, 200)

    assert len(train_texts) == len(train_labels) == 400
    assert len(test_texts) == len(test_labels) == 200
    assert train_meta["class_counts"] == {"0": 200, "1": 200}
    assert test_meta["class_counts"] == {"0": 100, "1": 100}
    assert train_meta["rows"] == 400 and test_meta["rows"] == 200


def test_sst2_metadata_is_independent_and_pinned(fake_hub) -> None:
    *_, train_meta, test_meta = read_sst2(400, 200)

    assert fake_hub["revision"] == SST2_REVISION
    assert train_meta["revision"] == SST2_REVISION
    assert train_meta["row_ids_sha256"] != test_meta["row_ids_sha256"]
    assert "internal holdout" in train_meta["evaluation_design"]
    assert train_meta["split"] == "train"
    assert test_meta["split"].startswith("evaluation")
    assert train_meta["source_split"] == "train"


def test_sst2_split_is_deterministic(fake_hub) -> None:
    first = read_sst2(400, 200)
    second = read_sst2(400, 200)
    assert first[4] == second[4]
    assert first[5] == second[5]
    assert first[0] == second[0]


def test_sst2_invalid_revision_fails_loudly(monkeypatch) -> None:
    import datasets

    def broken(*args, **kwargs):
        raise OSError("revision not found")

    monkeypatch.setattr(datasets, "load_dataset", broken)
    with pytest.raises(RuntimeError, match="pinned revision"):
        read_sst2(400, 200)


def test_sst2_start_and_end_ids_are_disjoint(fake_hub) -> None:
    train_texts, _, test_texts, _, _, _ = read_sst2(400, 200)
    assert set(train_texts).isdisjoint(test_texts)


def test_agnews_loader_unchanged(fake_hub) -> None:
    texts, labels, meta = read_news("train", 200)
    assert len(texts) == len(labels) == 200
    assert fake_hub["path"] == "fancyzhx/ag_news"
    assert fake_hub["revision"] == NEWS_REVISION
    assert meta["dataset"] == "fancyzhx/ag_news"
    assert meta["strategy"] == "stratified"
    assert meta["rows"] == 200
    assert set(labels) == {0, 1, 2, 3}


def test_parser_dispatches_task() -> None:
    parser = build_parser()
    assert parser.parse_args(["--out", "x"]).task == "agnews"
    assert parser.parse_args(["--out", "x", "--task", "sst2"]).task == "sst2"
    with pytest.raises(SystemExit):
        parser.parse_args(["--out", "x", "--task", "mnli"])
