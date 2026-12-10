"""Offline deterministic tests of the bounded AG News adaptation."""

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts import run_news_adaptation as adaptation
from src.config import ModelConfig
from src.model import SmallEncoder


def test_subset_keeps_first_rows_per_class_in_locked_order() -> None:
    ordered = [8, 14, 2, 5, 11, 4, 7, 3, 1, 0, 13, 12]
    labels = [2, 1, 2, 0, 1, 3, 1, 0, 2, 3, 0, 3]
    selected = adaptation.low_label_rows(ordered, labels, per_class=2)
    assert selected == [8, 14, 2, 5, 11, 4, 3, 0]
    assert Counter(dict(zip(ordered, labels, strict=True))[row] for row in selected) == {
        0: 2, 1: 2, 2: 2, 3: 2,
    }


def test_one_update_changes_encoder_and_returns_ordered_predictions() -> None:
    config = ModelConfig(
        vocab_size=16, width=8, heads=2, layers=1, ffn_width=16, special_token_ids=(0, 1, 2),
    )
    torch.manual_seed(17)
    encoder = SmallEncoder(config)
    before = encoder.token_embeddings.weight.detach().clone()
    train = adaptation.NewsBatch(
        torch.tensor([[1, 4, 2, 0], [1, 5, 6, 2]]),
        torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool),
        torch.tensor([0, 1]),
    )
    head = adaptation.make_head(config.width, seed=17)
    assert all(torch.equal(a, b) for a, b in zip(
        head.parameters(), adaptation.make_head(config.width, seed=17).parameters(), strict=True,
    ))
    model = adaptation.NewsClassifier(encoder, head, [0, 1, 2])
    stats = adaptation.fit(model, train, order=[torch.tensor([1, 0])])
    assert stats["updates"] == 1
    assert stats["train_nonpadding_tokens"] == 7
    assert stats["train_label_presentations"] == 2
    assert not torch.equal(encoder.token_embeddings.weight, before)
    predictions = adaptation.predict(model, train)
    assert predictions == model(train.ids, train.mask).argmax(dim=-1).tolist()


def test_study_mode_rejects_non_kaggle_execution() -> None:
    with pytest.raises(RuntimeError, match="Kaggle CUDA T4"):
        adaptation.study_device()


def test_parquet_lock_preserves_text_label_and_original_row(tmp_path: Path) -> None:
    labels = [0, 1, 2, 3] * 4
    texts = [f"News row {i}" for i in range(len(labels))]
    path = tmp_path / "train.parquet"
    pq.write_table(pa.table({"label": labels, "text": texts}), path)
    locked = adaptation.load_locked(path, limit=8, pool_size=16)
    assert locked.row_ids == [14, 9, 13, 8, 6, 7, 11, 4]
    assert locked.labels == [labels[row] for row in locked.row_ids]
    assert locked.texts == [texts[row] for row in locked.row_ids]
    with pytest.raises(ValueError, match="checksum"):
        adaptation.load_locked(path, limit=8, pool_size=16, expected_sha256="0" * 64)
