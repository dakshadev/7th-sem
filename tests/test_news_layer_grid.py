from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.run_news_layer_grid import extract, locked_rows, score
from src.config import ModelConfig
from src.model import SmallEncoder


def test_locked_rows_record_exact_order_and_labels() -> None:
    labels = [0, 1, 2, 3] * 10
    rows = locked_rows([str(i) for i in range(40)], labels, 16)
    assert len(set(rows.ids)) == 16
    assert rows.labels == [labels[i] for i in rows.ids]
    assert rows.texts == [str(i) for i in rows.ids]
    assert rows.labels.count(3) == 4


def test_layer_grid_uses_pre_layer_input_and_excludes_padding() -> None:
    model = SmallEncoder(ModelConfig(width=8, heads=2, layers=2, ffn_width=16)).eval()
    ids = torch.tensor([[101, 411, 102, 0], [101, 412, 413, 102]])
    attention = ids.ne(0)
    out = extract(model, ids, attention)
    assert list(out) == ['L0', 'L1', 'L2', 'L1+final']
    torch.testing.assert_close(out['L0'][0], model.embedding_norm(
        model.token_embeddings(ids[:1, 1]) + model.position_embeddings(torch.tensor([1]))
    )[0])
    torch.testing.assert_close(out['L1+final'], torch.cat((out['L1'], out['L2']), dim=1))
    with torch.inference_mode():
        expected = model(ids, attention).last_hidden_state[0, 1]
    torch.testing.assert_close(out['L2'][0], expected)


def test_classifier_keeps_predictions_in_test_order() -> None:
    train = np.array([[2], [1], [-1], [-2]])
    test = np.array([[-2], [2], [-1], [1]])
    result = score(train, [1, 1, 0, 0], test, [0, 1, 0, 1])
    assert result['predictions'] == [0, 1, 0, 1]
    assert result['accuracy'] == 1.0


def test_report_rejects_correct_count_that_disagrees_with_predictions() -> None:
    from scripts.build_news_followup import checked_accuracy

    assert checked_accuracy({'predictions': [0, 0], 'accuracy': 0.5}, [0, 1]) == 0.5
    with pytest.raises(ValueError, match='does not match'):
        checked_accuracy({'predictions': [0, 0], 'accuracy': 0.8}, [0, 1])


def test_checks_tokenizer_metadata_not_only_vocab(tmp_path: Path) -> None:
    from scripts.run_news_layer_grid import tokenizer_hashes

    (tmp_path / 'tokenizer.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='tokenizer.json'):
        tokenizer_hashes(tmp_path)


def test_feature_exports_never_share_a_directory(tmp_path: Path) -> None:
    from scripts.run_news_layer_grid import feature_run_directory

    first = feature_run_directory(tmp_path)
    second = feature_run_directory(tmp_path)
    assert first.is_dir() and second.is_dir() and first != second
