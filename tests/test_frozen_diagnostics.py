import numpy as np
import torch

from scripts.run_frozen_diagnostics import article_frequency, pool_words, sample_positions


def test_idf_counts_documents_not_occurrences_and_excludes_specials():
    ids = torch.tensor([[0, 1, 1, 2], [0, 2, 3, 0]])
    weights = article_frequency([(ids, ids.ne(0))], 4, [0])
    assert weights[0].item() == 0
    assert weights[1] > weights[2]
    assert weights[1] == weights[3]


def test_weighted_pooling_ignores_padding_and_can_change_the_average():
    h = torch.tensor([[[10.], [1.], [3.], [90.]]])
    idx = torch.tensor([[0, 1, 2, 0]])
    weights = torch.tensor([0., 1., 3.])
    torch.testing.assert_close(pool_words(h, weights[idx]), torch.tensor([[2.5]]))


def test_positions_are_capped_and_have_known_labels():
    ids = torch.tensor([[1, 2, 2], [2, 3, 1]])
    entries = sample_positions([(ids, torch.ones_like(ids, dtype=torch.bool))], [1, 2], 2)
    _, rows, cols, labels = entries[0]
    np.testing.assert_array_equal(np.bincount(labels), [2, 2])
    np.testing.assert_array_equal(ids[rows, cols], np.array([1, 2])[labels])
