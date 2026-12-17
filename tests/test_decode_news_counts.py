import numpy as np

from scripts.decode_news_counts import count_articles, select_threshold


def test_counts_accumulate_repeated_tokens_and_skip_rejected_tokens():
    result = count_articles(np.array([0, 0, 0, 1]), np.array([1, 1, 0, 2]), 3, 2)
    np.testing.assert_array_equal(result, [[2, 0], [0, 1], [0, 0]])


def test_threshold_penalizes_background_false_positives():
    labels = np.array([1, 2, 0, 0])
    best = np.array([1, 2, 1, 2])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    threshold = select_threshold(labels, best, scores)
    np.testing.assert_array_equal(np.where(scores >= threshold, best, 0), labels)
