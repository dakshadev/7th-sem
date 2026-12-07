"""Exercise the paired word-order diagnostic without network or checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import BertWordPieceTokenizer

from scripts.probe_word_swap_layers import (
    count_recovery,
    encode_pairs,
    find_swap,
    pair_probe,
    paired_interval,
    split_pairs,
    swap_features,
)
from src.config import ModelConfig
from src.model import SmallEncoder


@pytest.fixture
def tokenizer(tmp_path: Path) -> BertWordPieceTokenizer:
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nthe\nsmall\ncat\nsat\non\nmat\n.\n"
        "tree\ndog\nran\nfish\nflew\nwe\nsaw\nred\nwing\nby\ncar\n",
        encoding="utf-8",
    )
    return BertWordPieceTokenizer(str(vocab), lowercase=True)


def test_swap_rejects_punctuation_and_preserves_left_to_right_slots() -> None:
    pair = find_swap("1", "The small cat sat on the mat.", "small The cat sat on the mat.")
    assert pair is not None
    assert (pair.site, pair.words) == (0, ("small", "the"))
    assert pair.natural == ("the", "small", "cat", "sat", "on", "the", "mat.")
    assert find_swap("2", "a cat. sat", "cat. a sat") is None
    assert find_swap("3", "a cat sat", "sat cat a") is None


def test_original_and_swapped_encode_the_same_token_bag_and_two_distinct_positions(
    tokenizer: BertWordPieceTokenizer,
) -> None:
    pair = find_swap("1", "we saw the red cat", "we saw red the cat")
    assert pair is not None
    encoded, dropped = encode_pairs([pair], tokenizer, max_length=12)
    assert dropped == {} and len(encoded) == 1
    assert encoded[0].natural.slots == encoded[0].swapped.slots == ((3,), (4,))
    assert sorted(encoded[0].natural.ids) == sorted(encoded[0].swapped.ids)
    too_short, dropped = encode_pairs([pair], tokenizer, max_length=5)
    assert too_short == [] and dropped == {"too_long": 1}


def test_split_never_shares_a_swap_word_group_or_a_duplicate_source(
    tokenizer: BertWordPieceTokenizer,
) -> None:
    sentences = [("the cat sat", "cat the sat"), ("the cat ran", "cat the ran"),
                 ("the cat sat", "cat the sat"), ("a dog ran", "dog a ran"),
                 ("the fish ran", "fish the ran"), ("on the mat", "the on mat")]
    pairs = [find_swap(str(i), a, b) for i, (a, b) in enumerate(sentences)]
    encoded, _ = encode_pairs([p for p in pairs if p is not None], tokenizer, max_length=12)
    train, test = split_pairs(encoded, seed=42)
    assert len(train) + len(test) == 5
    assert not {x.pair.words for x in train} & {x.pair.words for x in test}
    assert not {x.pair.natural for x in train} & {x.pair.natural for x in test}


def test_paired_linear_readout_fits_signal_but_counts_identical_scores_as_ties() -> None:
    eyes = np.array([[1.0, 0.1], [2.0, -1.0], [1.3, 0.6]], dtype=np.float32)
    assert pair_probe(eyes, eyes).tolist() == [1.0, 1.0, 1.0]
    assert pair_probe(eyes, -eyes).tolist() == [0.0, 0.0, 0.0]
    assert pair_probe(eyes, np.zeros_like(eyes)).tolist() == [0.5, 0.5, 0.5]


def test_probe_exposes_mean_and_ordered_slot_differences_at_each_layer(
    tokenizer: BertWordPieceTokenizer,
) -> None:
    pair = find_swap("1", "we saw the red cat", "we saw red the cat")
    assert pair is not None
    pairs, _ = encode_pairs([pair], tokenizer, max_length=12)
    torch.manual_seed(17)
    model = SmallEncoder(ModelConfig(vocab_size=24, max_length=12, width=8, layers=2,
                                     heads=2, ffn_width=16, special_token_ids=(0, 1, 2, 3, 4)))
    features = swap_features(model, pairs, batch_size=1, device=torch.device("cpu"))
    assert set(features) == {"L1.mean", "L1.site", "L2.mean", "L2.site"}
    assert features["L1.mean"].shape == (1, 8)
    assert features["L1.site"].shape == (1, 16)
    assert np.isfinite(features["L2.site"]).all()


def test_cluster_interval_handles_pairs_with_constant_delta() -> None:
    x = np.array([0.25, 0.25, 0.25], dtype=np.float64)
    assert paired_interval(x, ["a", "a", "b"], repeats=100, confidence=0.95) == (0.25, 0.25)
    assert count_recovery(np.array([0.1, 0.1]), (0.04, 0.16), (0.04, 0.16))
    assert not count_recovery(np.array([0.1, -0.01]), (0.04, 0.16), (0.04, 0.16))
    assert not count_recovery(np.array([0.1, 0.1]), (-0.01, 0.16), (0.04, 0.16))
    assert not count_recovery(np.array([0.1, 0.1]), (0.04, 0.16), (-0.01, 0.16))
