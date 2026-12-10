"""Leakage and training checks for the controlled role capacity pilot."""

import copy
import importlib
from dataclasses import replace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from src.config import ModelConfig


def test_held_out_task_is_disjoint_balanced_and_unigram_invariant() -> None:
    assert importlib.util.find_spec("scripts.run_sentence_roles") is not None, "missing runner"
    roles = importlib.import_module("scripts.run_sentence_roles")
    train, test = roles.make_splits()
    assert roles.make_splits() == (train, test)
    assert len(train) == 3456
    assert len(test) == 480
    assert len({row.template for row in test}) == 4
    assert {row.template for row in train}.isdisjoint(row.template for row in test)
    assert {row.candidates for row in train}.isdisjoint(row.candidates for row in test)
    assert {name for row in train for name in row.candidates} == {
        name for row in test for name in row.candidates
    }
    for split in (train, test):
        controls = roles.audit_split(split)
        assert controls == {"oracle": 1.0, "unigram": 0.5, "first_name": 0.5}
    with pytest.raises(ValueError, match="swap"):
        roles.audit_split([replace(test[0], text="jane called mike.")] + test[1:])


def test_cpu_step_updates_encoder_only_in_end_to_end_arm() -> None:
    roles = importlib.import_module("scripts.run_sentence_roles")
    assert hasattr(roles, "fit"), "missing supervised optimizer"
    torch.set_num_threads(2)
    rows = roles.make_splits()[0][:8]
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab = special + sorted({word for row in rows for word in roles.words(row.text)} | {".", ","})
    backend = Tokenizer(WordPiece({word: i for i, word in enumerate(vocab)}))
    backend.pre_tokenizer = BertPreTokenizer()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=special[0],
        unk_token=special[1],
        cls_token=special[2],
        sep_token=special[3],
        mask_token=special[4],
    )
    config = ModelConfig(
        vocab_size=len(vocab),
        width=16,
        layers=1,
        ffn_width=32,
        max_length=32,
        special_token_ids=tuple(range(5)),
    )
    batch = roles.encode(rows, tokenizer, config)
    assert torch.equal(
        batch.input_ids.gather(1, batch.positions),
        torch.tensor([[vocab.index(name) for name in row.candidates] for row in rows]),
    )
    torch.manual_seed(17)
    init = roles.RoleModel(config)
    trained = copy.deepcopy(init)
    frozen = copy.deepcopy(init)
    cpu = torch.device("cpu")
    for model, freeze in ((trained, False), (frozen, True)):
        metrics = roles.fit(model, batch, cpu, seed=17, epochs=1, batch_size=8, freeze=freeze)
        assert metrics["updates"] == 1
        assert metrics["nonpadding_tokens"] == batch.attention_mask.sum().item()
        assert not torch.equal(model.head.weight, init.head.weight)
    key = "layers.0.linear1.weight"
    first = init.encoder.state_dict()[key]
    assert not torch.equal(trained.encoder.state_dict()[key], first)
    assert torch.equal(frozen.encoder.state_dict()[key], first)


def test_pair_accuracy_does_not_credit_a_constant_prediction() -> None:
    roles = importlib.import_module("scripts.run_sentence_roles")
    assert hasattr(roles, "score"), "missing endpoint scorer"
    test = roles.make_splits()[1]
    fixed = roles.score(test, [0] * len(test))
    assert fixed["accuracy"] == 0.5
    assert fixed["both_swap_members_correct"] == 0.0
    perfect = roles.score(test, [row.label for row in test])
    assert perfect["accuracy"] == perfect["both_swap_members_correct"] == 1.0
