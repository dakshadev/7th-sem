import math
from pathlib import Path

import pytest
import torch

from scripts.run_contrastive import run_experiment
from src.config import (
    ContrastiveConfig,
    ExperimentConfig,
    MaskConfig,
    ModelConfig,
    ObjectiveConfig,
    OptimizerConfig,
    RunConfig,
    load_config,
)
from src.contrastive import (
    ContrastiveTrainer,
    duplicate_negative_mask,
    l2_normalize,
    pool_view_embedding,
    sample_span_view_mask,
    symmetric_contrastive_loss,
)
from src.contrastive_data import (
    ContrastiveBatch,
    ContrastiveExample,
    StatefulLogicalBatchStream,
    examples_from_artifact,
    examples_from_texts,
    pack_logical_batches,
    remove_exact_duplicates,
    row_content_hash,
    stream_sha256,
)
from src.train import load_exported_student


def tiny_config(
    arm: str = "sc_drop",
    *,
    dropout: float = 0.2,
    max_updates: int = 8,
    learning_rate: float = 1e-2,
    token_budget: int = 10000,
    logical_batch_size: int = 4,
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            vocab_size=32,
            max_length=12,
            width=16,
            layers=2,
            heads=4,
            ffn_width=32,
            dropout=dropout,
            special_token_ids=(0, 1, 2, 3),
        ),
        objective=ObjectiveConfig(kind="contrastive", label="SC-TEST"),
        contrastive=ContrastiveConfig(
            arm=arm,  # type: ignore[arg-type]
            temperature=0.05,
            logical_batch_size=logical_batch_size,
            duplicate_negative_masking=True,
            mask_ratio=0.1 if arm == "sc_mask" else 0.0,
        ),
        mask=MaskConfig(mask_token_id=3),
        optimizer=OptimizerConfig(
            learning_rate=learning_rate, warmup_updates=0, max_updates=max_updates
        ),
        run=RunConfig(seed=17, token_budget=token_budget, checkpoint_every_updates=1, device="cpu"),
    )


def make_batch(
    count: int = 4,
    *,
    length: int = 12,
    content_tokens: int = 8,
    hashes: list[str] | None = None,
) -> ContrastiveBatch:
    rows = []
    for index in range(count):
        tokens = [1] + [5 + ((index * 7 + position) % 20) for position in range(content_tokens)]
        tokens.append(2)
        padding = length - len(tokens)
        ids = torch.tensor(tokens + [0] * padding, dtype=torch.long)
        attention = torch.tensor([True] * len(tokens) + [False] * padding)
        rows.append((ids, attention))
    ids_tensor = torch.stack([row[0] for row in rows])
    attention_tensor = torch.stack([row[1] for row in rows])
    if hashes is None:
        hashes = [row_content_hash(ids, attention) for ids, attention in rows]
    return ContrastiveBatch(
        input_ids=ids_tensor,
        attention_mask=attention_tensor,
        content_hashes=tuple(hashes),
    )


def synthetic_examples(count: int, length: int = 10) -> list[ContrastiveExample]:
    examples = []
    for index in range(count):
        tokens = [1] + [5 + ((index * 11 + position) % 25) for position in range(6)] + [2]
        ids = torch.tensor(tokens + [0] * (length - len(tokens)), dtype=torch.long)
        attention = torch.tensor([True] * len(tokens) + [False] * (length - len(tokens)))
        examples.append(
            ContrastiveExample(
                input_ids=ids,
                attention_mask=attention,
                content_hash=row_content_hash(ids, attention)
                + f"{index:04d}",  # keep synthetic examples distinct
            )
        )
    return examples


class FakeTokenizer:
    all_special_ids = [0, 1, 2, 3]
    vocab_size = 32
    mask_token_id = 3

    def __call__(
        self,
        text: str,
        *,
        max_length: int = 12,
        truncation: bool = True,
        padding: str = "max_length",
        return_attention_mask: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        words = [word for word in text.split() if word.isalpha()]
        ids = (
            [1]
            + [5 + (sum(ord(char) for char in word) % 20) for word in words[: max_length - 2]]
            + [2]
        )
        if truncation:
            ids = ids[:max_length]
        attention = [1] * len(ids) + [0] * (max_length - len(ids))
        ids = ids + [0] * (max_length - len(ids))
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([attention], dtype=torch.long),
        }


def test_configs_load_both_arms_with_shared_student_seed_and_budgets() -> None:
    drop = load_config("configs/sc_drop.json")
    mask = load_config("configs/sc_mask.json")
    assert drop.objective.kind == "contrastive" and mask.objective.kind == "contrastive"
    assert drop.contrastive.arm == "sc_drop" and drop.contrastive.mask_ratio == 0.0
    assert mask.contrastive.arm == "sc_mask" and mask.contrastive.mask_ratio == 0.1
    assert drop.contrastive.temperature == mask.contrastive.temperature == 0.05
    assert drop.contrastive.logical_batch_size == mask.contrastive.logical_batch_size == 32
    assert (drop.model.width, drop.model.layers, drop.model.heads) == (256, 4, 4)
    assert drop.model == mask.model and drop.run.seed == mask.run.seed == 17
    assert drop.run.token_budget == mask.run.token_budget == 5_000_000
    assert drop.optimizer.max_updates == mask.optimizer.max_updates == 10_000
    assert ExperimentConfig.from_dict(drop.to_dict()) == drop
    with pytest.raises(ValueError, match="mask_ratio"):
        ContrastiveConfig(arm="sc_drop", mask_ratio=0.1)
    with pytest.raises(ValueError, match="mask_ratio"):
        ContrastiveConfig(arm="sc_mask", mask_ratio=0.0)
    with pytest.raises(ValueError, match="dropout"):
        ExperimentConfig(
            model=ModelConfig(
                vocab_size=32,
                max_length=12,
                width=16,
                layers=2,
                heads=4,
                ffn_width=32,
                dropout=0.0,
                special_token_ids=(0, 1, 2, 3),
            ),
            objective=ObjectiveConfig(kind="contrastive"),
            mask=MaskConfig(mask_token_id=3),
        )


def test_symmetric_loss_matches_hand_computed_both_directions() -> None:
    view1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    view2 = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    result = symmetric_contrastive_loss(view1, view2, ["a", "b"], temperature=1.0)
    expected_row = (math.log(1 + math.exp(-2)) + math.log(2.0)) / 2
    expected_col = math.log(1 + math.exp(-1))
    expected = 0.5 * (expected_row + expected_col)
    torch.testing.assert_close(result.logits, torch.tensor([[1.0, -1.0], [0.0, 0.0]]))
    torch.testing.assert_close(result.row_loss, torch.tensor(expected_row))
    torch.testing.assert_close(result.column_loss, torch.tensor(expected_col))
    torch.testing.assert_close(result.loss, torch.tensor(expected))
    assert not torch.allclose(result.row_loss, result.column_loss)
    assert result.duplicate_pairs_masked == 0


def test_row_permutation_invariance_and_duplicate_hash_permutation() -> None:
    torch.manual_seed(3)
    view1 = torch.randn(4, 8)
    view2 = torch.randn(4, 8)
    hashes = ["a", "b", "c", "d"]
    base = symmetric_contrastive_loss(view1, view2, hashes, temperature=0.05).loss
    permutation = torch.tensor([2, 0, 3, 1])
    permuted = symmetric_contrastive_loss(
        view1[permutation],
        view2[permutation],
        [hashes[i] for i in permutation.tolist()],
        temperature=0.05,
    ).loss
    torch.testing.assert_close(base, permuted, rtol=1e-6, atol=1e-7)
    dup_hashes = ["a", "a", "b", "c"]
    dup_base = symmetric_contrastive_loss(view1, view2, dup_hashes, temperature=0.05).loss
    perm_dup = symmetric_contrastive_loss(
        view1[permutation],
        view2[permutation],
        [dup_hashes[i] for i in permutation.tolist()],
        temperature=0.05,
    ).loss
    torch.testing.assert_close(dup_base, perm_dup, rtol=1e-6, atol=1e-7)


def test_duplicate_negative_masking_excludes_duplicate_columns() -> None:
    view1 = torch.eye(3)
    view2 = torch.eye(3)
    hashes = ["a", "a", "b"]
    result = symmetric_contrastive_loss(view1, view2, hashes, temperature=1.0)
    expected = (2 * math.log(1 + math.exp(-1)) + math.log(1 + 2 * math.exp(-1))) / 3
    torch.testing.assert_close(result.loss, torch.tensor(expected))
    assert result.effective_negatives.tolist() == [1, 1, 2]
    assert result.duplicate_pairs_masked == 2
    mask = duplicate_negative_mask(hashes)
    assert not bool(mask[0, 1]) and bool(mask[0, 2]) and bool(mask[2, 0])
    unmaskedVIEWS = symmetric_contrastive_loss(
        view1, view2, hashes, temperature=1.0, duplicate_negative_masking=False
    )
    assert not torch.allclose(result.loss, unmaskedVIEWS.loss)
    assert unmaskedVIEWS.effective_negatives.tolist() == [2, 2, 2]


def test_loss_gradients_flow_to_both_views() -> None:
    view1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], requires_grad=True)
    view2 = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], requires_grad=True)
    loss = symmetric_contrastive_loss(view1, view2, ["a", "b", "c"], temperature=0.2).loss
    loss.backward()
    assert view1.grad is not None and view2.grad is not None
    assert float(view1.grad.abs().sum()) > 0 and float(view2.grad.abs().sum()) > 0


def test_joint_loss_uses_off_diagonal_negatives_not_diagonal_only() -> None:
    view1 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    view2 = view1.clone()
    hashes = ["a", "b", "c"]
    base = symmetric_contrastive_loss(view1, view2, hashes, temperature=1.0).loss
    changed_view2 = view2.clone()
    changed_view2[2] = torch.tensor([1.0, 1.0, 0.0])
    changed = symmetric_contrastive_loss(view1, changed_view2, hashes, temperature=1.0).loss
    assert not torch.allclose(base, changed)
    # A diagonal-only objective (only positive pairs) is zero here; the real loss is positive.
    assert float(base.item()) > 0.0
    diagonal_only = -torch.log(torch.ones(3)).mean()
    assert diagonal_only == 0.0 and not torch.allclose(base, diagonal_only)


def test_span_mask_eligibility_rounding_no_corruption_and_all_masked_guard() -> None:
    eligible = torch.zeros(20, dtype=torch.bool)
    eligible[[2, 3, 4, 5, 6, 7, 9, 10, 11, 12]] = True  # 10 eligible, gap at 8
    generator = torch.Generator().manual_seed(11)
    mask = sample_span_view_mask(
        eligible, ratio=0.1, mean_span_length=3, max_span_length=5, generator=generator
    )
    assert int(mask.sum()) == 1  # round(0.1 * 10)
    assert not bool((mask & ~eligible).any())
    assert mask.dtype == torch.bool and mask.shape == eligible.shape
    repeat_generator = torch.Generator().manual_seed(11)
    repeat = sample_span_view_mask(
        eligible, ratio=0.1, mean_span_length=3, max_span_length=5, generator=repeat_generator
    )
    assert torch.equal(mask, repeat)
    # Both views are independent: with many eligible positions and target 1 they can differ;
    # across two draws the masks are drawn from independent streams.
    many = torch.ones(40, dtype=torch.bool)
    first = sample_span_view_mask(many, ratio=0.1, generator=torch.Generator().manual_seed(1))
    second = sample_span_view_mask(many, ratio=0.1, generator=torch.Generator().manual_seed(2))
    assert int(first.sum()) == 4 and int(second.sum()) == 4
    assert not torch.equal(first, second)
    no_corruption = sample_span_view_mask(
        eligible[:4].clone(), ratio=0.1, generator=torch.Generator().manual_seed(5)
    )
    assert int(no_corruption.sum()) == 0
    with pytest.raises(ValueError, match="all-masked"):
        sample_span_view_mask(
            torch.tensor([True, True, True, True, True]),
            ratio=0.9,
            generator=torch.Generator().manual_seed(0),
        )
    with pytest.raises(ValueError, match="mask ratio"):
        sample_span_view_mask(torch.ones(3, dtype=torch.bool), ratio=1.2)


def test_pool_view_excludes_specials_pad_and_corrupted_and_guards_all_masked() -> None:
    hidden = torch.zeros(2, 6, 3)
    hidden[0, 0] = torch.tensor([1e6, 0.0, 0.0])  # CLS
    hidden[0, 4] = torch.tensor([0.0, 1e6, 0.0])  # corrupted content token
    hidden[0, 5] = torch.tensor([0.0, 0.0, 1e6])  # PAD
    hidden[0, 1] = torch.tensor([1.0, 2.0, 3.0])  # visible content
    hidden[0, 2] = torch.tensor([3.0, 2.0, 1.0])  # visible content
    hidden[0, 3] = torch.tensor([0.0, 0.0, 1.0])  # SEP special
    hidden[1] = torch.tensor(
        [
            [9.0, 9.0, 9.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [9.0, 9.0, 9.0],
            [9.0, 9.0, 9.0],
            [9.0, 9.0, 9.0],
        ]
    )
    clean_ids = torch.tensor([[1, 5, 6, 2, 7, 0], [1, 8, 9, 2, 0, 0]], dtype=torch.long)
    attention = torch.tensor(
        [[True, True, True, True, True, False], [True, True, True, True, False, False]]
    )
    corruption = torch.tensor(
        [[False, False, False, False, True, False], [False, False, False, False, False, False]]
    )
    pool_mask = attention & ~corruption
    # Exclude specials explicitly from expected visible sets.
    expected_row0 = torch.tensor([2.0, 2.0, 2.0])  # mean(1,2,3 and 3,2,1)
    expected_row0 = expected_row0 / expected_row0.norm()
    expected_row1 = torch.tensor([0.0, 1.0, 1.0]) / 2.0
    expected_row1 = expected_row1 / expected_row1.norm()
    result = pool_view_embedding(
        hidden, pool_mask, clean_ids, attention_mask=attention, special_token_ids=(0, 1, 2, 3)
    )
    torch.testing.assert_close(result[0], expected_row0)
    torch.testing.assert_close(result[1], expected_row1)
    torch.testing.assert_close(result.norm(dim=-1), torch.ones(2))
    with pytest.raises(ValueError, match="no visible content"):
        pool_view_embedding(
            hidden,
            torch.tensor(
                [[False, False, False, False, False, False], [True, True, True, True, False, False]]
            ),
            clean_ids,
            attention_mask=attention,
            special_token_ids=(0, 1, 2, 3),
        )
    with pytest.raises(ValueError, match="zero-norm"):
        l2_normalize(torch.tensor([[0.0, 0.0]]))


def test_independent_dropout_views_nonzero_reproducible_and_rng_isolated() -> None:
    trainer = ContrastiveTrainer(tiny_config("sc_drop", dropout=0.2))
    batch = make_batch(count=3, content_tokens=8)
    empty = torch.zeros_like(batch.input_ids, dtype=torch.bool)
    torch.manual_seed(999)
    expected_global = torch.rand(3)
    torch.manual_seed(999)
    first = trainer.encode_views(
        batch.input_ids, batch.attention_mask, (empty, empty), step_index=0
    )
    got_global = torch.rand(3)
    torch.testing.assert_close(got_global, expected_global)
    second = trainer.encode_views(
        batch.input_ids, batch.attention_mask, (empty, empty), step_index=0
    )
    assert not torch.allclose(first[0], first[1], atol=1e-6)
    torch.testing.assert_close(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])
    assert torch.isfinite(first[0]).all() and torch.isfinite(first[1]).all()
    torch.testing.assert_close(first[0].norm(dim=-1), torch.ones(3))
    torch.testing.assert_close(first[1].norm(dim=-1), torch.ones(3))
    other_step = trainer.encode_views(
        batch.input_ids, batch.attention_mask, (empty, empty), step_index=1
    )
    assert not torch.allclose(first[0], other_step[0], atol=1e-6)


def test_sc_mask_independent_views_masks_reproducible_and_skip_no_corruption_rows() -> None:
    trainer = ContrastiveTrainer(tiny_config("sc_mask", dropout=0.2))
    batch = make_batch(count=4, content_tokens=8)
    masks_a = trainer._corruption_masks(batch.input_ids, batch.attention_mask, 0)
    masks_b = trainer._corruption_masks(batch.input_ids, batch.attention_mask, 0)
    assert torch.equal(masks_a[0], masks_b[0]) and torch.equal(masks_a[1], masks_b[1])
    assert not torch.equal(masks_a[0], masks_a[1])
    specials = torch.tensor([0, 1, 2, 3])
    for mask in masks_a:
        assert not bool((mask & ~batch.attention_mask).any())
        assert not bool((mask & torch.isin(batch.input_ids, specials)).any())
        assert mask.sum(dim=1).tolist() == [round(0.1 * 8)] * 4
    result = trainer.step(batch)
    assert result.updated and result.loss is not None and math.isfinite(result.loss)
    assert result.active_examples == 4 and result.skipped_no_corruption_rows == 0
    assert result.masked_positions_view1 > 0 and result.masked_positions_view2 > 0
    assert result.pooled_positions_view1 > 0 and result.pooled_positions_view2 > 0

    ids_rows = []
    attention_rows = []
    for content in (8, 8, 8, 4):
        tokens = [1] + [5 + ((content + pos) % 20) for pos in range(content)] + [2]
        padding = 12 - len(tokens)
        ids_rows.append(tokens + [0] * padding)
        attention_rows.append([True] * len(tokens) + [False] * padding)
    mixed = ContrastiveBatch(
        input_ids=torch.tensor(ids_rows),
        attention_mask=torch.tensor(attention_rows),
        content_hashes=tuple(f"h{i}" for i in range(4)),
    )
    mixed_result = trainer.step(mixed)
    assert mixed_result.updated and mixed_result.active_examples == 3
    assert mixed_result.skipped_no_corruption_rows == 1
    all_short_rows = []
    for i in range(2):
        tokens = [1, 5 + i, 6 + i, 7 + i, 8 + i, 2]
        padding = 12 - len(tokens)
        all_short_rows.append((tokens + [0] * padding, [True] * len(tokens) + [False] * padding))
    all_short = ContrastiveBatch(
        input_ids=torch.tensor([row[0] for row in all_short_rows]),
        attention_mask=torch.tensor([row[1] for row in all_short_rows]),
        content_hashes=("a", "b"),
    )
    before_updates = trainer.counters.updates
    skipped = trainer.step(all_short)
    assert skipped.loss is None and not skipped.updated
    assert skipped.skipped_no_corruption_rows == 2 and skipped.active_examples == 0
    assert trainer.counters.updates == before_updates
    assert trainer.counters.skipped_batches == 1


def test_trainer_both_views_receive_gradients_and_loss_is_one_joint_scalar() -> None:
    trainer = ContrastiveTrainer(tiny_config("sc_drop", dropout=0.2))
    batch = make_batch(count=4, content_tokens=8)
    before = next(trainer.student.parameters()).detach().clone()
    result = trainer.step(batch)
    assert result.updated and result.loss is not None and math.isfinite(result.loss)
    assert result.active_examples == 4 and result.effective_negatives_min == 3
    assert result.effective_negatives_mean == 3.0 and result.effective_negatives_max == 3
    assert result.pooled_positions_view1 == 4 * 8
    assert result.pooled_positions_view2 == 4 * 8
    assert trainer.counters.updates == 1
    after = next(trainer.student.parameters()).detach()
    assert not torch.equal(before, after)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in trainer.student.parameters()
    )
    # Verify both views actually carry gradient before the optimizer step.
    trainer2 = ContrastiveTrainer(tiny_config("sc_drop", dropout=0.2))
    empty = torch.zeros_like(batch.input_ids, dtype=torch.bool)
    view1, view2, _, _ = trainer2.encode_views(
        batch.input_ids, batch.attention_mask, (empty, empty), step_index=0
    )
    view1.retain_grad()
    view2.retain_grad()
    loss = symmetric_contrastive_loss(view1, view2, batch.content_hashes, temperature=0.05).loss
    loss.backward()
    assert view1.grad is not None and view2.grad is not None
    assert float(view1.grad.abs().sum()) > 0 and float(view2.grad.abs().sum()) > 0


def test_checkpoint_resume_reproduces_next_step_and_export_is_teacher_free(tmp_path: Path) -> None:
    config = tiny_config("sc_mask", dropout=0.2, max_updates=4)
    batch = make_batch(count=4, content_tokens=8)
    full = ContrastiveTrainer(config)
    full.step(batch)
    expected = full.checkpoint_state()
    full.step(batch)

    interrupted = ContrastiveTrainer(config)
    interrupted.step(batch)
    checkpoint = tmp_path / "checkpoint.pt"
    interrupted.save_checkpoint(checkpoint, {"epoch": 2, "position": 1})
    resumed = ContrastiveTrainer(config)
    assert resumed.load_checkpoint(checkpoint) == {"epoch": 2, "position": 1}
    resumed.step(batch)
    for name in expected["student"]:
        assert name in full.checkpoint_state()["student"]
        torch.testing.assert_close(
            resumed.student.state_dict()[name], full.student.state_dict()[name]
        )
    assert resumed.counters.updates == full.counters.updates == 2
    assert resumed.attempts == full.attempts

    export = tmp_path / "student.pt"
    resumed.export_student(export)
    payload = torch.load(export, map_location="cpu", weights_only=True)
    assert set(payload) == {"schema_version", "model_config", "student"}
    assert payload["schema_version"] == 1
    standalone = load_exported_student(export)
    assert not standalone.training
    ids, attention = batch.input_ids, batch.attention_mask
    resumed.student.eval()
    torch.testing.assert_close(
        standalone(ids, attention).last_hidden_state,
        resumed.student(ids, attention).last_hidden_state,
    )


def test_overfit_tiny_fixed_batch_decreases_loss() -> None:
    trainer = ContrastiveTrainer(
        tiny_config("sc_drop", dropout=0.2, max_updates=60, learning_rate=5e-2)
    )
    batch = make_batch(count=4, content_tokens=8)
    losses = []
    for _ in range(40):
        result = trainer.step(batch)
        assert result.loss is not None and math.isfinite(result.loss)
        losses.append(result.loss)
    first = sum(losses[:5]) / 5
    last = sum(losses[-5:]) / 5
    assert last < first * 0.9, (first, last)


def test_text_stream_dedup_skips_no_content_and_records_common_hash() -> None:
    texts = [
        "alpha beta gamma",
        "alpha beta gamma",
        "",
        "   ",
        "delta epsilon zeta eta theta iota",
        "delta epsilon zeta eta theta iota",
        "!!!",
    ]
    tokenizer = FakeTokenizer()
    examples, stats = examples_from_texts(
        texts, tokenizer, max_length=12, special_token_ids=(0, 1, 2, 3)
    )
    assert stats["skipped_empty_texts"] == 2
    assert stats["skipped_no_content_rows"] == 1
    assert len(examples) == 4
    ordered_hash = stream_sha256(examples)
    unique, dedupe = remove_exact_duplicates(examples)
    assert dedupe == {"input_rows": 4, "unique_rows": 2, "duplicates_removed": 2}
    assert stream_sha256(unique) != ordered_hash
    assert all(item.attention_mask.dtype == torch.bool for item in unique)
    assert all(item.input_ids.dtype == torch.long for item in unique)
    again, _ = examples_from_texts(texts, tokenizer, max_length=12, special_token_ids=(0, 1, 2, 3))
    assert stream_sha256(again) == ordered_hash


def test_artifact_stream_extracts_clean_rows_records_hash_and_dedups(tmp_path: Path) -> None:
    ids1 = torch.tensor([[1, 5, 6, 7, 2, 0], [1, 5, 6, 7, 2, 0], [1, 2, 0, 0, 0, 0]])
    attention1 = torch.tensor(
        [
            [True, True, True, True, True, False],
            [True, True, True, True, True, False],
            [True, True, False, False, False, False],
        ]
    )
    ids2 = torch.tensor([[1, 8, 9, 10, 2]])
    attention2 = torch.tensor([[True, True, True, True, True]])
    artifact = tmp_path / "batches.pt"
    torch.save(
        [
            {
                "input_ids": ids1,
                "masked_input_ids": ids1.clone(),
                "attention_mask": attention1,
                "prediction_mask": torch.zeros_like(attention1),
            },
            {
                "input_ids": ids2,
                "masked_input_ids": ids2.clone(),
                "attention_mask": attention2,
                "prediction_mask": torch.zeros_like(attention2),
            },
        ],
        artifact,
    )
    examples, stats = examples_from_artifact(artifact, special_token_ids=(0, 1, 2, 3))
    assert stats["skipped_no_content_rows"] == 1
    assert stats["rows_with_content"] == 3
    assert len(stats["artifact_sha256"]) == 64 and stats["kind"] == "artifact"
    unique, dedupe = remove_exact_duplicates(examples)
    assert dedupe["duplicates_removed"] == 1 and len(unique) == 2
    batches, audit = pack_logical_batches(unique, batch_size=2)
    assert len(batches) == 1 and batches[0].input_ids.shape == (2, 6)
    # The shorter second example was padded with pad_token_id and pad attention false.
    assert not bool(batches[0].attention_mask[1, -1]) and int(batches[0].input_ids[1, -1]) == 0
    assert audit["effective_negatives_per_anchor"]["min"] == 1


def test_logical_batch_tail_merge_repack_and_audit() -> None:
    expected_sizes = {
        2: [2],
        32: [32],
        33: [16, 17],
        34: [17, 17],
        35: [17, 18],
        64: [32, 32],
        65: [32, 16, 17],
    }
    for count, sizes in expected_sizes.items():
        examples = synthetic_examples(count)
        batches, audit = pack_logical_batches(examples, batch_size=32)
        assert audit["batch_sizes"] == sizes
        assert sum(batch.input_ids.shape[0] for batch in batches) == count
        assert all(
            batch.input_ids.shape[0] == size for batch, size in zip(batches, sizes, strict=True)
        )
        assert audit["tail_repacked"] == (count > 32 and count % 32 != 0)
        assert audit["effective_negatives_per_anchor"]["min"] == min(sizes) - 1
        assert audit["effective_negatives_per_anchor"]["max"] == max(sizes) - 1
        assert audit["unique_content_hashes"] == count
        assert all(
            len(batch.content_hashes) == size for batch, size in zip(batches, sizes, strict=True)
        )
    with pytest.raises(ValueError, match="at least two"):
        pack_logical_batches(synthetic_examples(1), batch_size=32)


def test_stateful_stream_wraps_epochs_and_restores_position() -> None:
    batches, _ = pack_logical_batches(synthetic_examples(4), batch_size=2)
    stream = StatefulLogicalBatchStream(batches)
    iterator = iter(stream)
    first = next(iterator)
    assert first is batches[0] and stream.state_dict() == {"epoch": 0, "position": 0}
    stream.commit()
    assert stream.state_dict() == {"epoch": 0, "position": 1}
    second = next(iterator)
    assert second is batches[1]
    restored = StatefulLogicalBatchStream(batches)
    restored.load_state_dict({"epoch": 3, "position": 1})
    assert restored.state_dict() == {"epoch": 3, "position": 1}
    restored_iterator = iter(restored)
    next(restored_iterator)
    restored.commit()
    assert restored.state_dict() == {"epoch": 4, "position": 0}
    with pytest.raises(ValueError, match="commit"):
        StatefulLogicalBatchStream(batches).commit()
    # Deterministically reach epoch wrap: commit each yielded batch in turn.
    stream = StatefulLogicalBatchStream(batches)
    it = iter(stream)
    next(it)
    stream.commit()
    next(it)
    stream.commit()
    assert stream.state_dict() == {"epoch": 1, "position": 0}


def test_runner_end_to_end_small_fixture_metadata_export_and_reload(tmp_path: Path) -> None:
    config = tiny_config("sc_mask", dropout=0.2, max_updates=2, token_budget=10000)
    examples = synthetic_examples(6)
    unique, dedupe = remove_exact_duplicates(examples)
    ordered_hash = stream_sha256(examples)
    batches, audit = pack_logical_batches(unique, batch_size=4)
    manifest = {
        "kind": "unit-fixture",
        "ordered_stream_sha256": ordered_hash,
        "deduplicated_stream_sha256": stream_sha256(unique),
        "common_stream_sha256": ordered_hash,
        **dedupe,
        "batching": audit,
    }
    output = tmp_path / "run"
    summary = run_experiment(config, batches, manifest, output)
    assert summary["stop_reason"] == "complete"
    assert summary["updates"] == 2 and summary["rows"] == 2
    assert summary["first_loss"] is not None and math.isfinite(summary["first_loss"])
    assert summary["last_loss"] is not None and math.isfinite(summary["last_loss"])
    assert summary["data_manifest"]["common_stream_sha256"] == ordered_hash
    assert (output / "metrics.jsonl").read_text(encoding="utf-8").count("\n") == 2
    assert (output / "checkpoint.pt").exists()
    metadata = __import__("json").loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["lifecycle"]["status"] == "completed"
    assert metadata["data_manifest"] == manifest
    standalone = load_exported_student(output / "student.pt")
    assert not standalone.training
    payload = torch.load(output / "student.pt", map_location="cpu", weights_only=True)
    assert set(payload) == {"schema_version", "model_config", "student"}
