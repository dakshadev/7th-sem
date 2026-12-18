"""Tests for the causal mean-vector auxiliary objective and its checkpoint state."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest
import torch

from src.config import (
    ExperimentConfig,
    MaskConfig,
    MeanAuxConfig,
    ModelConfig,
    ObjectiveConfig,
    OptimizerConfig,
    RunConfig,
    TeacherConfig,
)
from src.train import Trainer, _mean_aux_projection_matrix


def tiny_config(
    *, enabled: bool, target: Literal["token_projection", "shuffled"] = "token_projection"
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            vocab_size=32,
            max_length=8,
            width=16,
            layers=2,
            heads=4,
            ffn_width=32,
            dropout=0.0,
            special_token_ids=(0, 1, 2, 3),
        ),
        objective=ObjectiveConfig(kind="latent", target="final", predictor="attention",
                                  loss="mse", label="AUX", predictor_dropout=0.0),
        mask=MaskConfig(policy="span", ratio=0.15, span_length=3, max_span_length=5),
        teacher=TeacherConfig(mode="ema", ema_decay=0.5, target_norm="none"),
        optimizer=OptimizerConfig(learning_rate=1e-2, warmup_updates=0, max_updates=8),
        mean_aux=MeanAuxConfig(enabled=enabled, target=target, weight=1.0, projection_seed=11),
        run=RunConfig(seed=7, token_budget=1000, checkpoint_every_updates=1,
                      init_streams="isolated"),
    )


def batch() -> dict[str, torch.Tensor]:
    ids = torch.tensor([[1, 8, 9, 10, 2, 0], [1, 11, 12, 13, 2, 0]])
    selected = torch.tensor(
        [[False, True, False, True, False, False], [False, True, False, True, False, False]]
    )
    masked = ids.clone()
    masked[selected] = 3
    return {
        "input_ids": ids,
        "masked_input_ids": masked,
        "attention_mask": ids.ne(0),
        "prediction_mask": selected,
    }


def test_mean_aux_validation_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        MeanAuxConfig(weight=0.0)
    with pytest.raises(ValueError):
        MeanAuxConfig(target="other")  # type: ignore[arg-type]
    config = tiny_config(enabled=True)
    with pytest.raises(ValueError, match="kind='latent'"):
        ExperimentConfig(
            model=config.model, objective=ObjectiveConfig(kind="mlm", label="C"),
            mask=config.mask, teacher=config.teacher, optimizer=config.optimizer,
            mean_aux=config.mean_aux, run=config.run,
        )


def test_projection_matrix_is_deterministic() -> None:
    first = _mean_aux_projection_matrix(32, 16, 11)
    second = _mean_aux_projection_matrix(32, 16, 11)
    other = _mean_aux_projection_matrix(32, 16, 12)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    assert first.shape == (32, 16)


def test_aux_step_is_finite_and_logs_unweighted_term() -> None:
    trainer = Trainer(tiny_config(enabled=True))
    assert trainer.mean_aux_head is not None
    before = next(trainer.student.parameters()).detach().clone()
    head_before = next(trainer.mean_aux_head.parameters()).detach().clone()
    result = trainer.step(batch())
    assert result.updated and result.loss is not None
    assert torch.isfinite(torch.tensor(result.loss))
    assert result.mean_aux_loss is not None and 0.0 <= result.mean_aux_loss <= 2.0
    assert not torch.equal(before, next(trainer.student.parameters()))
    assert not torch.equal(head_before, next(trainer.mean_aux_head.parameters()))


def test_disabled_aux_has_no_head_or_log_term() -> None:
    trainer = Trainer(tiny_config(enabled=False))
    assert trainer.mean_aux_head is None
    result = trainer.step(batch())
    assert result.updated and result.mean_aux_loss is None


def test_shuffled_control_uses_same_initialisation_but_different_loss() -> None:
    content = Trainer(tiny_config(enabled=True, target="token_projection"))
    shuffled = Trainer(tiny_config(enabled=True, target="shuffled"))
    assert content.mean_aux_head is not None and shuffled.mean_aux_head is not None
    content_student = content.student.state_dict()
    shuffled_student = shuffled.student.state_dict()
    assert content_student.keys() == shuffled_student.keys()
    for key in content_student:
        assert torch.equal(content_student[key], shuffled_student[key]), key
    for (name, left), (_, right) in zip(content.mean_aux_head.state_dict().items(),
                                        shuffled.mean_aux_head.state_dict().items(), strict=True):
        assert torch.equal(left, right), name
    content_projection = content._mean_aux_projection
    shuffled_projection = shuffled._mean_aux_projection
    assert content_projection is not None and shuffled_projection is not None
    assert torch.equal(content_projection, shuffled_projection)
    c = content.step(batch())
    s = shuffled.step(batch())
    assert c.mean_aux_loss is not None and s.mean_aux_loss is not None
    assert c.mean_aux_loss != s.mean_aux_loss


def test_checkpoint_roundtrip_restores_aux_head_and_resume_state(tmp_path: Path) -> None:
    config = tiny_config(enabled=True)
    trainer = Trainer(config)
    trainer.step(batch())
    path = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(path)
    resumed = Trainer(config)
    assert resumed.mean_aux_head is not None
    state = resumed.load_checkpoint(path)
    assert state is None
    restored_head = resumed.mean_aux_head
    assert restored_head is not None
    trained_head = trainer.mean_aux_head
    assert trained_head is not None
    assert restored_head.state_dict().keys() == trained_head.state_dict().keys()
    for key, value in trained_head.state_dict().items():
        assert torch.equal(value, restored_head.state_dict()[key])
    assert resumed.counters.updates == trainer.counters.updates
