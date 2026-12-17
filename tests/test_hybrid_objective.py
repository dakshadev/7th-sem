"""Track B tests: hybrid masked-word + latent objective and span comparators."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch

from src.config import (
    ExperimentConfig,
    MaskConfig,
    ModelConfig,
    ObjectiveConfig,
    OptimizerConfig,
    RunConfig,
    TeacherConfig,
    load_config,
)
from src.model import SmallEncoder
from src.objectives import (
    AttentionPredictor,
    MLMHead,
    selected_mlm_loss,
    selected_mlm_loss_from_states,
)
from src.train import Trainer, load_exported_student, set_seed


def tiny_config(
    kind: str = "hybrid",
    *,
    label: str = "HYBRID-SPAN",
    latent_weight: float = 1.0,
    mlm_weight: float = 1.0,
    dropout: float = 0.0,
    teacher_mode: str = "ema",
    init_streams: str = "isolated",
) -> ExperimentConfig:
    objective_kwargs: dict[str, object] = {
        "kind": kind,
        "label": label,
        "predictor_dropout": dropout,
    }
    if kind == "hybrid":
        objective_kwargs["latent_weight"] = latent_weight
        objective_kwargs["mlm_weight"] = mlm_weight
    return ExperimentConfig(
        model=ModelConfig(
            vocab_size=32,
            max_length=8,
            width=16,
            layers=2,
            heads=4,
            ffn_width=32,
            dropout=dropout,
            special_token_ids=(0, 1, 2, 3),
        ),
        objective=ObjectiveConfig(**objective_kwargs),  # type: ignore[arg-type]
        mask=MaskConfig(policy="span", ratio=0.15, span_length=3, max_span_length=5),
        teacher=TeacherConfig(ema_decay=0.5, mode=teacher_mode, target_norm="none"),
        optimizer=OptimizerConfig(learning_rate=1e-2, warmup_updates=0, max_updates=8),
        run=RunConfig(
            seed=7,
            token_budget=1000,
            checkpoint_every_updates=1,
            init_streams=init_streams,
        ),
    )


def batch(no_targets: bool = False) -> dict[str, torch.Tensor]:
    ids = torch.tensor([[1, 8, 9, 10, 2, 0], [1, 11, 12, 13, 2, 0]])
    selected = torch.tensor(
        [[False, True, False, True, False, False], [False, True, False, True, False, False]]
    )
    if no_targets:
        selected.zero_()
    masked = ids.clone()
    masked[selected] = 3
    return {
        "input_ids": ids,
        "masked_input_ids": masked,
        "attention_mask": ids.ne(0),
        "prediction_mask": selected,
    }


def _assert_state_equal(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
    assert left.keys() == right.keys()
    for name in left:
        torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)


def test_hybrid_uses_one_masked_student_forward_clean_teacher_and_shared_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.train as train_module

    trainer = Trainer(tiny_config())
    assert trainer.mlm_head is not None and trainer.predictor is not None
    assert trainer.teacher is not None
    calls: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {"student": [], "teacher": []}

    def record(name: str, _module: object, args: tuple[torch.Tensor, ...]) -> None:
        calls[name].append((args[0].detach().clone(), args[1].detach().clone()))

    trainer.student.register_forward_pre_hook(lambda module, args: record("student", module, args))
    trainer.teacher.register_forward_pre_hook(lambda module, args: record("teacher", module, args))
    captured: list[tuple[str, torch.Tensor | None, torch.Tensor]] = []
    original_mlm = train_module.selected_mlm_loss_from_states
    original_latent = train_module.latent_loss

    def mlm_spy(head, hidden, input_ids, prediction_mask):
        captured.append(("mlm", input_ids.detach().clone(), prediction_mask.detach().clone()))
        return original_mlm(head, hidden, input_ids, prediction_mask)

    def latent_spy(predictions, targets, prediction_mask, kind, beta=1.0):
        captured.append(("latent", None, prediction_mask.detach().clone()))
        return original_latent(predictions, targets, prediction_mask, kind, beta)

    monkeypatch.setattr(train_module, "selected_mlm_loss_from_states", mlm_spy)
    monkeypatch.setattr(train_module, "latent_loss", latent_spy)

    data = batch()
    result = trainer.step(data)
    assert result.updated and result.loss is not None
    assert result.latent_loss is not None and result.mlm_loss is not None
    assert result.loss == pytest.approx(result.latent_loss + result.mlm_loss, rel=1e-5, abs=1e-6)

    assert len(calls["student"]) == 1 and len(calls["teacher"]) == 1
    torch.testing.assert_close(calls["student"][0][0], data["masked_input_ids"])
    torch.testing.assert_close(calls["student"][0][1], data["attention_mask"])
    torch.testing.assert_close(calls["teacher"][0][0], data["input_ids"])
    torch.testing.assert_close(calls["teacher"][0][1], data["attention_mask"])
    assert [name for name, _, _ in captured] == ["mlm", "latent"]
    torch.testing.assert_close(captured[0][2], captured[1][2])
    assert captured[0][1] is not None
    torch.testing.assert_close(captured[0][1], data["input_ids"])


def test_selected_only_ce_matches_selected_mlm_loss_reference() -> None:
    generator = torch.Generator().manual_seed(0)
    head = MLMHead(8, 16)
    hidden = torch.randn(2, 5, 8, generator=generator)
    ids = torch.randint(0, 16, (2, 5), generator=generator)
    mask = torch.tensor(
        [[False, True, False, True, False], [True, False, True, False, False]]
    )
    selected = selected_mlm_loss_from_states(head, hidden, ids, mask)
    reference = selected_mlm_loss(head(hidden), ids, mask)
    assert selected.targets == reference.targets == 4
    assert selected.loss is not None and reference.loss is not None
    torch.testing.assert_close(selected.loss, reference.loss, rtol=1e-5, atol=1e-6)
    assert selected_mlm_loss_from_states(head, hidden, ids, torch.zeros_like(mask)).loss is None


def test_hybrid_loss_matches_weighted_paired_arms_and_both_branches_grad_student() -> None:
    latent_cfg = tiny_config(kind="latent", label="EMA-SPAN")
    mlm_cfg = tiny_config(kind="mlm", label="MLM-SPAN")
    hybrid_cfg = tiny_config(
        kind="hybrid", label="HYBRID-SPAN", latent_weight=0.7, mlm_weight=1.3
    )
    latent, mlm, hybrid = Trainer(latent_cfg), Trainer(mlm_cfg), Trainer(hybrid_cfg)

    _assert_state_equal(latent.student.state_dict(), mlm.student.state_dict())
    _assert_state_equal(latent.student.state_dict(), hybrid.student.state_dict())
    assert latent.predictor is not None and hybrid.predictor is not None
    _assert_state_equal(latent.predictor.state_dict(), hybrid.predictor.state_dict())
    assert mlm.mlm_head is not None and hybrid.mlm_head is not None
    _assert_state_equal(mlm.mlm_head.state_dict(), hybrid.mlm_head.state_dict())

    data = batch()

    def loss_and_grads(trainer: Trainer) -> tuple[float, dict[str, torch.Tensor]]:
        local = trainer._move_and_validate(data)
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            outcome = trainer._loss(local)
        assert outcome.loss is not None
        assert torch.isfinite(outcome.loss)
        outcome.loss.backward()
        grads: dict[str, torch.Tensor] = {}
        for name, parameter in trainer.student.named_parameters():
            assert parameter.grad is not None
            grads[name] = parameter.grad.detach().clone()
        return float(outcome.loss.detach().item()), grads

    latent_loss, latent_grads = loss_and_grads(latent)
    mlm_loss, mlm_grads = loss_and_grads(mlm)
    hybrid_loss, hybrid_grads = loss_and_grads(hybrid)

    assert hybrid_loss == pytest.approx(0.7 * latent_loss + 1.3 * mlm_loss, rel=1e-4, abs=1e-5)
    assert any(row.abs().max() > 0 for row in latent_grads.values())
    assert any(row.abs().max() > 0 for row in mlm_grads.values())
    for name in latent_grads:
        expected = 0.7 * latent_grads[name] + 1.3 * mlm_grads[name]
        torch.testing.assert_close(hybrid_grads[name], expected, rtol=1e-4, atol=1e-5)


def test_hybrid_step_single_backward_optimizer_and_ema_and_teacher_has_no_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = Trainer(tiny_config())
    assert trainer.teacher is not None
    assert all(not item.requires_grad for item in trainer.teacher.parameters())
    counts = {"backward": 0, "optimizer": 0, "ema": 0}
    original_backward = torch.Tensor.backward

    def counting_backward(self, *args, **kwargs):
        counts["backward"] += 1
        return original_backward(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", counting_backward)

    def counting_optimizer(*_args: object, **_kwargs: object) -> None:
        counts["optimizer"] += 1

    trainer.optimizer.register_step_pre_hook(counting_optimizer)
    original_ema = trainer._ema_update

    def counting_ema() -> None:
        counts["ema"] += 1
        original_ema()

    monkeypatch.setattr(trainer, "_ema_update", counting_ema)
    student_before = copy.deepcopy(trainer.student.state_dict())
    teacher_before = [item.detach().clone() for item in trainer.teacher.parameters()]
    result = trainer.step(batch())
    assert result.updated
    assert counts == {"backward": 1, "optimizer": 1, "ema": 1}
    assert all(item.grad is None for item in trainer.teacher.parameters())
    for old, new, student in zip(
        teacher_before, trainer.teacher.parameters(), trainer.student.parameters(), strict=True
    ):
        torch.testing.assert_close(new.detach(), old * 0.5 + student.detach() * 0.5)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            student_before.values(), trainer.student.state_dict().values(), strict=True
        )
    )


def test_hybrid_zero_target_batch_skips_without_forward_or_nan() -> None:
    trainer = Trainer(tiny_config())
    trainer.student.forward = lambda *_args, **_kwargs: pytest.fail(  # type: ignore[method-assign]
        "zero-target hybrid batch must not forward"
    )
    result = trainer.step(batch(no_targets=True))
    assert not result.updated and result.loss is None and result.targets == 0
    assert result.latent_loss is None and result.mlm_loss is None
    assert trainer.counters.updates == 0 and trainer.counters.skipped_batches == 1
    assert trainer.counters.nonpadding_tokens == 10


def test_hybrid_checkpoint_roundtrip_restores_student_heads_teacher_and_resume(
    tmp_path: Path,
) -> None:
    cfg = tiny_config()
    trainer = Trainer(cfg)
    trainer.step(batch())
    trainer.step(batch())
    state = trainer.checkpoint_state()
    assert state["mlm_head"] is not None
    assert state["predictor"] is not None
    assert state["teacher"] is not None
    path = tmp_path / "hybrid.pt"
    trainer.save_checkpoint(path, {"position": 2})
    resumed = Trainer(cfg)
    assert resumed.load_checkpoint(path) == {"position": 2}
    for name in ("mlm_head", "predictor", "teacher"):
        module = getattr(resumed, name)
        assert module is not None
        _assert_state_equal(getattr(trainer, name).state_dict(), module.state_dict())
    _assert_state_equal(trainer.student.state_dict(), resumed.student.state_dict())
    expected = trainer.step(batch())
    actual = resumed.step(batch())
    assert expected.updated and actual.updated
    assert expected.loss == pytest.approx(actual.loss, rel=1e-6, abs=1e-7)
    _assert_state_equal(trainer.student.state_dict(), resumed.student.state_dict())
    export = tmp_path / "student.pt"
    trainer.export_student(export)
    standalone = load_exported_student(export)
    assert not standalone.training
    ids, attention = batch()["input_ids"], batch()["attention_mask"]
    torch.testing.assert_close(
        standalone(ids, attention).last_hidden_state,
        trainer.student.eval()(ids, attention).last_hidden_state,
    )


def test_hybrid_config_validation_rejects_unsensible_settings() -> None:
    assert ObjectiveConfig(kind="hybrid").latent_weight == 1.0
    assert ObjectiveConfig(kind="hybrid").mlm_weight == 1.0
    assert ObjectiveConfig(kind="hybrid", mlm_head_width=8).mlm_head_width == 8
    for name in ("latent_weight", "mlm_weight"):
        for bad in (0.0, -0.5, math.nan, math.inf):
            with pytest.raises(ValueError, match=name):
                ObjectiveConfig(kind="hybrid", **{name: bad})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mlm_head_width"):
        ObjectiveConfig(kind="latent", mlm_head_width=8)
    with pytest.raises(ValueError, match="hybrid"):
        ObjectiveConfig(kind="hybrid", predictor="linear")
    with pytest.raises(ValueError, match="hybrid"):
        ObjectiveConfig(kind="hybrid", loss="smooth_l1")
    with pytest.raises(ValueError, match="hybrid"):
        ObjectiveConfig(kind="hybrid", target="top2_normalized")
    with pytest.raises(ValueError, match="teacher"):
        ExperimentConfig(
            objective=ObjectiveConfig(kind="hybrid", label="HYBRID-SPAN"),
            teacher=TeacherConfig(mode="self"),
        )
    valid = ExperimentConfig(
        objective=ObjectiveConfig(
            kind="hybrid", label="HYBRID-SPAN", latent_weight=0.5, mlm_weight=2.0
        ),
        mask=MaskConfig(policy="span", resample_in_loop=True),
        run=RunConfig(init_streams="isolated"),
    )
    assert ExperimentConfig.from_dict(valid.to_dict()) == valid
    with pytest.raises(ValueError, match="init_streams"):
        RunConfig(init_streams="other")  # type: ignore[arg-type]


def test_old_configs_still_load_with_unchanged_defaults() -> None:
    cases = [
        ("configs/latent_a.json", "latent", "A"),
        ("configs/latent_a2_v2.json", "latent", "A2"),
        ("configs/mlm_c.json", "mlm", "C"),
        ("configs/mlm_c2_v2.json", "mlm", "C2"),
    ]
    for path, kind, label in cases:
        config = load_config(path)
        assert (config.objective.kind, config.objective.label) == (kind, label)
        assert config.objective.latent_weight == 1.0
        assert config.objective.mlm_weight == 1.0
        assert config.run.init_streams == "legacy"
        assert ExperimentConfig.from_dict(config.to_dict()) == config


def test_legacy_init_streams_preserve_recorded_initialization() -> None:
    mlm_cfg = tiny_config(kind="mlm", label="C", init_streams="legacy")
    mlm_trainer = Trainer(mlm_cfg)
    set_seed(mlm_cfg.run.seed)
    manual_student = SmallEncoder(mlm_cfg.model)
    manual_head = MLMHead(mlm_cfg.model.width, mlm_cfg.model.vocab_size)
    _assert_state_equal(manual_student.state_dict(), mlm_trainer.student.state_dict())
    assert mlm_trainer.mlm_head is not None
    _assert_state_equal(manual_head.state_dict(), mlm_trainer.mlm_head.state_dict())

    latent_cfg = tiny_config(kind="latent", label="A", init_streams="legacy")
    latent_trainer = Trainer(latent_cfg)
    set_seed(latent_cfg.run.seed)
    manual_student = SmallEncoder(latent_cfg.model)
    _manual_teacher = SmallEncoder(latent_cfg.model)
    manual_predictor = AttentionPredictor(latent_cfg.model, latent_cfg.objective.predictor_dropout)
    _assert_state_equal(manual_student.state_dict(), latent_trainer.student.state_dict())
    assert latent_trainer.predictor is not None
    _assert_state_equal(manual_predictor.state_dict(), latent_trainer.predictor.state_dict())


def test_isolated_init_streams_share_student_and_paired_heads_across_arms() -> None:
    latent = Trainer(tiny_config(kind="latent", label="EMA-SPAN"))
    mlm = Trainer(tiny_config(kind="mlm", label="MLM-SPAN"))
    hybrid = Trainer(tiny_config(kind="hybrid", label="HYBRID-SPAN"))
    assert mlm.teacher is None
    assert latent.teacher is not None and hybrid.teacher is not None
    _assert_state_equal(latent.student.state_dict(), mlm.student.state_dict())
    _assert_state_equal(latent.student.state_dict(), hybrid.student.state_dict())
    assert latent.predictor is not None and hybrid.predictor is not None
    _assert_state_equal(latent.predictor.state_dict(), hybrid.predictor.state_dict())
    assert mlm.mlm_head is not None and hybrid.mlm_head is not None
    _assert_state_equal(mlm.mlm_head.state_dict(), hybrid.mlm_head.state_dict())


def test_span_comparator_configs_declare_the_shared_recipe() -> None:
    a2 = load_config("configs/latent_a2_v2.json")
    ema = load_config("configs/ema_span.json")
    mlm = load_config("configs/mlm_span.json")
    hybrid = load_config("configs/hybrid_span.json")
    for config in (ema, mlm, hybrid):
        assert config.model.width == 256 and config.model.layers == 4 and config.model.heads == 4
        assert config.mask.policy == "span"
        assert config.mask.ratio == 0.15
        assert config.mask.span_length == 3
        assert config.mask.max_span_length == 5
        assert config.mask.corruption == "mask"
        assert config.mask.resample_in_loop is True
        assert config.run.seed == 17
        assert config.run.token_budget == 5_000_000
        assert config.run.init_streams == "isolated"
    assert (ema.objective.kind, ema.objective.label) == ("latent", "EMA-SPAN")
    assert (ema.objective.target, ema.objective.predictor, ema.objective.loss) == (
        "final", "attention", "mse",
    )
    assert ema.teacher.ema_decay == a2.teacher.ema_decay == 0.996
    assert ema.teacher.ema_decay_end == a2.teacher.ema_decay_end == 0.9999
    assert ema.teacher.target_norm == a2.teacher.target_norm == "none"
    assert ema.objective.predictor_dropout == a2.objective.predictor_dropout
    assert ema.mask == a2.mask
    assert (mlm.objective.kind, mlm.objective.label) == ("mlm", "MLM-SPAN")
    assert mlm.objective.mlm_head_width is None
    assert (hybrid.objective.kind, hybrid.objective.label) == ("hybrid", "HYBRID-SPAN")
    assert hybrid.objective.latent_weight > 0 and math.isfinite(hybrid.objective.latent_weight)
    assert hybrid.objective.mlm_weight > 0 and math.isfinite(hybrid.objective.mlm_weight)
    assert hybrid.teacher.ema_decay == 0.996
    assert hybrid.teacher.ema_decay_end == 0.9999


def test_calibration_helper_measures_raw_training_only_gradients_and_restores_state() -> None:
    from src.calibration import calibrate_hybrid_weight, choose_latent_weight

    trainer = Trainer(tiny_config(latent_weight=0.5, mlm_weight=2.0))
    assert trainer.teacher is not None and trainer.mlm_head is not None
    assert trainer.predictor is not None
    batches = [batch(), batch(no_targets=True), batch()]
    student_before = copy.deepcopy(trainer.student.state_dict())
    mlm_before = copy.deepcopy(trainer.mlm_head.state_dict())
    predictor_before = copy.deepcopy(trainer.predictor.state_dict())
    teacher_before = copy.deepcopy(trainer.teacher.state_dict())
    optimizer_before = copy.deepcopy(trainer.optimizer.state_dict())
    counters_before = copy.deepcopy(trainer.counters)
    torch.manual_seed(999)
    expected_random = torch.rand(5)
    torch.manual_seed(999)

    report = calibrate_hybrid_weight(trainer, batches, max_batches=3)
    torch.testing.assert_close(torch.rand(5), expected_random)
    assert trainer.counters == counters_before
    _assert_state_equal(trainer.student.state_dict(), student_before)
    _assert_state_equal(trainer.mlm_head.state_dict(), mlm_before)
    _assert_state_equal(trainer.predictor.state_dict(), predictor_before)
    _assert_state_equal(trainer.teacher.state_dict(), teacher_before)
    assert str(trainer.optimizer.state_dict()) == str(optimizer_before)

    assert report["batches_measured"] == 2
    assert report["batches_skipped"] == 1
    assert len(report["per_batch"]) == 2
    ratios = []
    for entry in report["per_batch"]:
        assert len(entry["batch_hash"]) == 64
        assert entry["latent_norm"] > 0 and math.isfinite(entry["latent_norm"])
        assert entry["mlm_norm"] > 0 and math.isfinite(entry["mlm_norm"])
        assert entry["ratio"] == pytest.approx(entry["mlm_norm"] / entry["latent_norm"])
        ratios.append(entry["ratio"])
    assert report["batch_hashes"] == [entry["batch_hash"] for entry in report["per_batch"]]
    expected_lambda = max(0.01, min(10.0, sorted(ratios)[len(ratios) // 2]))
    assert report["chosen_lambda"] == pytest.approx(expected_lambda)
    assert 0.01 <= report["chosen_lambda"] <= 10.0
    assert calibrate_hybrid_weight(trainer, batches, max_batches=3) == report
    assert choose_latent_weight([100.0]) == 10.0
    assert choose_latent_weight([0.001]) == 0.01
    assert choose_latent_weight([0.5, 1.5]) == 1.0
    with pytest.raises(ValueError, match="positive"):
        choose_latent_weight([0.0])


def test_calibration_helper_rejects_non_hybrid_and_empty_selection() -> None:
    from src.calibration import calibrate_hybrid_weight

    with pytest.raises(ValueError, match="hybrid"):
        calibrate_hybrid_weight(Trainer(tiny_config(kind="latent", label="EMA-SPAN")), [batch()])
    with pytest.raises(ValueError, match="no"):
        calibrate_hybrid_weight(Trainer(tiny_config()), [batch(no_targets=True)])
