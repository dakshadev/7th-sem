"""Deterministic CPU tests for Track A frozen-BERT masked latent distillation."""

from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import BertConfig, BertModel

from src.bert_teacher import (
    bert_state_digest,
    bert_teacher_descriptor,
    load_frozen_bert_teacher,
)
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
from src.objectives import latent_loss
from src.train import Trainer, load_exported_student, metadata, run_batches

HIDDEN_SIZE = 24
WIDTH = 16
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


@pytest.fixture(scope="module")
def tiny_bert_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("tiny_bert")
    config = BertConfig(
        vocab_size=32,
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=32,
        type_vocab_size=2,
        pad_token_id=0,
    )
    torch.manual_seed(4321)
    model = BertModel(config, add_pooling_layer=False)
    model.save_pretrained(str(directory))
    return directory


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


def distill_config(
    tiny_bert_dir: Path,
    mode: str = "bert_random",
    *,
    dropout: float = 0.0,
    bert_seed: int = 7,
    label: str = "DT-TEST",
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            vocab_size=32,
            max_length=16,
            width=WIDTH,
            layers=2,
            heads=4,
            ffn_width=32,
            dropout=dropout,
            special_token_ids=(0, 1, 2, 3),
        ),
        objective=ObjectiveConfig(
            kind="latent",
            target="final",
            predictor="attention",
            loss="mse",
            label=label,
            predictor_dropout=dropout,
        ),
        teacher=TeacherConfig(
            mode=mode,  # type: ignore[arg-type]
            target_norm="none",
            bert_path=str(tiny_bert_dir),
            bert_local_files_only=True,
            bert_seed=bert_seed,
        ),
        mask=MaskConfig(
            policy="span",
            ratio=0.15,
            span_length=2,
            max_span_length=4,
            mask_token_id=3,
            resample_in_loop=True,
        ),
        optimizer=OptimizerConfig(learning_rate=1e-2, warmup_updates=0, max_updates=8),
        run=RunConfig(seed=7, token_budget=1000, checkpoint_every_updates=1),
    )


def _flatten(value: object, prefix: str = "") -> dict[str, object]:
    items: dict[str, object] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            items.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    else:
        items[prefix] = value
    return items


def _assert_tree_equal(left: object, right: object) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys()
        for key in left:
            _assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert isinstance(right, type(left)) and len(left) == len(right)
        for first, second in zip(left, right, strict=True):
            _assert_tree_equal(first, second)
    else:
        assert left == right


def test_teacher_config_defaults_validation_and_old_configs_unchanged() -> None:
    defaults = TeacherConfig()
    assert defaults.mode == "ema"
    assert defaults.bert_model == "google-bert/bert-base-uncased"
    assert defaults.bert_revision == REVISION
    assert defaults.bert_path is None
    assert defaults.bert_local_files_only is False
    assert defaults.bert_seed == 0

    old_paths = sorted(
        path
        for path in Path("configs").glob("*.json")
        if path.name not in {"distill_random.json", "distill_pretrained.json"}
    )
    assert len(old_paths) >= 15
    for path in old_paths:
        loaded = load_config(path)
        assert loaded.teacher.mode not in {"bert_random", "bert_pretrained"}
        assert loaded.teacher.bert_path is None
        assert loaded.teacher.bert_revision == REVISION
        assert loaded == ExperimentConfig.from_dict(loaded.to_dict())
    anchor = load_config("configs/latent_a2_v2.json")
    assert (anchor.objective.label, anchor.run.seed) == ("A2", 17)
    assert anchor.mask.resample_in_loop is True
    assert anchor.teacher.mode == "ema"

    explicit = ExperimentConfig.from_dict(
        {
            "objective": {"kind": "latent", "target": "final"},
            "teacher": {"mode": "bert_pretrained", "bert_local_files_only": True},
        }
    )
    assert explicit.teacher.mode == "bert_pretrained"
    assert explicit.teacher.bert_local_files_only is True
    assert explicit.teacher.bert_revision == REVISION
    assert ExperimentConfig.from_dict(explicit.to_dict()) == explicit


def test_config_rejects_invalid_frozen_teacher_combinations() -> None:
    for mode in ("bert_random", "bert_pretrained"):
        valid = ExperimentConfig(
            objective=ObjectiveConfig(kind="latent", target="final"),
            teacher=TeacherConfig(mode=mode),  # type: ignore[arg-type]
        )
        assert valid.teacher.mode == mode
        with pytest.raises(ValueError, match="objective kind"):
            ExperimentConfig(teacher=TeacherConfig(mode=mode))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="objective.target"):
            ExperimentConfig(
                objective=ObjectiveConfig(kind="latent", target="top2_normalized"),
                teacher=TeacherConfig(mode=mode),  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="target_norm"):
        TeacherConfig(mode="bert_random", target_norm="layernorm")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ema_decay_end"):
        TeacherConfig(mode="bert_pretrained", ema_decay_end=0.999)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bert_seed"):
        TeacherConfig(mode="bert_random", bert_seed=-1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bert_model"):
        TeacherConfig(mode="bert_random", bert_model="")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bert_revision"):
        TeacherConfig(mode="bert_pretrained", bert_revision="")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bert_path"):
        TeacherConfig(mode="bert_pretrained", bert_path="")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bert_local_files_only"):
        TeacherConfig(
            mode="bert_pretrained", bert_local_files_only="yes"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="teacher mode"):
        TeacherConfig(mode="bert_magic")  # type: ignore[arg-type]


def test_track_a_configs_match_a2_recipe_and_are_labelled() -> None:
    random_cfg = load_config("configs/distill_random.json")
    pretrained_cfg = load_config("configs/distill_pretrained.json")
    assert random_cfg.objective.label == "DT-RAND"
    assert pretrained_cfg.objective.label == "DT-PT"
    for cfg, expected_mode in (
        (random_cfg, "bert_random"),
        (pretrained_cfg, "bert_pretrained"),
    ):
        assert cfg.teacher.mode == expected_mode
        assert cfg.teacher.bert_model == "google-bert/bert-base-uncased"
        assert cfg.teacher.bert_revision == REVISION
        assert cfg.teacher.target_norm == "none"
        assert cfg.teacher.bert_seed == 17
        dims = (cfg.model.layers, cfg.model.width, cfg.model.heads, cfg.model.ffn_width)
        assert dims == (4, 256, 4, 1024)
        assert (cfg.model.vocab_size, cfg.model.max_length) == (30522, 128)
        assert (cfg.run.seed, cfg.run.token_budget) == (17, 700000)
        assert cfg.mask.policy == "span"
        assert cfg.mask.ratio == 0.15
        assert cfg.mask.resample_in_loop is True
        assert cfg.objective.kind == "latent"
        assert cfg.objective.target == "final"
        assert cfg.objective.predictor == "attention"
        assert cfg.objective.loss == "mse"
    random_flat = _flatten(random_cfg.to_dict())
    pretrained_flat = _flatten(pretrained_cfg.to_dict())
    differing = {
        key for key, value in random_flat.items() if pretrained_flat[key] != value
    }
    assert differing == {"objective.label", "teacher.mode"}


def test_teacher_construction_is_isolated_offline_and_same_architecture(
    tiny_bert_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    random_cfg = TeacherConfig(
        mode="bert_random",
        bert_path=str(tiny_bert_dir),
        bert_local_files_only=True,
        bert_seed=123,
    )
    torch.manual_seed(999)
    expected_draw = torch.rand(4)
    torch.manual_seed(999)
    torch_state = torch.get_rng_state().clone()
    random.seed(999)
    python_state = random.getstate()
    random_model = load_frozen_bert_teacher(random_cfg, torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    torch.manual_seed(999)
    torch.testing.assert_close(torch.rand(4), expected_draw, rtol=0, atol=0)
    assert random_model.pooler is None
    assert "pooler.dense.weight" not in random_model.state_dict()
    assert not random_model.training
    assert all(not parameter.requires_grad for parameter in random_model.parameters())

    pretrained_cfg = replace(random_cfg, mode="bert_pretrained")
    pretrained_model = load_frozen_bert_teacher(pretrained_cfg, torch.device("cpu"))
    assert pretrained_model.pooler is None
    assert set(pretrained_model.state_dict()) == set(random_model.state_dict())
    assert random_model.config.hidden_size == pretrained_model.config.hidden_size == HIDDEN_SIZE
    assert any(
        not torch.equal(first, second)
        for first, second in zip(
            random_model.parameters(), pretrained_model.parameters(), strict=True
        )
    )
    saved = BertModel.from_pretrained(
        str(tiny_bert_dir), local_files_only=True, add_pooling_layer=False
    )
    for name, tensor in saved.state_dict().items():
        assert torch.equal(pretrained_model.state_dict()[name], tensor)

    again = load_frozen_bert_teacher(random_cfg, torch.device("cpu"))
    assert bert_state_digest(again) == bert_state_digest(random_model)
    other_seed = load_frozen_bert_teacher(
        replace(random_cfg, bert_seed=124), torch.device("cpu")
    )
    assert bert_state_digest(other_seed) != bert_state_digest(random_model)
    descriptor = bert_teacher_descriptor(random_cfg, random_model)
    assert descriptor["state_digest"] == bert_state_digest(random_model)
    assert descriptor["hidden_size"] == HIDDEN_SIZE
    assert descriptor["add_pooling_layer"] is False


def test_student_init_is_independent_of_teacher_and_matches_plain_seed(
    tiny_bert_dir: Path,
) -> None:
    random_trainer = Trainer(distill_config(tiny_bert_dir, "bert_random"))
    pretrained_trainer = Trainer(distill_config(tiny_bert_dir, "bert_pretrained"))
    plain_cfg = replace(
        random_trainer.config, teacher=TeacherConfig(mode="self", target_norm="none")
    )
    plain_trainer = Trainer(plain_cfg)
    assert random_trainer.frozen_teacher is not None
    assert pretrained_trainer.frozen_teacher is not None
    assert plain_trainer.frozen_teacher is None
    assert bert_state_digest(random_trainer.frozen_teacher) != bert_state_digest(
        pretrained_trainer.frozen_teacher
    )
    for name in random_trainer.student.state_dict():
        expected = random_trainer.student.state_dict()[name]
        assert torch.equal(pretrained_trainer.student.state_dict()[name], expected)
        assert torch.equal(plain_trainer.student.state_dict()[name], expected)
    projection = random_trainer.target_projection
    assert projection is not None
    assert pretrained_trainer.target_projection is not None
    assert tuple(projection.weight.shape) == (HIDDEN_SIZE, WIDTH)
    assert torch.equal(
        projection.weight, pretrained_trainer.target_projection.weight
    )
    assert random_trainer.student.config.width == WIDTH != HIDDEN_SIZE
    assert random_trainer.student.token_embeddings.weight.shape == (32, WIDTH)


def test_targets_use_clean_ids_and_are_distinct_float32(tiny_bert_dir: Path) -> None:
    trainer = Trainer(distill_config(tiny_bert_dir, "bert_random", dropout=0.2))
    local = trainer._move_and_validate(batch())
    seen: dict[str, Any] = {}

    def pre_hook(module, args, kwargs):  # type: ignore[no-untyped-def]
        seen["input_ids"] = kwargs["input_ids"].detach().clone()
        seen["attention_mask"] = kwargs["attention_mask"].detach().clone()
        seen["training"] = module.training
        seen["grad_enabled"] = torch.is_grad_enabled()

    handle = trainer.frozen_teacher.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        targets = trainer._latent_targets(local, None)
    finally:
        handle.remove()
    assert seen["training"] is False
    assert seen["grad_enabled"] is False
    assert torch.equal(seen["input_ids"], local["input_ids"])
    assert torch.equal(seen["attention_mask"], local["attention_mask"].long())
    assert targets.shape == (int(local["prediction_mask"].sum()), HIDDEN_SIZE)
    assert targets.dtype == torch.float32
    assert not targets.requires_grad
    assert torch.isfinite(targets).all()
    assert targets.unique(dim=0).shape[0] >= 2
    assert targets.std().item() > 1e-6

    with torch.no_grad():
        expected = trainer.frozen_teacher(
            input_ids=local["input_ids"],
            attention_mask=local["attention_mask"].long(),
        ).last_hidden_state[local["prediction_mask"]]
    torch.testing.assert_close(targets, expected, rtol=0, atol=0)

    partial = dict(local)
    partial["prediction_mask"] = torch.tensor(
        [[False, True, False, False, False, False], [False, False, False, True, False, False]]
    )
    part_targets = trainer._latent_targets(partial, None)
    assert part_targets.shape == (2, HIDDEN_SIZE)
    with torch.no_grad():
        full = trainer.frozen_teacher(
            input_ids=partial["input_ids"],
            attention_mask=partial["attention_mask"].long(),
        ).last_hidden_state
    torch.testing.assert_close(part_targets, full[partial["prediction_mask"]], rtol=0, atol=0)

    corrupted = dict(local)
    corrupted["masked_input_ids"] = local["masked_input_ids"].clone()
    corrupted["masked_input_ids"][local["prediction_mask"]] = 7
    with torch.no_grad():
        alternate = trainer.frozen_teacher(
            input_ids=corrupted["masked_input_ids"],
            attention_mask=corrupted["attention_mask"].long(),
        ).last_hidden_state[local["prediction_mask"]]
    assert not torch.allclose(targets, alternate)
    torch.testing.assert_close(
        trainer._latent_targets(corrupted, None), targets, rtol=0, atol=0
    )


@pytest.mark.parametrize("mode", ["bert_random", "bert_pretrained"])
def test_step_trains_student_predictor_projection_and_freezes_teacher(
    tiny_bert_dir: Path, mode: str
) -> None:
    trainer = Trainer(distill_config(tiny_bert_dir, mode))
    assert trainer.teacher is None
    assert trainer.frozen_teacher is not None
    assert trainer.target_projection is not None
    projection = trainer.target_projection
    assert projection.weight.shape == (HIDDEN_SIZE, WIDTH)
    teacher = trainer.frozen_teacher
    teacher_before = {
        name: tensor.detach().clone() for name, tensor in teacher.state_dict().items()
    }
    digest_before = bert_state_digest(teacher)
    student_before = [item.detach().clone() for item in trainer.student.parameters()]
    predictor_before = [item.detach().clone() for item in trainer.predictor.parameters()]
    projection_before = [item.detach().clone() for item in projection.parameters()]
    optimizer_parameters = [
        item for group in trainer.optimizer.param_groups for item in group["params"]
    ]
    trainable = [
        item
        for module in (trainer.student, trainer.predictor, projection)
        for item in module.parameters()
    ]
    assert len(optimizer_parameters) == len(trainable)
    assert {id(item) for item in optimizer_parameters}.isdisjoint(
        {id(item) for item in teacher.parameters()}
    )
    result = trainer.step(batch())
    assert result.updated and result.targets == 4
    assert result.loss is not None and math.isfinite(result.loss)
    for before, module in (
        (student_before, trainer.student),
        (predictor_before, trainer.predictor),
        (projection_before, projection),
    ):
        after = [item.detach() for item in module.parameters()]
        assert any(not torch.equal(old, new) for old, new in zip(before, after, strict=True))
    assert not teacher.training
    assert all(not item.requires_grad for item in teacher.parameters())
    assert all(item.grad is None for item in teacher.parameters())
    assert bert_state_digest(teacher) == digest_before
    for name, tensor in teacher.state_dict().items():
        assert torch.equal(tensor, teacher_before[name])


def test_projection_placement_preserves_latent_loss_after_gather(
    tiny_bert_dir: Path,
) -> None:
    trainer = Trainer(distill_config(tiny_bert_dir, "bert_random"))
    local = trainer._move_and_validate(batch())
    projection = trainer.target_projection
    assert projection is not None
    for module in (trainer.student, trainer.predictor, projection):
        module.eval()
    with torch.no_grad():
        student_output = trainer.student(local["masked_input_ids"], local["attention_mask"])
        predictions = trainer.predictor(
            student_output.last_hidden_state, local["attention_mask"]
        )
        targets = trainer._latent_targets(local, student_output)
        projected = projection(predictions)
        gathered_projected = projection(predictions[local["prediction_mask"]])
        expected = latent_loss(projected, targets, local["prediction_mask"], "mse", 1.0)
        gathered = torch.nn.functional.mse_loss(gathered_projected, targets)
    torch.testing.assert_close(
        projected[local["prediction_mask"]], gathered_projected, rtol=1e-6, atol=1e-6
    )
    assert expected.loss is not None
    torch.testing.assert_close(expected.loss, gathered, rtol=1e-6, atol=1e-6)
    outcome = trainer._loss(local)
    assert outcome.loss is not None
    torch.testing.assert_close(outcome.loss.detach(), expected.loss, rtol=1e-6, atol=1e-6)


def test_checkpoint_resume_reconstructs_verifiable_teacher_state(
    tiny_bert_dir: Path, tmp_path: Path
) -> None:
    cfg = distill_config(tiny_bert_dir, "bert_pretrained", dropout=0.2)
    full = Trainer(cfg)
    full.step(batch())
    full.step(batch())
    expected_rng = torch.rand(5)
    expected = full.checkpoint_state()
    interrupted = Trainer(cfg)
    interrupted.step(batch())
    checkpoint = tmp_path / "bert.pt"
    interrupted.save_checkpoint(checkpoint, {"position": 1})
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["teacher"] is None
    assert state["target_projection"] is not None
    assert state["frozen_teacher"]["state_digest"] == bert_state_digest(
        interrupted.frozen_teacher
    )
    assert state["frozen_teacher"]["mode"] == "bert_pretrained"
    assert state["frozen_teacher"]["path"] == str(tiny_bert_dir)
    assert all(
        not isinstance(value, torch.Tensor) for value in state["frozen_teacher"].values()
    )
    resumed = Trainer(cfg)
    assert resumed.load_checkpoint(checkpoint) == {"position": 1}
    resumed.step(batch())
    _assert_tree_equal(expected["student"], resumed.student.state_dict())
    _assert_tree_equal(expected["predictor"], resumed.predictor.state_dict())
    _assert_tree_equal(expected["target_projection"], resumed.target_projection.state_dict())
    _assert_tree_equal(expected["optimizer"], resumed.optimizer.state_dict())
    _assert_tree_equal(expected["scheduler"], resumed.scheduler.state_dict())
    assert expected["counters"] == resumed.checkpoint_state()["counters"]
    torch.testing.assert_close(torch.rand(5), expected_rng, rtol=0, atol=0)
    assert resumed.frozen_teacher is not None and not resumed.frozen_teacher.training


def test_metadata_records_teacher_descriptor_and_state_digest(
    tiny_bert_dir: Path, tmp_path: Path
) -> None:
    trainer = Trainer(distill_config(tiny_bert_dir, "bert_random"))
    assert trainer.frozen_teacher is not None
    descriptor = trainer.frozen_teacher_descriptor()
    assert descriptor == bert_teacher_descriptor(
        trainer.config.teacher, trainer.frozen_teacher
    )
    direct = metadata(trainer.config, torch.device("cpu"), descriptor)
    assert direct["frozen_teacher"]["state_digest"] == descriptor["state_digest"]
    assert direct["teacher"]["frozen"]["state_digest"] == descriptor["state_digest"]
    assert direct["teacher"]["frozen"]["hidden_size"] == HIDDEN_SIZE
    output = tmp_path / "run"
    rows = run_batches(trainer, [batch()], output)
    assert len(rows) == 1
    record = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert record["frozen_teacher"]["state_digest"] == descriptor["state_digest"]
    assert record["frozen_teacher"]["mode"] == "bert_random"
    assert record["frozen_teacher"]["path"] == str(tiny_bert_dir)
    assert record["frozen_teacher"]["hidden_size"] == HIDDEN_SIZE
    assert record["teacher"]["mode"] == "bert_random"
    assert record["teacher"]["frozen"]["state_digest"] == descriptor["state_digest"]


def test_resume_refuses_unverifiable_teacher_state(
    tiny_bert_dir: Path, tmp_path: Path
) -> None:
    cfg = distill_config(tiny_bert_dir, "bert_random")
    trainer = Trainer(cfg)
    trainer.step(batch())
    good_path = tmp_path / "good.pt"
    trainer.save_checkpoint(good_path)
    state = torch.load(good_path, map_location="cpu", weights_only=False)
    broken_cases = {
        "missing": {**state, "frozen_teacher": None},
        "digest": {
            **state,
            "frozen_teacher": {**state["frozen_teacher"], "state_digest": "0" * 64},
        },
        "weights": {**state, "teacher": {"surprise": torch.zeros(1)}},
        "projection": {**state, "target_projection": None},
    }
    for name, payload in broken_cases.items():
        path = tmp_path / f"{name}.pt"
        torch.save(payload, path)
        with pytest.raises(ValueError, match="cannot verify frozen BERT teacher state"):
            Trainer(cfg).load_checkpoint(path)

    different_seed = replace(cfg, teacher=replace(cfg.teacher, bert_seed=99))
    with pytest.raises(ValueError, match="incompatible"):
        Trainer(different_seed).load_checkpoint(good_path)

    copied = tmp_path / "tiny_copy"
    shutil.copytree(tiny_bert_dir, copied)
    pretrained_cfg = distill_config(copied, "bert_pretrained")
    pretrained = Trainer(pretrained_cfg)
    pretrained.step(batch())
    pretrained_path = tmp_path / "pretrained.pt"
    pretrained.save_checkpoint(pretrained_path)
    replacement = BertConfig.from_pretrained(str(copied), local_files_only=True)
    torch.manual_seed(777)
    replacement_model = BertModel(replacement, add_pooling_layer=False)
    replacement_model.save_pretrained(str(copied))
    with pytest.raises(ValueError, match="cannot verify frozen BERT teacher state"):
        Trainer(pretrained_cfg).load_checkpoint(pretrained_path)


def test_export_contains_only_student_weights_and_reloads(
    tiny_bert_dir: Path, tmp_path: Path
) -> None:
    trainer = Trainer(distill_config(tiny_bert_dir, "bert_pretrained"))
    trainer.step(batch())
    export = tmp_path / "student.pt"
    trainer.export_student(export)
    payload = torch.load(export, map_location="cpu", weights_only=True)
    assert set(payload) == {"schema_version", "model_config", "student"}
    assert payload["schema_version"] == 1
    assert set(payload["student"]) == set(trainer.student.state_dict())
    assert sum(t.numel() for t in payload["student"].values()) == sum(
        p.numel() for p in trainer.student.parameters()
    )
    trainer.student.eval()
    ids, attention = batch()["input_ids"], batch()["attention_mask"]
    with torch.no_grad():
        expected = trainer.student(ids, attention).last_hidden_state.clone()
    restored = load_exported_student(export)
    assert not restored.training
    with torch.no_grad():
        actual = restored(ids, attention).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_old_teacher_modes_are_unchanged(tiny_bert_dir: Path) -> None:
    base = distill_config(tiny_bert_dir, "bert_random")
    self_cfg = replace(base, teacher=TeacherConfig(mode="self", target_norm="none"))
    self_trainer = Trainer(self_cfg)
    assert self_trainer.frozen_teacher is None
    assert self_trainer.target_projection is None
    assert self_trainer.teacher is None
    state = self_trainer.checkpoint_state()
    assert state["frozen_teacher"] is None
    assert state["target_projection"] is None
    ema_cfg = replace(
        base, teacher=TeacherConfig(mode="ema", target_norm="none", ema_decay=0.5)
    )
    ema_trainer = Trainer(ema_cfg)
    assert ema_trainer.frozen_teacher is None
    assert ema_trainer.target_projection is None
    assert ema_trainer.teacher is not None
    ema_state = ema_trainer.checkpoint_state()
    assert ema_state["teacher"] is not None
    assert ema_state["frozen_teacher"] is None
    assert ema_state["target_projection"] is None
    legacy_meta = metadata(ema_cfg)
    assert legacy_meta["frozen_teacher"] is None
    assert legacy_meta["teacher"]["mode"] == "ema"

