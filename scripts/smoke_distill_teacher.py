"""CPU smoke for Track A frozen-BERT distillation on a synthetic tiny batch.

Run from the worktree with the project interpreter:
    python -E -m scripts.smoke_distill_teacher
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from transformers import BertConfig, BertModel

from src.config import load_config
from src.train import StatefulBatchSequence, Trainer, load_exported_student, run_batches


def make_tiny_bert(directory: Path) -> None:
    config = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        type_vocab_size=2,
        pad_token_id=0,
    )
    torch.manual_seed(20260717)
    model = BertModel(config, add_pooling_layer=False)
    model.save_pretrained(str(directory))


def smoke_batch() -> dict[str, torch.Tensor]:
    ids = torch.tensor(
        [
            [101, 8, 9, 10, 11, 102, 0, 0],
            [101, 12, 13, 14, 15, 102, 0, 0],
        ]
    )
    selected = torch.tensor(
        [
            [False, False, True, False, True, False, False, False],
            [False, False, True, False, True, False, False, False],
        ]
    )
    masked = ids.clone()
    masked[selected] = 103
    return {
        "input_ids": ids,
        "masked_input_ids": masked,
        "attention_mask": ids.ne(0),
        "prediction_mask": selected,
    }


def run_mode(
    config_path: Path, tiny_bert_dir: Path, output: Path
) -> dict[str, Any]:
    config = load_config(config_path)
    teacher = replace(
        config.teacher,
        bert_path=str(tiny_bert_dir),
        bert_local_files_only=True,
    )
    config = replace(config, teacher=teacher)
    trainer = Trainer(config)
    assert trainer.frozen_teacher is not None
    descriptor = trainer.frozen_teacher_descriptor()
    assert descriptor is not None
    local_batch = trainer._move_and_validate(smoke_batch())
    with torch.no_grad():
        targets = trainer._latent_targets(local_batch, None)
    before = {
        name: [parameter.detach().clone() for parameter in module.parameters()]
        for name, module in (
            ("student", trainer.student),
            ("predictor", trainer.predictor),
            ("projection", trainer.target_projection),
        )
        if module is not None
    }
    batches = [smoke_batch(), smoke_batch(), smoke_batch()]
    sequence = StatefulBatchSequence(batches)
    rows = run_batches(trainer, sequence, output, data_state=sequence.state_dict)
    changed = {}
    for name, module in (
        ("student", trainer.student),
        ("predictor", trainer.predictor),
        ("projection", trainer.target_projection),
    ):
        if module is not None:
            changed[name] = max(
                float((old - new.detach()).abs().max())
                for old, new in zip(before[name], module.parameters(), strict=True)
            )
    state = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    record = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    trainer.export_student(output / "student.pt")
    export_payload = torch.load(output / "student.pt", map_location="cpu", weights_only=True)
    restored = load_exported_student(output / "student.pt")
    ids, attention = local_batch["input_ids"], local_batch["attention_mask"]
    trainer.student.eval()
    with torch.no_grad():
        expected = trainer.student(ids, attention).last_hidden_state
        reloaded = restored(ids, attention).last_hidden_state
    reload_delta = float((expected - reloaded).abs().max())
    resumed = Trainer(config)
    resumed_data = resumed.load_checkpoint(output / "checkpoint.pt")
    return {
        "label": config.objective.label,
        "mode": config.teacher.mode,
        "descriptor": descriptor,
        "target_shape": list(targets.shape),
        "target_dtype": str(targets.dtype),
        "target_std": float(targets.std()),
        "target_unique_rows": int(targets.unique(dim=0).shape[0]),
        "target_finite": bool(torch.isfinite(targets).all()),
        "updates": trainer.counters.updates,
        "nonpadding_tokens": trainer.counters.nonpadding_tokens,
        "losses": [row["loss"] for row in rows],
        "changed_max_abs": changed,
        "teacher_digest_unchanged": descriptor["state_digest"]
        == (trainer.frozen_teacher_descriptor() or {})["state_digest"],
        "checkpoint_teacher_is_none": state["teacher"] is None,
        "checkpoint_has_projection": state["target_projection"] is not None,
        "checkpoint_digest_matches": state["frozen_teacher"]["state_digest"]
        == descriptor["state_digest"],
        "metadata_digest_matches": record["frozen_teacher"]["state_digest"]
        == descriptor["state_digest"],
        "export_keys": sorted(export_payload),
        "export_reload_max_abs": reload_delta,
        "resumed_data_state": resumed_data,
        "resumed_teacher_digest_matches": (resumed.frozen_teacher_descriptor() or {})[
            "state_digest"
        ]
        == descriptor["state_digest"],
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="track_a_smoke_") as temporary:
        workspace = Path(temporary)
        tiny_dir = workspace / "tiny_bert"
        tiny_dir.mkdir()
        make_tiny_bert(tiny_dir)
        results = []
        for name in ("distill_random.json", "distill_pretrained.json"):
            output = workspace / name.replace(".json", "")
            result = run_mode(root / "configs" / name, tiny_dir, output)
            results.append(result)
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
