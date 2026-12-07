"""Check that observing a training trajectory does not change the training."""

from pathlib import Path

import torch

from scripts.run_word_swap_trajectory import capture_series, validation_measurements
from src.config import ExperimentConfig
from src.masking import MaskResampler
from src.synthetic import make_synthetic_batches
from src.train import Trainer, load_exported_student


def test_checkpoint_observations_preserve_the_original_schedule_and_parameters(
    tmp_path: Path,
) -> None:
    config = ExperimentConfig.from_dict({
        "model": {"vocab_size": 32, "max_length": 8, "width": 8, "layers": 2,
                  "heads": 2, "ffn_width": 16, "special_token_ids": [0, 1, 2, 3, 4]},
        "mask": {"policy": "span", "mask_token_id": 3, "resample_in_loop": True},
        "objective": {"kind": "latent", "label": "A2", "target": "final"},
        "optimizer": {"warmup_updates": 1, "max_updates": 4},
        "run": {"seed": 17, "token_budget": 64, "device": "cpu"},
    })
    torch.set_num_threads(2)
    batches = make_synthetic_batches(5, 2, 8, 32, 99)
    heldout = make_synthetic_batches(2, 2, 8, 32, 77)
    direct = Trainer(config)
    mask = MaskResampler.from_config(config)
    for batch in batches[:4]:
        assert direct.step(mask(batch)).updated
    series = capture_series(
        config, batches, out=tmp_path / "series", stops=(1, 3, 4),
        observe=lambda trainer: validation_measurements(trainer, heldout),
    )
    assert [row["updates"] for row in series] == [0, 1, 3, 4]
    assert [row["nonpadding_tokens"] for row in series] == [0, 16, 48, 64]
    assert len({row["validation"]["targets"] for row in series}) == 1
    assert series[-1]["validation"]["teacher"]["width"] == 8
    assert series[-1]["validation"]["student"]["width"] == 8
    assert series[0]["learning_rate"] > series[-1]["learning_rate"] == 0.0
    snapshot = load_exported_student(tmp_path / "series" / series[-1]["student"]["path"])
    recovered = snapshot.state_dict()
    assert all(torch.equal(t, recovered[k]) for k, t in direct.student.state_dict().items())
