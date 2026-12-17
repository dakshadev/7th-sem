"""Training-only gradient calibration for the hybrid objective's loss weight.

The hybrid total is ``latent_weight * latent_mse + mlm_weight * selected_ce``. Cross-entropy
and MSE live on different scales, so choosing ``latent_weight`` by eye compares term scale
rather than term effect. This helper measures the raw gradient norm of each branch on the
shared top encoder block (``student.layers[-1]``) on a fixed, small set of **training-only**
batches, **before any optimizer step**, and returns the per-batch values plus a chosen positive
lambda:

    lambda = clip(median(per-batch mlm_grad_norm / latent_grad_norm), [0.01, 10.0])

with ``mlm_weight`` fixed at 1.0. The ratio balances the two branches' gradient contribution on
the shared encoder. Selection must never use validation or final-test data; log the returned
batch hashes, norms and chosen lambda alongside the run.

The measurement does not step the optimizer, update the EMA teacher, mutate counters or
parameters, or consume RNG state: module training flags and RNG are restored afterwards.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor

from .objectives import latent_loss, selected_mlm_loss_from_states
from .train import Batch, Trainer, _restore_rng, _rng_state

LAMBDA_LOWER = 0.01
LAMBDA_UPPER = 10.0


def batch_sha256(batch: Mapping[str, Tensor]) -> str:
    """Stable hash over sorted batch keys, shapes, dtypes and raw tensor bytes."""
    digest = hashlib.sha256()
    for key in sorted(batch):
        value = batch[key]
        if not isinstance(value, Tensor):
            raise ValueError("batch values must be tensors")
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def choose_latent_weight(
    ratios: Iterable[float],
    *,
    lower: float = LAMBDA_LOWER,
    upper: float = LAMBDA_UPPER,
) -> float:
    """Median of per-batch mlm/latent gradient ratios, clipped to [lower, upper]."""
    values = [float(value) for value in ratios]
    if not values:
        raise ValueError("no per-batch gradient ratios to choose a latent weight")
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("gradient ratios must be finite and positive")
    if not 0 < lower <= upper:
        raise ValueError("lambda clip bounds must satisfy 0 < lower <= upper")
    return float(min(upper, max(lower, statistics.median(values))))


def _top_block_gradient_norm(
    loss: Tensor, parameters: list[Tensor], *, retain_graph: bool
) -> float:
    gradients = torch.autograd.grad(
        loss, parameters, retain_graph=retain_graph, allow_unused=True
    )
    total = torch.zeros((), dtype=loss.dtype)
    for gradient in gradients:
        if gradient is not None:
            total = total + gradient.detach().pow(2).sum()
    return float(torch.sqrt(total).item())


def calibrate_hybrid_weight(
    trainer: Trainer,
    batches: Iterable[Batch],
    *,
    max_batches: int = 8,
    lower: float = LAMBDA_LOWER,
    upper: float = LAMBDA_UPPER,
) -> dict[str, Any]:
    """Measure raw latent/MLM gradient norms on training batches without optimizing.

    ``batches`` must be a fixed sequence of training-only batches. Zero-target batches are
    validated and skipped (counted, not measured). Returns a JSON-serialisable report:
    ``per_batch`` entries carry ``batch_hash``, ``latent_norm``, ``mlm_norm``, ``ratio`` and
    ``targets``; top level carries ``chosen_lambda`` and ``batch_hashes``.
    """
    if max_batches <= 0:
        raise ValueError("max_batches must be positive")
    if not 0 < lower <= upper:
        raise ValueError("lambda clip bounds must satisfy 0 < lower <= upper")
    config = trainer.config
    if config.objective.kind != "hybrid":
        raise ValueError("lambda calibration only applies to a trainer with a hybrid objective")
    if trainer.mlm_head is None or trainer.predictor is None:
        raise ValueError("hybrid calibration requires both an MLM head and a latent predictor")
    modules = [trainer.student, trainer.mlm_head, trainer.predictor]
    training_flags = [(module, module.training) for module in modules]
    saved_rng = _rng_state()
    per_batch: list[dict[str, Any]] = []
    fetched = 0
    skipped = 0
    try:
        for module in modules:
            module.train()
        for batch in batches:
            if fetched >= max_batches:
                break
            batch_hash = batch_sha256(batch)
            fetched += 1
            local = trainer._move_and_validate(batch)
            if not bool(local["prediction_mask"].any()):
                skipped += 1
                continue
            with torch.enable_grad():
                student_output = trainer.student(
                    local["masked_input_ids"], local["attention_mask"]
                )
                hidden = student_output.last_hidden_state
                mlm_outcome = selected_mlm_loss_from_states(
                    trainer.mlm_head,
                    hidden,
                    local["input_ids"],
                    local["prediction_mask"],
                )
                targets = trainer._latent_targets(local, student_output)
                predictions = trainer.predictor(hidden, local["attention_mask"])
                latent_outcome = latent_loss(
                    predictions,
                    targets,
                    local["prediction_mask"],
                    config.objective.loss,
                    config.objective.smooth_l1_beta,
                )
                if mlm_outcome.loss is None or latent_outcome.loss is None:
                    skipped += 1
                    continue
                top_block = [
                    parameter
                    for parameter in trainer.student.layers[-1].parameters()
                    if parameter.requires_grad
                ]
                latent_norm = _top_block_gradient_norm(
                    latent_outcome.loss, top_block, retain_graph=True
                )
                mlm_norm = _top_block_gradient_norm(
                    mlm_outcome.loss, top_block, retain_graph=False
                )
            if not math.isfinite(latent_norm) or latent_norm <= 0:
                raise ValueError("latent branch produced a non-positive or non-finite grad norm")
            if not math.isfinite(mlm_norm) or mlm_norm <= 0:
                raise ValueError("MLM branch produced a non-positive or non-finite grad norm")
            per_batch.append(
                {
                    "batch_index": fetched - 1,
                    "batch_hash": batch_hash,
                    "targets": int(mlm_outcome.targets),
                    "latent_norm": latent_norm,
                    "mlm_norm": mlm_norm,
                    "ratio": mlm_norm / latent_norm,
                }
            )
    finally:
        for module, flag in training_flags:
            module.train(flag)
        _restore_rng(saved_rng)
    if not per_batch:
        raise ValueError(
            "no hybrid calibration batches with targets were supplied; cannot choose a lambda"
        )
    ratios = [entry["ratio"] for entry in per_batch]
    return {
        "chosen_lambda": choose_latent_weight(ratios, lower=lower, upper=upper),
        "statistic": "median",
        "clip": [lower, upper],
        "latent_weight_key": "latent_weight",
        "mlm_weight_fixed_at": 1.0,
        "batches_fetched": fetched,
        "batches_measured": len(per_batch),
        "batches_skipped": skipped,
        "per_batch": per_batch,
        "batch_hashes": [entry["batch_hash"] for entry in per_batch],
        "config_label": config.objective.label,
        "note": (
            "Training-only calibration measured before optimization; "
            "ratio = mlm_grad_norm / latent_grad_norm on student.layers[-1]; "
            "chosen_lambda is the clipped median ratio. Never select on validation/test data."
        ),
    }
