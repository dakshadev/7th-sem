"""Two-view sentence contrastive learning for Track C (SC-DROP and SC-MASK).

Shared randomly initialized SmallEncoder, masked mean pooling excluding padding/specials and
view-corrupted positions, L2-normalized vectors with no projection head, and one symmetric
cross-entropy loss over the full logical batch of in-batch cross-view pairs. Cosine logits are
FP32. Each view's dropout pass uses an independent seeded RNG stream, derived from the run seed
and the trainer's attempt counter, so two views differ and resume is reproducible.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from torch import Tensor

from .config import ExperimentConfig
from .contrastive_data import ContrastiveBatch
from .evaluate import masked_mean_pooling
from .model import SmallEncoder

CONTRASTIVE_CHECKPOINT_SCHEMA = 1
EXPORT_SCHEMA = 1


@dataclass(frozen=True)
class ContrastiveLossResult:
    loss: Tensor
    row_loss: Tensor
    column_loss: Tensor
    logits: Tensor
    allowed_negative_mask: Tensor
    effective_negatives: Tensor
    duplicate_pairs_masked: int


@dataclass
class ContrastiveCounters:
    updates: int = 0
    nonpadding_tokens: int = 0
    base_spans_presented: int = 0
    active_spans: int = 0
    skipped_batches: int = 0
    skipped_no_corruption_rows: int = 0
    masked_positions_view1: int = 0
    masked_positions_view2: int = 0
    pooled_positions_view1: int = 0
    pooled_positions_view2: int = 0
    training_seconds: float = 0.0


@dataclass(frozen=True)
class ContrastiveStepResult:
    loss: float | None
    updated: bool
    active_examples: int
    skipped_no_corruption_rows: int
    effective_negatives_min: int
    effective_negatives_mean: float
    effective_negatives_max: int
    masked_positions_view1: int
    masked_positions_view2: int
    pooled_positions_view1: int
    pooled_positions_view2: int
    nonpadding_tokens: int
    duplicate_positives_masked: int = 0


def l2_normalize(vectors: Tensor, eps: float = 1e-8) -> Tensor:
    if vectors.ndim != 2:
        raise ValueError("sentence embeddings must be [batch, width]")
    if not torch.isfinite(vectors).all():
        raise ValueError("non-finite sentence embedding before normalization")
    values = vectors.float()
    norms = values.norm(dim=-1)
    if (norms <= eps).any():
        raise ValueError("zero-norm sentence embedding before normalization")
    return values / norms.unsqueeze(-1)


def duplicate_negative_mask(content_hashes: Sequence[str]) -> Tensor:
    count = len(content_hashes)
    if count < 2:
        raise ValueError("contrastive loss needs at least two base examples")
    if any(not isinstance(item, str) or not item for item in content_hashes):
        raise ValueError("content hashes must be nonempty strings")
    allowed = torch.ones(count, count, dtype=torch.bool)
    allowed.fill_diagonal_(False)
    for left in range(count):
        for right in range(left + 1, count):
            if content_hashes[left] == content_hashes[right]:
                allowed[left, right] = False
                allowed[right, left] = False
    return allowed


def symmetric_contrastive_loss(
    view1: Tensor,
    view2: Tensor,
    content_hashes: Sequence[str],
    *,
    temperature: float,
    duplicate_negative_masking: bool = True,
) -> ContrastiveLossResult:
    """Symmetric cross-entropy with diagonal positives and other eligible examples negatives.

    Logits are FP32 cosine similarities divided by ``temperature``. A base example whose content
    hash equals another's is not treated as a negative for it (masked with -inf). The loss is one
    scalar averaging the view1->view2 and view2->view1 cross-entropy directions.
    """
    if view1.ndim != 2 or view2.shape != view1.shape:
        raise ValueError("both views must share [batch, width]")
    count, width = view1.shape
    if count < 2 or width < 1:
        raise ValueError("contrastive loss needs at least two examples and one dimension")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if len(content_hashes) != count:
        raise ValueError("one content hash is required per base example")

    normalized1 = l2_normalize(view1)  # already normalized in the encoder path; idempotent
    normalized2 = l2_normalize(view2)
    logits = (normalized1 @ normalized2.transpose(0, 1)) / float(temperature)
    logits = logits.float()
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite cosine logits")

    allowed = duplicate_negative_mask(content_hashes)
    if not duplicate_negative_masking:
        allowed = torch.ones(count, count, dtype=torch.bool).fill_diagonal_(False)
    duplicate_pairs = int(
        ((torch.arange(count).unsqueeze(1) != torch.arange(count).unsqueeze(0)) & ~allowed).sum()
    )
    if not allowed.any():
        raise ValueError("no effective negatives remain after duplicate-negative masking")

    keep = torch.eye(count, dtype=torch.bool, device=logits.device) | allowed.to(logits.device)
    masked_logits = logits.masked_fill(~keep, float("-inf"))
    labels = torch.arange(count, device=logits.device)
    row_loss = functional.cross_entropy(masked_logits, labels)
    column_loss = functional.cross_entropy(masked_logits.transpose(0, 1), labels)
    loss = 0.5 * (row_loss + column_loss)
    if not torch.isfinite(loss):
        raise ValueError("non-finite contrastive loss")
    effective = allowed.sum(dim=1)
    return ContrastiveLossResult(
        loss=loss,
        row_loss=row_loss,
        column_loss=column_loss,
        logits=logits.detach(),
        allowed_negative_mask=allowed,
        effective_negatives=effective,
        duplicate_pairs_masked=duplicate_pairs,
    )


def round_mask_target(num_eligible: int, ratio: float) -> int:
    """Round half up (ratio * eligible_count); 0 means a no-corruption row."""
    if num_eligible < 0:
        raise ValueError("eligible count must be nonnegative")
    if not 0 < ratio < 1:
        raise ValueError("mask ratio must be in (0, 1)")
    return int(math.floor(ratio * num_eligible + 0.5))


def sample_span_view_mask(
    eligible_mask: Tensor,
    *,
    ratio: float,
    mean_span_length: int = 3,
    max_span_length: int = 5,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample a contiguous span corruption mask restricted to eligible content tokens.

    The number of selected positions is round(ratio * number_of_eligible_tokens) (half up).
    An empty mask is returned for rows whose rounded target is zero; such rows are skipped by
    the SC-MASK trainer as no-corruption rows. A target covering every eligible token is
    rejected (all-masked guard) because pooling would have no visible content token.
    """
    if eligible_mask.ndim != 1 or eligible_mask.dtype != torch.bool:
        raise ValueError("eligible_mask must be a 1-D boolean tensor")
    if mean_span_length < 1 or max_span_length < 1:
        raise ValueError("span lengths must be positive")
    if mean_span_length > max_span_length:
        raise ValueError("mean span length must not exceed max span length")
    length = int(eligible_mask.shape[0])
    eligible_indices = torch.nonzero(eligible_mask, as_tuple=False).squeeze(-1)
    eligible_count = int(eligible_indices.numel())
    selected = torch.zeros(length, dtype=torch.bool)
    target = round_mask_target(eligible_count, ratio)
    if target == 0:
        return selected
    if target >= eligible_count:
        raise ValueError("view corruption would mask all eligible tokens (all-masked guard)")

    masked = 0
    attempts = 0
    p = 1.0 / float(max(1, mean_span_length))
    while masked < target and attempts < max(50, eligible_count * 10):
        attempts += 1
        available = eligible_mask & ~selected
        available_indices = torch.nonzero(available, as_tuple=False).squeeze(-1)
        if available_indices.numel() == 0:
            break
        pick = int(
            torch.randint(0, int(available_indices.numel()), (1,), generator=generator).item()
        )
        start = int(available_indices[pick].item())
        u = float(torch.rand(1, generator=generator).item())
        u = max(1e-7, min(1.0 - 1e-7, u))
        sampled = int(math.floor(math.log(1.0 - u) / math.log(1.0 - p))) + 1
        span = max(1, min(sampled, max_span_length, target - masked))
        for step in range(span):
            position = start + step
            if position >= length:
                break
            if not bool(eligible_mask[position].item()) or bool(selected[position].item()):
                break
            selected[position] = True
            masked += 1
            if masked >= target:
                break
    if masked < target:
        remaining = torch.nonzero(eligible_mask & ~selected, as_tuple=False).squeeze(-1)
        need = min(target - masked, int(remaining.numel()))
        if need > 0:
            order = torch.randperm(int(remaining.numel()), generator=generator)[:need]
            selected[remaining[order]] = True
            masked += need
    if masked != target or bool((selected & ~eligible_mask).any()):
        raise ValueError("span mask sampler failed eligibility or target invariants")
    return selected


def pool_view_embedding(
    hidden_states: Tensor,
    view_pool_mask: Tensor,
    clean_input_ids: Tensor,
    *,
    attention_mask: Tensor,
    special_token_ids: Sequence[int],
    eps: float = 1e-8,
) -> Tensor:
    """Masked mean pooling over visible, non-corrupted, non-special tokens; returns unit vectors."""
    if hidden_states.ndim != 3 or view_pool_mask.shape != hidden_states.shape[:2]:
        raise ValueError("hidden states and view_pool_mask shapes do not align")
    if (
        clean_input_ids.shape != view_pool_mask.shape
        or attention_mask.shape != view_pool_mask.shape
    ):
        raise ValueError("view pooling tensors must share [batch, length]")
    if view_pool_mask.dtype != torch.bool or attention_mask.dtype != torch.bool:
        raise ValueError("view pooling and attention masks must be boolean")
    if (view_pool_mask & ~attention_mask).any():
        raise ValueError("view pooling mask touches padding")
    specials = torch.tensor(
        tuple(int(item) for item in special_token_ids),
        dtype=clean_input_ids.dtype,
        device=clean_input_ids.device,
    )
    visible = view_pool_mask & ~torch.isin(clean_input_ids, specials)
    if not bool(visible.any(dim=1).all()):
        raise ValueError(
            "view pooling mask leaves no visible content token (all content masked or specials)"
        )
    if not torch.isfinite(hidden_states[visible]).all():
        raise ValueError("non-finite hidden state at a pooled position")
    pooled = masked_mean_pooling(
        hidden_states, view_pool_mask, clean_input_ids, [int(item) for item in special_token_ids]
    )
    if not torch.isfinite(pooled).all():
        raise ValueError("non-finite pooled vector")
    return l2_normalize(pooled, eps=eps)


def derive_seed(base_seed: int, step_index: int, view_index: int, tag: str) -> int:
    payload = f"{base_seed}:{step_index}:{view_index}:{tag}".encode("ascii")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


@contextmanager
def _independent_torch_seed(seed: int, device: torch.device) -> Iterator[None]:
    devices: list[int] = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        yield


class ContrastiveTrainer:
    def __init__(self, config: ExperimentConfig, device: str | torch.device | None = None) -> None:
        if config.objective.kind != "contrastive":
            raise ValueError("ContrastiveTrainer requires objective.kind == 'contrastive'")
        self.config = config
        self.device = torch.device(device or config.run.device)
        torch.manual_seed(config.run.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.run.seed)
        self.student = SmallEncoder(config.model).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=config.optimizer.learning_rate,
            betas=config.optimizer.betas,
            weight_decay=config.optimizer.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._schedule_scale)
        self.counters = ContrastiveCounters()
        self.attempts = 0

    def _schedule_scale(self, update: int) -> float:
        warmup, maximum = self.config.optimizer.warmup_updates, self.config.optimizer.max_updates
        if warmup and update < warmup:
            return (update + 1) / warmup
        return max(0.0, (maximum - update) / max(1, maximum - warmup))

    def _validate_batch(self, batch: ContrastiveBatch) -> tuple[Tensor, Tensor, tuple[str, ...]]:
        ids = batch.input_ids.to(self.device)
        attention = batch.attention_mask.to(self.device)
        if ids.dtype != torch.long or attention.dtype != torch.bool:
            raise ValueError("input_ids must be int64 and attention_mask boolean")
        if ids.ndim != 2 or ids.shape[0] < 2 or ids.shape[1] == 0:
            raise ValueError("logical batch must be nonempty [batch>=2, length]")
        if attention.shape != ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        if not bool(attention.any(dim=1).all()):
            raise ValueError("every base span must contain at least one valid token")
        if int(ids.min().item()) < 0 or int(ids.max().item()) >= self.config.model.vocab_size:
            raise ValueError("input_ids outside configured vocabulary")
        hashes = tuple(batch.content_hashes)
        if len(hashes) != ids.shape[0]:
            raise ValueError("one content hash is required per base span")
        return ids, attention, hashes

    def _corruption_masks(
        self, ids: Tensor, attention: Tensor, step_index: int
    ) -> tuple[Tensor, Tensor]:
        count, length = ids.shape
        empty = torch.zeros((count, length), dtype=torch.bool)
        arm = self.config.contrastive.arm
        if arm == "sc_drop":
            return empty, empty.clone()
        specials = torch.tensor(
            tuple(int(item) for item in self.config.model.special_token_ids), dtype=ids.dtype
        )
        ids_cpu = ids.detach().cpu()
        eligible = attention.detach().cpu() & ~torch.isin(ids_cpu, specials)
        masks: list[Tensor] = []
        for view_index in range(2):
            generator = torch.Generator()
            generator.manual_seed(
                derive_seed(self.config.run.seed, step_index, view_index, "span_mask")
            )
            rows = [
                sample_span_view_mask(
                    row_eligible,
                    ratio=self.config.contrastive.mask_ratio,
                    mean_span_length=self.config.contrastive.mask_mean_span_length,
                    max_span_length=self.config.contrastive.mask_max_span_length,
                    generator=generator,
                )
                for row_eligible in eligible
            ]
            masks.append(torch.stack(rows, dim=0))
        return masks[0].to(self.device), masks[1].to(self.device)

    def encode_views(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        corruption_masks: tuple[Tensor, Tensor],
        *,
        step_index: int,
        training: bool = True,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
        """Encode two views with independent dropout streams; return unit vectors and masks."""
        ids = input_ids.to(self.device)
        attention = attention_mask.to(self.device)
        specials = torch.tensor(
            tuple(int(item) for item in self.config.model.special_token_ids),
            dtype=ids.dtype,
            device=self.device,
        )
        special_mask = torch.isin(ids, specials)
        self.student.train(training)
        context = torch.enable_grad() if training else torch.no_grad()
        vectors: list[Tensor] = []
        pool_masks: list[Tensor] = []
        view_ids_list: list[Tensor] = []
        with context:
            for view_index in range(2):
                corruption = corruption_masks[view_index].to(self.device)
                if corruption.shape != ids.shape or corruption.dtype != torch.bool:
                    raise ValueError("corruption mask must be boolean [batch, length]")
                if bool((corruption & ~attention).any()) or bool((corruption & special_mask).any()):
                    raise ValueError("corruption mask touches padding or a special token")
                view_ids = ids.clone()
                view_ids[corruption] = int(self.config.mask.mask_token_id)
                pool_mask = attention & ~special_mask & ~corruption
                if not bool(pool_mask.any(dim=1).all()):
                    raise ValueError(
                        "view pooling mask leaves no visible content token (all-masked guard)"
                    )
                seed = derive_seed(self.config.run.seed, step_index, view_index, "dropout")
                with _independent_torch_seed(seed, self.device):
                    output = self.student(view_ids, attention)
                pooled = pool_view_embedding(
                    output.last_hidden_state,
                    pool_mask,
                    ids,
                    attention_mask=attention,
                    special_token_ids=self.config.model.special_token_ids,
                )
                vectors.append(pooled)
                pool_masks.append(pool_mask)
                view_ids_list.append(view_ids)
        return (
            vectors[0],
            vectors[1],
            (pool_masks[0], pool_masks[1]),
            (
                corruption_masks[0].to(self.device),
                corruption_masks[1].to(self.device),
            ),
        )

    def step(self, batch: ContrastiveBatch, training: bool = True) -> ContrastiveStepResult:
        ids, attention, hashes = self._validate_batch(batch)
        count = ids.shape[0]
        tokens = int(attention.sum().item())
        step_index = self.attempts
        mask1, mask2 = self._corruption_masks(ids, attention, step_index)
        mask1 = mask1.to(self.device)
        mask2 = mask2.to(self.device)
        if self.config.contrastive.arm == "sc_mask":
            active_mask = mask1.any(dim=1) & mask2.any(dim=1)
        else:
            active_mask = torch.ones(count, dtype=torch.bool, device=self.device)
        skipped = int((~active_mask).sum().item())
        active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        active_count = int(active_indices.numel())
        if active_count < 2:
            if training:
                self.counters.skipped_batches += 1
                self.counters.skipped_no_corruption_rows += skipped
                self.counters.base_spans_presented += count
                self.counters.nonpadding_tokens += tokens
                self.attempts += 1
            return ContrastiveStepResult(
                loss=None,
                updated=False,
                active_examples=active_count,
                skipped_no_corruption_rows=skipped,
                effective_negatives_min=0,
                effective_negatives_mean=0.0,
                effective_negatives_max=0,
                masked_positions_view1=0,
                masked_positions_view2=0,
                pooled_positions_view1=0,
                pooled_positions_view2=0,
                nonpadding_tokens=tokens,
            )

        active_ids = ids[active_indices]
        active_attention = attention[active_indices]
        active_hashes = tuple(hashes[int(index.item())] for index in active_indices)
        active_mask1 = mask1[active_indices]
        active_mask2 = mask2[active_indices]
        view1, view2, pool_masks, corruption = self.encode_views(
            active_ids,
            active_attention,
            (active_mask1, active_mask2),
            step_index=step_index,
            training=training,
        )
        outcome = symmetric_contrastive_loss(
            view1,
            view2,
            active_hashes,
            temperature=self.config.contrastive.temperature,
            duplicate_negative_masking=self.config.contrastive.duplicate_negative_masking,
        )
        if not torch.isfinite(outcome.loss):
            raise FloatingPointError("non-finite contrastive loss")
        effective = outcome.effective_negatives
        if training:
            self.optimizer.zero_grad(set_to_none=True)
            outcome.loss.backward()
            parameters = [item for group in self.optimizer.param_groups for item in group["params"]]
            if not all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in parameters
            ):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("non-finite gradients")
            torch.nn.utils.clip_grad_norm_(parameters, self.config.optimizer.grad_clip_norm)
            self.optimizer.step()
            self.scheduler.step()
            self.counters.updates += 1
            self.counters.nonpadding_tokens += tokens
            self.counters.base_spans_presented += count
            self.counters.active_spans += active_count
            self.counters.skipped_no_corruption_rows += skipped
            masked1 = int(corruption[0].sum().item())
            masked2 = int(corruption[1].sum().item())
            pooled1 = int(pool_masks[0].sum().item())
            pooled2 = int(pool_masks[1].sum().item())
            self.counters.masked_positions_view1 += masked1
            self.counters.masked_positions_view2 += masked2
            self.counters.pooled_positions_view1 += pooled1
            self.counters.pooled_positions_view2 += pooled2
            self.attempts += 1
        else:
            masked1 = int(corruption[0].sum().item())
            masked2 = int(corruption[1].sum().item())
            pooled1 = int(pool_masks[0].sum().item())
            pooled2 = int(pool_masks[1].sum().item())
        return ContrastiveStepResult(
            loss=float(outcome.loss.item()),
            updated=bool(training),
            active_examples=active_count,
            skipped_no_corruption_rows=skipped,
            effective_negatives_min=int(effective.min().item()),
            effective_negatives_mean=float(effective.float().mean().item()),
            effective_negatives_max=int(effective.max().item()),
            masked_positions_view1=masked1,
            masked_positions_view2=masked2,
            pooled_positions_view1=pooled1,
            pooled_positions_view2=pooled2,
            nonpadding_tokens=tokens,
            duplicate_positives_masked=int(outcome.duplicate_pairs_masked),
        )

    def checkpoint_state(self, data_state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return {
            "schema_version": CONTRASTIVE_CHECKPOINT_SCHEMA,
            "objective_kind": "contrastive",
            "config": self.config.to_dict(),
            "student": self.student.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "counters": asdict(self.counters),
            "attempts": self.attempts,
            "rng": torch.get_rng_state(),
            "data_state": dict(data_state) if data_state is not None else None,
        }

    def save_checkpoint(
        self, path: str | Path, data_state: Mapping[str, Any] | None = None
    ) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(self.checkpoint_state(data_state), temporary)
        temporary.replace(destination)

    def load_checkpoint(self, path: str | Path) -> Mapping[str, Any] | None:
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        if state.get("schema_version") != CONTRASTIVE_CHECKPOINT_SCHEMA:
            raise ValueError("unsupported contrastive checkpoint schema")
        if state.get("objective_kind") != "contrastive":
            raise ValueError("checkpoint is not a contrastive run")
        stored = state.get("config") or {}
        if _contrastive_resume_semantics(stored) != _contrastive_resume_semantics(
            self.config.to_dict()
        ):
            raise ValueError("checkpoint config is incompatible with this trainer")
        self.student.load_state_dict(state["student"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.counters = ContrastiveCounters(**state["counters"])
        self.attempts = int(state["attempts"])
        if "rng" in state:
            torch.set_rng_state(state["rng"].detach().cpu())
        return state["data_state"]

    def export_student(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": EXPORT_SCHEMA,
                "model_config": asdict(self.config.model),
                "student": self.student.state_dict(),
            },
            destination,
        )


def _contrastive_resume_semantics(config: Mapping[str, Any]) -> dict[str, Any]:
    model = dict(config.get("model") or {})
    objective = dict(config.get("objective") or {})
    contrastive = dict(config.get("contrastive") or {})
    run = dict(config.get("run") or {})
    return {
        "model": {
            key: model.get(key)
            for key in ("vocab_size", "max_length", "width", "layers", "heads", "ffn_width")
        },
        "objective_kind": objective.get("kind"),
        "contrastive": contrastive,
        "seed": run.get("seed"),
    }
