"""Ordered sentence-span stream, exact duplicate removal and logical batching (Track C).

The contrastive arms share one ordered base-span stream. Each base span is a clean tokenized
row with a boolean attention mask. Exact duplicate token sequences are removed in stream order
and both stream hashes are recorded. Two-view corruption is independent of this module.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class ContrastiveExample:
    input_ids: Tensor
    attention_mask: Tensor
    content_hash: str


@dataclass(frozen=True)
class ContrastiveBatch:
    input_ids: Tensor
    attention_mask: Tensor
    content_hashes: tuple[str, ...]


def row_content_hash(input_ids: Tensor, attention_mask: Tensor) -> str:
    """Stable hash of the exact valid token-id sequence (special tokens included)."""
    if input_ids.ndim != 1 or attention_mask.shape != input_ids.shape:
        raise ValueError("rows must be matching 1-D tensors")
    if attention_mask.dtype != torch.bool:
        raise ValueError("attention_mask must be boolean")
    tokens = [int(item) for item in input_ids[attention_mask].tolist()]
    payload = json.dumps(tokens, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def stream_sha256(examples: Sequence[ContrastiveExample]) -> str:
    hasher = hashlib.sha256()
    for example in examples:
        hasher.update(example.content_hash.encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _has_content_tokens(input_ids: Tensor, attention_mask: Tensor, special_ids: Tensor) -> bool:
    eligible = attention_mask & ~torch.isin(input_ids, special_ids)
    return bool(eligible.any())


def _examples_from_rows(
    ids_rows: Iterable[Tensor],
    attention_rows: Iterable[Tensor],
    special_ids: Tensor,
) -> tuple[list[ContrastiveExample], dict[str, int]]:
    examples: list[ContrastiveExample] = []
    skipped_no_content_rows = 0
    for input_ids, attention_mask in zip(ids_rows, attention_rows, strict=True):
        if not _has_content_tokens(input_ids, attention_mask, special_ids):
            skipped_no_content_rows += 1
            continue
        examples.append(
            ContrastiveExample(
                input_ids=input_ids.to(torch.long),
                attention_mask=attention_mask.to(torch.bool),
                content_hash=row_content_hash(input_ids, attention_mask),
            )
        )
    return examples, {
        "rows_with_content": len(examples),
        "skipped_no_content_rows": skipped_no_content_rows,
    }


def examples_from_texts(
    texts: Sequence[str],
    tokenizer: Any,
    *,
    max_length: int,
    special_token_ids: Sequence[int],
) -> tuple[list[ContrastiveExample], dict[str, int]]:
    """Tokenize an ordered text stream with a BERT-style tokenizer (or a test double)."""
    specials = torch.tensor(tuple(int(item) for item in special_token_ids), dtype=torch.long)
    ids_rows: list[Tensor] = []
    attention_rows: list[Tensor] = []
    skipped_empty_texts = 0
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            skipped_empty_texts += 1
            continue
        encoding = tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids_rows.append(encoding["input_ids"].squeeze(0))
        attention_rows.append(encoding["attention_mask"].squeeze(0).bool())
    examples, stats = _examples_from_rows(ids_rows, attention_rows, specials)
    stats["skipped_empty_texts"] = skipped_empty_texts
    return examples, stats


def examples_from_artifact(
    path: str | Path,
    *,
    special_token_ids: Sequence[int],
) -> tuple[list[ContrastiveExample], dict[str, Any]]:
    """Read clean rows from an existing tokenized batch artifact (list[dict] or batched dict)."""
    source_path = Path(path)
    payload = torch.load(source_path, map_location="cpu", weights_only=True)
    batches: list[dict[str, Tensor]]
    if isinstance(payload, list) and payload and all(isinstance(item, dict) for item in payload):
        batches = payload
    elif isinstance(payload, dict) and "input_ids" in payload and "attention_mask" in payload:
        batches = [{"input_ids": payload["input_ids"], "attention_mask": payload["attention_mask"]}]
    elif isinstance(payload, dict) and isinstance(payload.get("batches"), list):
        batches = payload["batches"]
    else:
        raise ValueError(
            "artifact must be a list[dict] of batches or a dict with input_ids/attention_mask"
        )
    if not batches or not all(
        isinstance(item, dict) and "input_ids" in item and "attention_mask" in item
        for item in batches
    ):
        raise ValueError("every artifact batch needs input_ids and attention_mask")

    specials = torch.tensor(tuple(int(item) for item in special_token_ids), dtype=torch.long)
    ids_rows: list[Tensor] = []
    attention_rows: list[Tensor] = []
    for batch in batches:
        ids, attention = batch["input_ids"], batch["attention_mask"]
        if ids.ndim != 2 or attention.shape != ids.shape:
            raise ValueError("artifact input_ids/attention_mask must share [batch, length]")
        if ids.dtype != torch.long or attention.dtype != torch.bool:
            raise ValueError("artifact rows must be int64 ids and boolean attention masks")
        for row_ids, row_attention in zip(ids, attention, strict=True):
            ids_rows.append(row_ids)
            attention_rows.append(row_attention)
    examples, stats = _examples_from_rows(ids_rows, attention_rows, specials)
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    metadata: dict[str, Any] = {
        **stats,
        "kind": "artifact",
        "path": str(source_path),
        "artifact_sha256": digest,
    }
    return examples, metadata


def remove_exact_duplicates(
    examples: Sequence[ContrastiveExample],
) -> tuple[list[ContrastiveExample], dict[str, int]]:
    """Remove exact duplicate token sequences, keeping the first occurrence in stream order."""
    seen: set[str] = set()
    unique: list[ContrastiveExample] = []
    duplicates_removed = 0
    for example in examples:
        if example.content_hash in seen:
            duplicates_removed += 1
            continue
        seen.add(example.content_hash)
        unique.append(example)
    return unique, {
        "input_rows": len(examples),
        "unique_rows": len(unique),
        "duplicates_removed": duplicates_removed,
    }


def _pad_examples(subset: Sequence[ContrastiveExample], pad_token_id: int) -> ContrastiveBatch:
    length = max(int(item.input_ids.shape[0]) for item in subset)
    ids_rows: list[Tensor] = []
    attention_rows: list[Tensor] = []
    for item in subset:
        size = int(item.input_ids.shape[0])
        if size == length:
            ids_rows.append(item.input_ids)
            attention_rows.append(item.attention_mask)
        else:
            ids = torch.full((length,), pad_token_id, dtype=torch.long)
            attention = torch.zeros(length, dtype=torch.bool)
            ids[:size] = item.input_ids
            attention[:size] = item.attention_mask
            ids_rows.append(ids)
            attention_rows.append(attention)
    return ContrastiveBatch(
        input_ids=torch.stack(ids_rows, dim=0),
        attention_mask=torch.stack(attention_rows, dim=0),
        content_hashes=tuple(item.content_hash for item in subset),
    )


def pack_logical_batches(
    examples: Sequence[ContrastiveExample],
    *,
    batch_size: int,
    pad_token_id: int = 0,
) -> tuple[list[ContrastiveBatch], dict[str, Any]]:
    """Build logical batches of base spans, merging/repacking a partial tail.

    Full batches hold ``batch_size`` examples. If a remainder exists and there is a preceding
    full batch, that full batch and the tail are merged and repacked into two balanced batches
    whose sizes differ by at most one (and are both <= batch_size). With fewer than two base
    spans no contrastive negatives exist and ValueError is raised.
    """
    if batch_size < 2:
        raise ValueError("logical batch size must be at least 2")
    if len(examples) < 2:
        raise ValueError("contrastive stream needs at least two unique base spans")

    chunks: list[list[ContrastiveExample]] = []
    full = len(examples) // batch_size
    for index in range(full):
        chunks.append(list(examples[index * batch_size : (index + 1) * batch_size]))
    tail = list(examples[full * batch_size :])
    tail_repacked = False
    if tail:
        if chunks:
            combined = chunks.pop() + tail
            first = len(combined) // 2
            chunks.append(combined[:first])
            chunks.append(combined[first:])
            tail_repacked = True
        else:
            chunks.append(tail)

    batches = [_pad_examples(chunk, pad_token_id) for chunk in chunks]
    sizes = [len(chunk) for chunk in chunks]
    # Exact duplicates were removed upstream, so every other base example is an eligible
    # negative. The trainer additionally audits duplicate-hash masking per logical step.
    effective = [max(0, size - 1) for size in sizes]
    audit: dict[str, Any] = {
        "logical_batch_size": batch_size,
        "base_spans": len(examples),
        "batch_count": len(batches),
        "batch_sizes": sizes,
        "tail_repacked": tail_repacked,
        "tail_size": len(tail),
        "effective_negatives_per_anchor": {
            "min": min(effective),
            "mean": sum(effective) / len(effective),
            "max": max(effective),
            "total": sum(effective),
        },
        "unique_content_hashes": len({item.content_hash for item in examples}),
    }
    return batches, audit


def build_stream_manifest(
    examples: Sequence[ContrastiveExample],
    *,
    ordered_sha256: str,
    source_stats: Mapping[str, Any],
) -> dict[str, Any]:
    unique_sha256 = stream_sha256(examples)
    return {
        **dict(source_stats),
        "ordered_stream_sha256": ordered_sha256,
        "deduplicated_stream_sha256": unique_sha256,
        "common_stream_sha256": ordered_sha256,
        "unique_base_spans": len(examples),
    }


@dataclass
class StatefulLogicalBatchStream:
    """Repeats logical batches in order, cycling epochs; advances only after commit()."""

    batches: list[ContrastiveBatch]
    epoch: int = 0
    position: int = 0
    _pending: bool = field(default=False, init=False)

    def _advance(self) -> None:
        self.position += 1
        if self.position >= len(self.batches):
            self.position = 0
            self.epoch += 1

    def __iter__(self) -> Iterator[ContrastiveBatch]:
        while True:
            if self._pending:
                self._advance()
                self._pending = False
            self._pending = True
            yield self.batches[self.position]

    def commit(self) -> None:
        if not self._pending:
            raise ValueError("cannot commit before processing a batch")
        self._pending = False
        self._advance()

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state: Mapping[str, int]) -> None:
        epoch, position = int(state["epoch"]), int(state["position"])
        if epoch < 0 or not 0 <= position < len(self.batches):
            raise ValueError("invalid logical batch stream position")
        self.epoch, self.position, self._pending = epoch, position, False
