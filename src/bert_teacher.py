"""Frozen BERT teacher loading and state fingerprints for Track A distillation."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from .config import BERT_TEACHER_MODES, TeacherConfig

if TYPE_CHECKING:
    from transformers import BertModel


def load_frozen_bert_teacher(settings: TeacherConfig, device: torch.device) -> BertModel:
    """Build the frozen BERT teacher described by ``settings`` on ``device``.

    ``bert_pretrained`` loads the pinned pretrained weights; ``bert_random`` re-creates the
    same BertConfig from scratch inside an isolated RNG seeded with ``settings.bert_seed``, so
    neither the student initialisation nor the training RNG stream is disturbed. Both branches
    disable the pooler and return an eval-mode, parameter-frozen encoder.
    """
    from transformers import BertConfig, BertModel

    if settings.mode not in BERT_TEACHER_MODES:
        raise ValueError(
            "load_frozen_bert_teacher requires teacher.mode 'bert_random' or 'bert_pretrained'"
        )
    if settings.bert_path is not None:
        source = settings.bert_path
        if not Path(source).is_dir():
            raise FileNotFoundError(f"local BERT teacher directory does not exist: {source}")
        revision: str | None = None
        local_only = True
    else:
        source = settings.bert_model
        revision = settings.bert_revision
        local_only = settings.bert_local_files_only

    if settings.mode == "bert_pretrained":
        model = BertModel.from_pretrained(
            source,
            revision=revision,
            local_files_only=local_only,
            add_pooling_layer=False,
        )
    else:
        bert_config = BertConfig.from_pretrained(
            source, revision=revision, local_files_only=local_only
        )
        python_state = random.getstate()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(settings.bert_seed)
                random.seed(settings.bert_seed)
                model = BertModel(bert_config, add_pooling_layer=False)
        finally:
            random.setstate(python_state)
    model = model.to(device)
    model.requires_grad_(False)
    model.eval()
    return model


def bert_state_digest(model: nn.Module) -> str:
    """Stable sha256 over sorted state_dict names, dtypes, shapes and raw bytes."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def bert_teacher_descriptor(settings: TeacherConfig, model: BertModel) -> dict[str, Any]:
    """JSON-serialisable provenance descriptor for the frozen BERT teacher."""
    config = model.config
    return {
        "mode": settings.mode,
        "model": settings.bert_model,
        "revision": settings.bert_revision,
        "path": settings.bert_path,
        "local_files_only": settings.bert_local_files_only or settings.bert_path is not None,
        "seed": settings.bert_seed if settings.mode == "bert_random" else None,
        "hidden_size": int(config.hidden_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "vocab_size": int(config.vocab_size),
        "add_pooling_layer": False,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "state_digest": bert_state_digest(model),
        "state_digest_algorithm": "sha256(sorted state_dict name/dtype/shape/bytes)",
    }
