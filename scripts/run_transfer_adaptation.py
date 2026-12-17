"""Locked low-label fine-tuning evaluation for the three-track study.

This runner adapts a student encoder to AG News (400 labels) or SST-2 (100 or 400 labels)
using the locked probe-fit rows from the transfer evaluation manifest and scores the task's
locked evaluation split. It is deliberately independent of the older hard-coded news
adaptation evidence: every input row, label, parquet file, tokenizer file and architecture
is verified against the supplied manifest and data root.

Training protocol matches the recorded AG News adaptation recipe: full fine-tuning of all
encoder weights plus a fresh linear classification head, AdamW (lr=3e-4, weight decay=0.01),
batch size 32, 5 epochs, fixed ``torch.randperm(seed)`` order per epoch, a head initialized
from an isolated ``torch.manual_seed(seed)`` stream, and a student encoder loaded from each
provided ``--start LABEL=PATH`` export or initialized untrained from the same seed. A start
path may contain ``{seed}`` and a start without a path, or with ``untrained`` as its path,
uses the same-seed untrained encoder. All smoke runs are CPU-correctness only and marked
``smoke-only`` in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypedDict

import torch
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ModelConfig
from src.evaluate import masked_mean_pooling
from src.model import SmallEncoder
from src.train import load_exported_student

BATCH_SIZE = 32
EPOCHS = 5
LR = 3e-4
WEIGHT_DECAY = 0.01
ALLOWED_SEEDS = (17, 43, 59)
ALLOWED_BUDGETS = (100, 400)
ALLOWED_TASKS = ("ag_news", "sst2")
TASK_CLASSES = {"ag_news": 4, "sst2": 2}
TASK_BUDGET_PER_CLASS: dict[str, dict[int, int]] = {
    "ag_news": {400: 100},
    "sst2": {100: 50, 400: 200},
}
SCHEMA_VERSION = 1
PACKAGE = "three-track-transfer-adaptation"
SMOKE_LABELS_PER_CLASS = 2
SMOKE_EPOCHS = 1
MANIFEST_NAME = "three-track-transfer-eval-v1"


@dataclass(frozen=True)
class AdaptationBatch:
    ids: Tensor
    mask: Tensor
    labels: Tensor


class FitCounts(TypedDict):
    updates: int
    train_label_presentations: int
    train_nonpadding_tokens: int


@dataclass(frozen=True)
class RowSplit:
    split: str
    row_ids: list[int]
    labels: list[int]
    texts: list[str]
    parquet_filename: str
    parquet_sha256: str

    def manifest(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "row_ids": self.row_ids,
            "labels": self.labels,
            "row_ids_sha256": json_digest(self.row_ids),
            "labels_sha256": json_digest(self.labels),
            "texts_sha256": json_digest(self.texts),
            "count": len(self.row_ids),
            "parquet_filename": self.parquet_filename,
            "parquet_sha256": self.parquet_sha256,
        }


@dataclass(frozen=True)
class TaskData:
    task: str
    num_classes: int
    probe_fit: RowSplit
    evaluation: RowSplit
    parquet_files: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class StartSpec:
    label: str
    path: str | None


@dataclass(frozen=True)
class ResolvedStart:
    label: str
    kind: str
    path: str | None
    sha256: str | None


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_digest(values: Any) -> str:
    """Hash a JSON value with the same serialization the locked manifest uses."""
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def canonical_digest(values: Any) -> str:
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def config_digest(config: ModelConfig) -> str:
    return canonical_digest(asdict(config))


def tensor_hash(tensors: Sequence[Tensor]) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((array.shape, array.dtype)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def labels_per_class(task: str, label_budget: int) -> int:
    if task not in TASK_BUDGET_PER_CLASS:
        raise ValueError(f"unsupported task {task!r}; expected one of {ALLOWED_TASKS}")
    budgets = TASK_BUDGET_PER_CLASS[task]
    if label_budget not in budgets:
        raise ValueError(
            f"{task} adaptation does not allow label budget {label_budget}; "
            f"allowed budgets are {sorted(budgets)}"
        )
    return budgets[label_budget]


def low_label_rows(
    ordered: Sequence[int],
    labels: Sequence[int],
    per_class: int,
    num_classes: int,
) -> list[int]:
    """Take the first k rows of each class without changing locked sample order."""
    if len(ordered) != len(labels):
        raise ValueError("ordered row IDs and labels must have the same length")
    if per_class <= 0 or num_classes < 2:
        raise ValueError("Require a positive quota and at least two classes")
    if len(set(ordered)) != len(ordered):
        raise ValueError("Require unique train row IDs")
    counts: Counter[int] = Counter()
    rows: list[int] = []
    for row, label in zip(ordered, labels, strict=True):
        if label not in range(num_classes):
            raise ValueError(f"Unexpected label {label} for {num_classes} classes")
        if counts[label] < per_class:
            rows.append(row)
            counts[label] += 1
    if any(counts[label] != per_class for label in range(num_classes)):
        raise ValueError(f"Cannot meet per-class quota {per_class}: {dict(counts)}")
    return rows


def select_low_label_rows(rows: RowSplit, per_class: int, num_classes: int) -> RowSplit:
    selected = low_label_rows(rows.row_ids, rows.labels, per_class, num_classes)
    lookup = {row: index for index, row in enumerate(rows.row_ids)}
    return RowSplit(
        split=rows.split,
        row_ids=selected,
        labels=[rows.labels[lookup[row]] for row in selected],
        texts=[rows.texts[lookup[row]] for row in selected],
        parquet_filename=rows.parquet_filename,
        parquet_sha256=rows.parquet_sha256,
    )


def classification_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
    num_classes: int,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score

    if len(labels) != len(predictions):
        raise ValueError("labels and predictions must have the same length")
    if not labels:
        raise ValueError("cannot score an empty prediction vector")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if any(label < 0 or label >= num_classes for label in labels):
        raise ValueError("labels outside [0, num_classes)")
    if any(prediction < 0 or prediction >= num_classes for prediction in predictions):
        raise ValueError("predictions outside [0, num_classes)")
    return {
        "n": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=list(range(num_classes)),
                average="macro",
                zero_division=0,
            )
        ),
    }


def parse_start(value: str) -> StartSpec:
    if "=" in value:
        label, raw_path = value.split("=", 1)
    else:
        label, raw_path = value, "untrained"
    label = label.strip()
    raw_path = raw_path.strip()
    if not label:
        raise ValueError("--start label must be nonempty")
    if raw_path.lower() in {"", "untrained", "random", "random-init"}:
        return StartSpec(label=label, path=None)
    return StartSpec(label=label, path=raw_path)


def parse_starts(values: Sequence[str]) -> list[StartSpec]:
    if not values:
        raise ValueError("at least one --start LABEL=PATH is required")
    starts = [parse_start(value) for value in values]
    labels = [start.label for start in starts]
    if len(set(labels)) != len(labels):
        raise ValueError("--start labels must be unique")
    return starts


def expand_start(spec: StartSpec, seed: int) -> ResolvedStart:
    if spec.path is None:
        return ResolvedStart(label=spec.label, kind="untrained", path=None, sha256=None)
    raw = spec.path.replace("{seed}", str(seed))
    path = Path(raw)
    if path.is_dir():
        candidate = path / "student.pt"
        if not candidate.is_file():
            raise FileNotFoundError(f"start directory has no student.pt: {path}")
        path = candidate
    if not path.is_file():
        raise FileNotFoundError(f"missing start export: {path}")
    return ResolvedStart(
        label=spec.label,
        kind="export",
        path=str(path.resolve()),
        sha256=sha256_file(path),
    )


def inspect_starts(
    starts: Sequence[StartSpec],
    seeds: Sequence[int],
) -> tuple[ModelConfig, dict[tuple[int, str], ResolvedStart], dict[str, ModelConfig]]:
    resolved: dict[tuple[int, str], ResolvedStart] = {}
    export_configs: dict[str, ModelConfig] = {}
    for seed in seeds:
        for spec in starts:
            item = expand_start(spec, seed)
            resolved[(seed, spec.label)] = item
            if item.kind == "export":
                assert item.path is not None
                if item.path not in export_configs:
                    export_configs[item.path] = load_exported_student(
                        item.path, device="cpu"
                    ).config
    if export_configs:
        values = list(export_configs.values())
        reference = values[0]
        for path, candidate in export_configs.items():
            if candidate != reference:
                raise ValueError(
                    f"start export architecture mismatch for {path}: {candidate} != {reference}"
                )
    else:
        reference = ModelConfig()
    return reference, resolved, export_configs


def _load_tokenizer_from_dir(tokenizer_dir: Path) -> Any:
    from transformers import BertTokenizerFast

    return BertTokenizerFast.from_pretrained(str(tokenizer_dir))


def verify_manifest(manifest: dict[str, Any]) -> None:
    if not isinstance(manifest, dict):
        raise ValueError("manifest root must be a JSON object")
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported transfer manifest schema_version")
    if manifest.get("name") != MANIFEST_NAME:
        raise ValueError("unexpected transfer manifest name")
    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ValueError("manifest tokenizer metadata is missing")
    if not isinstance(tokenizer.get("name"), str) or not isinstance(
        tokenizer.get("revision"), str
    ):
        raise ValueError("manifest tokenizer name/revision are missing")
    hashes = tokenizer.get("sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("manifest tokenizer hashes are missing")
    for name, expected in hashes.items():
        if (
            not isinstance(name, str)
            or not isinstance(expected, str)
            or len(expected) != 64
        ):
            raise ValueError("manifest tokenizer hashes must map filenames to sha256 hex")
    max_length = tokenizer.get("max_length")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 2:
        raise ValueError("manifest tokenizer max_length must be an integer >= 2")
    benchmarks = manifest.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        raise ValueError("manifest benchmarks are missing")


def load_verified_tokenizer(
    manifest: dict[str, Any],
    tokenizer_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    tokenizer_meta = manifest["tokenizer"]
    hashes: dict[str, str] = {}
    for name, expected in tokenizer_meta["sha256"].items():
        path = tokenizer_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing tokenizer file {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"tokenizer checksum mismatch for {name}: {actual}")
        hashes[name] = actual
    tokenizer = _load_tokenizer_from_dir(tokenizer_dir)
    info = {
        "name": tokenizer_meta["name"],
        "revision": tokenizer_meta["revision"],
        "sha256": hashes,
        "hash_verified": True,
        "local_dir": str(tokenizer_dir.resolve()),
        "max_length": int(tokenizer_meta["max_length"]),
    }
    return tokenizer, info


def assert_tokenizer_matches(
    tokenizer: Any,
    config: ModelConfig,
    tokenizer_meta: dict[str, Any],
) -> None:
    try:
        vocab_size = len(tokenizer)
    except TypeError as error:
        raise ValueError("tokenizer does not expose a vocabulary size") from error
    if vocab_size != config.vocab_size:
        raise ValueError(
            f"tokenizer vocabulary size {vocab_size} does not match model config "
            f"vocab_size {config.vocab_size}"
        )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id != config.pad_token_id:
        raise ValueError(
            f"tokenizer pad_token_id {pad_token_id} does not match model config "
            f"pad_token_id {config.pad_token_id}"
        )
    special_ids = getattr(tokenizer, "all_special_ids", None)
    if special_ids is None:
        raise ValueError("tokenizer does not expose all_special_ids")
    if {int(item) for item in special_ids} != set(config.special_token_ids):
        raise ValueError(
            f"tokenizer special ids {sorted(int(item) for item in special_ids)} do not match "
            f"model config special_token_ids {list(config.special_token_ids)}"
        )
    max_length = tokenizer_meta.get("max_length")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError("manifest tokenizer max_length must be an integer")
    if max_length != config.max_length:
        raise ValueError(
            f"manifest tokenizer max_length {max_length} does not match model config "
            f"max_length {config.max_length}"
        )


def _resolve_parquet(data_root: Path, entry: dict[str, Any]) -> Path:
    filename = entry.get("filename")
    if not isinstance(filename, str) or not filename:
        raise ValueError("manifest parquet entry is missing filename")
    path = data_root / filename
    if not path.is_file():
        raise FileNotFoundError(f"missing parquet file {path}")
    actual = sha256_file(path)
    if actual != entry.get("sha256"):
        raise ValueError(f"parquet checksum mismatch for {path}: {actual}")
    return path


def _read_parquet_rows(
    path: Path,
    columns: list[str],
    expected_rows: int,
) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=columns)
    if table.num_rows != expected_rows:
        raise ValueError(
            f"parquet row count mismatch for {path}: {table.num_rows} != {expected_rows}"
        )
    missing = [name for name in columns if name not in table.column_names]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return {name: table[name].to_pylist() for name in columns}


def _verify_index_meta(
    meta: dict[str, Any],
    name: str,
    num_classes: int,
    expected_rows: int,
) -> tuple[list[int], list[int]]:
    if "row_ids" not in meta or "labels" not in meta:
        raise ValueError(f"{name} is missing row_ids or labels")
    row_ids = [int(item) for item in meta["row_ids"]]
    labels = [int(item) for item in meta["labels"]]
    if len(row_ids) != len(labels):
        raise ValueError(f"{name} row/label length mismatch")
    if len(set(row_ids)) != len(row_ids):
        raise ValueError(f"{name} row IDs are not unique")
    if "used" in meta and int(meta["used"]) != len(row_ids):
        raise ValueError(f"{name} used count mismatch")
    if json_digest(row_ids) != meta.get("row_ids_sha256"):
        raise ValueError(f"{name} row_ids_sha256 mismatch")
    if json_digest(labels) != meta.get("labels_sha256"):
        raise ValueError(f"{name} labels_sha256 mismatch")
    if any(row_id < 0 or row_id >= expected_rows for row_id in row_ids):
        raise ValueError(f"{name} row ID out of range")
    if any(label < 0 or label >= num_classes for label in labels):
        raise ValueError(f"{name} label outside [0, {num_classes})")
    return row_ids, labels


def load_task_data(
    manifest: dict[str, Any],
    data_root: Path,
    task: str,
) -> TaskData:
    if task not in ALLOWED_TASKS:
        raise ValueError(f"unsupported task {task!r}; expected one of {ALLOWED_TASKS}")
    benchmarks = manifest.get("benchmarks")
    if not isinstance(benchmarks, dict) or task not in benchmarks:
        raise ValueError(f"manifest does not contain benchmark {task!r}")
    benchmark = benchmarks[task]
    if not isinstance(benchmark, dict) or benchmark.get("task") != "classification":
        raise ValueError(f"{task} is not a classification benchmark")
    label_names = benchmark.get("label_names")
    num_classes = TASK_CLASSES[task]
    if not isinstance(label_names, list) or len(label_names) != num_classes:
        raise ValueError(f"{task} manifest must define {num_classes} label names")
    text_fields = benchmark.get("text_fields")
    if (
        not isinstance(text_fields, list)
        or len(text_fields) != 1
        or not isinstance(text_fields[0], str)
    ):
        raise ValueError(f"{task} requires exactly one text field")
    text_field = text_fields[0]
    label_field = benchmark.get("label_field")
    if not isinstance(label_field, str) or not label_field:
        raise ValueError(f"{task} manifest is missing label_field")
    fit_meta = benchmark.get("probe_fit")
    eval_meta = benchmark.get("evaluation")
    if not isinstance(fit_meta, dict) or not isinstance(eval_meta, dict):
        raise ValueError(f"{task} manifest is missing probe_fit or evaluation")
    fit_split = fit_meta.get("split")
    eval_split = eval_meta.get("split")
    if not isinstance(fit_split, str) or not isinstance(eval_split, str):
        raise ValueError(f"{task} probe_fit/evaluation split names are missing")
    if fit_split == eval_split:
        raise ValueError(f"{task} probe_fit and evaluation share a split")
    parquet_entries = benchmark.get("parquet")
    if not isinstance(parquet_entries, dict):
        raise ValueError(f"{task} manifest parquet entries are missing")
    for split in (fit_split, eval_split):
        if split not in parquet_entries or not isinstance(parquet_entries[split], dict):
            raise ValueError(f"{task} manifest has no parquet entry for split {split}")

    def load_split(
        split: str,
        entry: dict[str, Any],
        meta: dict[str, Any],
        name: str,
    ) -> RowSplit:
        path = _resolve_parquet(data_root, entry)
        expected_rows = int(entry["rows"])
        rows = _read_parquet_rows(path, [text_field, label_field], expected_rows)
        row_ids, labels = _verify_index_meta(meta, name, num_classes, expected_rows)
        texts = [str(rows[text_field][index]) for index in row_ids]
        parquet_labels = [int(rows[label_field][index]) for index in row_ids]
        if parquet_labels != labels:
            raise ValueError(f"{name} labels mismatch parquet")
        if json_digest(texts) != meta.get("texts_sha256"):
            raise ValueError(f"{name} texts_sha256 mismatch")
        return RowSplit(
            split=split,
            row_ids=row_ids,
            labels=labels,
            texts=texts,
            parquet_filename=str(entry["filename"]),
            parquet_sha256=str(entry["sha256"]),
        )

    probe_fit = load_split(fit_split, parquet_entries[fit_split], fit_meta, f"{task} probe_fit")
    evaluation = load_split(
        eval_split, parquet_entries[eval_split], eval_meta, f"{task} evaluation"
    )
    if set(probe_fit.texts) & set(evaluation.texts):
        raise ValueError(f"{task} probe_fit and evaluation texts overlap")
    parquet_files = {
        fit_split: {
            "filename": probe_fit.parquet_filename,
            "path": str((data_root / probe_fit.parquet_filename).resolve()),
            "sha256": probe_fit.parquet_sha256,
        },
        eval_split: {
            "filename": evaluation.parquet_filename,
            "path": str((data_root / evaluation.parquet_filename).resolve()),
            "sha256": evaluation.parquet_sha256,
        },
    }
    return TaskData(
        task=task,
        num_classes=num_classes,
        probe_fit=probe_fit,
        evaluation=evaluation,
        parquet_files=parquet_files,
    )


def make_head(width: int, num_classes: int, seed: int) -> nn.Linear:
    """Create a head on a per-seed stream without advancing the global RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Linear(width, num_classes)


def build_untrained_encoder(config: ModelConfig, seed: int) -> SmallEncoder:
    torch.manual_seed(seed)
    return SmallEncoder(config)


class TransferClassifier(nn.Module):
    def __init__(self, encoder: SmallEncoder, head: nn.Linear, special_ids: Sequence[int]) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.special_ids = [int(item) for item in special_ids]

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        features = self.encoder(ids, mask).last_hidden_state
        return self.head(masked_mean_pooling(features, mask, ids, self.special_ids))


def make_batch_order(
    size: int,
    *,
    epochs: int,
    seed: int,
    batch_size: int = BATCH_SIZE,
) -> list[Tensor]:
    if size < 1 or epochs < 1 or batch_size < 1:
        raise ValueError("size, epochs and batch_size must be positive")
    generator = torch.Generator().manual_seed(seed)
    order: list[Tensor] = []
    for _ in range(epochs):
        permutation = torch.randperm(size, generator=generator)
        order.extend(permutation.split(batch_size))
    return order


def describe_order(row_ids: Sequence[int], order: Sequence[Tensor]) -> dict[str, Any]:
    batches = [[row_ids[int(index)] for index in batch.tolist()] for batch in order]
    return {
        "batches": batches,
        "batch_count": len(batches),
        "batches_sha256": json_digest(batches),
        "ordered_row_ids": [row_id for batch in batches for row_id in batch],
        "ordered_row_ids_sha256": json_digest(
            [row_id for batch in batches for row_id in batch]
        ),
    }


def encode_rows(
    tokenizer: Any,
    rows: RowSplit,
    *,
    max_length: int,
    device: torch.device,
) -> AdaptationBatch:
    if not rows.texts:
        raise ValueError("cannot encode an empty row split")
    encoded = tokenizer(
        rows.texts,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="pt",
    )
    ids = encoded["input_ids"]
    mask = encoded["attention_mask"]
    if not isinstance(ids, Tensor) or not isinstance(mask, Tensor):
        raise ValueError("tokenizer must return torch tensors")
    if ids.shape != mask.shape or ids.shape[0] != len(rows.texts):
        raise ValueError("tokenizer output shape does not match the row split")
    ids = ids.long()
    mask = mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("each example must contain at least one valid token")
    labels = torch.tensor(rows.labels, dtype=torch.long)
    if labels.shape[0] != ids.shape[0]:
        raise ValueError("label count does not match tokenized rows")
    return AdaptationBatch(
        ids=ids.to(device),
        mask=mask.to(device),
        labels=labels.to(device),
    )


def fit(
    model: TransferClassifier,
    train: AdaptationBatch,
    order: Sequence[Tensor],
) -> FitCounts:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    presentations = 0
    tokens = 0
    device = train.ids.device
    for step, indices in enumerate(order, start=1):
        optimizer.zero_grad(set_to_none=True)
        index = indices.to(device)
        mask = train.mask[index]
        logits = model(train.ids[index], mask)
        loss = nn.functional.cross_entropy(logits, train.labels[index])
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite adaptation loss at step {step}")
        loss.backward()
        optimizer.step()
        presentations += int(indices.numel())
        tokens += int(mask.sum().item())
    return {
        "updates": len(order),
        "train_label_presentations": presentations,
        "train_nonpadding_tokens": tokens,
    }


@torch.inference_mode()
def predict(
    model: TransferClassifier,
    rows: AdaptationBatch,
    batch_size: int = BATCH_SIZE,
) -> list[int]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    predictions: list[int] = []
    for start in range(0, rows.ids.shape[0], batch_size):
        stop = start + batch_size
        logits = model(rows.ids[start:stop], rows.mask[start:stop])
        predictions.extend(int(item) for item in logits.argmax(dim=-1).tolist())
    if len(predictions) != rows.ids.shape[0]:
        raise ValueError("prediction count does not match evaluation rows")
    return predictions


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    raise ValueError(f"unsupported device {name!r}; expected 'cpu' or 'cuda'")


def output_paths(out: Path) -> tuple[Path, Path]:
    """Interpret --out as a directory or a .json report path."""
    if out.exists() and out.is_dir():
        return out, out / "transfer_adaptation.json"
    if out.suffix.lower() == ".json":
        return out.parent, out
    return out, out / "transfer_adaptation.json"


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def safe_label(label: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in label)


def save_adapted_artifact(
    path: Path,
    model: TransferClassifier,
    config: ModelConfig,
    metadata: dict[str, Any],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_config": asdict(config),
        "student": {
            name: value.detach().cpu() for name, value in model.encoder.state_dict().items()
        },
        "classifier": {
            name: value.detach().cpu() for name, value in model.head.state_dict().items()
        },
        **metadata,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return sha256_file(path)


def _resume_existing(
    report_path: Path,
    identity: dict[str, Any],
    *,
    protocol: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]] | None:
    if not report_path.is_file():
        return None
    existing = json.loads(report_path.read_text(encoding="utf-8"))
    if existing.get("schema_version") != SCHEMA_VERSION or existing.get("package") != PACKAGE:
        raise ValueError("cannot resume a report with different schema/package")
    failures = [
        key
        for key, expected in identity.items()
        if existing.get("resume_identity", {}).get(key) != expected
    ]
    if existing.get("resume_identity") != identity:
        raise ValueError(f"resume report incompatible fields: {failures or ['identity']}")
    if existing.get("protocol") != protocol:
        raise ValueError("resume report protocol differs from this runner")
    runs = existing.get("runs")
    if not isinstance(runs, list) or not all(isinstance(row, dict) for row in runs):
        raise ValueError("resume report has malformed runs")
    batch_orders = existing.get("batch_orders")
    if not isinstance(batch_orders, dict):
        raise ValueError("resume report has malformed batch_orders")
    return runs, batch_orders, existing


def run_adaptation(args: Any) -> dict[str, Any]:
    started = time.perf_counter()
    manifest_path = Path(args.manifest)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    verify_manifest(manifest)
    task = str(args.task)
    if task not in ALLOWED_TASKS:
        raise ValueError(f"unsupported task {task!r}; expected one of {ALLOWED_TASKS}")
    label_budget = int(args.label_budget)
    per_class = labels_per_class(task, label_budget)
    num_classes = TASK_CLASSES[task]
    smoke = bool(getattr(args, "smoke", False))
    seeds_arg = getattr(args, "seed", None)
    seeds = [int(item) for item in seeds_arg] if seeds_arg else list(ALLOWED_SEEDS)
    if not seeds:
        raise ValueError("at least one --seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seed values must be unique")
    for seed in seeds:
        if seed not in ALLOWED_SEEDS:
            raise ValueError(f"unsupported seed {seed}; allowed seeds are {ALLOWED_SEEDS}")
    starts = parse_starts(list(getattr(args, "start", None) or []))
    device = resolve_device(str(args.device))
    data_root = Path(args.data_root)
    tokenizer_arg = getattr(args, "tokenizer_dir", None)
    tokenizer_dir = Path(tokenizer_arg) if tokenizer_arg else data_root / "tokenizer"
    out_dir, report_path = output_paths(Path(args.out))
    out_dir.mkdir(parents=True, exist_ok=True)

    task_data = load_task_data(manifest, data_root, task)
    selected_per_class = SMOKE_LABELS_PER_CLASS if smoke else per_class
    epochs = SMOKE_EPOCHS if smoke else EPOCHS
    train_rows = select_low_label_rows(task_data.probe_fit, selected_per_class, num_classes)
    if len(train_rows.row_ids) != selected_per_class * num_classes:
        raise ValueError("label selection does not match the balanced quota")
    if set(train_rows.texts) & set(task_data.evaluation.texts):
        raise ValueError(f"{task} selected training texts overlap evaluation texts")

    tokenizer, tokenizer_info = load_verified_tokenizer(manifest, tokenizer_dir)
    config, resolved_starts, _ = inspect_starts(starts, seeds)
    assert_tokenizer_matches(tokenizer, config, manifest["tokenizer"])
    config_sha = config_digest(config)

    file_hashes = {
        "parquet": {
            split: {"filename": entry["filename"], "sha256": entry["sha256"]}
            for split, entry in task_data.parquet_files.items()
        },
        "tokenizer": dict(tokenizer_info["sha256"]),
    }
    data_root_sha = canonical_digest(file_hashes)
    protocol = {
        "optimizer": "AdamW",
        "schedule": "constant",
        "learning_rate": LR,
        "final_learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "epochs": epochs,
        "loss": "cross entropy",
        "precision": "fp32",
        "full_finetune": True,
        "pooling": "final-layer mean excluding padding and all special tokens",
        "head_init": "isolated torch.manual_seed(seed) before head creation",
        "encoder_init": (
            "provided student export per start; untrained starts use "
            "torch.manual_seed(seed) + SmallEncoder(config)"
        ),
        "batch_order": (
            "one torch.Generator(seed); torch.randperm(size) per epoch; batch size 32"
        ),
        "evaluation": "after fixed epochs only; no test-driven model selection",
        "token_count": "attention_mask True, including BERT CLS and SEP",
    }
    identity = {
        "task": task,
        "label_budget": label_budget,
        "smoke": smoke,
        "labels_per_class": selected_per_class,
        "num_classes": num_classes,
        "epochs": epochs,
        "seeds": seeds,
        "start_labels": [spec.label for spec in starts],
        "manifest_sha256": manifest_sha,
        "data_root_sha256": data_root_sha,
        "model_config_sha256": config_sha,
        "tokenizer_sha256": tokenizer_info["sha256"],
        "adaptation_row_ids_sha256": json_digest(train_rows.row_ids),
        "adaptation_labels_sha256": json_digest(train_rows.labels),
    }

    resume_flag = bool(getattr(args, "resume", False))
    resumed = _resume_existing(report_path, identity, protocol=protocol) if resume_flag else None
    existing_runs: list[dict[str, Any]] = []
    existing_batch_orders: dict[str, Any] = {}
    if resumed is not None:
        existing_runs, existing_batch_orders_raw, _ = resumed
        existing_batch_orders = {
            str(seed): dict(value)
            for seed, value in existing_batch_orders_raw.items()
            if isinstance(value, dict)
        }
    existing_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for row in existing_runs:
        key = (int(row["seed"]), str(row["start_label"]))
        if key in existing_by_key:
            raise ValueError(f"duplicate run key in resumed report: {key}")
        existing_by_key[key] = row

    start_records = []
    for seed in seeds:
        for spec in starts:
            item = resolved_starts[(seed, spec.label)]
            start_records.append(
                {
                    "seed": seed,
                    "label": spec.label,
                    "kind": item.kind,
                    "path": item.path,
                    "sha256": item.sha256,
                    "config_sha256": config_sha,
                }
            )

    class_counts = Counter(train_rows.labels)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "package": PACKAGE,
        "status": "running",
        "smoke_only": smoke,
        "not_a_research_result": smoke,
        "task": task,
        "label_budget": label_budget,
        "labels_per_class": selected_per_class,
        "labels_used": len(train_rows.row_ids),
        "num_classes": num_classes,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "provenance": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "argv": sys.argv,
        },
        "manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": manifest_sha,
            "name": manifest.get("name"),
            "schema_version": manifest.get("schema_version"),
            "expected_counts": manifest.get("expected_counts"),
        },
        "data_root": {
            "path": str(data_root.resolve()),
            "tokenizer_dir": str(tokenizer_dir.resolve()),
            "files": file_hashes,
            "sha256": data_root_sha,
        },
        "tokenizer": tokenizer_info,
        "model_config": {"config": asdict(config), "sha256": config_sha},
        "protocol": protocol,
        "resume_identity": identity,
        "splits": {
            "probe_fit": task_data.probe_fit.manifest(),
            "evaluation": task_data.evaluation.manifest(),
            "disjointness": {
                "split_names_disjoint": (
                    task_data.probe_fit.split != task_data.evaluation.split
                ),
                "exact_text_intersection": len(
                    set(task_data.probe_fit.texts) & set(task_data.evaluation.texts)
                ),
                "composite_split_row_intersection": 0,
            },
        },
        "adaptation_train": {
            "split": train_rows.split,
            "selection": (
                f"smoke: first {selected_per_class} rows per class in locked probe_fit order"
                if smoke
                else "first per-class rows in locked probe_fit order; nested across budgets"
            ),
            "per_class": selected_per_class,
            "labels_used": len(train_rows.row_ids),
            "row_ids": train_rows.row_ids,
            "labels": train_rows.labels,
            "row_ids_sha256": json_digest(train_rows.row_ids),
            "labels_sha256": json_digest(train_rows.labels),
            "texts_sha256": json_digest(train_rows.texts),
            "class_counts": {str(label): class_counts[label] for label in range(num_classes)},
            "parquet_filename": train_rows.parquet_filename,
            "parquet_sha256": train_rows.parquet_sha256,
        },
        "start_specs": [
            {"label": spec.label, "path": spec.path if spec.path is not None else "untrained"}
            for spec in starts
        ],
        "starts": start_records,
        "batch_orders": existing_batch_orders,
        "runs": list(existing_runs),
        "limitations": (
            [
                "Smoke-only correctness run: 2 labels per class, 1 epoch; not a research result",
                "One fixed subset and supervised recipe; smoke output is not a score",
            ]
            if smoke
            else [
                "One fixed low-label subset per class in locked probe_fit order; one recipe",
                "Constant learning rate for 5 epochs; no hyperparameter search or test tuning",
                "SST-2 uses official validation only for final scoring; no tuning rows are used",
                "Endpoint predictions only; adapted exports are optional, not needed for metrics",
            ]
        ),
        "wall_seconds": 0.0,
    }
    write_json_atomic(report_path, report)

    train_batch = encode_rows(
        tokenizer, train_rows, max_length=config.max_length, device=device
    )
    eval_batch = encode_rows(
        tokenizer, task_data.evaluation, max_length=config.max_length, device=device
    )
    expected_train_tokens = int(train_batch.mask.sum().item()) * epochs
    orders = {
        seed: make_batch_order(len(train_rows.row_ids), epochs=epochs, seed=seed)
        for seed in seeds
    }
    order_descriptions = {
        seed: describe_order(train_rows.row_ids, order) for seed, order in orders.items()
    }
    for seed, descriptor in order_descriptions.items():
        prior = existing_batch_orders.get(str(seed))
        if prior is not None:
            if prior.get("batches_sha256") != descriptor["batches_sha256"]:
                raise ValueError(f"resumed batch order mismatch for seed {seed}")
            continue
        report["batch_orders"][str(seed)] = descriptor

    save_checkpoints = bool(getattr(args, "save_checkpoints", False))
    print(
        json.dumps(
            {
                "task": task,
                "label_budget": label_budget,
                "labels_used": len(train_rows.row_ids),
                "smoke_only": smoke,
                "device": str(device),
                "seeds": seeds,
                "starts": [spec.label for spec in starts],
                "report": str(report_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        for seed in seeds:
            order = orders[seed]
            descriptor = order_descriptions[seed]
            head_hashes: set[str] = set()
            for row in report["runs"]:
                if int(row["seed"]) == seed and row.get("head_initial_sha256"):
                    head_hashes.add(str(row["head_initial_sha256"]))
            for spec in starts:
                key = (seed, spec.label)
                resolved = resolved_starts[key]
                if key in existing_by_key:
                    row = existing_by_key[key]
                    if row.get("start_sha256") != resolved.sha256:
                        raise ValueError(
                            f"start export changed for resumed run {seed}/{spec.label}"
                        )
                    continue
                run_started = time.perf_counter()
                if resolved.kind == "export":
                    assert resolved.path is not None
                    encoder = load_exported_student(resolved.path, device=device)
                    if encoder.config != config:
                        raise ValueError(
                            f"architecture mismatch for start {spec.label}: "
                            f"{encoder.config} != {config}"
                        )
                else:
                    encoder = build_untrained_encoder(config, seed).to(device)
                encoder.config = config
                encoder_hash = tensor_hash(list(encoder.state_dict().values()))
                head = make_head(config.width, num_classes, seed).to(device)
                head_hash = tensor_hash(list(head.state_dict().values()))
                head_hashes.add(head_hash)
                model = TransferClassifier(
                    encoder, head, tokenizer.all_special_ids
                ).to(device)
                model.requires_grad_(True)
                trainable_parameters = int(
                    sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    )
                )
                total_parameters = int(
                    sum(parameter.numel() for parameter in model.parameters())
                )
                torch.manual_seed(seed)  # matched dropout stream, independent of start loading
                fit_started = time.perf_counter()
                counts = fit(model, train_batch, order)
                train_seconds = time.perf_counter() - fit_started
                if counts["train_label_presentations"] != len(train_rows.row_ids) * epochs:
                    raise ValueError(f"label presentation budget mismatch for {seed}/{spec.label}")
                if counts["train_nonpadding_tokens"] != expected_train_tokens:
                    raise ValueError(f"token budget mismatch for {seed}/{spec.label}")
                encoder_final_hash = tensor_hash(list(model.encoder.state_dict().values()))
                head_final_hash = tensor_hash(list(model.head.state_dict().values()))
                evaluation_started = time.perf_counter()
                predictions = predict(model, eval_batch)
                evaluation_seconds = time.perf_counter() - evaluation_started
                metrics = classification_metrics(
                    task_data.evaluation.labels, predictions, num_classes
                )
                artifact_path: str | None = None
                artifact_sha: str | None = None
                if save_checkpoints:
                    candidate = out_dir / (
                        f"{task}-b{label_budget}-s{seed}-{safe_label(spec.label)}.pt"
                    )
                    artifact_sha = save_adapted_artifact(
                        candidate,
                        model,
                        config,
                        {
                            "task": task,
                            "seed": seed,
                            "start_label": spec.label,
                            "label_budget": label_budget,
                            "labels_per_class": selected_per_class,
                            "labels_used": len(train_rows.row_ids),
                            "smoke_only": smoke,
                        },
                    )
                    artifact_path = str(candidate.resolve())
                run_row = {
                    "task": task,
                    "label_budget": label_budget,
                    "labels_per_class": selected_per_class,
                    "labels_used": len(train_rows.row_ids),
                    "seed": seed,
                    "start_label": spec.label,
                    "start_kind": resolved.kind,
                    "start_path": resolved.path,
                    "start_sha256": resolved.sha256,
                    "config_sha256": config_sha,
                    "manifest_sha256": manifest_sha,
                    "data_root_sha256": data_root_sha,
                    "device": str(device),
                    "epochs": epochs,
                    "batch_size": BATCH_SIZE,
                    "updates": counts["updates"],
                    "train_row_ids": train_rows.row_ids,
                    "ordered_train_row_ids": descriptor["ordered_row_ids"],
                    "ordered_train_row_ids_sha256": descriptor["ordered_row_ids_sha256"],
                    "batch_order_sha256": descriptor["batches_sha256"],
                    "encoder_initial_sha256": encoder_hash,
                    "head_initial_sha256": head_hash,
                    "encoder_final_sha256": encoder_final_hash,
                    "head_final_sha256": head_final_hash,
                    "total_parameters": total_parameters,
                    "trainable_parameters": trainable_parameters,
                    "train_label_presentations": counts["train_label_presentations"],
                    "train_nonpadding_tokens": counts["train_nonpadding_tokens"],
                    "evaluation_row_ids_sha256": json_digest(task_data.evaluation.row_ids),
                    "evaluation_labels_sha256": json_digest(task_data.evaluation.labels),
                    "predictions": predictions,
                    "predictions_sha256": json_digest(predictions),
                    "n": metrics["n"],
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "train_seconds": train_seconds,
                    "evaluation_seconds": evaluation_seconds,
                    "wall_seconds": time.perf_counter() - run_started,
                    "checkpoint": artifact_path,
                    "checkpoint_sha256": artifact_sha,
                }
                report["runs"].append(run_row)
                report["wall_seconds"] = time.perf_counter() - started
                write_json_atomic(report_path, report)
                summary = {
                    key: value
                    for key, value in run_row.items()
                    if key not in {"predictions", "train_row_ids", "ordered_train_row_ids"}
                }
                print(json.dumps(summary, sort_keys=True), flush=True)
            if len(head_hashes) != 1:
                raise ValueError(f"Head initialization mismatch for seed {seed}")
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        report["wall_seconds"] = time.perf_counter() - started
        write_json_atomic(report_path, report)
        raise

    report["status"] = "smoke-only" if smoke else "completed"
    report["wall_seconds"] = time.perf_counter() - started
    write_json_atomic(report_path, report)
    print(
        f"Wrote {report_path} ({len(report['runs'])} runs; {sha256_file(report_path)})",
        flush=True,
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("results/person1/transfer_eval_manifest.json"),
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        help="local pinned tokenizer directory; defaults to <data-root>/tokenizer",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output directory (writes transfer_adaptation.json) or a .json report path",
    )
    parser.add_argument("--task", choices=ALLOWED_TASKS, required=True)
    parser.add_argument("--label-budget", type=int, choices=ALLOWED_BUDGETS, required=True)
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        choices=ALLOWED_SEEDS,
        help="study seed; repeat for multiple seeds (default: 17, 43, 59)",
    )
    parser.add_argument(
        "--start",
        action="append",
        required=True,
        help=(
            "LABEL=PATH student export (PATH may contain {seed}); "
            "use LABEL=untrained for same-seed untrained initialization"
        ),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="CPU correctness run: first 2 rows per class and 1 epoch; marked smoke-only",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an identical report, skipping completed (seed, start) runs",
    )
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="save adapted encoder+classifier export per run next to the report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_adaptation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
