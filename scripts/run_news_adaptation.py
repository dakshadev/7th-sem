"""End-to-end low-label AG News adaptation from matched 5M student checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor, nn

from src.evaluate import masked_mean_pooling
from src.model import SmallEncoder

BATCH_SIZE = 32
EPOCHS = 5
LR = 3e-4
WEIGHT_DECAY = 0.01


@dataclass(frozen=True)
class NewsBatch:
    ids: Tensor
    mask: Tensor
    labels: Tensor


class FitCounts(TypedDict):
    updates: int
    train_label_presentations: int
    train_nonpadding_tokens: int


class NewsClassifier(nn.Module):
    def __init__(self, encoder: SmallEncoder, head: nn.Linear, special_ids: list[int]) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.special_ids = special_ids

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        features = self.encoder(ids, mask).last_hidden_state
        return self.head(masked_mean_pooling(features, mask, ids, self.special_ids))


def make_head(width: int, seed: int) -> nn.Linear:
    # Create on CPU from a separate per-seed RNG stream; checkpoint loading cannot change it.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return nn.Linear(width, 4)


def fit(model: NewsClassifier, train: NewsBatch, order: Sequence[Tensor]) -> FitCounts:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    presentations = 0
    tokens = train.mask.new_zeros((), dtype=torch.int64)
    for step, indices in enumerate(order, start=1):
        optimizer.zero_grad(set_to_none=True)
        mask = train.mask[indices]
        logits = model(train.ids[indices], mask)
        loss = nn.functional.cross_entropy(logits, train.labels[indices])
        if not loss.isfinite():
            raise ValueError(f"Nonfinite adaptation loss at step {step}")
        loss.backward()
        optimizer.step()
        presentations += indices.numel()
        tokens += mask.sum()
    return {
        "updates": len(order),
        "train_label_presentations": presentations,
        "train_nonpadding_tokens": int(tokens.item()),
    }


@torch.inference_mode()
def predict(model: NewsClassifier, test: NewsBatch) -> list[int]:
    model.eval()
    predictions: list[int] = []
    for i in range(0, len(test.ids), BATCH_SIZE):
        rows = slice(i, i + BATCH_SIZE)
        predictions.extend(model(test.ids[rows], test.mask[rows]).argmax(dim=-1).tolist())
    return predictions


def study_device() -> torch.device:
    available = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if available else None
    print(f"torch={torch.__version__} cuda={torch.version.cuda} {available=} {gpu=}", flush=True)
    if not (Path("/kaggle/input").is_dir() and available and gpu and "T4" in gpu):
        raise RuntimeError("Study requires Kaggle CUDA T4; only --smoke may use CPU")
    return torch.device("cuda:0")


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def low_label_rows(ordered: Sequence[int], labels: Sequence[int], per_class: int) -> list[int]:
    """Take the first k rows of each class without changing locked sample order."""
    counts: Counter[int] = Counter()
    rows = []
    if per_class <= 0 or len(set(ordered)) != len(ordered):
        raise ValueError("Require a positive quota and unique train row IDs")
    for row, label in zip(ordered, labels, strict=True):
        if label not in range(4):
            raise ValueError(f"Unexpected AG News label: {label}")
        if counts[label] < per_class:
            rows.append(row)
            counts[label] += 1
    if any(counts[label] != per_class for label in range(4)):
        raise ValueError(f"Cannot meet per-class quota {per_class}: {dict(counts)}")
    return rows


@dataclass(frozen=True)
class NewsSplit:
    row_ids: list[int]
    labels: list[int]
    texts: list[str]
    parquet_sha256: str

    def manifest(self) -> dict[str, object]:
        return {"row_ids": self.row_ids, "labels": self.labels,
                "parquet_sha256": self.parquet_sha256}


DATASET = "fancyzhx/ag_news"
DATA_REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
TOKENIZER = "google-bert/bert-base-uncased"
TOKENIZER_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
TOKENIZER_HASHES = {
    "config.json": "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
DATA_HASHES = {
    "train": "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
    "test": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
}
COMMIT = "a91d3d9090a3a0d581f5efff967cbca516072d56"
EVIDENCE = Path("results/person1/probe_clean.json")
SEEDS = (17, 43)
ARMS = ("init", "a2", "c2")
SPLIT_SEED = 42


def load_locked(
    path: Path, *, limit: int, pool_size: int, expected_sha256: str | None = None,
) -> NewsSplit:
    import pyarrow.parquet as pq

    from scripts.run_probe import stratified_indices

    digest = sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Parquet checksum mismatch: {path.name}: {digest}")
    table = pq.read_table(path, columns=["text", "label"])
    labels = table["label"].to_pylist()
    if len(labels) != pool_size or set(labels) != set(range(4)) or limit > pool_size:
        raise ValueError(f"Unexpected AG News pool in {path}")
    order = stratified_indices(labels, limit, SPLIT_SEED)
    selected = table.take(order)
    return NewsSplit(order, selected["label"].to_pylist(), selected["text"].to_pylist(), digest)


def labelled_subset(split: NewsSplit, per_class: int) -> NewsSplit:
    selected = low_label_rows(split.row_ids, split.labels, per_class)
    lookup = dict(zip(split.row_ids, zip(split.labels, split.texts, strict=True), strict=True))
    return NewsSplit(selected, [lookup[row][0] for row in selected],
                     [lookup[row][1] for row in selected], split.parquet_sha256)


def tensor_hash(tensors: Sequence[Tensor]) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((array.shape, array.dtype)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def matched_order(size: int, epochs: int, seed: int) -> list[Tensor]:
    rng = torch.Generator().manual_seed(seed)
    return [batch for _ in range(epochs)
            for batch in torch.randperm(size, generator=rng).split(BATCH_SIZE)]


def verified_checkpoints(mount: Path) -> dict[tuple[int, str], tuple[Path, str]]:
    students = json.loads(EVIDENCE.read_text(encoding="utf-8"))["students"]
    checkpoints = {}
    for seed in SEEDS:
        for arm in ARMS[1:]:
            run_id = f"b5000000-s{seed}-{arm}"
            files = list(mount.rglob(f"{run_id}/student.pt"))
            if len(files) != 1:
                raise ValueError(f"Expected one {run_id}/student.pt in {mount}; found {files}")
            actual = sha256(files[0])
            if actual != students[run_id]["student_sha256"]:
                raise ValueError(f"{run_id} checkpoint checksum mismatch: {actual}")
            checkpoints[seed, arm] = files[0], actual
    return checkpoints


def run(args: argparse.Namespace, device: torch.device) -> None:
    from sklearn.metrics import accuracy_score, f1_score

    from src.config import ModelConfig
    from src.data import get_bert_tokenizer
    from src.train import load_exported_student

    started = time.perf_counter()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not args.smoke and commit != COMMIT:
        raise ValueError(f"Expected base {COMMIT}, got {commit}")
    checkpoints = verified_checkpoints(args.mount) if args.mount else {}
    tokenizer_hashes = {name: sha256(args.tokenizer_dir / name) for name in TOKENIZER_HASHES}
    if tokenizer_hashes != TOKENIZER_HASHES:
        raise ValueError("Pinned BERT tokenizer checksum mismatch")
    tokenizer = get_bert_tokenizer(str(args.tokenizer_dir))
    config = (load_exported_student(next(iter(checkpoints.values()))[0]).config
              if checkpoints else ModelConfig(width=32, layers=1, ffn_width=64))
    if (len(tokenizer) != config.vocab_size or tokenizer.pad_token_id != config.pad_token_id
            or set(tokenizer.all_special_ids) != set(config.special_token_ids)):
        raise ValueError("Tokenizer metadata does not match model configuration")
    train = load_locked(args.train_parquet, limit=6000, pool_size=120000,
                        expected_sha256=DATA_HASHES["train"])
    test = load_locked(args.test_parquet, limit=2000, pool_size=7600,
                       expected_sha256=DATA_HASHES["test"])
    low = labelled_subset(train, 1 if args.smoke else 100)
    heldout = labelled_subset(test, 1) if args.smoke else test

    def encode(split: NewsSplit) -> NewsBatch:
        batch = tokenizer(split.texts, padding="max_length", truncation=True,
                          max_length=config.max_length, return_tensors="pt")
        return NewsBatch(batch["input_ids"].to(device), batch["attention_mask"].bool().to(device),
                         torch.tensor(split.labels, device=device, dtype=torch.long))

    train_batch, test_batch = encode(low), encode(heldout)
    args.out.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    epochs = 1 if args.smoke else EPOCHS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    arms = ARMS if checkpoints else ARMS[:1]
    for seed in seeds:
        order = matched_order(len(low.row_ids), epochs, seed)
        ordered_ids = [[low.row_ids[index] for index in batch.tolist()] for batch in order]
        head_hashes = set()
        for arm in arms:
            checkpoint, source_hash = checkpoints.get((seed, arm), (None, None))
            torch.manual_seed(seed)  # same SmallEncoder construction as the frozen init reference
            encoder = load_exported_student(checkpoint) if checkpoint else SmallEncoder(config)
            if encoder.config != config:
                raise ValueError(f"Architecture mismatch for {seed}/{arm}")
            encoder_hash = tensor_hash(list(encoder.state_dict().values()))
            head = make_head(config.width, seed)
            head_hash = tensor_hash(list(head.state_dict().values()))
            head_hashes.add(head_hash)
            model = NewsClassifier(encoder, head, tokenizer.all_special_ids).to(device)
            torch.manual_seed(seed)  # same dropout stream, independent of checkpoint loading
            arm_start = time.perf_counter()
            counts = fit(model, train_batch, order)
            train_seconds = time.perf_counter() - arm_start
            if (counts["train_label_presentations"] != len(low.row_ids) * epochs
                    or counts["train_nonpadding_tokens"] != int(train_batch.mask.sum()) * epochs):
                raise ValueError(f"Budget mismatch for {seed}/{arm}")
            predictions = predict(model, test_batch)
            artifact = args.out / f"news-s{seed}-{arm}.pt"
            torch.save({"schema_version": 1, "model_config": vars(config),
                        "student": model.encoder.cpu().state_dict(),
                        "classifier": model.head.cpu().state_dict()}, artifact)
            row = {"seed": seed, "arm": arm, "source_run_id": checkpoint.parent.name
                   if checkpoint else None, "source_checkpoint_sha256": source_hash,
                   "encoder_initial_sha256": encoder_hash, "head_initial_sha256": head_hash,
                   "train_seconds": train_seconds, **counts,
                   "test_nonpadding_tokens": int(test_batch.mask.sum()),
                   "accuracy": float(accuracy_score(heldout.labels, predictions)),
                   "macro_f1": float(f1_score(heldout.labels, predictions, labels=list(range(4)),
                                              average="macro", zero_division=0)),
                   "predictions": predictions, "checkpoint": artifact.name,
                   "checkpoint_sha256": sha256(artifact)}
            rows.append(row)
            print({k: v for k, v in row.items() if k != "predictions"}, flush=True)
        if len(head_hashes) != 1:
            raise ValueError(f"Head initialization mismatch for seed {seed}")
        (args.out / f"news_batch_order_s{seed}.json").write_text(json.dumps(ordered_ids),
                                                                 encoding="utf-8")
    report = {
        "status": "smoke-only" if args.smoke else "completed", "code_base_commit": commit,
        "runner_sha256": sha256(Path(__file__)), "evidence_sha256": sha256(EVIDENCE),
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda"
        else None, "argv": sys.argv, "wall_seconds": time.perf_counter() - started,
        "model_config": vars(config), "dataset": DATASET, "dataset_revision": DATA_REVISION,
        "sampling_seed": SPLIT_SEED, "tokenizer": TOKENIZER,
        "tokenizer_revision": TOKENIZER_REVISION, "tokenizer_sha256": tokenizer_hashes,
        "locked_train": train.manifest(), "locked_test": test.manifest(),
        "adaptation_train": low.manifest(), "evaluation_test": heldout.manifest(),
        "training": {"epochs": epochs, "batch_size": BATCH_SIZE, "optimizer": "AdamW",
                     "schedule": "constant", "learning_rate": LR, "final_learning_rate": LR,
                     "weight_decay": WEIGHT_DECAY, "loss": "cross entropy", "precision": "fp32",
                     "pooling": "final-layer mean excluding padding and all special tokens",
                     "evaluation": "after fixed epochs only; random-head scores not meaningful",
                     "token_count": "attention_mask True, including BERT CLS and SEP",
                     "batch_order_sha256": {
                         str(s): sha256(args.out / f"news_batch_order_s{s}.json") for s in seeds}},
        "limitations": ["One AG News label budget, one fixed subset and one supervised recipe",
                        "Two paired seeds; no hyperparameter search or test-driven model selection",
                        "Unfrozen final-layer readout; not a layer localization result",
                        "Endpoint supervised exports are for inference, not resumption"],
        "runs": rows,
    }
    output = args.out / "news_adaptation.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output} ({len(rows)} arms; {sha256(output)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--mount", type=Path, help="Kaggle checkpoint root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="CPU correctness only: four real rows")
    args = parser.parse_args()
    if args.smoke:
        torch.set_num_threads(2)
        device = torch.device("cpu")
    else:
        if args.mount is None:
            parser.error("--mount is required for the full matched study")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = study_device()
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    run(args, device)


if __name__ == "__main__":
    main()
