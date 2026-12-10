"""Controlled actor identification; supervised capacity, not a T-JEPA result."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.config import ModelConfig
from src.model import SmallEncoder

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

SPLIT_SEED = 2718
BASE_COMMIT = "a91d3d9090a3a0d581f5efff967cbca516072d56"
TOKENIZER = "google-bert/bert-base-uncased"
TOKENIZER_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
EPOCHS, BATCH_SIZE, SEEDS = 8, 64, (17, 43)
NAMES = tuple(
    "alice anna ben carol clara dan david emma frank grace henry jane john julia "
    "kate leo lisa mark mary mike nina paul rose sam".split()
)
TRAIN_TEMPLATES = (
    "{a} thanked {b} yesterday.",
    "after lunch, {a} greeted {b}.",
    "{a} openly praised {b} at work.",
    "that evening, {a} visited {b} downtown.",
    "{b} was called by {a} on monday.",
    "before noon, {b} was followed by {a}.",
    "{b} had been interviewed by {a} at home.",
    "earlier, {b} got invited by {a} for dinner.",
)
TEST_TEMPLATES = (
    "in the park, {a} quietly helped {b}.",
    "{a} phoned {b} just before sunset.",
    "{b} will be escorted by {a} tomorrow.",
    "on friday, {b} was briefly joined by {a}.",
)


@dataclass(frozen=True)
class Row:
    template: str
    candidates: tuple[str, str]
    text: str
    label: int


def make_splits() -> tuple[list[Row], list[Row]]:
    rng = random.Random(SPLIT_SEED)
    pairs = list(combinations(sorted(NAMES), 2))
    rng.shuffle(pairs)

    def generate(templates: tuple[str, ...], groups: Sequence[tuple[str, str]]) -> list[Row]:
        rows = [
            Row(template, pair, template.format(a=pair[label], b=pair[1 - label]), label)
            for template in templates
            for pair in groups
            for label in (0, 1)
        ]
        rng.shuffle(rows)
        return rows

    train = generate(TRAIN_TEMPLATES, pairs[60:])
    test = generate(TEST_TEMPLATES, pairs[:60])
    for group in (lambda r: r.template, lambda r: r.candidates, lambda r: r.text):
        if {group(r) for r in train} & {group(r) for r in test}:
            raise ValueError("train/test group overlap")
    if {n for r in train for n in r.candidates} != {n for r in test for n in r.candidates}:
        raise ValueError("split must reuse all names but hold out whole combinations")
    return train, test


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def oracle(row: Row) -> int:
    """Given the template, extract its actor slot from the surface text; do not read label."""
    pattern = re.escape(row.template).replace(r"\{a\}", r"(?P<actor>[a-z]+)")
    pattern = pattern.replace(r"\{b\}", r"(?P<other>[a-z]+)")
    match = re.fullmatch(pattern, row.text)
    if match is None or set(match.groups()) != set(row.candidates):
        raise ValueError(f"text does not match entity swap template: {row.text!r}")
    return row.candidates.index(match["actor"])


def audit_split(rows: list[Row]) -> dict[str, float]:
    """Reject broken minimal pairs and verify the exact histogram-only ceiling."""
    if not rows or len({row.text for row in rows}) != len(rows):
        raise ValueError("empty split or duplicate text")
    groups: dict[tuple[str, tuple[str, str]], list[Row]] = defaultdict(list)
    histograms: dict[tuple[tuple[str, int], ...], Counter[int]] = defaultdict(Counter)
    first_correct = oracle_correct = 0
    for row in rows:
        groups[row.template, row.candidates].append(row)
        tokens = words(row.text)
        if any(tokens.count(name) != 1 for name in row.candidates):
            raise ValueError("each entity must occur once per swap member")
        histograms[tuple(sorted(Counter(tokens).items()))][row.label] += 1
        first_correct += tokens.index(row.candidates[row.label]) < tokens.index(
            row.candidates[1 - row.label]
        )
        oracle_correct += oracle(row) == row.label
    for pair in groups.values():
        if sorted(row.label for row in pair) != [0, 1] or Counter(words(pair[0].text)) != Counter(
            words(pair[1].text)
        ):
            raise ValueError("swap pair must contain opposite labels and identical word counts")
    if oracle_correct != len(rows) or first_correct * 2 != len(rows):
        raise ValueError("oracle must be exact and first-name rule balanced")
    # Best possible deterministic classifier of the histogram, even if given test counts.
    max_unigram_correct = sum(max(counts.values()) for counts in histograms.values())
    return {
        "oracle": oracle_correct / len(rows),
        "unigram": max_unigram_correct / len(rows),
        "first_name": first_correct / len(rows),
    }


@dataclass(frozen=True)
class Batch:
    input_ids: Tensor
    attention_mask: Tensor
    positions: Tensor
    labels: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(*(tensor.to(device) for tensor in self.tensors()))

    def take(self, indices: Tensor) -> Batch:
        return Batch(*(tensor[indices] for tensor in self.tensors()))

    def tensors(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.input_ids, self.attention_mask, self.positions, self.labels


def encode(rows: list[Row], tokenizer: PreTrainedTokenizerBase, config: ModelConfig) -> Batch:
    if (
        not tokenizer.is_fast
        or tokenizer.vocab_size != config.vocab_size
        or tokenizer.pad_token_id != config.pad_token_id
        or set(tokenizer.all_special_ids) != set(config.special_token_ids)
    ):
        raise ValueError("tokenizer does not match encoder vocabulary and special tokens")
    encoded = tokenizer(
        [row.text for row in rows],
        padding=True,
        truncation=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    ids, mask = encoded["input_ids"], encoded["attention_mask"].bool()
    if ids.shape[1] > config.max_length or (ids == tokenizer.unk_token_id).any():
        raise ValueError("unexpected unknown token or overlength sentence")
    positions = []
    for row, offsets in zip(rows, encoded["offset_mapping"].tolist(), strict=True):
        starts = {start: i for i, (start, end) in enumerate(offsets) if end > start}
        spans = {match[0]: match.start() for match in re.finditer(r"[a-z]+", row.text)}
        positions.append([starts[spans[name]] for name in row.candidates])
    return Batch(ids, mask, torch.tensor(positions), torch.tensor([row.label for row in rows]))


class RoleModel(nn.Module):
    """Score both named candidates with the same head on their contextual vectors."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = SmallEncoder(config)
        self.head = nn.Linear(config.width, 1, bias=False)

    def forward(self, batch: Batch) -> Tensor:
        span = self.encoder(batch.input_ids, batch.attention_mask).last_hidden_state
        positions = batch.positions.unsqueeze(-1).expand(-1, -1, span.shape[-1])
        return self.head(span.gather(1, positions)).squeeze(-1)


PEAK_LR = 3e-4
WEIGHT_DECAY = 0.01


def fit(
    model: RoleModel,
    data: Batch,
    device: torch.device,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    freeze: bool,
    update_limit: int | None = None,
) -> dict[str, int | float | str]:
    if epochs < 1 or batch_size < 1 or (update_limit is not None and update_limit < 1):
        raise ValueError("training budget must be positive")
    model.to(device).train()
    # Keep dropout behavior matched during fitting; only encoder gradients are removed.
    model.encoder.requires_grad_(not freeze)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=PEAK_LR,
        weight_decay=WEIGHT_DECAY,
    )
    torch.manual_seed(seed + 2000)
    rng = torch.Generator().manual_seed(seed + 1000)
    n = len(data.labels)
    batches = [
        batch for _ in range(epochs) for batch in torch.randperm(n, generator=rng).split(batch_size)
    ]
    batches = batches[:update_limit]
    if not batches:
        raise ValueError("no training batches")
    gpu_data = data.to(device)
    token_counts = data.attention_mask.sum(1)
    nonpadding_tokens = sum(token_counts[ids].sum().item() for ids in batches)
    losses = []
    first_lr = last_lr = PEAK_LR
    start = time.perf_counter()
    for step, ids in enumerate(batches):
        last_lr = PEAK_LR * (1.0 - 0.9 * step / max(len(batches) - 1, 1))
        for group in optimizer.param_groups:
            group["lr"] = last_lr
        batch = gpu_data.take(ids.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch), batch.labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    history = torch.stack(losses).tolist()  # synchronize device before recording training time
    elapsed = time.perf_counter() - start
    if not all(map(math.isfinite, history)):
        raise ValueError("nonfinite supervised loss")
    return {
        "updates": len(batches),
        "nonpadding_tokens": nonpadding_tokens,
        "targets": sum(len(ids) for ids in batches),
        "train_seconds": elapsed,
        "first_loss": history[0],
        "last_loss": history[-1],
        "first_lr": first_lr,
        "last_lr": last_lr,
    }


def score(rows: list[Row], predictions: list[int]) -> dict[str, Any]:
    pairs: dict[tuple[str, tuple[str, str]], list[bool]] = defaultdict(list)
    templates: dict[str, list[bool]] = defaultdict(list)
    for row, pred in zip(rows, predictions, strict=True):
        if pred not in (0, 1):
            raise ValueError("invalid actor prediction")
        correct = pred == row.label
        pairs[row.template, row.candidates].append(correct)
        templates[row.template].append(correct)
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("incomplete evaluation pairs")
    return {
        "accuracy": mean(pred == row.label for row, pred in zip(rows, predictions, strict=True)),
        "both_swap_members_correct": mean(all(pair) for pair in pairs.values()),
        "per_template_accuracy": {template: mean(acc) for template, acc in templates.items()},
    }


def paired_gain(rows: list[Row], trained: list[int], frozen: list[int]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row, end_to_end, head_only in zip(rows, trained, frozen, strict=True):
        groups[row.candidates].append(int(end_to_end == row.label) - int(head_only == row.label))
    group_gains = [mean(group) for group in groups.values()]
    rng = random.Random(42)
    draws = sorted(mean(rng.choices(group_gains, k=len(group_gains))) for _ in range(2000))
    return {"accuracy_gain": mean(group_gains), "pair_group_bootstrap_95": [draws[50], draws[1949]]}


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(rows: list[Row]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "templates": sorted({row.template for row in rows}),
        "entity_pair_groups": len({row.candidates for row in rows}),
        "label_counts": dict(sorted(Counter(row.label for row in rows).items())),
        "ordered_rows_sha256": digest([asdict(row) for row in rows]),
        "controls": audit_split(rows),
    }


def token_audit(rows: list[Row], data: Batch) -> dict[str, Any]:
    bags: dict[tuple[str, tuple[str, str]], list[Counter[int]]] = defaultdict(list)
    ids = data.input_ids.tolist()
    masks = data.attention_mask.tolist()
    for row, seq, mask in zip(rows, ids, masks, strict=True):
        bags[row.template, row.candidates].append(
            Counter(token for token, valid in zip(seq, mask, strict=True) if valid)
        )
    if not bags or any(len(pair) != 2 or pair[0] != pair[1] for pair in bags.values()):
        raise ValueError("WordPiece unigram bags differ within swap pairs")
    return {
        "matching_wordpiece_pairs": len(bags),
        "nonpadding_tokens": int(data.attention_mask.sum()),
        "input_sha256": digest([ids, masks, data.positions.tolist()]),
    }


@torch.inference_mode()
def predict(model: RoleModel, data: Batch, device: torch.device) -> list[int]:
    model.eval()
    data = data.to(device)
    chunks = torch.arange(len(data.labels), device=device).split(BATCH_SIZE)
    return torch.cat([model(data.take(ids)).argmax(1) for ids in chunks]).tolist()


LIMITATIONS = [
    "Handwritten binary English clauses only; all names repeat but name pairs and templates don't.",
    "Names are supplied as candidates; span detection is not learned. No pretrained BERT weights.",
    "The 'by' cue or token positions can solve this; not evidence of general semantics.",
    "The oracle is given the template and is a generator check, not a learned competitor.",
    "Pair-group intervals are conditional on the fixed templates and shared names.",
    "Two seeds are not a population estimate. This does not measure the original T-JEPA objective.",
]


def run(smoke: bool, out: Path, offline: bool) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from transformers import __version__ as transformers_version

    start = time.perf_counter()
    cuda = torch.cuda.is_available()
    device = torch.device("cpu" if smoke else "cuda:0")
    env = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": cuda,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "device": str(device),
        "python": platform.python_version(),
        "transformers": transformers_version,
    }
    print(json.dumps(env), flush=True)
    if not smoke and not (cuda and torch.version.cuda):
        raise RuntimeError("research mode requires CUDA; use smoke for CPU plumbing")
    if smoke:
        torch.set_num_threads(2)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not smoke and base != BASE_COMMIT:
        raise RuntimeError(f"expected backbone revision {BASE_COMMIT}; found {base}")
    out.mkdir(parents=True, exist_ok=False)
    train, test = make_splits()
    train_info, test_info = describe(train), describe(test)
    config = ModelConfig()
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER,
        revision=TOKENIZER_REVISION,
        use_fast=True,
        local_files_only=offline,
    )
    train_data, test_data = encode(train, tokenizer, config), encode(test, tokenizer, config)
    train_info.update(token_audit(train, train_data))
    test_info.update(token_audit(test, test_data))
    epochs, seeds = (1, SEEDS[:1]) if smoke else (EPOCHS, SEEDS)
    fits = []
    for seed in seeds:
        torch.manual_seed(seed)
        trained = RoleModel(config)
        frozen = copy.deepcopy(trained)
        entry: dict[str, Any] = {"seed": seed}
        for name, model in (("end_to_end", trained), ("frozen_random_encoder", frozen)):
            metrics = fit(
                model,
                train_data,
                device,
                seed=seed,
                epochs=epochs,
                batch_size=BATCH_SIZE,
                freeze=name == "frozen_random_encoder",
                update_limit=2 if smoke else None,
            )
            print(json.dumps({"seed": seed, "arm": name, **metrics}), flush=True)
            if not smoke:
                # Endpoint exports are for re-probing, not optimizer/resume snapshots.
                filename = f"{name}-{seed}.pt"
                torch.save(model.cpu().state_dict(), out / filename)
                metrics.update(checkpoint=filename, checkpoint_sha256=file_sha(out / filename))
            entry[name] = metrics
        fits.append((entry, trained, frozen))
    # Endpoints only, after all fits; held-out labels never select training settings.
    results = []
    for entry, trained, frozen in fits:
        for name, model in (("end_to_end", trained), ("frozen_random_encoder", frozen)):
            predictions = predict(model.to(device), test_data, device)
            entry[name].update(predictions=predictions, **score(test, predictions))
            model.cpu()
        entry["comparison"] = paired_gain(
            test,
            entry["end_to_end"]["predictions"],
            entry["frozen_random_encoder"]["predictions"],
        )
        results.append(entry)
    return {
        "status": "completed",
        "mode": "cpu_plumbing_only" if smoke else "cuda_pilot",
        "base_commit": base,
        "runner_sha256": file_sha(Path(__file__)),
        "command": ["python", "-m", "scripts.run_sentence_roles", *sys.argv[1:]],
        "env": env,
        "model": asdict(config),
        "encoder_parameters": sum(p.numel() for p in fits[0][1].encoder.parameters()),
        "tokenizer": TOKENIZER,
        "tokenizer_revision": TOKENIZER_REVISION,
        "split_seed": SPLIT_SEED,
        "train": train_info,
        "test": test_info,
        "runs": results,
        "budget": {
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "peak_lr": PEAK_LR,
            "weight_decay": WEIGHT_DECAY,
            "update_limit": 2 if smoke else None,
            "reference_project_budget_tokens": 5_000_000,
        },
        "limitations": LIMITATIONS,
        "wall_seconds": time.perf_counter() - start,
    }


def verify(out: Path) -> None:
    data = json.loads((out / "sentence_roles.json").read_text(encoding="utf-8"))
    train, test = make_splits()
    smoke = data["mode"] == "cpu_plumbing_only"
    if not smoke and (
        data["mode"] != "cuda_pilot"
        or data["base_commit"] != BASE_COMMIT
        or not data["env"]["cuda_available"]
        or data["env"]["device"] != "cuda:0"
    ):
        raise ValueError("invalid GPU provenance")
    if (data["status"], data["tokenizer"], data["tokenizer_revision"], data["runner_sha256"]) != (
        "completed",
        TOKENIZER,
        TOKENIZER_REVISION,
        file_sha(Path(__file__)),
    ):
        raise ValueError("invalid tokenizer, completion or runner provenance")
    for split, rows in (("train", train), ("test", test)):
        expected = describe(rows)
        expected["label_counts"] = {str(k): v for k, v in expected["label_counts"].items()}
        if any(data[split][key] != value for key, value in expected.items()):
            raise ValueError(f"{split} manifest mismatch")
        if data[split]["matching_wordpiece_pairs"] * 2 != len(rows):
            raise ValueError(f"incomplete {split} WordPiece audit")
    if [row["seed"] for row in data["runs"]] != list(SEEDS[:1] if smoke else SEEDS):
        raise ValueError("missing/unexpected seeds")
    for row in data["runs"]:
        for arm in ("end_to_end", "frozen_random_encoder"):
            metrics = row[arm]
            recomputed = score(test, metrics["predictions"])
            if any(metrics[key] != value for key, value in recomputed.items()):
                raise ValueError("endpoint score mismatch")
            if not smoke:
                expected = (
                    EPOCHS * math.ceil(len(train) / BATCH_SIZE),
                    EPOCHS * len(train),
                    EPOCHS * data["train"]["nonpadding_tokens"],
                )
                measured = (metrics["updates"], metrics["targets"], metrics["nonpadding_tokens"])
                if measured != expected:
                    raise ValueError("incorrect training budget")
                name = f"{arm}-{row['seed']}.pt"
                if (
                    metrics["checkpoint"] != name
                    or file_sha(out / name) != metrics["checkpoint_sha256"]
                ):
                    raise ValueError(f"checkpoint mismatch: {name}")
            print(row["seed"], arm, json.dumps(recomputed, sort_keys=True))
        comparison = paired_gain(
            test,
            row["end_to_end"]["predictions"],
            row["frozen_random_encoder"]["predictions"],
        )
        if comparison != row["comparison"]:
            raise ValueError("paired comparison mismatch")
    print(f"Verified {data['mode']} evidence and endpoint predictions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "smoke", "train", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--offline", action="store_true", help="Read only the pinned local cache")
    args = parser.parse_args()
    if args.mode == "audit":
        train, test = make_splits()
        print(json.dumps({"train": describe(train), "test": describe(test)}, indent=2))
        return
    if args.out is None:
        parser.error("--out is required")
    if args.mode == "verify":
        verify(args.out)
        return
    result = run(args.mode == "smoke", args.out, args.offline)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    (args.out / "sentence_roles.json").write_text(payload, encoding="utf-8")
    print("=== SENTENCE ROLES RESULT JSON ===", payload, "=== END RESULT JSON ===", flush=True)


if __name__ == "__main__":
    main()
