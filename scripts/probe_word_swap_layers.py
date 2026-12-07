"""Compare frozen encoder layers on adjacent swaps without retraining the encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tokenizers import BertWordPieceTokenizer

from src.model import SmallEncoder
from src.train import load_exported_student

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "person1"
DENSE = NDArray[np.floating[Any]]
MIN_GAIN = 0.02
# Four primary comparisons: two conditions by two readouts (high-budget, final layer).
PRIMARY_CONFIDENCE = 1 - 0.05 / 4


@dataclass(frozen=True)
class Swap:
    pair_id: str
    natural: tuple[str, ...]
    swapped: tuple[str, ...]
    site: int
    words: tuple[str, ...]


@dataclass(frozen=True)
class Encoded:
    ids: tuple[int, ...]
    slots: tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class EncodedPair:
    pair: Swap
    natural: Encoded
    swapped: Encoded

    @property
    def group(self) -> str:
        return " ".join(self.pair.words)


def find_swap(pair_id: str, natural: str, swapped: str) -> Swap | None:
    left, right = tuple(natural.lower().split()), tuple(swapped.lower().split())
    if len(left) != len(right):
        return None
    changed = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
    if len(changed) != 2 or changed[1] != changed[0] + 1:
        return None
    site = changed[0]
    words = left[site:site + 2]
    if words != right[site:site + 2][::-1] or not all(word.isalpha() for word in words):
        return None
    return Swap(pair_id, left, right, site, tuple(sorted(words)))


def encode_pairs(
    pairs: list[Swap], tokenizer: BertWordPieceTokenizer, *, max_length: int,
) -> tuple[list[EncodedPair], dict[str, int]]:
    encodings = tokenizer.encode_batch(
        [list(text) for pair in pairs for text in (pair.natural, pair.swapped)],
        is_pretokenized=True,
    )
    kept, dropped = [], Counter[str]()
    unknown = tokenizer.token_to_id("[UNK]")
    for i, pair in enumerate(pairs):
        a, b = encodings[2 * i:2 * i + 2]
        if max(len(a.ids), len(b.ids)) > max_length:
            dropped["too_long"] += 1
            continue
        if a.ids == b.ids or Counter(a.ids) != Counter(b.ids):
            dropped["token_bag_or_identity"] += 1
            continue
        sides = []
        for item in (a, b):
            first = tuple(j for j, word in enumerate(item.word_ids) if word == pair.site)
            second = tuple(j for j, word in enumerate(item.word_ids) if word == pair.site + 1)
            if not first or not second or any(item.ids[j] == unknown for j in (*first, *second)):
                break
            sides.append(Encoded(tuple(item.ids), (first, second)))
        if len(sides) != 2:
            dropped["unusable_slot"] += 1
            continue
        kept.append(EncodedPair(pair, *sides))
    return kept, dict(dropped)


def split_pairs(
    pairs: list[EncodedPair], *, seed: int,
) -> tuple[list[EncodedPair], list[EncodedPair]]:
    groups: dict[str, list[EncodedPair]] = defaultdict(list)
    originals = set()
    for pair in pairs:
        original = pair.pair.natural
        if original not in originals:
            groups[pair.group].append(pair)
            originals.add(original)
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("The task needs at least two distinct swapped-word groups")
    random.Random(seed).shuffle(keys)
    boundary = max(1, int(len(keys) * 0.8))
    return (
        [pair for key in keys[:boundary] for pair in groups[key]],
        [pair for key in keys[boundary:] for pair in groups[key]],
    )


def _correct(scores: DENSE) -> DENSE:
    return np.where(scores > 1e-10, 1.0, np.where(scores < -1e-10, 0.0, 0.5))


def _score_pairs(train: Any, test: Any) -> DENSE:
    # Present both directions during fit; there is no intercept or order cue in the readout.
    from scipy import sparse

    combine = sparse.vstack if sparse.issparse(train) else np.concatenate
    x = combine((train, -train))
    y = np.repeat((1, 0), train.shape[0])
    classifier = LogisticRegression(C=1.0, fit_intercept=False, solver="liblinear", random_state=42)
    classifier.fit(x, y)
    return _correct(classifier.decision_function(test))


def pair_probe(train: DENSE, test: DENSE) -> DENSE:
    scale = StandardScaler(with_mean=False).fit(np.concatenate((train, -train)))
    return _score_pairs(scale.transform(train), scale.transform(test))


def _diff(matrix: Any) -> Any:
    return matrix[0::2] - matrix[1::2]


def lexical_refs(train: list[EncodedPair], test: list[EncodedPair]) -> dict[str, DENSE]:
    def texts(pairs: list[EncodedPair]) -> list[str]:
        return [" ".join(t) for p in pairs for t in (p.pair.natural, p.pair.swapped)]

    def slot_words(pairs: list[EncodedPair]) -> list[dict[str, int]]:
        return [{f"left={t[p.pair.site]}": 1, f"right={t[p.pair.site + 1]}": 1}
                for p in pairs for t in (p.pair.natural, p.pair.swapped)]

    training, testing = texts(train), texts(test)
    vocab = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
    vocab.fit(training)
    for data in (training, testing):
        delta = _diff(vocab.transform(data))
        if delta.nnz and np.max(np.abs(delta.data)) > 1e-12:
            raise ValueError("Unigram features should exactly tie within every pair")
    adjacent = TfidfVectorizer(ngram_range=(1, 2), tokenizer=str.split, token_pattern=None,
                               lowercase=False)
    bag_train = _diff(adjacent.fit_transform(training))
    bag_test = _diff(adjacent.transform(testing))
    site = DictVectorizer()
    site_train = _diff(site.fit_transform(slot_words(train)))
    site_test = _diff(site.transform(slot_words(test)))
    return {
        "unigram": np.full(len(test), 0.5),
        "word_and_bigrams": _score_pairs(bag_train, bag_test),
        "local_word_slots": _score_pairs(site_train, site_test),
    }


def _encode_batch(
    examples: list[Encoded], device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(example.ids) for example in examples)
    ids = torch.zeros((len(examples), width), dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    slots = torch.zeros((len(examples), 2, width), dtype=torch.bool)
    for i, example in enumerate(examples):
        n = len(example.ids)
        ids[i, :n] = torch.tensor(example.ids)
        attention[i, :n] = True
        for role, pos in enumerate(example.slots):
            slots[i, role, list(pos)] = True
    return ids.to(device), attention.to(device), slots.to(device)


def swap_features(
    model: SmallEncoder, pairs: list[EncodedPair], *, batch_size: int, device: torch.device,
) -> dict[str, DENSE]:
    width, layers = model.config.width, model.config.layers
    features: dict[str, DENSE] = {
        f"L{layer}.{kind}": np.empty((len(pairs), width * multiplier), dtype=np.float32)
        for layer in range(1, layers + 1) for kind, multiplier in (("mean", 1), ("site", 2))
    }
    # Group comparable lengths for padding efficiency, then restore input order.
    indices = sorted(range(len(pairs)), key=lambda i: len(pairs[i].natural.ids))
    special = torch.tensor(model.config.special_token_ids, device=device)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            ix = indices[start:start + batch_size]
            examples = [ex for i in ix for ex in (pairs[i].natural, pairs[i].swapped)]
            ids, attention, slots = _encode_batch(examples, device)
            keep = (attention & ~torch.isin(ids, special)).unsqueeze(-1)
            slot_weights = slots.to(torch.float32)
            slot_weights /= slot_weights.sum(2, keepdim=True)
            hidden = model(ids, attention, return_hidden_states=True).hidden_states
            for layer, state in enumerate(hidden, 1):
                mean = (state * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1)
                site = (slot_weights @ state).flatten(1)
                for kind, value in (("mean", mean), ("site", site)):
                    features[f"L{layer}.{kind}"][ix] = (value[0::2] - value[1::2]).cpu().numpy()
    return features


def paired_interval(
    values: DENSE, groups: list[str], *, repeats: int, confidence: float,
) -> tuple[float, float]:
    """Resample held-out word groups, not individual pair members or training seeds."""
    if len(groups) != len(values) or not groups or not 0 < confidence < 1 or repeats < 1:
        raise ValueError("Invalid paired bootstrap inputs")
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(sums), (repeats, len(sums)))
    stats = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(stats, [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(low), float(high)


def count_recovery(
    per_seed: DENSE, gain_interval: tuple[float, float], interaction: tuple[float, float],
) -> bool:
    """Require a positive positional gain and evidence it exceeds the pooled gain."""
    return bool(len(per_seed) >= 2 and (per_seed >= MIN_GAIN).all()
                and gain_interval[0] > 0 and interaction[0] > 0)


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read_task(path: Path) -> tuple[list[Swap], int]:
    task = json.loads(path.read_bytes())["pairs_data"]
    pairs = []
    for row in task:
        labels = row["label_a"], row["label_b"]
        if set(labels) != {0, 1}:
            raise ValueError(f"Task has an unbalanced pair: {row['pair_id']}")
        texts = row["text_a"], row["text_b"]
        pair = find_swap(str(row["pair_id"]), texts[1 - labels[0]], texts[labels[0]])
        if pair is not None:
            pairs.append(pair)
    if len({pair.pair_id for pair in pairs}) != len(pairs):
        raise ValueError("Repeated pair ID")
    return pairs, len(task)


def _code_outcomes(values: DENSE) -> str:
    return "".join(str(int(2 * score)) for score in values)


def _run_ids(sweep: dict[str, Any]) -> list[str]:
    return sorted(row["run"] for row in sweep["runs"] if row["label"] in {"A2", "C2"})


def _contrast(
    ids: list[str], matching_seed: dict[str, int], outputs: dict[str, dict[str, DENSE]],
    member: str, groups: list[str], confidence: float,
) -> tuple[dict[str, Any], DENSE]:
    deltas = np.stack([outputs[run][member] - outputs[f"init-s{matching_seed[run]}"][member]
                       for run in ids])
    average = deltas.mean(axis=0)
    return ({"by_seed": deltas.mean(axis=1).tolist(), "gain": float(average.mean()),
              "interval": paired_interval(average, groups, repeats=2500, confidence=confidence)},
            average)


def compare(
    runs: dict[str, dict[str, Any]], outputs: dict[str, dict[str, DENSE]], groups: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not runs:
        raise ValueError("No matched saved runs")
    by_tier: dict[str, Any] = {}
    primaries: dict[str, Any] = {}
    high = max(row["budget_tokens"] for row in runs.values())
    ordering = {(row["budget_tokens"], row["label"]) for row in runs.values()}
    seed_map = {name: runs[name]["seed"] for name in runs}
    for budget, label in sorted(ordering):
        ids = sorted(name for name, row in runs.items()
                     if (row["budget_tokens"], row["label"]) == (budget, label))
        measures = outputs[ids[0]]
        final = max(int(key.split(".")[0][1:]) for key in measures)
        tier = f"{budget}/{label}"
        table = {}
        by_tier[tier] = table
        diffs = {}
        for member in measures:
            primary = member.startswith(f"L{final}.") and budget == high
            confidence = PRIMARY_CONFIDENCE if primary else 0.95
            table[member], diffs[member] = _contrast(
                ids, seed_map, outputs, member, groups, confidence,
            )
        if budget == high:
            mean = table[f"L{final}.mean"]
            site = table[f"L{final}.site"]
            interaction = diffs[f"L{final}.site"] - diffs[f"L{final}.mean"]
            interval = paired_interval(interaction, groups, repeats=2500,
                                       confidence=PRIMARY_CONFIDENCE)
            primaries[label] = {
                "final_mean": mean, "final_site": site,
                "site_minus_mean_training_gain": float(interaction.mean()),
                "site_minus_mean_interval": interval,
                "hidden_by_mean_supported": count_recovery(
                    np.asarray(site["by_seed"]), tuple(site["interval"]), interval,
                ),
                "any_final_gain": len(ids) >= 2 and any(
                    all(score >= MIN_GAIN for score in metric["by_seed"])
                    and metric["interval"][0] > 0 for metric in (mean, site)
                ),
            }
    return by_tier, primaries


def execute(args: argparse.Namespace) -> dict[str, Any]:
    started = perf_counter()
    sweep = json.loads(args.sweep.read_bytes())
    evidence = json.loads(args.probe.read_bytes())["students"]
    chosen = sorted(args.run_id or _run_ids(sweep))
    if len(set(chosen)) != len(chosen):
        raise ValueError("Duplicate selected run")
    rows = {row["run"]: row for row in sweep["runs"]}
    runs = {}
    for name in chosen:
        if name not in _run_ids(sweep):
            raise ValueError(f"Expected A2 or C2 checkpoint: {name}")
        path = args.weights / name / "student.pt"
        digest = _digest(path)
        if digest != evidence[name]["student_sha256"]:
            raise ValueError(f"Checkpoint digest does not match recorded probe: {name}")
        runs[name] = {**rows[name], "student_sha256": digest}
    pairs, input_count = _read_task(args.task)
    if args.pair_limit:
        pairs = pairs[:args.pair_limit]
    tokenizer = BertWordPieceTokenizer(str(args.vocab), lowercase=True)
    if tokenizer.get_vocab_size() != 30522:
        raise ValueError("Expected the project BERT uncased vocabulary (30,522 tokens)")
    encoded, encoding_drops = encode_pairs(pairs, tokenizer, max_length=128)
    train, test = split_pairs(encoded, seed=args.seed)
    if len(train) < 30 or len(test) < 20:
        raise ValueError("Insufficient train/test pairs for the held-out check")
    groups = [p.group for p in test]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    print(f"{len(train)} train pairs / {len(test)} test pairs; {len(runs)} verified checkpoints",
          flush=True)
    reference = lexical_refs(train, test)
    if reference["word_and_bigrams"].mean() <= 0.55:
        raise ValueError("Order-aware positive control did not clear the task's pilot floor")
    print({key: float(v.mean()) for key, v in reference.items()}, flush=True)
    outputs = {}
    arch = None

    def evaluate(name: str, model: SmallEncoder) -> None:
        features = swap_features(model, train + test, batch_size=args.batch_pairs, device=device)
        outputs[name] = {key: pair_probe(value[:len(train)], value[len(train):])
                         for key, value in features.items()}
        print(name, {key: round(float(v.mean()), 4) for key, v in outputs[name].items()},
              flush=True)

    for name in runs:
        model = load_exported_student(args.weights / name / "student.pt", device=device)
        if model.config != arch and arch is not None:
            raise ValueError(f"Encoder architecture does not match: {name}")
        arch = model.config
        evaluate(name, model)
        del model
    if arch is None:
        raise ValueError("No matched encoder architecture")
    for seed in sorted({row["seed"] for row in runs.values()}):
        torch.manual_seed(seed)
        evaluate(f"init-s{seed}", SmallEncoder(arch).to(device).eval())
    table, primary = compare(runs, outputs, groups)
    return {
        "stage": "saved-checkpoint-probe" if not args.pair_limit else "bounded-probe",
        "code_sha256": _digest(Path(__file__)),
        "source": {"task_sha256": _digest(args.task), "vocab_sha256": _digest(args.vocab),
                   "probe_sha256": _digest(args.probe), "sweep_sha256": _digest(args.sweep)},
        "environment": {"device": str(device), "torch": str(torch.__version__),
                        "device_name": torch.cuda.get_device_name() if device.type == "cuda"
                        else "CPU", "threads": args.threads, "seconds": perf_counter() - started},
        "dataset": {"input_pairs": input_count, "parsed_pairs_used": len(pairs),
                    "encode_dropped": encoding_drops, "duplicates_removed": len(encoded)
                    - len(train) - len(test), "train_pairs": len(train), "test_pairs": len(test),
                    "groups_train": len({p.group for p in train}), "groups_test": len(set(groups)),
                    "seed": args.seed, "group_rule": "unordered swapped word pair",
                    "train_ids": [p.pair.pair_id for p in train],
                    "test_ids": [p.pair.pair_id for p in test], "test_groups": groups},
        "runs": runs,
        "references": {key: float(v.mean()) for key, v in reference.items()},
        "accuracies": {key: {readout: float(v.mean()) for readout, v in metrics.items()}
                       for key, metrics in outputs.items()},
        "paired_outcomes": {
            "encoding": "0=incorrect;1=tie;2=correct; order matches test_ids",
            "references": {key: _code_outcomes(v) for key, v in reference.items()},
            "models": {key: {kind: _code_outcomes(v) for kind, v in row.items()}
                       for key, row in outputs.items()},
        },
        "gains_vs_matched_init": table, "primary_final_layer": primary,
        "rules": {"primary_confidence": PRIMARY_CONFIDENCE, "min_gain_each_seed": MIN_GAIN,
                  "exploratory_confidence": 0.95,
                  "intervals": "Clustered by swapped words, conditional on these weights",
                  "limits": "Synthetic swaps and supplied positions; not general syntax. "
                  "Seed matching uses local Torch, not archived update-zero weights."},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Root with run/student.pt")
    parser.add_argument("--vocab", type=Path, required=True, help="BERT uncased vocab.txt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", type=Path, default=RESULTS / "word_order_task.json")
    parser.add_argument("--probe", type=Path, default=RESULTS / "probe_clean.json")
    parser.add_argument("--sweep", type=Path, default=RESULTS / "sweep_why_campaign.json")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-pairs", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pair-limit", type=int, help="Explicitly labelled bounded invocation")
    parser.add_argument("--run-id", action="append", help="Limit to selected checkpoint(s)")
    args = parser.parse_args()
    if min(args.batch_pairs, args.threads, args.pair_limit or 1) < 1:
        parser.error("thread, pair and batch counts must be positive")
    with threadpool_limits(limits=args.threads):
        report = execute(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(args.out)
    print("CHECKPOINT_PROBE "+json.dumps(report["primary_final_layer"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
