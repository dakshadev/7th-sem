"""Why does training hurt a lexical probe? Measure what changes in the pooled vector.

The probe reads one vector per sentence: the mean over token positions. Three candidate
explanations survive everything else:

  identity loss   the pooled vector forgets which words were present. Measured as how well a
                  linear probe recovers the token from its own pooled contribution, and as the
                  cosine similarity between occurrences of the same word.
  mixing          the pooled vector becomes dominated by context, so two different words in
                  similar sentences look alike. Measured as the cosine between different words.
  scale           the trained representation has a different spread, which would make the
                  comparison unfair rather than the representation worse.

Each model is measured on the same sentences with the same token bucket, so differences are
attributable to the model and not the data.

Usage:
    python scratch/representation_diagnostic.py --out diag.json RUN [RUN ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ExperimentConfig  # noqa: E402
from src.model import SmallEncoder  # noqa: E402

TOKENIZER = "bert-base-uncased"
TOP_TOKENS = 150
SENTENCES = 500
MAX_LENGTH = 64


def load(run: Path | None, device):
    if run is None or str(run) == "init":
        config = ExperimentConfig.from_dict(json.loads(Path("configs/mlm_c2_v2.json").read_text()))
        torch.manual_seed(0)
        model = SmallEncoder(config.model)
        name = "init"
    else:
        payload = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
        config = ExperimentConfig.from_dict(payload["config"])
        model = SmallEncoder(config.model)
        model.load_state_dict(payload["student"])
        name = run.name
    model.to(device).eval().requires_grad_(False)
    return name, model, config


def pooled_and_tokens(model, tokenizer, texts, device, vocab_ids):
    pooled, per_word = [], {}
    for text in texts:
        batch = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].bool().to(device)
        with torch.no_grad():
            output = model(ids, mask, return_hidden_states=True)
        states = output.hidden_states[-1][0].cpu().numpy()
        flat = ids[0].cpu().numpy()
        keep = [i for i, token_id in enumerate(flat) if token_id in vocab_ids]
        if not keep:
            continue
        pooled.append(states[keep].mean(axis=0))
        for position in keep:
            per_word.setdefault(int(flat[position]), []).append(states[position])
    return np.asarray(pooled), per_word


def cos(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    device = torch.device(args.device)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    data = load_dataset("fancyzhx/ag_news", split="train")
    texts = [row["text"] for row in data.select(range(min(SENTENCES, len(data))))]

    counts: dict[int, int] = {}
    for text in texts:
        for token_id in tokenizer(text)["input_ids"]:
            counts[token_id] = counts.get(token_id, 0) + 1
    top = [tid for tid, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:TOP_TOKENS]]
    vocab_ids = set(top)

    report = {}
    for run in (args.runs or [None]):
        name, model, config = load(run, device)
        pooled, per_word = pooled_and_tokens(model, tokenizer, texts, device, vocab_ids)

        # within-word: same word, different sentences. between-word: different words.
        within, between = [], []
        representative = {word: vectors[0] for word, vectors in per_word.items() if len(vectors) > 3}
        for word, vectors in per_word.items():
            if len(vectors) < 4:
                continue
            sample = vectors[:12]
            for i in range(len(sample)):
                for j in range(i + 1, len(sample)):
                    within.append(cos(sample[i], sample[j]))
        words = list(representative)
        for i, word_a in enumerate(words):
            for word_b in words[i + 1: i + 25]:
                between.append(cos(representative[word_a], representative[word_b]))

        norms = np.linalg.norm(pooled, axis=1)
        report[name] = {
            "sentences": int(len(pooled)),
            "vector_norm_mean": float(norms.mean()),
            "vector_norm_sd": float(norms.std()),
            "within_word_cosine": float(np.mean(within)) if within else None,
            "between_word_cosine": float(np.mean(between)) if between else None,
            "separation": (float(np.mean(within) - np.mean(between))
                           if within and between else None),
            "pooled_variance_across_sentences": float(pooled.var(axis=0).mean()),
        }
        print(json.dumps({name: report[name]}), flush=True)

    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
