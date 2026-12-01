"""Decide the mechanism: does training destroy token identity in the representation?

AG News is largely lexical. A random-init encoder still separates topics because its mean-pooled
token embeddings act like a noisy bag of words, and a bag of words is exactly what TF-IDF uses to
reach 0.875 on this probe. If training replaces token identity with contextual prediction, the
lexical signal a mean-pooled probe relies on is destroyed, and accuracy falls even though the
training loss is falling.

This measures that directly: how well the hidden state at a position still identifies which token
was there. High decodability means the representation still carries word identity.

Usage:
    python scratch/token_identity_probe.py --run runs/b5000000-s17-a2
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
TOP_TOKENS = 200
SENTENCES = 600
MAX_LENGTH = 64


def load_encoder(run: Path | None, device: torch.device) -> tuple[SmallEncoder, ExperimentConfig]:
    if run is None:
        config = ExperimentConfig.from_dict(json.loads(Path("configs/mlm_c2_v2.json").read_text()))
        torch.manual_seed(0)
        model = SmallEncoder(config.model)          # same default init the probe's band uses
    else:
        payload = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
        config = ExperimentConfig.from_dict(payload["config"])
        model = SmallEncoder(config.model)
        model.load_state_dict(payload["student"])
    model.to(device).eval()
    model.requires_grad_(False)
    return model, config


def collect(model: SmallEncoder, config, texts, tokenizer, device, vocab_ids):
    hidden, labels = [], []
    for text in texts:
        encoded = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        ids = encoded["input_ids"].to(device)
        mask = encoded["attention_mask"].bool().to(device)
        with torch.no_grad():
            output = model(ids, mask, return_hidden_states=True)
        states = output.hidden_states[-1][0].cpu().numpy()
        flat_ids = ids[0].cpu().numpy()
        for position, token_id in enumerate(flat_ids):
            if token_id in vocab_ids:
                hidden.append(states[position])
                labels.append(vocab_ids[token_id])
    return np.asarray(hidden), np.asarray(labels)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None, help="run directory, or omit for init")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from datasets import load_dataset
    from sklearn.linear_model import LogisticRegression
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
    vocab_ids = {tid: index for index, tid in enumerate(top)}

    model, config = load_encoder(args.run, device)
    hidden, labels = collect(model, config, texts, tokenizer, device, vocab_ids)
    if len(hidden) < 200:
        raise SystemExit("not enough labelled positions")

    split = int(len(hidden) * 0.8)
    classifier = LogisticRegression(C=1.0, max_iter=200, solver="lbfgs", n_jobs=4)
    classifier.fit(hidden[:split], labels[:split])
    accuracy = float(classifier.score(hidden[split:], labels[split:]))
    chance = 1.0 / TOP_TOKENS

    report = {
        "run": str(args.run) if args.run else "random-init",
        "token_identity_accuracy": accuracy,
        "chance": chance,
        "positions": int(len(hidden)),
        "tokens": TOP_TOKENS,
    }
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
