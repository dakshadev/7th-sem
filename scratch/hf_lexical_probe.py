"""Probe a Hugging Face encoder on the same AG News split the students were scored on.

Used to ask whether our corpus helps or hurts a model that already works. Same stratified 6000/2000
split, same linear readout, same pooling as the student probe, so the numbers sit in one table.

Usage:
    python scratch/hf_lexical_probe.py --out out.json --model DIR [--model DIR] [--baseline ID]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEED = 42
TRAIN, TEST = 6000, 2000
MAX_LENGTH = 128


def stratified(rows, limit, seed):
    by_class: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        by_class.setdefault(int(row["label"]), []).append(index)
    rng = np.random.default_rng(seed)
    wanted = limit // len(by_class)
    chosen = []
    for label in sorted(by_class):
        pool = np.array(by_class[label])
        chosen.extend(rng.permutation(pool)[:wanted].tolist())
    return [rows[i] for i in sorted(chosen)]


def features(model_dir, texts, device, pooling: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir)).to(device).eval()
    model.requires_grad_(False)
    out = []
    for start in range(0, len(texts), 32):
        chunk = texts[start: start + 32]
        batch = tokenizer(chunk, truncation=True, max_length=MAX_LENGTH,
                          padding="max_length", return_tensors="pt")
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].bool().to(device)
        with torch.no_grad():
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        if pooling == "cls":
            pooled = hidden[:, 0]
        else:
            keep = mask.unsqueeze(-1).to(hidden.dtype)
            special = torch.tensor(list(tokenizer.all_special_ids), device=device)
            keep = keep * (~torch.isin(ids, special)).unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pooling", default="mean", choices=["mean", "cls"])
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_rows = stratified(list(load_dataset("fancyzhx/ag_news", split="train")), TRAIN, SEED)
    test_rows = stratified(list(load_dataset("fancyzhx/ag_news", split="test")), TEST, SEED)
    x_train = [r["text"] for r in train_rows]
    x_test = [r["text"] for r in test_rows]
    y_train = [int(r["label"]) for r in train_rows]
    y_test = [int(r["label"]) for r in test_rows]

    report = {"pooling": args.pooling, "train": len(x_train), "test": len(x_test), "models": {}}
    targets = list(args.model) + ([args.baseline] if args.baseline else [])
    for name in targets:
        tr = features(name, x_train, device, args.pooling)
        te = features(name, x_test, device, args.pooling)
        scaler = StandardScaler()
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        clf.fit(scaler.fit_transform(tr), y_train)
        accuracy = float(clf.score(scaler.transform(te), y_test))
        label = str(name)
        report["models"][label] = {"accuracy": accuracy}
        print(json.dumps({label: accuracy}), flush=True)

    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
