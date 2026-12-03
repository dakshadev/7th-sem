"""Is the word-order information absent from the student, or present but unreadable?

A linear probe at chance has two explanations: the representation does not distinguish the two
strings at all, or it distinguishes them in a way a linear readout cannot find. Those have opposite
implications, so measure the distance directly.

For every pair, compute the cosine between the pooled vector of the real sentence and the pooled
vector of the swapped one. A model that cannot tell them apart puts them at cosine 1.0. A model that
can puts them further apart. This does not depend on the readout at all.

Usage:
    python scratch/order_distance.py --task task.json --out out.json [--model DIR|--student PT]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MAX_LENGTH = 64


def pooled(fn, texts, device):
    return np.concatenate([fn(texts[start: start + 64]) for start in range(0, len(texts), 64)])


def make_student_fn(path: Path, device):
    import torch
    from transformers import AutoTokenizer

    from src.evaluate import masked_mean_pooling
    from src.train import load_exported_student

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = load_exported_student(path, device=str(device)).to(device).eval()
    model.requires_grad_(False)

    def fn(chunk):
        batch = tokenizer(chunk, truncation=True, max_length=MAX_LENGTH,
                          padding="max_length", return_tensors="pt")
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].bool().to(device)
        with torch.no_grad():
            out = model(ids, mask, return_hidden_states=True)
        return masked_mean_pooling(out.hidden_states[-1], mask, ids,
                                   special_token_ids=tokenizer.all_special_ids).cpu().numpy()

    return fn


def make_hf_fn(name: str, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from src.evaluate import masked_mean_pooling

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    model.requires_grad_(False)

    def fn(chunk):
        batch = tokenizer(chunk, truncation=True, max_length=MAX_LENGTH,
                          padding="max_length", return_tensors="pt")
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].bool().to(device)
        with torch.no_grad():
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        return masked_mean_pooling(hidden, mask, ids,
                                   special_token_ids=tokenizer.all_special_ids).cpu().numpy()

    return fn


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--student", type=Path, action="append", default=[])
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=600)
    args = parser.parse_args()

    import torch

    device = torch.device(args.device)
    torch.set_num_threads(4)

    pairs = json.loads(args.task.read_text())["pairs_data"][: args.limit]
    left = [pair["text_a"] for pair in pairs]
    right = [pair["text_b"] for pair in pairs]

    report = {"pairs": len(pairs), "models": {}}

    def measure(label, fn):
        a = pooled(fn, left, device)
        b = pooled(fn, right, device)
        dots = (a * b).sum(axis=1)
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cosine = dots / np.maximum(norms, 1e-8)
        report["models"][label] = {
            "mean_pairwise_cosine": float(cosine.mean()),
            "min_cosine": float(cosine.min()),
            "p10_cosine": float(np.percentile(cosine, 10)),
            "fraction_above_0.99": float((cosine > 0.99).mean()),
            "mean_vector_norm": float(np.linalg.norm(a, axis=1).mean()),
        }
        print(json.dumps({label: report["models"][label]}), flush=True)

    for name in args.model:
        measure(name, make_hf_fn(name, device))
    for path in args.student:
        measure(path.parent.name, make_student_fn(path, device))

    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
