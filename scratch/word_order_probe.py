"""Probe any encoder on the word-order task, where a bag of words is at chance by construction.

Each item is a real sentence or the same sentence with one adjacent function-word swap. The two
classes share their vocabulary exactly, so a unigram model cannot separate them. Anything above
0.5 is evidence that the encoder represents word order.

Reports three references alongside the students, because a student number is meaningless without
them:

  tfidf unigram   must be 0.5000. If it is not, the task is leaking and the run is void.
  tfidf bigram    what surface word pairs can do on their own
  frozen BERT     whether the readout can detect order at all. If BERT is also at chance, the
                  probe is broken, not the students.

Usage:
    python scratch/word_order_probe.py --task task.json --out out.json \
        --student run/student.pt [--student ...] [--bert bert-base-uncased]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_items(path: Path, seed: int) -> tuple[list[str], list[int], list[str], list[int]]:
    data = json.loads(path.read_text())
    pairs = data["pairs_data"]
    random.Random(seed).shuffle(pairs)
    split = int(len(pairs) * 0.8)
    train_pairs, test_pairs = pairs[:split], pairs[split:]

    def flatten(chunk):
        texts, labels = [], []
        for pair in chunk:
            texts.extend([pair["text_a"], pair["text_b"]])
            labels.extend([pair["label_a"], pair["label_b"]])
        return texts, labels

    train_texts, train_labels = flatten(train_pairs)
    test_texts, test_labels = flatten(test_pairs)
    return train_texts, train_labels, test_texts, test_labels


def tfidf_reference(train_texts, train_labels, test_texts, test_labels, ngram, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = TfidfVectorizer(ngram_range=ngram, min_df=1, sublinear_tf=True, token_pattern=r"\S+")
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    model.fit(vectorizer.fit_transform(train_texts), train_labels)
    return float(model.score(vectorizer.transform(test_texts), test_labels))


def probe_arrays(train_x, train_y, test_x, test_y, seed: int) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed, solver="lbfgs")
    model.fit(scaler.fit_transform(train_x), train_y)
    return float(model.score(scaler.transform(test_x), test_y))


def student_features(student: Path, texts, max_length: int, device):
    import torch
    from transformers import AutoTokenizer

    from src.evaluate import masked_mean_pooling
    from src.train import load_exported_student

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = load_exported_student(student, device=str(device)).to(device).eval()
    model.requires_grad_(False)
    features = []
    for start in range(0, len(texts), 64):
        chunk = texts[start: start + 64]
        batch = tokenizer(chunk, truncation=True, max_length=max_length,
                          padding="max_length", return_tensors="pt")
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].bool().to(device)
        with torch.no_grad():
            output = model(ids, mask, return_hidden_states=True)
        pooled = masked_mean_pooling(
            output.hidden_states[-1], mask, ids, special_token_ids=tokenizer.all_special_ids
        )
        features.append(pooled.cpu().numpy())
    return np.concatenate(features, axis=0)


def bert_features(texts, max_length: int, device, model_name: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from src.evaluate import masked_mean_pooling

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    encoder.requires_grad_(False)
    features = []
    for start in range(0, len(texts), 32):
        chunk = texts[start: start + 32]
        batch = tokenizer(chunk, truncation=True, max_length=max_length,
                          padding="max_length", return_tensors="pt")
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].bool().to(device)
        with torch.no_grad():
            hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = masked_mean_pooling(hidden, mask, ids,
                                     special_token_ids=tokenizer.all_special_ids)
        features.append(pooled.cpu().numpy())
    return np.concatenate(features, axis=0)


def hf_features(model_dir, texts, max_length: int, device):
    """Features from any Hugging Face masked-LM checkpoint, local directory or hub id."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from src.evaluate import masked_mean_pooling

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    base = AutoModel.from_pretrained(str(model_dir))
    model = base.to(device).eval()
    model.requires_grad_(False)
    features = []
    for start in range(0, len(texts), 32):
        chunk = texts[start: start + 32]
        batch = tokenizer(chunk, truncation=True, max_length=max_length,
                          padding="max_length", return_tensors="pt")
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].bool().to(device)
        with torch.no_grad():
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = masked_mean_pooling(hidden, mask, ids,
                                     special_token_ids=tokenizer.all_special_ids)
        features.append(pooled.cpu().numpy())
    return np.concatenate(features, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--student", type=Path, action="append", default=[])
    parser.add_argument("--bert", default=None)
    parser.add_argument("--model", type=Path, action="append", default=[],
                        help="a continued-pretraining HF directory to probe as an arm")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import torch

    device = torch.device(args.device)
    torch.set_num_threads(4)

    train_texts, train_labels, test_texts, test_labels = load_items(args.task, args.seed)
    report = {
        "task": str(args.task),
        "train_items": len(train_texts),
        "test_items": len(test_texts),
        "chance": 0.5,
        "references": {},
        "students": {},
    }

    report["references"]["tfidf_unigram"] = tfidf_reference(
        train_texts, train_labels, test_texts, test_labels, (1, 1), args.seed)
    report["references"]["tfidf_bigram"] = tfidf_reference(
        train_texts, train_labels, test_texts, test_labels, (1, 2), args.seed)
    print(json.dumps({"reference": report["references"]}), flush=True)

    if args.bert:
        train_x = bert_features(train_texts, args.max_length, device, args.bert)
        test_x = bert_features(test_texts, args.max_length, device, args.bert)
        accuracy = probe_arrays(train_x, train_labels, test_x, test_labels, args.seed)
        report["references"]["bert"] = accuracy
        print(json.dumps({"bert": accuracy}), flush=True)

    for model_dir in args.model:
        label = model_dir.parent.name if model_dir.name == "model" else model_dir.name
        train_x = hf_features(model_dir, train_texts, args.max_length, device)
        test_x = hf_features(model_dir, test_texts, args.max_length, device)
        accuracy = probe_arrays(train_x, train_labels, test_x, test_labels, args.seed)
        report["students"][f"cpt:{label}"] = {
            "accuracy": accuracy, "above_chance": accuracy > 0.5,
        }
        print(json.dumps({f"cpt:{label}": accuracy}), flush=True)

    for student in args.student:
        train_x = student_features(student, train_texts, args.max_length, device)
        test_x = student_features(student, test_texts, args.max_length, device)
        accuracy = probe_arrays(train_x, train_labels, test_x, test_labels, args.seed)
        report["students"][student.parent.name] = {
            "accuracy": accuracy,
            "above_chance": accuracy > 0.5,
        }
        print(json.dumps({student.parent.name: accuracy}), flush=True)

    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
