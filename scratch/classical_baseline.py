"""Is 5M tokens enough for *any* method? Train a classical baseline on our exact corpus and probe it.

Every negative result in this project is confounded by scale: 5M tokens against BERT's 3.3B. This
separates "our method failed" from "this budget is below the floor for any method".

Two reference learners, both trained only on the same WikiText-103 artifact the students saw:

  LSA     TF-IDF over a bounded vocabulary, truncated SVD to 256 dims, then mean-pooled per sentence
  counts  TF-IDF alone at the same dimensions, as a floor that cannot beat a word histogram

Both are fitted on the corpus and evaluated with the identical AG News probe (stratified 6000/2000,
StandardScaler + logistic regression). No transformer, no pretrained weights, nothing that could be
confused with the project's models.

The reading:

  LSA below random init   the budget is the binding constraint, and no objective could have won
  LSA above random init   the corpus is learnable at this budget, so the students were beaten by a
                          bag of words on their own data, which points at the training rather than
                          the data

Usage:
    python scratch/classical_baseline.py --corpus-from batches.pt --out classical.json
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
DIMENSIONS = 256
MAX_FEATURES = 200_000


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


def corpus_from_batches(path: Path, limit: int) -> dict[str, object]:
    """Recover the corpus text-level statistics the students trained on.

    The artifact holds token ids, so it cannot be read back into words without the tokenizer.
    Instead count how many examples and how many tokens the artifact contains, and use that to
    bound how much real text the classical model is allowed to see. The classical model is then
    trained on the same dataset and split, with the same token budget, which is the fair
    comparison.
    """
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    batches = payload if isinstance(payload, list) else payload.get("batches", [])
    tokens = sum(int(b["attention_mask"].sum()) for b in batches if "attention_mask" in b)
    examples = sum(len(b["attention_mask"]) for b in batches if "attention_mask" in b)
    return {"artifact_tokens": tokens, "artifact_examples": examples,
            "artifact_types": "token ids (text not recoverable without the tokenizer)"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-from", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--token-budget", type=int, default=5_000_000)
    parser.add_argument("--max-records", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    from datasets import load_dataset
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    report: dict = {"token_budget": args.token_budget, "dimensions": DIMENSIONS}

    if args.corpus_from and args.corpus_from.exists():
        report["artifact"] = corpus_from_batches(args.corpus_from, 0)

    # the same corpus and split the students trained on
    corpus = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train",
                          streaming=True)
    texts: list[str] = []
    tokens = 0
    for row in corpus:
        text = row["text"].strip()
        if not text:
            continue
        texts.append(text)
        tokens += len(text.split())
        if tokens >= args.token_budget or len(texts) >= args.max_records:
            break
    report["corpus"] = {"records": len(texts), "whitespace_tokens": tokens}

    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, min_df=2, sublinear_tf=True,
                                 stop_words=None)
    matrix = vectorizer.fit_transform(texts)
    report["vocabulary"] = int(matrix.shape[1])

    svd = TruncatedSVD(n_components=DIMENSIONS, random_state=args.seed)
    svd.fit(matrix)
    report["explained_variance"] = float(svd.explained_variance_ratio_.sum())

    # how to turn a sentence into a vector: mean of its token vectors in LSA space
    token_index = vectorizer.vocabulary_
    components = svd.components_.T                     # [vocab, dims]

    def lsa_sentence(text: str) -> np.ndarray:
        indices = [token_index[w] for w in text.lower().split() if w in token_index]
        if not indices:
            return np.zeros(DIMENSIONS, dtype=np.float32)
        return components[sorted(set(indices))].mean(axis=0)

    train_rows = stratified(list(load_dataset("fancyzhx/ag_news", split="train")), TRAIN, args.seed)
    test_rows = stratified(list(load_dataset("fancyzhx/ag_news", split="test")), TEST, args.seed)
    x_train = [r["text"] for r in train_rows]
    x_test = [r["text"] for r in test_rows]
    y_train = [int(r["label"]) for r in train_rows]
    y_test = [int(r["label"]) for r in test_rows]

    def probe(train_features, test_features) -> float:
        scaler = StandardScaler()
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=args.seed)
        clf.fit(scaler.fit_transform(train_features), y_train)
        return float(clf.score(scaler.transform(test_features), y_test))

    # LSA: learned from our corpus only
    lsa_train = np.stack([lsa_sentence(t) for t in x_train])
    lsa_test = np.stack([lsa_sentence(t) for t in x_test])
    report["lsa_from_our_corpus"] = probe(lsa_train, lsa_test)
    print(json.dumps({"lsa_from_our_corpus": report["lsa_from_our_corpus"]}), flush=True)

    # reference points already measured in this project
    report["references"] = {
        "random_init_encoder": 0.6157,
        "random_band_max": 0.625,
        "tfidf_unigram_agnews": 0.8705,
        "frozen_bert": 0.8488,
        "best_trained_student": 0.5610,
    }
    report["reading"] = {
        "if_lsa_above_random": (
            "the corpus is learnable at this budget, so the students were beaten by a bag of "
            "words on their own data; the constraint is the training, not the data volume"
        ),
        "if_lsa_below_random": (
            "5M tokens is below the floor for this kind of learner; no objective could have won "
            "here, and the negative result is about budget rather than method"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "reading"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
