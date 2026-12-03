"""How much of AG News can be solved by word counts alone?

If a unigram model matches the bigram model, the benchmark needs no word order at all, and any
encoder that reorganises word order gains nothing on it. That is the claim under test.
"""
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from datasets import load_dataset

SEED = 42
TRAIN, TEST = 6000, 2000


def stratified(rows, limit, seed):
    by_class = {}
    for index, row in enumerate(rows):
        by_class.setdefault(int(row["label"]), []).append(index)
    rng = np.random.default_rng(seed)
    wanted = limit // len(by_class)
    chosen = []
    for label in sorted(by_class):
        pool = np.array(by_class[label])
        chosen.extend(rng.permutation(pool)[:wanted].tolist())
    return [rows[i] for i in sorted(chosen)]

train_rows = stratified(list(load_dataset("fancyzhx/ag_news", split="train")), TRAIN, SEED)
test_rows = stratified(list(load_dataset("fancyzhx/ag_news", split="test")), TEST, SEED)
x_train = [r["text"] for r in train_rows]
x_test = [r["text"] for r in test_rows]
y_train = [int(r["label"]) for r in train_rows]
y_test = [int(r["label"]) for r in test_rows]

# word order destroyed: same words, shuffled
rng = np.random.default_rng(SEED)
x_train_shuffled = [" ".join(rng.permutation(t.split())) for t in x_train]
x_test_shuffled = [" ".join(rng.permutation(t.split())) for t in x_test]

variants = {
    "unigram only": (1, 1),
    "unigram + bigram": (1, 2),
    "bigram only": (2, 2),
}
report = {}
for name, ngram in variants.items():
    for order, (tr, te) in {"original": (x_train, x_test),
                            "shuffled": (x_train_shuffled, x_test_shuffled)}.items():
        vec = TfidfVectorizer(ngram_range=ngram, min_df=2, sublinear_tf=True)
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        model.fit(vec.fit_transform(tr), y_train)
        acc = float(accuracy_score(y_test, model.predict(vec.transform(te))))
        report[f"{name} | {order}"] = round(acc, 4)
        print(json.dumps({f"{name} | {order}": round(acc, 4)}), flush=True)

majority = max(y_test.count(c) for c in set(y_test)) / len(y_test)
report["majority"] = round(majority, 4)
print(json.dumps({"majority": round(majority, 4)}))
open("results/person1/lexical_check.json", "w").write(json.dumps(report, indent=1))
