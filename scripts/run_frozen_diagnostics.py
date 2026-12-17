"""Diagnose frozen news transfer with matched classifier, pooling and token probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_selection import chi2
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import BertTokenizerFast

from scripts.run_news_layer_grid import (
    PINNED,
    REVISION,
    Rows,
    batches,
    digest,
    save,
    tokenizer_hashes,
)
from src.model import SmallEncoder
from src.train import load_exported_student

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/person1'
Batch = tuple[torch.Tensor, torch.Tensor]
Positions = tuple[int, np.ndarray, np.ndarray, np.ndarray]
SEED = 211


def presence(encoded: list[Batch], vocab: int) -> csr_matrix:
    docs, words = [], []
    start = 0
    for ids, mask in encoded:
        ri, ti = torch.where(mask)
        docs.append(ri.numpy() + start)
        words.append(ids[ri, ti].numpy())
        start += len(ids)
    rr, cc = np.concatenate(docs), np.concatenate(words)
    matrix = csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(start, vocab))
    matrix.data.fill(1)
    return matrix


def idf(present: csr_matrix, specials: list[int]) -> torch.Tensor:
    weights = np.log((1 + present.shape[0]) / (1 + np.asarray(present.sum(0)).ravel())) + 1
    weights[specials] = 0
    return torch.from_numpy(weights.astype(np.float32))


def article_frequency(encoded: list[Batch], vocab: int, specials: list[int]) -> torch.Tensor:
    return idf(presence(encoded, vocab), specials)


def pool_words(hidden: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (hidden * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-8)


def sample_positions(encoded: list[Batch], tokens: list[int], cap: int) -> list[Positions]:
    rng = np.random.default_rng(SEED)
    lookup = {token: k for k, token in enumerate(tokens)}
    by_label: list[list[tuple[int, int, int, int]]] = [[] for _ in tokens]
    target = torch.tensor(tokens)
    for batch, (ids, mask) in enumerate(encoded):
        row, col = torch.where(mask & torch.isin(ids, target))
        for ri, ci, token in zip(row.tolist(), col.tolist(), ids[row, col].tolist(), strict=True):
            label = lookup[token]
            by_label[label].append((batch, ri, ci, label))
    selected: dict[int, list[tuple[int, int, int]]] = {}
    for group in by_label:
        for ix in sorted(rng.choice(len(group), min(cap, len(group)), replace=False)):
            batch, row, col, label = group[ix]
            selected.setdefault(batch, []).append((row, col, label))
    return [(k, *np.asarray(v, dtype=np.int64).T) for k, v in sorted(selected.items())]


def topic_tokens(matrix: csr_matrix, y: list[int], tok: BertTokenizerFast) -> list[int]:
    tokens = sorted(i for word, i in tok.get_vocab().items() if word.isalpha() and len(word) >= 4)
    counts = np.asarray(matrix.sum(0)).ravel()
    candidates = [i for i in tokens if counts[i] >= 100]
    chosen = []
    for label in range(4):
        positive = np.asarray(y) == label
        chi = chi2(matrix[:, candidates], positive)[0]
        enriched = np.asarray(matrix[positive][:, candidates].mean(0)).ravel()
        enriched -= np.asarray(matrix[~positive][:, candidates].mean(0)).ravel()
        ranked = [candidates[i] for i in np.argsort(-chi, kind='stable') if enriched[i] > 0]
        chosen.extend([i for i in ranked if i not in chosen][:6])
    if len(chosen) != 24:
        raise ValueError('Too few positively enriched topic tokens')
    return chosen


def metric(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    return {'accuracy': float(accuracy_score(y, p)),
            'macro_f1': float(f1_score(y, p, average='macro', zero_division=0)),
            'predictions': p.tolist()}


def fit_topic(x: np.ndarray, y: np.ndarray, test: np.ndarray, labels: np.ndarray) -> dict:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=42))
    return metric(labels, model.fit(x, y).predict(test))


def readout(x: np.ndarray, y: np.ndarray, test: np.ndarray, labels: np.ndarray) -> dict:
    fit, val = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
    outcomes = {}
    for family in ('linear', 'rbf'):
        candidates = []
        values = [(0.0, c) for c in (0.1, 1.0, 10.0)] if family == 'linear' else [
            (scale / x.shape[1], c) for scale in (0.25, 1.0, 4.0) for c in (1.0, 10.0)
        ]
        for gamma, c in values:
            steps = [StandardScaler()]
            if family == 'rbf':
                steps.append(Nystroem(
                    gamma=gamma, n_components=min(len(fit), 384), random_state=SEED,
                ))
            model = make_pipeline(*steps, LogisticRegression(C=c, max_iter=1000, random_state=42))
            validation = float(model.fit(x[fit], y[fit]).score(x[val], y[val]))
            candidates.append((validation, model, gamma, c))
        best, model, gamma, c = max(candidates, key=lambda item: item[0])
        model.fit(x, y)
        outcomes[family] = {**metric(labels, model.predict(test)), 'validation_accuracy': best,
                            'gamma': gamma, 'C': c}
    return outcomes


@torch.inference_mode()
def features(
    model: SmallEncoder, encoded: list[Batch], idf_weights: torch.Tensor, picks: list[Positions],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    rows = {k: (ri, ci, y) for k, ri, ci, y in picks}
    collect = [{f'L{i}': [] for i in range(5)} for _ in range(3)]
    token_labels = []
    embed: list[torch.Tensor] = []

    def capture(_module: torch.nn.Module, _args: tuple, output: torch.Tensor) -> None:
        embed.append(output)

    with model.embedding_dropout.register_forward_hook(capture):
        for batch, (ids, mask) in enumerate(encoded):
            embed.clear()
            h = model(ids, mask, return_hidden_states=True).hidden_states
            uniform = mask & (idf_weights[ids] != 0)
            weighted = mask * idf_weights[ids]
            for i, hidden in enumerate((*embed, *h)):
                key = f'L{i}'
                collect[0][key].append(pool_words(hidden, uniform).numpy())
                collect[1][key].append(pool_words(hidden, weighted).numpy())
                if batch in rows:
                    ri, ci, _ = rows[batch]
                    collect[2][key].append(hidden[ri, ci].numpy())
            if batch in rows:
                token_labels.append(rows[batch][2])
    a, b, c = ({key: np.concatenate(values) for key, values in group.items()}
               for group in collect)
    return a, b, c, np.concatenate(token_labels)


def source_rows(args: argparse.Namespace, manifest: dict) -> dict[str, Rows]:
    if manifest['revision'] != REVISION:
        raise ValueError('Unexpected news revision')
    splits = {}
    for split, size in (('train', 6000), ('test', 2000)):
        path = args.news / f'{split}.parquet'
        sample = manifest['splits'][split]
        if digest(path) != PINNED[split] or sample['sha256'] != PINNED[split]:
            raise ValueError(f'Source hash mismatch: {split}')
        data = pq.read_table(path, columns=['text', 'label']).to_pydict()
        ids = sample['row_ids']
        labels = [data['label'][i] for i in ids]
        if len(ids) != size or len(set(ids)) != size or labels != sample['labels']:
            raise ValueError(f'Wrong sample: {split}')
        splits[split] = Rows(ids, labels, [data['text'][i] for i in ids])
    return splits


def run(args: argparse.Namespace) -> None:
    start = perf_counter()
    manifest_path = RESULTS / 'ag_news_split.json'
    raw = manifest_path.read_bytes()
    report = json.loads((RESULTS / 'news_layer_grid.json').read_bytes())
    if hashlib.sha256(raw).hexdigest() != report['manifest_sha256']:
        raise ValueError('Feature grid and locked row manifest differ')
    splits = source_rows(args, json.loads(raw))
    train, test = (splits[k] for k in ('train', 'test'))
    y, labels = np.array(train.labels), np.array(test.labels)
    result = {'source_sha256': digest(Path(__file__)), 'split_sha256': digest(manifest_path),
              'torch': str(torch.__version__), 'readouts': {}, 'tokens_and_pooling': {}}
    if args.mode in ('all', 'nonlinear'):
        directory = args.saved_features / report['feature_run']
        for key, row in sorted(report['models'].items()):
            path = directory / row['features']
            if digest(path) != row['feature_sha256']:
                raise ValueError(f'Feature hash mismatch: {key}')
            with np.load(path, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays['train_ids'], train.ids)
                np.testing.assert_array_equal(arrays['test_ids'], test.ids)
                values = {
                    layer: readout(arrays[f'train_{layer}'], y, arrays[f'test_{layer}'], labels)
                    for layer in ('L1', 'L4')
                }
            result['readouts'][key] = values
            print('READOUT', key, {k: {a: round(d['accuracy'], 4) for a, d in v.items()}
                                  for k, v in values.items()}, flush=True)
    if args.mode in ('all', 'tokens'):
        tokenizer_hashes(args.tokenizer)
        tok = BertTokenizerFast.from_pretrained(args.tokenizer, local_files_only=True)
        encoded_train, encoded_test = (batches(tok, r, args.batch_size) for r in (train, test))
        present = presence(encoded_train, tok.vocab_size)
        weights = article_frequency(encoded_train, tok.vocab_size, tok.all_special_ids)
        tokens = topic_tokens(present, train.labels, tok)
        selected_train = sample_positions(encoded_train, tokens, 150)
        selected_test = sample_positions(encoded_test, tokens, 80)
        result['topic_wordpieces'] = tok.convert_ids_to_tokens(tokens)
        config = None
        for key in sorted(report['models']):
            recipe, tag = key.split('-')
            seed = int(tag[1:])
            if recipe == 'init':
                if config is None:
                    raise ValueError('Verify a checkpoint before making the random reference')
                torch.manual_seed(seed)
                model = SmallEncoder(config).eval()
                initial = hashlib.sha256()
                for name, tensor in model.state_dict().items():
                    initial.update(name.encode())
                    initial.update(tensor.numpy().tobytes())
                if initial.hexdigest() != report['models'][key]['weight_sha256']:
                    raise ValueError(f'Untrained weights differ: {key}')
            else:
                file = args.weights / f'b5000000-s{seed}-{recipe}' / 'student.pt'
                if digest(file) != report['models'][key]['weight_sha256']:
                    raise ValueError(f'Checkpoint hash mismatch: {key}')
                model = load_exported_student(file)
                if config is not None and model.config != config:
                    raise ValueError('Checkpoint architectures differ')
                config = model.config
            tr, tr_idf, tr_token, yt = features(model, encoded_train, weights, selected_train)
            te, te_idf, te_token, yl = features(model, encoded_test, weights, selected_test)
            if min(np.bincount(yt, minlength=len(tokens))) < 20 or min(
                np.bincount(yl, minlength=len(tokens))
            ) < 10:
                raise ValueError('A selected topic token has too little held-out support')
            result['token_test_labels'] = yl.tolist()
            result['token_train_counts'] = np.bincount(yt).tolist()
            pooled = {}
            token_scores = {}
            for layer in tr:
                pooled[layer] = {'uniform': fit_topic(tr[layer], y, te[layer], labels),
                                 'idf': fit_topic(tr_idf[layer], y, te_idf[layer], labels)}
                model_token = make_pipeline(StandardScaler(), RidgeClassifier(alpha=10))
                pred = model_token.fit(tr_token[layer], yt).predict(te_token[layer])
                token_scores[layer] = metric(yl, pred)
            result['tokens_and_pooling'][key] = {'pooling': pooled, 'token_decoder': token_scores}
            print('TOKENS/POOL', key, 'L4',
                  {k: round(v['accuracy'], 4) for k, v in pooled['L4'].items()},
                  'token L0/L4', [round(token_scores[k]['macro_f1'], 4) for k in ('L0', 'L4')],
                  flush=True)
    result['seconds'] = perf_counter() - start
    save(args.out, result)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('news', 'tokenizer', 'weights', 'saved-features', 'out'):
        p.add_argument(f'--{flag}', required=True, type=Path)
    p.add_argument('--mode', choices=('all', 'nonlinear', 'tokens'), default='all')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == '__main__':
    main()
