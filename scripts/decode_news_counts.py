"""Count topic tokens decoded from frozen final-layer states, without oracle positions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import BertTokenizerFast

from scripts.run_frozen_diagnostics import RESULTS, fit_topic, source_rows
from scripts.run_news_layer_grid import Rows, batches, digest, save, tokenizer_hashes
from src.model import SmallEncoder
from src.train import load_exported_student

SEED = 313
MODES = ('mean_vector', 'actual_counts', 'decoded_counts')
Batch = tuple[torch.Tensor, torch.Tensor]


def count_articles(rows: np.ndarray, words: np.ndarray, docs: int, topics: int) -> np.ndarray:
    keep = words != 0
    count = np.bincount(rows[keep] * topics + words[keep] - 1, minlength=docs * topics)
    return count.reshape(docs, topics)


def tally(labels: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    return {'correct_topic': int(np.sum((pred == labels) & (labels != 0))),
            'predicted_topic': int(np.count_nonzero(pred)),
            'actual_topic': int(np.count_nonzero(labels)),
            'eligible': len(labels)}


def select_threshold(labels: np.ndarray, best: np.ndarray, scores: np.ndarray) -> float:
    if not np.any(labels) or not np.any(labels == 0):
        raise ValueError('Calibration needs topic and background tokens')
    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 201)))
    actual = np.count_nonzero(labels)

    def quality(cutoff: float) -> tuple[float, float]:
        accepted = scores >= cutoff
        right = np.sum(accepted & (best == labels))
        return float(2 * right / (actual + accepted.sum())), float(cutoff)

    return max((float(v) for v in grid), key=quality)


def restrict(rows: Rows, order: np.ndarray) -> Rows:
    return Rows([rows.ids[i] for i in order], [rows.labels[i] for i in order],
                [rows.texts[i] for i in order])


def positions(
    encoded: list[Batch], specials: list[int], lookup: torch.Tensor,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    special = torch.tensor(specials)
    result = []
    for ids, mask in encoded:
        row, col = torch.where(mask & ~torch.isin(ids, special))
        result.append((row.numpy(), col.numpy(), lookup[ids[row, col]].numpy()))
    return result


def sample_fit(labels: np.ndarray, topic_count: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    chosen = []
    for k in range(topic_count + 1):
        candidates = np.flatnonzero(labels == k)
        if len(candidates) < 20:
            raise ValueError(f'Too few decoder-training positions for token {k}')
        limit = 16000 if k == 0 else 600
        chosen.append(rng.choice(candidates, min(limit, len(candidates)), replace=False))
    return np.sort(np.concatenate(chosen))


@torch.inference_mode()
def encode_positions(
    model: SmallEncoder, texts: list[Batch],
    pos: list[tuple[np.ndarray, np.ndarray, np.ndarray]], selected: np.ndarray | None = None,
) -> Any:
    start = 0
    for (ids, mask), (row, col, _) in zip(texts, pos, strict=True):
        end = start + len(row)
        if selected is not None:
            lo, hi = np.searchsorted(selected, [start, end])
            indices = selected[lo:hi] - start
            row, col = row[indices], col[indices]
        start = end
        if len(row):
            state = model(ids, mask).last_hidden_state
            yield state[row, col].numpy()
        else:
            yield np.empty((0, model.config.width), dtype=np.float32)


def best_topics(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Maximum topic-vs-background margin. No token IDs or labels enter this decision.
    best = scores[:, 1:].argmax(axis=1) + 1
    return best, scores[np.arange(len(scores)), best] - scores[:, 0]


def decode(
    model: SmallEncoder, classifier: Any, encoded: list[Batch],
    pos: list[tuple[np.ndarray, np.ndarray, np.ndarray]], cutoff: float | None,
    topics: int,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, dict]:
    matrices, predictions, margins = [], [], []
    totals = dict.fromkeys(('correct_topic', 'predicted_topic', 'actual_topic', 'eligible'), 0)
    hidden = encode_positions(model, encoded, pos)
    for (ids, _), (row, _, truth), x in zip(encoded, pos, hidden, strict=True):
        if len(x):
            best, score = best_topics(classifier.decision_function(x))
        else:
            best, score = np.array([], dtype=np.int64), np.array([], dtype=np.float64)
        if cutoff is None:
            predictions.append(best)
            margins.append(score)
        else:
            pred = np.where(score >= cutoff, best, 0)
            matrices.append(count_articles(row, pred, len(ids), topics))
            for k, v in tally(truth, pred).items():
                totals[k] += v
    if cutoff is None:
        return np.concatenate(predictions), np.concatenate(margins)
    return np.concatenate(matrices), totals


def true_counts(
    encoded: list[Batch], pos: list[tuple[np.ndarray, np.ndarray, np.ndarray]], topics: int,
) -> np.ndarray:
    return np.concatenate([count_articles(row, y, len(ids), topics)
                           for (ids, _), (row, _, y) in zip(encoded, pos, strict=True)])


def frozen_model(key: str, args: argparse.Namespace, grid: dict, config: Any) -> SmallEncoder:
    recipe, tag = key.split('-')
    seed = int(tag[1:])
    expected = grid['models'][key]['weight_sha256']
    if recipe != 'init':
        path = args.weights / f'b5000000-s{seed}-{recipe}' / 'student.pt'
        if digest(path) != expected:
            raise ValueError(f'Checkpoint hash mismatch: {key}')
        return load_exported_student(path)
    if config is None:
        raise ValueError('Need the checkpoint architecture')
    torch.manual_seed(seed)
    model = SmallEncoder(config).eval()
    witness = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        witness.update(name.encode())
        witness.update(tensor.numpy().tobytes())
    if witness.hexdigest() != expected:
        raise ValueError(f'Untrained-model weight hash mismatch: {key}')
    return model


def train_partition(labels: list[int]) -> dict[str, np.ndarray]:
    partition, news = train_test_split(np.arange(len(labels)), test_size=0.5,
                                       random_state=SEED, stratify=labels)
    fit, cal = train_test_split(partition, test_size=0.2, random_state=SEED,
                                stratify=np.asarray(labels)[partition])
    return {k: np.sort(v) for k, v in (('decoder', fit), ('calibration', cal), ('news', news))}


def run(args: argparse.Namespace) -> None:
    start = perf_counter()
    split_file = RESULTS / 'ag_news_split.json'
    diagnostic_file = RESULTS / 'frozen_token_pooling.json'
    grid = json.loads((RESULTS / 'news_layer_grid.json').read_bytes())
    previous = json.loads(diagnostic_file.read_bytes())
    if not (digest(split_file) == grid['manifest_sha256'] == previous['split_sha256']):
        raise ValueError('Inputs refer to different article splits')
    splits = source_rows(args, json.loads(split_file.read_bytes()))
    train, test = splits['train'], splits['test']
    partition = train_partition(train.labels)
    groups = {k: restrict(train, take) for k, take in partition.items()}
    groups['test'] = test
    tokenizer_hashes(args.tokenizer)
    tok = BertTokenizerFast.from_pretrained(args.tokenizer, local_files_only=True)
    words = previous['topic_wordpieces']
    token_ids = tok.convert_tokens_to_ids(words)
    topics = len(words)
    if topics != 24 or len(set(token_ids)) != topics or tok.unk_token_id in token_ids:
        raise ValueError('Could not lock the exact topic vocabulary')
    lookup = torch.zeros(tok.vocab_size, dtype=torch.long)
    lookup[token_ids] = torch.arange(1, topics + 1)
    encoded = {key: batches(tok, group, args.batch_size) for key, group in groups.items()}
    pos = {key: positions(value, tok.all_special_ids, lookup) for key, value in encoded.items()}
    actual = {key: true_counts(encoded[key], pos[key], topics) for key in ('news', 'test')}
    fit_labels = np.concatenate([truth for _, _, truth in pos['decoder']])
    cal_labels = np.concatenate([truth for _, _, truth in pos['calibration']])
    take = sample_fit(fit_labels, topics)
    y, target = np.array(groups['news'].labels), np.array(test.labels)
    ref = fit_topic(np.log1p(actual['news']), y, np.log1p(actual['test']), target)
    results: dict[str, Any] = {
        'source_sha256': digest(Path(__file__)), 'manifest_sha256': digest(split_file),
        'topics_sha256': digest(diagnostic_file), 'seed': SEED, 'device': 'cpu',
        'torch': str(torch.__version__), 'topic_wordpieces': words, 'token_ids': token_ids,
        'article_ids': {key: group.ids for key, group in groups.items()},
        'token_decoder_train_class_counts': np.bincount(fit_labels[take]).tolist(),
        'actual_counts': ref, 'models': {}, 'stage': 'full',
        'true_test_topic_tokens': int(actual['test'].sum()),
        'nonempty_test_articles': int((actual['test'].sum(1) > 0).sum()),
    }
    config = None
    for key, evidence in sorted(grid['models'].items()):
        model = frozen_model(key, args, grid, config)
        if config is not None and model.config != config:
            raise ValueError('Different architectures in the model grid')
        config = model.config
        if set(config.special_token_ids) != set(tok.all_special_ids):
            raise ValueError('Tokenizer/model specials disagree')
        x = np.concatenate(list(encode_positions(model, encoded['decoder'], pos['decoder'], take)))
        clf = make_pipeline(StandardScaler(), RidgeClassifier(alpha=10, class_weight='balanced'))
        clf.fit(x, fit_labels[take])
        best, score = decode(model, clf, encoded['calibration'], pos['calibration'], None, topics)
        cutoff = select_threshold(cal_labels, best, score)
        train_count, _ = decode(model, clf, encoded['news'], pos['news'], cutoff, topics)
        test_count, stats = decode(model, clf, encoded['test'], pos['test'], cutoff, topics)
        if stats['actual_topic'] != results['true_test_topic_tokens']:
            raise ValueError('Token accounting differs from actual counts')
        file = args.features / grid['feature_run'] / evidence['features']
        if digest(file) != evidence['feature_sha256']:
            raise ValueError('Averaged-vector feature checksum mismatch')
        with np.load(file, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['train_ids'], train.ids)
            np.testing.assert_array_equal(arrays['test_ids'], test.ids)
            v = fit_topic(arrays['train_L4'][partition['news']], y, arrays['test_L4'], target)
        d = fit_topic(np.log1p(train_count), y, np.log1p(test_count), target)
        results['models'][key] = {
            'weight_sha256': evidence['weight_sha256'], 'mean_vector': v, 'decoded_counts': d,
            'decoder_threshold': cutoff, 'token_recovery': stats,
            'exact_article_count_vectors': int(np.all(actual['test'] == test_count, axis=1).sum()),
            'l1_count_error': int(np.abs(actual['test'] - test_count).sum()),
        }
        print(key, 'mean', v['accuracy'], 'actual', ref['accuracy'], 'decoded', d['accuracy'],
              'token counts', stats, flush=True)
        save(args.out.with_name(args.out.stem + '-partial.json'), {**results, 'stage': 'partial'})
    results['seconds'] = perf_counter() - start
    save(args.out, results)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('news', 'tokenizer', 'weights', 'features', 'out'):
        p.add_argument(f'--{flag}', required=True, type=Path)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == '__main__':
    main()
