"""Lock AG News row order and score saved and untrained encoders at every layer on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import BertTokenizerFast

from scripts.run_probe import lexical_baseline, stratified_indices
from src.evaluate import masked_mean_pooling
from src.model import SmallEncoder
from src.train import load_exported_student

REVISION = 'eb185aade064a813bc0b7f42de02595523103ca4'
PINNED = {
    'train': 'fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee',
    'test': '71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb',
}
TOKENIZER_HASHES = {
    'tokenizer.json': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98',
    'tokenizer_config.json': 'a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
}
SEEDS = (17, 43)
SAMPLE_SEED = 42


@dataclass(frozen=True)
class Rows:
    ids: list[int]
    labels: list[int]
    texts: list[str]


def locked_rows(texts: list[str], labels: list[int], limit: int) -> Rows:
    if len(texts) != len(labels) or set(labels) != {0, 1, 2, 3} or limit % 4:
        raise ValueError('Expected aligned and evenly sampled four-class news rows')
    ids = stratified_indices(labels, limit, SAMPLE_SEED)
    selected = [labels[i] for i in ids]
    if len(set(ids)) != limit or any(selected.count(i) != limit // 4 for i in range(4)):
        raise ValueError('Could not lock the requested balanced sample')
    return Rows(ids, selected, [texts[i] for i in ids])


def digest(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def tokenizer_hashes(directory: Path) -> dict[str, str]:
    for name, expected in TOKENIZER_HASHES.items():
        path = directory / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Tokenizer file missing or has unexpected bytes: {name}')
    # An extra local override can take precedence over the three verified files.
    if {p.name for p in directory.iterdir() if p.is_file()} != set(TOKENIZER_HASHES):
        raise ValueError('Use a tokenizer directory containing exactly the three pinned files')
    return TOKENIZER_HASHES.copy()


def feature_run_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix='grid-', dir=root))


@torch.inference_mode()
def extract(model: SmallEncoder, ids: torch.Tensor, keep: torch.Tensor) -> dict[str, torch.Tensor]:
    # Capture the actual embedding-stack output rather than reproducing the model's forward path.
    embedding: list[torch.Tensor] = []
    def capture(_module: torch.nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> None:
        embedding.append(output)

    with model.embedding_dropout.register_forward_hook(capture):
        states = model(ids, keep, return_hidden_states=True).hidden_states
    if len(embedding) != 1:
        raise ValueError('Did not capture exactly one embedding stack output')
    pooled = {
        f'L{i}': masked_mean_pooling(state, keep, ids, list(model.config.special_token_ids))
        for i, state in enumerate((*embedding, *states))
    }
    pooled['L1+final'] = torch.cat((pooled['L1'], pooled[f'L{len(states)}']), dim=1)
    return pooled


def score(train: np.ndarray, train_y: list[int], test: np.ndarray, test_y: list[int]) -> dict:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=42))
    prediction = pipe.fit(train, train_y).predict(test)
    return {'accuracy': float(accuracy_score(test_y, prediction)),
            'macro_f1': float(f1_score(test_y, prediction, average='macro')),
            'predictions': prediction.tolist()}


def batches(tokenizer: BertTokenizerFast, rows: Rows, size: int) -> list[tuple]:
    result = []
    for i in range(0, len(rows.ids), size):
        group = tokenizer(rows.texts[i:i+size], padding=True, truncation=True,
                          max_length=128, return_tensors='pt')
        result.append((group['input_ids'], group['attention_mask'].bool()))
    return result


def matrix(model: SmallEncoder, encoded: list[tuple]) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for ids, keep in encoded:
        for layer, vector in extract(model, ids, keep).items():
            parts.setdefault(layer, []).append(vector.numpy())
    return {layer: np.concatenate(parts[layer]) for layer in parts}


def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8', newline='\n')
    tmp.replace(path)


def run(args: argparse.Namespace) -> None:
    started = perf_counter()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    script_hash = digest(Path(__file__))
    sample, splits = {}, {}
    for name, limit in (('train', args.train), ('test', args.test)):
        path = args.news / f'{name}.parquet'
        if digest(path) != PINNED[name]:
            raise ValueError(f'Source digest mismatch: {path}')
        dataset = pq.read_table(path, columns=['text', 'label']).to_pydict()
        r = splits[name] = locked_rows(dataset['text'], dataset['label'], limit)
        sample[name] = {'row_ids': r.ids, 'labels': r.labels, 'sha256': PINNED[name],
                        'row_ids_sha256': hashlib.sha256(json.dumps(r.ids).encode()).hexdigest()}
    tokenizer_files = tokenizer_hashes(args.tokenizer)
    tokenizer = BertTokenizerFast.from_pretrained(args.tokenizer, local_files_only=True)
    if tokenizer.vocab_size != 30522:
        raise ValueError('Unexpected tokenizer')
    if len(tokenizer.all_special_ids) != 5:
        raise ValueError('Unexpected tokenizer special IDs')
    manifest = {'dataset': 'fancyzhx/ag_news', 'revision': REVISION, 'sample_seed': SAMPLE_SEED,
                'sampler': 'scripts.run_probe.stratified_indices', 'splits': sample}
    args.out.mkdir(parents=True, exist_ok=True)
    feature_dir = feature_run_directory(args.features)
    splitfile = args.out / 'ag_news_split.json'
    save(splitfile, manifest)
    train, test = splits['train'], splits['test']
    baseline_args = {'train': (train.texts, train.labels, {'split': 'train'}),
                     'test': (test.texts, test.labels, {'split': 'test'}), 'seed': SAMPLE_SEED}
    lexical = {'unigram': lexical_baseline(**baseline_args, ngram_range=(1, 1)),
               'unigram_bigram': lexical_baseline(**baseline_args)}
    train_batches = batches(tokenizer, train, args.batch_size)
    test_batches = batches(tokenizer, test, args.batch_size)
    expected = json.loads(args.original.read_bytes())['students']
    results: dict[str, Any] = {}
    for seed in SEEDS if not args.one_seed else SEEDS[:1]:
        config = None
        for recipe in ('a2', 'c2', 'init'):
            weight_sha = None
            if recipe == 'init':
                torch.manual_seed(seed)
                if config is None:
                    raise ValueError('Run checkpoint conditions before the random reference')
                model = SmallEncoder(config).eval()
                h = hashlib.sha256()
                for key, tensor in model.state_dict().items():
                    h.update(key.encode())
                    h.update(tensor.numpy().tobytes())
                weight_sha = h.hexdigest()
            else:
                label = f'b5000000-s{seed}-{recipe}'
                path = args.weights / label / 'student.pt'
                weight_sha = digest(path)
                if weight_sha != expected[label]['student_sha256']:
                    raise ValueError(f'Checkpoint digest mismatch: {label}')
                model = load_exported_student(path)
                if config is not None and config != model.config:
                    raise ValueError('Matched condition architecture differs')
                config = model.config
            if set(model.config.special_token_ids) != set(tokenizer.all_special_ids):
                raise ValueError('Checkpoint/tokenizer special-token mismatch')
            x, y = matrix(model, train_batches), matrix(model, test_batches)
            if set(x) != set(y) or any(len(f) != len(train.ids) for f in x.values()) or any(
                len(f) != len(test.ids) for f in y.values()
            ):
                raise ValueError('Feature grid does not align with the frozen row order')
            filename = f'{recipe}-s{seed}.npz'
            file = feature_dir / filename
            np.savez(file, train_ids=np.array(train.ids), test_ids=np.array(test.ids), **{
                f'{split}_{layer}': net[layer] for split, net in (('train', x), ('test', y))
                for layer in net
            })
            with np.load(file, allow_pickle=False) as check:
                np.testing.assert_array_equal(check['train_ids'], train.ids)
                np.testing.assert_array_equal(check['test_ids'], test.ids)
                np.testing.assert_array_equal(check['test_L0'], y['L0'])
            scores = {layer: score(x[layer], train.labels, y[layer], test.labels) for layer in x}
            results[f'{recipe}-s{seed}'] = {'recipe': recipe, 'seed': seed,
                                            'weight_sha256': weight_sha, 'features': filename,
                                            'feature_sha256': digest(file), 'scores': scores}
            print(recipe, seed, {k: round(v['accuracy'], 4) for k, v in scores.items()}, flush=True)
    full = (args.train, args.test, args.one_seed) == (6000, 2000, False)
    save(args.out / 'news_layer_grid.json', {
        'stage': 'full' if full else 'smoke',
        'base_commit': commit, 'script_sha256': script_hash, 'manifest_sha256': digest(splitfile),
        'tokenizer_sha256': tokenizer_files, 'torch': str(torch.__version__), 'device': 'cpu',
        'seconds': perf_counter() - started, 'lexical': lexical, 'models': results,
        'feature_run': feature_dir.name,
        'execution': {'threads': args.threads, 'batch_size': args.batch_size,
                      'train': args.train, 'test': args.test, 'one_seed': args.one_seed},
        'limits': ['Pinned new comparison: historical per-row IDs were not archived.',
                   'L0 includes learned position and token vectors plus embedding normalization.',
                   'Untrained references use same numeric seeds on local Torch, not archived init.',
                   'Combined readout has twice the feature width, and is exploratory.'],
    })


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('news', 'tokenizer', 'weights', 'out', 'features'):
        p.add_argument(f'--{flag}', required=True, type=Path)
    p.add_argument('--original', type=Path, default=Path('results/person1/probe_clean.json'))
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--train', type=int, default=6000)
    p.add_argument('--test', type=int, default=2000)
    p.add_argument('--one-seed', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == '__main__':
    main()
