"""Verify the frozen topic-count comparison and render its report."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from scripts.build_frozen_diagnostics import checked
from scripts.run_news_layer_grid import digest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/person1'
OUTPUT = ROOT / 'docs/DECODED_NEWS_COUNTS.md'
COVERAGE = RESULTS / 'decoded_news_coverage.json'
NAMES = {'init': 'Untrained', 'a2': 'A2 latent', 'c2': 'C2 masked word'}
SEEDS = (17, 43)


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def record_coverage(result: dict, news: Path, tokenizer: Path) -> dict:
    import torch
    from transformers import BertTokenizerFast

    from scripts.decode_news_counts import positions, source_rows, true_counts
    from scripts.run_news_layer_grid import batches, tokenizer_hashes

    manifest = RESULTS / 'ag_news_split.json'
    test = source_rows(argparse.Namespace(news=news), load(manifest))['test']
    tokenizer_hashes(tokenizer)
    tok = BertTokenizerFast.from_pretrained(tokenizer, local_files_only=True)
    ids = tok.convert_tokens_to_ids(result['topic_wordpieces'])
    if ids != result['token_ids']:
        raise ValueError('Coverage vocabulary does not match the decoded study')
    lookup = torch.zeros(tok.vocab_size, dtype=torch.long)
    lookup[ids] = torch.arange(1, len(ids) + 1)
    encoded = batches(tok, test, 32)
    counts = true_counts(encoded, positions(encoded, tok.all_special_ids, lookup), len(ids))
    return {'manifest_sha256': digest(manifest), 'token_ids': ids, 'test_ids': test.ids,
            'selected_occurrences': counts.sum(1).tolist()}


def verify(result: dict[str, Any]) -> tuple[np.ndarray, dict]:
    manifest = RESULTS / 'ag_news_split.json'
    topics = RESULTS / 'frozen_token_pooling.json'
    grid = load(RESULTS / 'news_layer_grid.json')
    if (result['stage'] != 'full' or result['device'] != 'cpu'
            or result['manifest_sha256'] != digest(manifest)
            or result['topics_sha256'] != digest(topics)
            or result['source_sha256'] != digest(ROOT / 'scripts/decode_news_counts.py')):
        raise ValueError('Unexpected decoder run provenance')
    rows = load(manifest)['splits']
    split = result['article_ids']
    if split['test'] != rows['test']['row_ids']:
        raise ValueError('Test order differs from locked article IDs')
    sizes = {'decoder': 2400, 'calibration': 600, 'news': 3000, 'test': 2000}
    if set(split) != set(sizes) or any(len(split[k]) != size or len(set(split[k])) != size
                                       for k, size in sizes.items()):
        raise ValueError('Unexpected decoder and article split sizes')
    fit = [set(split[k]) for k in ('decoder', 'calibration', 'news')]
    allowed = set(rows['train']['row_ids'])
    if any(a & b for a, b in combinations(fit, 2)) or set.union(*fit) != allowed:
        raise ValueError('Article fitting partitions overlap or differ from locked IDs')
    if result['topic_wordpieces'] != load(topics)['topic_wordpieces']:
        raise ValueError('Did not use the original 24 topic tokens')
    labels = np.asarray(rows['test']['labels'])
    checked(result['actual_counts'], labels)
    models = result['models']
    if set(models) != {f'{k}-s{s}' for k in NAMES for s in SEEDS}:
        raise ValueError('Incomplete paired model comparison')
    for name, model in models.items():
        if model['weight_sha256'] != grid['models'][name]['weight_sha256']:
            raise ValueError(f'Unexpected model source: {name}')
        for mode in ('decoded_counts', 'mean_vector'):
            checked(model[mode], labels)
        stat = model['token_recovery']
        correct, pred, actual, total = [stat[k] for k in (
            'correct_topic', 'predicted_topic', 'actual_topic', 'eligible',
        )]
        if not (0 <= correct <= min(pred, actual) <= max(pred, actual) <= total
                and actual == result['true_test_topic_tokens'] > 0 and pred > 0):
            raise ValueError(f'Invalid held-out token counts: {name}')
        if not 0 <= model['exact_article_count_vectors'] <= len(labels):
            raise ValueError(f'Invalid count-vector agreement: {name}')
    return labels, models


def build(result: dict, coverage: dict) -> str:
    labels, models = verify(result)
    counts = result['actual_counts']['accuracy']
    sizes = np.asarray(coverage['selected_occurrences'])
    covered = sizes > 0
    if (coverage['manifest_sha256'] != result['manifest_sha256']
            or coverage['token_ids'] != result['token_ids']
            or coverage['test_ids'] != result['article_ids']['test']
            or sizes.shape != labels.shape or np.any(sizes < 0)
            or covered.sum() != result['nonempty_test_articles']
            or sizes.sum() != result['true_test_topic_tokens']):
        raise ValueError('Coverage record does not match the decoded study')
    metrics = []
    summary = []
    contrasts = []
    coverage_rows = []
    actual_correct = checked(result['actual_counts'], labels)
    indices = np.random.default_rng(313).integers(0, len(labels), size=(2000, len(labels)))
    for recipe, name in NAMES.items():
        group = []
        differences = []
        subgroup = []
        for s in SEEDS:
            m = models[f'{recipe}-s{s}']
            stat = m['token_recovery']
            precision = stat['correct_topic'] / stat['predicted_topic']
            recall = stat['correct_topic'] / stat['actual_topic']
            agreement = m['exact_article_count_vectors'] / len(labels)
            average, decoded = (m[k]['accuracy'] for k in ('mean_vector', 'decoded_counts'))
            group.append((average, decoded))
            hit = checked(m['decoded_counts'], labels)
            pooled = checked(m['mean_vector'], labels)
            differences.append(np.stack((hit - pooled, hit - actual_correct)))
            subgroup.append([v[mask].mean() for mask in (covered, ~covered)
                             for v in (pooled, hit, actual_correct)])
            metrics.append(f'| {name} | {s} | {average:.2%} | {decoded:.2%} | '
                           f'{precision:.2%} | {recall:.2%} | {agreement:.2%} |')
        avg, dec = map(mean, zip(*group, strict=True))
        summary.append(f'| {name} | {avg:.2%} | {dec:.2%} | {counts:.2%} |')
        cells = []
        for values in np.mean(differences, axis=0):
            lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975]) * 100
            cells.append(f'{values.mean()*100:+.2f} [{lo:+.2f}, {hi:+.2f}]')
        contrasts.append(f'| {name} | {cells[0]} | {cells[1]} |')
        values = ' | '.join(f'{v:.2%}' for v in np.mean(subgroup, axis=0))
        coverage_rows.append(f'| {name} | {values} |')
    return f'''<!-- Generated by scripts/build_decoded_news_counts.py. -->
# Can we recover news topic clues by decoding and counting words?

We used the same frozen encoders and the same {len(labels):,} held-out articles. The decoder scanned
**every non-special, non-padding position** in the final layer. It chose one of the same
{len(result['topic_wordpieces'])} topic tokens or rejected the position as background. It was
not told which positions contained a topic token. The reference counts actual token IDs over the
same truncated text, using only the same vocabulary. Neither count includes special tokens.

| Encoder, two-seed mean | Usual averaged vector | Decoded counts | Actual counts |
| --- | ---: | ---: | ---: |
{chr(10).join(summary)}

| Encoder | Decoded minus average (pp) | Decoded minus actual (pp) |
| --- | ---: | ---: |
{chr(10).join(contrasts)}

Brackets are paired 95% bootstrap intervals over test articles, conditional on the two model
seeds. They describe this split, not variation across future model training runs.

| Encoder | Seed | Averaged vector | Decoded counts | Precision | Recall | Exact counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(metrics)}

Precision and recall require the correct topic-token identity at the correct position; background
is counted as a false positive if misidentified. Exact article counts require equal counts for all
selected tokens in the article. Test articles with a selected token:
{result['nonempty_test_articles']:,} of {len(labels):,}. Total actual topic-token occurrences:
{result['true_test_topic_tokens']:,}.

## Where the count features are useful

This is a descriptive split by **actual** presence of any of the 24 selected tokens. It is not
an oracle routing rule to use at inference time.

| Encoder | With token: avg | Decoded | Actual | No token: avg | Decoded | Actual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(coverage_rows)}

## Method and limits

- From the existing training split: {len(result['article_ids']['decoder']):,} articles fit the
  linear token decoder, {len(result['article_ids']['calibration']):,} separate articles selected
  the rejection threshold, and {len(result['article_ids']['news']):,} others fit all three news
  classifiers. No article participated in more than one fitting stage. Row IDs are split-local.
- The news classifier was the same standardized logistic regression, trained separately on each
  input. For both count readouts the input was `log(1 + count)` of each of the selected tokens;
  for the vector baseline it was the usual final-layer average. These scores are not comparable
  head-to-head with prior baselines fit on a different number of labelled articles.
- This is a narrow check of a fixed set of topic clues. It cannot tell us whether other words or
  contextual clues survive. The AG News test set is reused, making the comparison exploratory.

[Raw predictions](../results/person1/decoded_news_counts.json) and [coverage
witness](../results/person1/decoded_news_coverage.json). Run
`python -m scripts.build_decoded_news_counts --check` to verify the report from saved outcomes.

```bash
python -m scripts.decode_news_counts --news /path/to/news --tokenizer /path/to/tokenizer \\
  --weights /path/to/runs --features /path/to/features \\
  --out results/person1/decoded_news_counts.json
```
'''


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=RESULTS / 'decoded_news_counts.json')
    p.add_argument('--out', type=Path, default=OUTPUT)
    p.add_argument('--coverage', type=Path, default=COVERAGE)
    p.add_argument('--news', type=Path, help='Pinned input folder for rebuilding coverage')
    p.add_argument('--tokenizer', type=Path, help='Pinned tokenizer for rebuilding coverage')
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = load(args.input)
    if args.news or args.tokenizer:
        if not (args.news and args.tokenizer) or args.check:
            p.error('To rebuild coverage, supply both --news and --tokenizer without --check')
        from scripts.run_news_layer_grid import save

        save(args.coverage, record_coverage(result, args.news, args.tokenizer))
    body = build(result, load(args.coverage))
    if args.check:
        if args.out.read_text(encoding='utf-8') != body:
            raise SystemExit('Decoded count report is stale')
    else:
        args.out.write_text(body, encoding='utf-8', newline='\n')
    print(f'Verified {args.out}')


if __name__ == '__main__':
    main()
