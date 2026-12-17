# Three-benchmark transfer evaluation package

This worktree contains the locked evaluation manifest, frozen/scoring CLI, independent
verifier, offline tests and a real-data lexical-baseline run for the three-track study.
It contains **no student scores**: student exports are scored later by passing `--student`.

## Locked data pins

Raw parquet and tokenizer files live outside the repository (downloaded to scratch under
`.../cache/scratch/transfer-eval-data/` with the canonical layout below). Downloads used
`curl -L --fail --retry 5`, and every file SHA-256 was checked against the manifest.

| Task | Split | File under `--data-root` | Rows | SHA-256 |
| --- | --- | --- | ---: | --- |
| AG News `fancyzhx/ag_news` rev `eb185aade064a813bc0b7f42de02595523103ca4` | train | `ag_news/train-00000-of-00001.parquet` | 120000 | `fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee` |
| same | test | `ag_news/test-00000-of-00001.parquet` | 7600 | `71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb` |
| GLUE/SST-2 `nyu-mll/glue` rev `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | train | `sst2/train-00000-of-00001.parquet` | 67349 | `66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229` |
| same | validation | `sst2/validation-00000-of-00001.parquet` | 872 | `a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b` |
| GLUE/STS-B `nyu-mll/glue` same revision | train | `stsb/train-00000-of-00001.parquet` | 5749 | `bbd93bbb988fd18437e02185fe3b2bd9a18350376c392e7820de9df1b247ed1f` |
| same | validation | `stsb/validation-00000-of-00001.parquet` | 1500 | `152de7cf1fa34ee4df1c243bd209b02ade21a1d5c4fb3b7da5240f78e4000aa9` |

Tokenizer `google-bert/bert-base-uncased` rev
`86b5e0934494bd15c9632b12f734a8a67f723594`, files under
`--data-root/tokenizer/`: `config.json` `7160e155...f187d20`, `tokenizer.json`
`ce64fce7...8c9a98`, `tokenizer_config.json` `a025160e...14bf10`, `vocab.txt`
`07eced37...2038a3` (full digests in `results/person1/transfer_eval_manifest.json`).

## Locked split decisions (manifest `schema_version: 1`)

- **AG News:** exact reuse of `results/person1/ag_news_split.json`, 6000 stratified train
  rows / 2000 test rows, seed 42, row-ID and label hashes recomputed and matched. No
  tuning subset in the archived lock; probe hyperparameters are fixed.
- **SST-2:** stratified 2000 balanced rows (1000/1000) from official `train`, seed 42, for
  probe fit. A disjoint 2000-row balanced tuning-only subset from the remaining official
  train rows (seed 43) is recorded with `used: false`, `excluded_from_probe_fit: true`.
  All 872 official `validation` rows are untouched final evaluation. No train/validation
  sentence overlap. One same-label duplicate pair remains in the sampled fit rows because
  sampling is locked on official train without fit-time deduplication; recorded in the
  manifest.
- **STS-B:** all 1500 official `validation` pairs are final. No scalar probe is fit.
  Official `train` is used only for the lexical baseline fit, after excluding the 6 train
  rows whose ordered pair (11 rows unordered) also occurs in validation; 5738 fit rows
  remain. Validation has two duplicated pair groups (rows 23/148 and 134/135) and each
  duplicate pair shares one bootstrap group id. Sentence-level overlap between official
  train/validation is intrinsic to STS-B and documented in the manifest.

Normalization, truncation, pooling, probe-head, lexical-baseline and bootstrap rules are
written verbatim into the manifest `rules` section. Raw texts are hashed verbatim; the
student tokenizer truncates at 128 tokens and masked-mean pooling excludes all special IDs;
the lexical matched variant truncates at the character end offset of the last retained
non-special token using the same tokenizer.

## Reproduce

```bash
PY="C:/Users/daksh/MyLife/Work/7th-sem/.venv/Scripts/python.exe"
DATA="C:/Users/daksh/AppData/Local/hermes/cache/scratch/transfer-eval-data"

$PY -E scripts/build_transfer_manifest.py --data-root "$DATA" \
  --out results/person1/transfer_eval_manifest.json

# Lexical-only real-data baselines (no student export required):
$PY -E scripts/evaluate_transfer.py --manifest results/person1/transfer_eval_manifest.json \
  --data-root "$DATA" --tokenizer-dir "$DATA/tokenizer" --lexical-only \
  --out results/person1/transfer_baselines.json

$PY -E scripts/verify_transfer_scores.py \
  --manifest results/person1/transfer_eval_manifest.json \
  --predictions results/person1/transfer_baselines.json --scope lexical \
  --out results/person1/transfer_baselines_verification.json

# Student scoring (arbitrary export path/output):
$PY -E scripts/evaluate_transfer.py --manifest results/person1/transfer_eval_manifest.json \
  --data-root "$DATA" --tokenizer-dir "$DATA/tokenizer" --student path/to/student.pt \
  --out path/to/student_transfer_eval.json
$PY -E scripts/verify_transfer_scores.py --manifest results/person1/transfer_eval_manifest.json \
  --predictions path/to/student_transfer_eval.json --scope full \
  --out path/to/student_transfer_eval_verification.json

$PY -E -m pytest tests/test_transfer_eval.py -q
```

Optional flags: `--pretrained-bert google-bert/bert-base-uncased` adds a labelled frozen
pretrained reference through the same cells; `--skip-lexical` omits lexical baselines;
`--bootstrap-resamples` and `--seed` must match the manifest. STS-B has an external
sentence-encoder baseline placeholder with `status: not_run` in the manifest/output; no
synthetic score is reported.

## Actual baseline run on real data

`results/person1/transfer_baselines.json`, generated with the locked manifest and verifier
report `results/person1/transfer_baselines_verification.json`. File SHA-256:
manifest `165b2aa5bd497f7db6e2a862245147889b8b748153d0f5d6f2031fc68e7cfcb4`,
baselines `6dfb326d9707493fb265667b4ec22419661aa9a496a1ba983b3f6e10910a89f3`,
verification `625667f49d9460474bd07d94b77ca7e2fa3f02fdc21c266516ada6526f76d0e2`:

| Benchmark | Lexical variant | n | Primary metrics |
| --- | --- | ---: | --- |
| AG News | matched_128 | 2000 | accuracy 0.875000, macro-F1 0.874461 |
| AG News | full_text | 2000 | accuracy 0.875000, macro-F1 0.874454 (reproduces archived 87.5% and archived macro-F1) |
| SST-2 | matched_128 | 872 | accuracy 0.719037, macro-F1 0.718218 |
| SST-2 | full_text | 872 | accuracy 0.719037, macro-F1 0.718218 |
| STS-B | matched_128 | 1500 | Spearman 0.607126, Pearson 0.599943 |
| STS-B | full_text | 1500 | Spearman 0.607126, Pearson 0.599943 |

The independent verifier passed all 439 checks on this baseline output. A scratch-only
smoke with a random-initialised tiny 8-dim export exercised the full student CLI and
verifier (681 checks passed); that smoke is not a scientific result and is not committed.

## Unresolved / deferred

- No trained student export was scored in this package; only baselines and the scratch
  smoke. Scoring needs the frozen export paths when available.
- Optional pretrained BERT reference and external STS-B sentence encoder baseline were not
  run here (the latter is an explicit `not_run` placeholder).
- Raw parquet/tokenizer files are intentionally not committed; the scratch path is local
  to this machine, while the manifest pins official URLs and SHA-256s.
