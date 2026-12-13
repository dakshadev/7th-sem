# P4 — the same grid on a second, non-topic task (SST-2 sentiment)

**Status:** complete 13 December 2026. Kernel `sudeepaaa007/p4-sst2` (Tesla T4), 9 runs
(A2/C2/K × seeds 17/43/59), 68 min. Artifact: `results/person1/series_sst2_3seed.json`.

**Validation status (13 Dec 2026):** provenance pinned and tested; frozen-BERT control added;
seed level remains three, so the P4 result is explicitly exploratory. See
[`P4_VALIDATION_AUDIT.md`](P4_VALIDATION_AUDIT.md) and [`P4_GATE.md`](P4_GATE.md).

Protocol: identical to the AG News grid except the probe task. SST-2 is read from
`nyu-mll/glue` (config `sst2`) at revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, training
split, sampled stratified with seed 42 into disjoint 6,000 train / 2,000 evaluation halves. Each
split records its own ordered row-ID hash and class counts. The evaluation half is an **internal
holdout sampled from the SST-2 training split**, not the official GLUE validation/dev split.
Frozen linear probe, masked-mean pooling, same 8,679-update schedule and snapshots. A TF-IDF
(1–2 gram) + logistic-regression lexical floor and a frozen-BERT positive control are computed on
the identical split: **0.793** and **0.846** respectively.

## 1. Results, mean over seeds

A2 (latent):

| Updates | L4 | L0 | rank (L4) | identity | MLP |
|---|---|---|---|---|---|
| 0 | 0.6373 | 0.6433 | 201.7 | 0.461 | 0.7020 |
| 128 | 0.6337 | 0.6427 | 193.6 | 0.404 | 0.6953 |
| 1,212 | 0.6307 | 0.6430 | 152.6 | 0.224 | 0.6485 |
| 4,339 | 0.6205 | 0.6410 | 107.7 | 0.164 | 0.6120 |
| 8,679 | 0.6223 | 0.6402 | 94.4 | 0.141 | 0.5963 |

C2 (masked-word):

| Updates | L4 | L0 | rank (L4) | identity | MLP |
|---|---|---|---|---|---|
| 0 | 0.6373 | 0.6433 | 201.7 | 0.461 | 0.7020 |
| 128 | 0.6345 | 0.6430 | 155.2 | 0.091 | 0.6822 |
| 1,212 | 0.6285 | 0.6425 | 87.1 | 0.047 | 0.6208 |
| 4,339 | 0.6213 | 0.6437 | 59.4 | 0.017 | 0.5937 |
| 8,679 | 0.6185 | 0.6425 | 60.7 | 0.028 | 0.5920 |

K (constant target):

| Updates | L4 | L0 | rank (L4) | identity | MLP |
|---|---|---|---|---|---|
| 0 | 0.6373 | 0.6433 | 201.7 | 0.461 | 0.7020 |
| 128 | 0.6377 | 0.6435 | 202.9 | 0.495 | 0.6945 |
| 1,212 | 0.6282 | 0.6430 | 194.8 | 0.424 | 0.6812 |
| 4,339 | 0.6277 | 0.6428 | 184.3 | 0.350 | 0.6808 |
| 8,679 | 0.6283 | 0.6427 | 178.5 | 0.312 | 0.6783 |

Endpoint deltas (L4, per seed), with an **exploratory** 2.5–97.5 percentile interval over the
three seed-level pairs (10,000 bootstrap draws; checkpoints from one run are not independent):

| Arm | s17 | s43 | s59 | Mean ± sd | Exploratory interval |
|---|---|---|---|---|---|
| A2 | −0.0050 | −0.0200 | −0.0200 | −0.0150 ± 0.0087 | [−0.0200, −0.0050] |
| C2 | +0.0015 | −0.0275 | −0.0305 | −0.0188 ± 0.0177 | [−0.0305, +0.0015] |
| K | −0.0065 | −0.0175 | −0.0030 | −0.0090 ± 0.0076 | [−0.0175, −0.0030] |

One C2 seed (+0.0015) does not degrade, and the C2 interval includes zero. Do not read the table
as "every run degrades".

## 2. What replicates and what does not

**Replicates (same direction, same ordering):**

- Mean endpoint score decreased for every arm in the tested seeds, with the same ordering as AG
  News: C2 (−1.9) > A2 (−1.5) > K (−0.9). The direction is consistent; the size is small and the
  C2 interval includes zero.
- The same geometry signature appears: final-layer rank falls 202 → 94 (A2), → 61 (C2), while K
  stays at 179; token-identity separation falls 0.46 → 0.14 (A2), → 0.03 (C2), → 0.31 (K).
- Embeddings are untouched (L0 0.643 → 0.640 in every arm), and the loss is concentrated in L2–L4.
- The MLP probe is below the linear probe in the trained arms at 5M (0.596 vs 0.622 for A2;
  0.592 vs 0.619 for C2) and above it for K (0.678 vs 0.628) — the same pattern as AG News.

**Does not replicate:**

- **Magnitude.** AG News lost 4.3 (A2) and 6.4 (C2) points; SST-2 loses 1.5 and 1.9. The effect
  is smaller on SST-2 — roughly a third — and at three seeds its interval is wide enough to be
  called exploratory rather than established.
- **Headroom.** The small encoder's frozen features are far below the lexical floor on SST-2
  (0.62–0.64 vs 0.79), and on AG News too (0.57–0.59 vs 0.875). In neither task do trained
  students approach the lexical baseline; the probe measures the encoder's own geometry, not a
  competitive downstream system.
- **K's isolation.** On SST-2 the constant-target control is only 0.9 points below init — within
  one seed-sd of zero — so the "target-independent component" is weaker here.

## 3. Interpretation

The degradation is not an AG News artifact: the same objectives damage the same layer of the same
encoder in the same order on a sentiment task, with the same rank/identity signature. But the size
of the effect depends on the task, which is consistent with the view that the residual gap reflects
how much topic/sentiment structure the final layer's rotated space still exposes to a linear
readout — a property of the task, the corpus and the encoder, not a fixed constant.

The task-parallel result also rules out the simplest AG News-specific explanations (label
frequency, article length, topic-class geometry): SST-2 sentences are short, binary and sentiment-
labelled, and the collapse ordering survives unchanged.

## 4. Baselines, environment and reproduction

| Reference | Score | Settings |
|---|---|---|
| TF-IDF lexical floor | 0.793 | 1–2 gram, min_df=2, max_features=200,000, sublinear_tf; LR(C=1.0, max_iter=2000), seed 42; 12,817 features |
| Frozen BERT positive control | **0.846** | `google-bert/bert-base-uncased@86b5e093…`, mean pooling over valid non-special tokens, max length 128, weights frozen, same probe and seed |
| Random-initialisation band | not measured for SST-2 | the 10-seed band exists only for AG News |

The BERT control is a labelled evaluation instrument, not a project condition; its weights never
enter a student. TF-IDF is a lexical baseline, not a representation-matched control.

Environment: Kaggle Tesla T4, torch 2.11.0+cu130, transformers 5.20.2, datasets 4.8.5,
scikit-learn 1.6.1, CPython 3.13; the BERT control also ran on Apple MPS (321 s). The P4 series
kernel took 68 min for nine runs.

```bash
# student grid (three seeds)
python -m scripts.run_degradation_series --task sst2 --arms a2,c2,k --seeds 17,43,59   --diagnostics --out <dir>
# frozen-BERT control
python -m scripts.run_sst2_bert_control --out results/person1/control_sst2_bert_5seed_split.json
# paired seed analysis
python -m scripts.analyze_sst2_seeds   --artifacts results/person1/series_sst2_3seed.json   --out results/person1/p4_seed_analysis.json
```

Artifacts: `results/person1/series_sst2_3seed.json` (original, preserved),
`results/person1/control_sst2_bert_5seed_split.json`,
`results/person1/p4_seed_analysis.json`.

## 5. Limitations

- The evaluation half is an internal holdout sampled from SST-2's training split (2,000 examples,
  disjoint from the 6,000 training rows); it is not the official GLUE validation/dev split.
- Positive control: frozen `google-bert/bert-base-uncased@86b5e093…` scores **0.846** under the
  identical probe and split, 0.053 above the TF-IDF floor — the probe detects good features on
  this task. It is an instrument, not a student condition.
- Three seeds (additional seeds 71/89 are prepared but not run), one probe seed, one architecture,
  final layer only.
- Same diagnostic caveats as P3c: rank, identity and init-direction each dissociate somewhere.

## 6. Next

- Run the prepared seeds 71/89 (kernel `sudeepaaa007/p4s-seeds-71-89`, currently blocked only by
  the branch push not being authorised) and re-issue the paired table with five seeds.
- The readout-generalisation check (probe budget and capacity) is designed in
  [`P5_PROTOCOL.md`](P5_PROTOCOL.md); execution waits on the P4 gate.

## 7. Changelog

- **Original P4 (13 Dec, 09:xx):** three-seed run on an unpinned dataset revision, combined
  train+test row hash copied to both split records, no positive control, "every trained arm
  loses" wording.
- **Validation pass (13 Dec, 19:xx):** revision pinned and enforced with a clear failure; separate
  per-split metadata with class counts and independent row-ID hashes; evaluation set labelled an
  internal holdout; mocked unit tests added; frozen-BERT control run (0.846); exploratory
  intervals added; language recalibrated. The 3-seed artifact is preserved unchanged; no new
  seeds have been run.
