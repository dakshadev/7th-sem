# P4 — the same grid on a second, non-topic task (SST-2 sentiment)

**Status:** complete 13 December 2026. Kernel `sudeepaaa007/p4-sst2` (Tesla T4), 9 runs
(A2/C2/K × seeds 17/43/59), 68 min. Artifact: `results/person1/series_sst2_3seed.json`.

Protocol: identical to the AG News grid except the probe task. SST-2 is read from
`nyu-mll/glue` (config `sst2`, training split), sampled stratified with seed 42 into disjoint
6,000 train / 2,000 test halves. Frozen linear probe, masked-mean pooling, same 8,679-update
schedule and snapshots. A TF-IDF (1–2 gram) + logistic-regression floor is computed on the
identical split: **0.793** (12,817 features).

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

Endpoint deltas (L4, per seed):

| Arm | s17 | s43 | s59 | Mean ± sd |
|---|---|---|---|---|
| A2 | −0.0050 | −0.0200 | −0.0200 | −0.0150 ± 0.0087 |
| C2 | +0.0015 | −0.0275 | −0.0305 | −0.0188 ± 0.0177 |
| K | −0.0065 | −0.0175 | −0.0030 | −0.0090 ± 0.0076 |

## 2. What replicates and what does not

**Replicates (same direction, same ordering):**

- Every trained arm loses frozen transfer on SST-2 as training proceeds, and the loss orders the
  same way as on AG News: C2 (−1.9) > A2 (−1.5) > K (−0.9).
- The same geometry signature appears: final-layer rank falls 202 → 94 (A2), → 61 (C2), while K
  stays at 179; token-identity separation falls 0.46 → 0.14 (A2), → 0.03 (C2), → 0.31 (K).
- Embeddings are untouched (L0 0.643 → 0.640 in every arm), and the loss is concentrated in L2–L4.
- The MLP probe is below the linear probe in the trained arms at 5M (0.596 vs 0.622 for A2;
  0.592 vs 0.619 for C2) and above it for K (0.678 vs 0.628) — the same pattern as AG News.

**Does not replicate:**

- **Magnitude.** AG News lost 4.3 (A2) and 6.4 (C2) points; SST-2 loses 1.5 and 1.9. The effect
  is real on both tasks but roughly a third the size on SST-2.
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

## 4. Limitations

- SST-2 test half is sampled from the training split (2,000 examples, disjoint from the 6,000
  training rows); not the official dev set.
- No frozen-BERT positive control on SST-2, so the probe's ceiling there is unknown; the TF-IDF
  floor (0.793) is the only reference.
- Three seeds, one probe seed, one architecture, final layer only.
- Same diagnostic caveats as P3c: rank, identity and init-direction each dissociate somewhere.

## 5. Next

- A BERT positive control on SST-2 to bound the probe (the AG News instrument was validated at
  0.849–0.856; SST-2 has no equivalent).
- The readout-generalisation check (probe capacity / more labels) proposed in P3c; if the residual
  gap shrinks with more probe data, it is a probe-generalisation effect rather than lost structure.
