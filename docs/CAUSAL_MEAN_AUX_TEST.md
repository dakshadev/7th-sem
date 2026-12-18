# Causal mean-vector auxiliary test — preregistered plan (18 December 2026)

## Question

Why do the frozen mean-pooled representations of token-level masked-pretrained students
score below their randomly initialised same-seed reference, even though token-level
information survives and low-label fine-tuning can reverse the ordering?

## Single mechanism under test

**Objective–readout mismatch.** The small encoder is trained only on masked-position
prediction; no term in the loss asks the article-level mean vector (the vector used by the
frozen probe) to preserve linearly readable token content. Random initialisation supplies
a usable lexical feature basis; pretraining reorganises the representation for local
prediction, moving it away from that basis. The architecture itself can support the
readout; the standard objective simply never trains it.

## Matched intervention

All arms use the same 4-layer/width-256/4-head encoder, cached 5M-token WikiText stream,
seeds 17/43/59, span masking ratio 0.15 with resampled masks, EMA-SPAN latent objective,
optimizer/schedule and isolated initialisation streams.

| Arm | Training objective | Extra trainable block | Existing/new |
| --- | --- | --- | --- |
| `EMA-SPAN` | Latent MSE to EMA teacher at masked positions | none | existing verified 3-seed runs |
| `AUX-BOW` | EMA-SPAN + cosine loss on the content-token **mean vector** predicting a fixed random projection of clean content-token IDs | one linear 256→256 head (~65,793 parameters); fixed projection matrix is non-trainable | new 3 seeds |
| `AUX-SHUF` | Same EMA-SPAN + head/loss, but the projected target rows are permuted within each batch by a step-specific permutation (text and target are unrelated) | identical linear head | new 3 seeds |

The auxiliary target is the average of fixed random per-token vectors
`W[input_ids]` over non-special, non-padding tokens, L2-normalised; the prediction is the
L2-normalised linear head output on the mean-pooled student state. It uses **no labels**
and is detached from the encoder graph. `mean_aux.weight = 1.0` and
`projection_seed = 314159` are fixed before outcomes are observed. Adding this term does
not change the data, masking, teacher, schedule or student architecture; the control arm
matches the added head and loss optimisation without the token-content correspondence.
Because the shuffled target changes each step, a model cannot memorise a fixed wrong
mapping over repeated epochs.

## Outcomes and control baseline

- **Primary:** frozen linear-probe accuracy on locked AG News (6,000 train / 2,000 test),
  standard content-mean pooling, exact locked evaluator and independent verifier.
- **Secondary:** locked SST-2 accuracy and STS-B Spearman; EMA masked latent loss level;
  auxiliary loss trajectory.
- **Reference:** same-seed `INIT` exports for seeds 17/43/59 already verified; extra
  initialisations seeds 71/89 are added to the initialisation distribution for context.
  Every trained-vs-init report is seed-matched; no claim rests on one random draw.

## Decision rule (fixed before running)

The mismatch explanation is **supported** only if all hold:

1. `AUX-BOW` beats `AUX-SHUF` on AG News by at least **3.0 percentage points** on mean
   and on at least **2/3 paired seeds** (content-specificity control).
2. `AUX-BOW` beats the matched `EMA-SPAN` mean on AG News by at least **3.0 pp** (the
   intervention improves the frozen readout over the token-only baseline).
3. The mean AG deficit versus its same-seed untrained `INIT` is reduced by at least
   **50%** relative to EMA-SPAN, i.e. `mean(AUX-BOW) - mean(INIT)` is no more than half
   of `mean(EMA) - mean(INIT)`, with per-seed paired evidence reported.
4. `AUX-BOW` does not catastrophically destroy the original masked objective: its final
   training latent loss is finite and its SST-2/STS-B scores are not lower than EMA-SPAN
   by more than 2 pp / 0.05 respectively (safety guard; not a win criterion).

If (1)–(4) fail, the result is reported as a **falsification or inconclusive test of
objective–readout mismatch**, not as confirmation. If only some pass (for example AUX-BOW
also improves AUX-SHUF, or improves the probe while damaging the masked objective), the
narrow hypothesis is rejected and the pattern is reported as-is. No threshold or recipe
tuning is done after seeing any outcome; there are only three seeds, one corpus and one
auxiliary target.

## Artifacts

- Code: `src/config.py` (`MeanAuxConfig`), `src/train.py` (head, target, loss, checkpoint),
  configs `configs/ema_aux_bow.json`, `configs/ema_aux_shuffled.json`.
- Tests: `tests/test_mean_aux.py` (validation, determinism, matched initialisation,
  shuffled control, finite/logged loss, checkpoint resume).
- Raw runs/evals stay in scratch; compact verified evidence is written under
  `results/person1/` and `docs/CAUSAL_MEAN_AUX_RESULTS.md` at completion.
