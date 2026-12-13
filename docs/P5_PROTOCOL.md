# P5 protocol — readout sensitivity of the measured degradation

**Status:** draft. Execution is blocked until the P4 gate is re-issued or the owner authorises
running on the exploratory base. This document fixes the design so the run is not improvised.

## 1. Question

How sensitive is the measured endpoint degradation to the downstream readout protocol — the
number of probe-training examples and the capacity of the readout? A deficit that vanishes with
more probe data or a stronger readout is a readout-generalisation effect; one that persists under
every tested readout is a property of the representation.

## 2. Factors and levels

| Factor | Levels |
|---|---|
| Probe-training budget | 500, 2,000, 6,000 examples (per-split, stratified) |
| Readout capacity | linear (StandardScaler + LR C=1.0, max_iter=1000) and MLP (one hidden layer, 256 units, alpha 1e-3, 60 epochs, fixed) |
| Checkpoint | update 0, 4,339 (2.5M tokens), 8,679 (5M tokens) |
| Condition | A2 (latent), C2 (masked-word); K (constant target) as control if compute allows |
| Encoder seeds | 17, 43, 59, 71, 89 (five; 71/89 carried over from the blocked P4 extension) |
| Probe seed | 42 for the main grid; 42/43/44 for a probe-variance slice at full budget, linear only |

## 3. Splits and matching

- Final evaluation: the canonical 2,000-example SST-2 internal holdout (pinned revision
  `bcdcba79…`), never used for tuning.
- Probe-training pool: the canonical 6,000-example training half; a 1,000-example validation
  subset is carved out of it for the probe-variance slice only. No hyperparameter is tuned on the
  evaluation set; every probe setting is fixed in advance (above).
- The 500- and 2,000-example budgets are stratified subsets of the same 6,000, drawn with seed 42
  once and reused for every checkpoint, condition and capacity, so differences are not sampling
  noise.
- Encoder seeds and probe seeds are recorded separately; the main grid keeps the probe seed fixed
  so the paired comparison is by encoder seed.

## 4. Hypotheses

- **H-budget:** if the deficit shrinks as probe-training data grows, the damage is partly a
  small-sample readout effect.
- **H-capacity:** if the MLP removes the deficit while the linear probe shows it, the information
  is present but not linearly accessible under that budget.
- **H-persistent:** if the deficit survives every budget × capacity cell, it is a property of the
  representation under this evaluation family.

## 5. Compute estimate

15 training runs (3 arms × 5 seeds) at ~6 min on a T4 ≈ 90 min; 45 checkpoint feature extractions
(8,000 texts each) plus probe fits ≈ 40–60 min. Total ≈ 2.5–3 GPU-hours, split across at most two
kernels to stay inside a single session. If fewer seeds can be run, the smallest useful design is
3 arms × 3 seeds × 3 checkpoints × 3 budgets × 2 capacities, labelled exploratory.

## 6. Output schema

One JSON per kernel: `protocol` (split metadata, revisions, probe settings), `environment`,
and `runs`: `{arm, encoder_seed, checkpoint_updates, probe_budget, capacity, probe_seed,
accuracy, macro_f1}`. No checkpoints are exported; features are computed in-kernel.

## 7. Analysis plan

- Per cell: mean over encoder seeds, sd, paired change versus the matching init cell (same budget,
  capacity, probe seed).
- Describe the budget × capacity interaction on the endpoint delta.
- Report the probe-variance slice separately (same features, three probe seeds) so probe
  randomness is not mistaken for encoder randomness.
- Intervals are exploratory percentile intervals over seed-level pairs; checkpoints from one run
  are not independent observations.

## 8. Interpretation rules

1. **Low-data readout sensitivity** — deficit appears only at small probe budgets.
2. **Capacity sensitivity** — deficit disappears only for the higher-capacity readout.
3. **Persistent deficit** — deficit in every tested readout cell.
4. **Unstable/inconclusive** — intervals overlap zero across cells and no monotone pattern.

An MLP recovering performance does not prove that all task-relevant information is present; it
demonstrates recovery under that readout only. A linear probe failing does not prove the
information is absent.

## 9. Stop conditions

- Stop and report if the split metadata does not match `bcdcba79…` or the canonical row hashes.
- Stop if fewer than three encoder seeds complete; label the result inconclusive.
- Do not add budgets or capacities mid-run to chase a result.
- Do not launch until the P4 gate is re-issued or the owner explicitly authorises the exploratory
  base.
