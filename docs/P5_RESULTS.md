# P5 — readout sensitivity of the measured degradation

**Status:** complete 13 December 2026. Kernels `sudeepaaa007/p5-readout-a` (seeds 17/43/59) and
`p5-readout-b` (seeds 71/89), Tesla T4. No tuning. Artifact:
`results/person1/p5_readout_5seed.json` (360 rows); analysis:
`results/person1/p5_readout_analysis.json`. Split hashes match the P4 five-seed artifact exactly.

Design: frozen L4 features at updates 0, 4,339 (2.5M) and 8,679 (5M); probe-training budgets of
500 / 2,000 / 6,000 examples drawn once from the canonical 6,000 and matched everywhere; two
readout capacities — linear (StandardScaler + LR C=1.0) and MLP (256 units, alpha 1e-3, 60
epochs, fixed); evaluation always the canonical 2,000-example internal holdout. Five encoder
seeds; probe seed 42.

## 1. Endpoint deltas, mean over five seeds (init → 5M)

| Arm | Budget | Linear | MLP |
|---|---|---|---|
| A2 | 500 | −0.0031 [−0.0145, +0.0064] | −0.0322 [−0.0474, −0.0132] |
| A2 | 2,000 | −0.0139 [−0.0282, −0.0031] | −0.0518 [−0.0634, −0.0413] |
| A2 | 6,000 | −0.0128 [−0.0183, −0.0073] | −0.0994 [−0.1067, −0.0912] |
| C2 | 500 | −0.0080 [−0.0175, +0.0008] | −0.0291 [−0.0413, −0.0161] |
| C2 | 2,000 | −0.0196 [−0.0339, −0.0037] | −0.0688 [−0.0803, −0.0573] |
| C2 | 6,000 | −0.0154 [−0.0258, −0.0050] | −0.1068 [−0.1161, −0.0989] |
| K | 500 | +0.0022 [−0.0032, +0.0081] | −0.0030 [−0.0073, +0.0017] |
| K | 2,000 | −0.0083 [−0.0174, −0.0002] | −0.0122 [−0.0184, −0.0055] |
| K | 6,000 | −0.0041 [−0.0117, +0.0036] | −0.0206 [−0.0258, −0.0151] |

Initial and final levels for the full-budget cells: A2 linear 0.6334 → 0.6206, MLP 0.6987 →
0.5993; C2 0.6334 → 0.6180, MLP 0.6987 → 0.5919; K 0.6334 → 0.6293, MLP 0.6987 → 0.6781.

## 2. Findings

1. **The deficit is not a small-data readout artifact.** With 2,000 and 6,000 probe examples the
   A2 and C2 linear deficits are negative with intervals excluding zero, and every MLP cell is
   negative. It does not vanish as the readout gets more data — it stabilises and, between 2,000
   and 6,000, changes little.
2. **More probe data makes the deficit *larger*, not smaller.** A2 linear goes −0.3 pp at 500
   examples (interval includes zero) to −1.4 pp at 2,000 and −1.3 pp at 6,000; C2 −0.8 → −2.0 →
   −1.5. The 500-example cells are underpowered; the honest summary is that the deficit is
   detectable once the readout has enough data, not that it disappears with less.
3. **Higher capacity amplifies the damage.** The MLP starts far above the linear probe at full
   budget (0.699 vs 0.633) and ends far below where it started (−9.9 A2, −10.7 C2). The trained
   representation loses the nonlinear structure that the untrained one had: the MLP advantage at
   init (about +6.5 points) is gone by 5M. Capacity does not rescue the deficit under any tested
   readout; it makes the comparison worse.
4. **The ordering remains objective-driven.** C2 ≥ A2 > K at every linear budget with enough
   examples; the constant-target control is near zero and its full-budget linear interval includes
   zero.
5. **Probe-seed variance is zero under the tested probe.** The probe-variance slice (probe seeds
   42/43/44, full budget, linear) returns identical means because `LogisticRegression(solver=lbfgs)`
   is deterministic on fixed features; `random_state` does not change the solution. Encoder seed is
   the only source of randomness here. This is a finding about the protocol, not about the model.

## 3. Interpretation against the P5 hypotheses

- **H-budget (deficit is a low-data readout effect):** rejected. The deficit is smallest at the
  smallest budget, where the readout is weakest; it is stable at 2,000–6,000.
- **H-capacity (a stronger readout removes the deficit):** rejected. The MLP shows the largest
  deficit; its init-time advantage is destroyed by training.
- **H-persistent (the deficit survives every tested readout cell):** supported. At every cell with
  a sufficiently trained readout, A2 and C2 lose frozen transfer and the loss orders by objective.

So within the tested readout family the measured degradation is a property of the representation,
not of the linear probe; and the "the linear probe just cannot read it" explanation is not
supported either — the more flexible readout reads *more* of the damage.

## 4. Deviations from the protocol and limitations

- The 1,000-example validation carve-out was not used: no hyperparameter was tuned, so there was
  nothing to tune against. Probe-training indices are matched across every comparison.
- The probe-variance slice is degenerate (zero variance) for the reason in finding 5; it documents
  a solver property rather than quantifying probe randomness.
- Five encoder seeds, one task (SST-2), one architecture (4×256), final layer only, MLP
  hyperparameters fixed and untuned.
- **No reuse artefacts were kept:** the runner deleted each encoder checkpoint after extracting a
  snapshot, and no feature arrays were saved, so this result cannot be audited further without
  re-training the encoders with export (see [`P5_1_PREFLIGHT.md`](P5_1_PREFLIGHT.md)).
- Intervals are exploratory percentile intervals over seed-level pairs; checkpoints within a run
  are not independent observations.

## 5. Reproduction

```bash
# rows (each kernel runs three/five seeds)
python -m scripts.run_p5_readout --out out --arms a2,c2,k --seeds 17,43,59
python -m scripts.run_p5_readout --out out --arms a2,c2,k --seeds 71,89
# analysis
python -m scripts.analyze_p5_readout --artifacts <a>/p5.json <b>/p5.json \
  --out results/person1/p5_readout_analysis.json
```

## 6. Next

The mechanism behind the loss of nonlinear structure (finding 3) is the open thread. The cheapest
follow-up is a feature-space comparison at init versus 5M under the MLP's own learned directions —
i.e. whether the nonlinear advantage is lost because the class directions rotate or because the
variance along them shrinks. That is a diagnostic on existing checkpoints, not a new training grid.
