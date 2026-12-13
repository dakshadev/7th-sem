# P3b — mechanism interventions and the order probe

**Status:** complete 13 December 2026. Kernel `sudeepaaa007/p3b-mechanism` (Tesla T4), 9 runs
(3 arms × 3 seeds), 79 min. Same grid, protocol and diagnostics as P3, with three mechanism
interventions:

- **J** — no EMA teacher (self-target): tests whether the teacher drives the collapse.
- **H** — VICReg variance/covariance term, weight 0.1: an anti-collapse intervention.
- **I** — Barlow redundancy term, weight 0.01: a decorrelation intervention.

Artifact: `results/person1/series_mechanism_3seed.json`.

> **Revision after P3c (13 December 2026):** the fixed-init-probe result shows that init-direction
> loss also dissociates from the residual accuracy drop (Barlow loses init directions like the
> others while preserving rank and identity). Read this note as "no single geometry statistic
> explains the residual gap", not as a mechanism. See [`P3C_RESULTS.md`](P3C_RESULTS.md).

## 1. Result (5M endpoint, mean ± sd over seeds; delta = L4 acc − init L4 acc)

| Arm | Δ linear L4 | Rank (L4) | Identity separation | MLP L4 | Swap-probe acc |
|---|---|---|---|---|---|
| A2 (latent, EMA) | −0.0427 ± 0.0153 | 73.3 | 0.181 | 0.5297 | — |
| C2 (masked-word) | −0.0637 ± 0.0070 | 38.0 | 0.005 | 0.4735 | — |
| K (constant target) | −0.0200 ± 0.0136 | 191.2 | 0.326 | 0.6053 | — |
| J (no EMA) | −0.0357 ± 0.0090 | 91.8 | 0.170 | 0.5452 | 0.504 |
| H (VICReg) | −0.0312 ± 0.0076 | 118.3 | 0.259 | 0.5565 | 0.504 |
| I (Barlow) | −0.0465 ± 0.0083 | 155.6 | 0.421 | 0.5615 | 0.498 |

## 2. What the interventions show

1. **The EMA teacher contributes to rank loss but not to identity loss.** Removing it (J) shrinks
   the accuracy drop from −4.3 to −3.6 and raises final rank from 73 to 92, while token-identity
   separation is unchanged (0.170 vs 0.181). The teacher is part of the story, not its cause.
2. **VICReg dampens the damage but does not prevent it.** H loses 3.1 points, keeps more rank
   (118) and more identity (0.26) than A2, and keeps the MLP above A2. This is the intervention
   that behaves most like a partial fix.
3. **Barlow breaks the geometry–transfer link.** I restores rank to 156 and identity to 0.42 —
   almost the constant-target control's geometry — yet its transfer loss (−4.7) is the *worst* of
   the latent arms. A representation can be high-rank, word-identity-preserving and still transfer
   badly. Rank collapse and identity loss therefore accompany the damage but are not sufficient
   explanations of it; decorrelation appears to flatten the directions a topic classifier needs.
4. **Word order never becomes linearly available.** The swap-discrimination probe sits at chance
   (0.49–0.51) at every snapshot, every arm and at initialization. Training does not create a
   measurable order invariance in these pairs, so H2 (harmful invariance) is not supported by this
   measure — the small encoder's final-layer pooled features never carried the order contrast.
5. **The target-independent component persists.** K loses 2.0 points with unchanged geometry, so
   some of the drop is generic to training, not to the objective.

## 3. Revised conclusion

The transfer loss is ordered by objective (C2 −6.4 < A2 −4.3 < J −3.6 < H −3.1 < K −2.0) and is
accompanied by a rank collapse and a loss of token identity — but the intervention grid shows the
accompaniment is not a sufficient cause: restoring rank and identity (Barlow) leaves the transfer
loss as bad as before. The better description is that training removes *task-relevant directions*
from the pooled representation; rank is one symptom, not the quantity that matters. Within the
original question, the answer stands (training damages linearly accessible topic information, and
nonlinearity cannot recover it), but the mechanism behind the damage is not rank collapse alone.

## 4. Limitations

- Three seeds per arm; differences between J/H/A2 are within ~1 seed-sd.
- VICReg/Barlow weights were taken from the earlier anti-collapse sweep (0.1 / 0.01), not tuned for
  this grid.
- The swap pairs are 400 near-identical strings; "at chance" may reflect the task, not the encoder.
- Final layer only; earlier layers and token-level contrast are not measured here.

## 5. Next

- P4: one second downstream task (non-topic) to test whether the damage is AG News-specific.
- A direction-alignment diagnostic (variance of features along the initialization-time probe
  direction, before and after training) is the natural follow-up to finding 3.
