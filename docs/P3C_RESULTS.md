# P3c — stale-probe transfer and direction alignment (and a correction to P3)

**Status:** complete 13 December 2026. Kernel `sudeepaaa007/p3c-direction` (Tesla T4), 9 runs
(A2, C2, I-Barlow × seeds 17/43/59), 94 min. Artifact:
`results/person1/series_direction_3seed.json`.

Added diagnostics:

- **Fixed-probe transfer** — the scaler and logistic probe fitted at update 0 are applied unchanged
  to every later snapshot. This measures whether the *specific task directions* present at
  initialization survive, independent of whether a fresh probe could relearn the task.
- **Direction alignment** — cosine between the probe coefficients refit at a snapshot and the
  initial coefficients (mean over the four class rows).

## 1. Results, mean over seeds

| Updates | A2 refit | A2 fixed | C2 refit | C2 fixed | I refit | I fixed | coef cos A2/C2/I |
|---|---|---|---|---|---|---|---|
| 0 | 0.6130 | 0.6130 | 0.6130 | 0.6130 | 0.6130 | 0.6130 | 1.00 / 1.00 / 1.00 |
| 128 | 0.6135 | 0.3862 | 0.6155 | 0.2500 | 0.6115 | 0.4003 | 0.91 / 0.91 / 0.91 |
| 1,212 | 0.6013 | 0.3023 | 0.5912 | 0.2568 | 0.6075 | 0.2915 | 0.68 / 0.70 / 0.69 |
| 4,339 | 0.5867 | 0.2963 | 0.5470 | 0.2707 | 0.5975 | 0.2745 | 0.52 / 0.55 / 0.51 |
| 8,679 | 0.5703 | 0.2802 | 0.5493 | 0.2700 | 0.5665 | 0.2685 | 0.49 / 0.52 / 0.42 |

Per-seed fixed-probe endpoints: A2 0.248/0.272/0.321; C2 0.272/0.264/0.275;
I 0.251/0.268/0.286. Refit endpoints in the same cells: A2 0.558/0.566/0.588;
C2 0.550/0.556/0.541; I 0.566/0.562/0.572.

## 2. Findings

1. **The initial readout is destroyed almost immediately, in every arm.** The probe fitted at
   update 0 falls to 0.39 by 128 updates, 0.30 by 700k and 0.28 at 5M — while the probe refit on
   the same features loses only 2–6 points. The encoder's code rotates early and heavily; a stale
   readout measures rotation, not information loss.
2. **Barlow does not preserve the init directions either**, despite preserving rank (156 vs 73)
   and token identity (0.42 vs 0.18): its fixed-probe accuracy (0.27) and coefficient cosine
   (0.42) are the *lowest* of the three arms. Init-direction loss therefore dissociates from the
   residual accuracy drop, exactly as rank and identity did.
3. **The residual drop is small and none of the current diagnostics explains it.** Refit accuracy
   falls 2–6 points (objective-ordered C2 > A2 > I), while rank, identity and init-direction each
   dissociate on at least one arm. The mechanism is unresolved rather than established.
4. **The P3 "information, not re-parameterisation" conclusion is weakened.** The MLP probe's
   underperformance at 5M (0.53 vs 0.57 linear) can be overfitting on 6,000 examples rather than
   proof that the information is gone; a stale probe recovering only 0.28 while a refit probe
   recovers 0.57 shows the readout is highly re-parameterisable. The defensible statement is:
   *a fitted readout recovers most of the accuracy after rotation; the residual 2–6 point gap is
   real, reproducible and objective-ordered, but its cause is not yet isolated.*

## 3. What still stands

- The frozen-probe effect exists and reproduces (A2 −4.3 ± 1.5, C2 −6.4 ± 0.7, K −2.0 ± 1.4),
  and every trained arm ends below the random band (8–12 band-sd).
- The effect is objective-ordered (masked-word > latent > constant target) and concentrated in
  the top two layers, with embeddings untouched.
- The effect survives full fine-tuning only as a low-label prior (P2): +3.2 points at 100 labels,
  reversed by 1,000.
- No single geometry statistic (rank, token identity, init-direction alignment) accounts for it.

## 4. Limitations

- Three seeds, one probe seed, one dataset, final layer only.
- The fixed probe is fitted once on 6,000 examples at init; its collapse partly reflects the
  high variance of a 256-dimensional linear readout, not only feature change.
- Coefficient cosine compares row-wise coefficients, which is sensitive to reparameterisation that
  leaves predictions unchanged; it is a rough alignment measure.
- MLP capacity/regularisation was not tuned, so its failure is not decisive.

## 5. Next

- P4: a second, non-topic downstream task to test generality.
- A readout-generalisation check: refit the probe with more training data or a capacity sweep; if
  the residual gap shrinks with more labels, it is a probe-generalisation effect, not lost
  information.
- A class-subspace alignment measure (variance explained by the init probe's class directions,
  not the coefficient cosine) to test direction-specific loss directly.
