# P3 — is the damage information loss or re-parameterisation?

**Status:** complete 13 December 2026. Kernel `sudeepaaa007/p3-diagnostics` (Tesla T4), 9 runs
(3 arms × 3 seeds), 84 min. Same P1 grid and protocol, with three diagnostics added at every
snapshot. Artifact: `results/person1/series_degradation_3seed.json` (superset of the P1 file:
identical grid plus a `diagnostics` block per snapshot).

Diagnostics:

- **Nonlinear probe** — StandardScaler + one-hidden-layer MLP (256 units, alpha 1e-3, 60 epochs,
  seed 42) on the same frozen L4 features and the same 6,000/2,000 split as the linear probe.
  If the information were present but not linearly readable, this should recover the accuracy.
- **Token identity** — within-word vs between-word cosine of final-layer token vectors, top-150
  token ids over 500 AG News sentences (the measure used in `scratch/representation_diagnostic.py`).
- **Swap similarity** — mean pooled cosine over 400 original/word-swapped pairs from
  `results/person1/word_order_task.json`; a rise would indicate learned word-order invariance (H2).

> **Revision after P3c (13 December 2026):** the fixed-init-probe diagnostic shows the encoder's
> code rotates almost immediately (stale probe 0.61 → 0.28) while a refit probe recovers most of
> the accuracy. The MLP's underperformance at 5M may be overfitting rather than evidence of lost
> information, so "information, not re-parameterisation" is weaker than stated here. The measured
> numbers below stand; the causal wording is superseded by [`P3C_RESULTS.md`](P3C_RESULTS.md).

## 1. The trajectory, mean over seeds 17 / 43 / 59

A2 (latent):

| Updates | Linear L4 | MLP L4 | MLP − linear | Identity separation | Within | Between |
|---|---|---|---|---|---|---|
| 0 | 0.6130 | 0.6363 | +0.0233 | 0.4806 | 0.5146 | 0.0340 |
| 128 | 0.6135 | 0.6262 | +0.0127 | 0.4373 | 0.4706 | 0.0333 |
| 1,212 | 0.6013 | 0.6030 | +0.0017 | 0.2470 | 0.2605 | 0.0135 |
| 4,339 | 0.5867 | 0.5448 | −0.0418 | 0.1967 | 0.2391 | 0.0424 |
| 8,679 | 0.5703 | 0.5297 | −0.0407 | 0.1808 | 0.2402 | 0.0593 |

C2 (masked-word):

| Updates | Linear L4 | MLP L4 | MLP − linear | Identity separation | Within | Between |
|---|---|---|---|---|---|---|
| 0 | 0.6130 | 0.6363 | +0.0233 | 0.4806 | 0.5146 | 0.0340 |
| 128 | 0.6155 | 0.6290 | +0.0135 | 0.0845 | 0.9140 | 0.8295 |
| 1,212 | 0.5912 | 0.5732 | −0.0180 | 0.0010 | 0.9139 | 0.9130 |
| 4,339 | 0.5470 | 0.4750 | −0.0720 | −0.0151 | 0.7978 | 0.8129 |
| 8,679 | 0.5493 | 0.4735 | −0.0758 | 0.0046 | 0.6211 | 0.6165 |

K (constant target):

| Updates | Linear L4 | MLP L4 | MLP − linear | Identity separation | Within | Between |
|---|---|---|---|---|---|---|
| 0 | 0.6130 | 0.6363 | +0.0233 | 0.4806 | 0.5146 | 0.0340 |
| 128 | 0.6103 | 0.6275 | +0.0172 | 0.5140 | 0.5588 | 0.0448 |
| 1,212 | 0.6022 | 0.6178 | +0.0157 | 0.4462 | 0.4932 | 0.0470 |
| 4,339 | 0.5963 | 0.6098 | +0.0135 | 0.3680 | 0.4041 | 0.0361 |
| 8,679 | 0.5930 | 0.6053 | +0.0123 | 0.3265 | 0.3573 | 0.0308 |

Per-seed endpoint identity separation: A2 0.167/0.191/0.184; C2 −0.025/0.024/0.014;
K 0.329/0.324/0.327.

## 2. What this establishes

1. **The lost accuracy is not recoverable by a nonlinear readout.** At initialization the MLP probe
   is *better* than the linear probe (+2.3 points). At 5M it is *worse* in both trained objectives
   (−4.1 A2, −7.6 C2). A representation that had merely rotated into a nonlinearly-readable form
   would show the opposite. The information is degraded, not hidden — the "lost linear
   accessibility" reading of H1 is rejected; what remains is H1 as removal / H3 as damage.
2. **Token-level word identity collapses.** Within-word cosine falls and between-word cosine rises
   until the separation is 0.18 (A2) and ~0.00 (C2). In C2 by 128 updates different words already
   sit at cosine 0.83 with each other; by 1,212 within and between are both ≈0.91 — the final layer
   has become nearly isotropic at token level. A2 keeps roughly a third of its separation; the
   constant-target control keeps two thirds.
3. **The ordering is objective-driven, not generic.** On every diagnostic the damage ranks
   C2 > A2 > K, the same order as the frozen-probe loss. The constant target — which still trains
   the encoder — preserves token identity and keeps the MLP's advantage, which is exactly what a
   target-independent "any training" component would look like.
4. **Rank collapse and identity collapse are the same event.** The P1 rank numbers (199 → 73 A2,
   → 38 C2, → 191 K) line up with the identity numbers snapshot by snapshot; both describe a final
   layer that progressively maps distinct tokens to the same direction.
5. **Order invariance could not be measured with this task.** The word-order pairs are so similar
   that the cosine sits at 0.9995 for every model, including the untrained one; the 0.9995 →
   0.9985 drift is negligible and the metric cannot discriminate. H2 remains untested; it needs
   the genuinely swapped pair task used in `word_swap_layers.json`, not these pairs.

## 3. Answer to the research question

Within this setup, a trained masked-latent encoder transfers worse than a random one because
training progressively compresses the last layer into a low-rank, near-isotropic space in which
distinct words are no longer separable. The pooled sentence vector loses topic information as a
consequence, the frozen linear probe loses accuracy with it, and a nonlinear probe cannot recover
the loss. About two points of the drop are target-independent (K); the rest is caused by the
objective, with masked-word prediction damaging the representation more than latent prediction.
This is representation damage (roughly H3 with H1's removal form), not a readout artifact and not
a mere re-parameterisation.

## 4. Limitations

- Three seeds, one probe seed, one dataset, one architecture (4×256), final layer only.
- Token identity uses a 150-token vocabulary over 500 sentences; it measures geometry, not whether
  a specific syntactic feature survives.
- The swap diagnostic failed to discriminate (see finding 5); H2 is still open.
- Adaptation is untested to date; "worse for a frozen probe" is not yet "worse after fine-tuning"
  — P2 is the next measurement.

## 5. Next

P2 (adaptation at 100/400/1,000 labels, full and top-layer, from init/A2@700k/A2@5M/C2@700k/C2@5M,
3 seeds) is packaged and pushing to a freed GPU slot. It closes the H4 question: whether the
damaged representation can still be adapted better than a random one when labels are scarce.
