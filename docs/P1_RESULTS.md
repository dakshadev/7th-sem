# P1 — where and when frozen transfer degrades

**Status:** first series complete 13 December 2026, seed 17, two arms (A2 latent, K constant
target), local CPU (`torch 2.11.0`, CPython 3.13.5, 3 threads per arm, two arms in parallel).
The 3-seed GPU replicate (A2/C2/K) is queued on Kaggle and has not started.

Command (per arm):

```bash
ALLOW_CPU=1 DEGRADATION_THREADS=3 python3 -m scripts.run_degradation_series \
  --arms a2 --seeds 17 --out <dir>
```

Protocol: canonical P0 protocol — AG News 6,000/2,000 stratified seed 42, frozen linear probe
(StandardScaler + LR C=1.0), masked-mean pooling, L0 = embedding stack. 8,679 updates,
4,995,100 non-padding tokens; snapshots at 0 / 128 / 1,212 / 4,339 / 8,679 updates.

## 1. The trajectory (final layer, mean pooling)

| Updates | Tokens | Val loss | L0 | L1 | L2 | L3 | L4 | L4 CLS | CKA vs init (L4) | Rank (L4) |
|---|---|---|---|---|---|---|---|---|---|---|
| A2 0 | 0 | 1.985 | 0.6130 | 0.6120 | 0.6195 | 0.6145 | 0.6085 | 0.5870 | 1.000 | 199.0 |
| A2 128 | 74k | 0.698 | 0.6130 | 0.6120 | 0.6190 | 0.6150 | 0.6225 | 0.5745 | 0.997 | 194.9 |
| A2 1,212 | 700k | 0.439 | 0.6140 | 0.6090 | 0.6105 | 0.6110 | 0.5985 | 0.5355 | 0.946 | 158.0 |
| A2 4,339 | 2.5M | 0.354 | 0.6165 | 0.6165 | 0.6110 | 0.6105 | 0.5965 | 0.5320 | 0.377 | 87.7 |
| A2 8,679 | 5.0M | 0.381 | 0.6200 | 0.6100 | 0.6110 | 0.5980 | 0.5835 | 0.5355 | 0.411 | 70.6 |
| K 0 | 0 | 0.736 | 0.6130 | 0.6120 | 0.6195 | 0.6145 | 0.6085 | 0.5870 | 1.000 | 199.0 |
| K 128 | 74k | 0.017 | 0.6125 | 0.6105 | 0.6180 | 0.6085 | 0.6085 | 0.5730 | 0.996 | 198.8 |
| K 1,212 | 700k | 0.000 | 0.6135 | 0.6105 | 0.6185 | 0.6185 | 0.6010 | 0.5555 | 0.997 | 196.2 |
| K 4,339 | 2.5M | 0.000 | 0.6135 | 0.6095 | 0.6140 | 0.6170 | 0.5900 | 0.5620 | 0.996 | 192.5 |
| K 8,679 | 5.0M | 0.000 | 0.6135 | 0.6085 | 0.6145 | 0.6180 | 0.5885 | 0.5610 | 0.995 | 190.7 |

Both arms start from identical weights (same seed, same init numbers), so the contrast is a
matched comparison. The random-band mean is 0.61565 ± 0.00563, so A2 ends 5.7 band-sd below it
and K 4.8 band-sd below.

## 2. What the trajectory says

1. **The embeddings do not degrade.** L0 is flat in K (0.6135 across all snapshots) and slightly
   improves in A2 (0.6130 → 0.6200). Everything that changes happens inside the Transformer stack,
   which confirms the layer-grid localization with a trajectory.
2. **The damage accumulates late and deep.** L1–L2 are stable in A2 (0.612→0.611 and 0.6195→0.611);
   L3 loses 1.6 points and L4 2.5. The 128-update snapshot is not degraded at all (L4 +1.4 points).
3. **The representation rotates hard between 700k and 2.5M.** Linear CKA of the final layer against
   initialization falls 0.946 → 0.377 in that interval, with L3 0.961 → 0.496 and L2 0.979 → 0.654.
   Between 2.5M and 5M CKA barely moves (0.377 → 0.411) while accuracy keeps falling
   (0.5965 → 0.5835): the drift happens early in that window, the readout consequence later.
4. **The final-layer feature space loses rank.** Effective singular rank of the L4 features falls
   199 → 70.6 across training in A2, while the constant-target control stays at 190.7. This is a
   rank collapse in the *student's final layer*, not in the teacher targets (the teacher measured
   rank 157.9/256 in `target_geometry_a2_5m.json`).
5. **CLS pooling is hit harder than mean pooling.** L4 CLS falls 0.587 → 0.536 (−5.1 points) with
   CKA 0.728, while mean pooling loses 2.5 points. A token the objective never supervises degrades
   more than the average of tokens it does supervise.
6. **A constant target also loses points, but without rotating.** K loses 2.0 points while CKA
   stays 0.995 and rank 191: a small part of the drop is not representational drift. The latent
   objective's extra 0.5 points over K is the part accompanied by rotation and rank loss.
7. **Validation loss and transfer decouple.** A2's held-out masked loss falls 1.985 → 0.354 and then
   *rises* to 0.381 while transfer falls. The self-supervised objective was still improving at the
   point where transfer was already degrading, and at the end it degrades too.

## 3. What this supports, and what it does not

Supported (one seed, matched init, fresh replicate):

- **H3 (optimization reshapes useful initial features)** is the best-supported mechanism so far:
  deep-layer features rotate away from initialization and lose rank, and the readout loses accuracy
  in the same window.
- **H1 (task-relevant information becomes less linearly accessible)** is consistent with the same
  evidence, but it is not separable from H3 with linear CKA alone: both predict lost linear
  accessibility. Rank and CKA are diagnostics of *change*, not of *information content*.
- **H5 (evaluation artifact)** gains support from an uncomfortable fact: this replicate ends at
  0.5835 for A2, not the archived 0.5575. Same protocol, same seed, rebuilt stream — a 2.6-point
  difference. Stream/artifact differences matter at this scale, which is exactly why the canonical
  protocol and artifact hashes matter.

Not established:

- Whether the rotation is *harmful* rather than merely large. A linear probe on rotated features
  could lose accuracy without information being destroyed; a nonlinear probe and a token-sensitivity
  probe are needed (P3).
- Anything about C2 — this series ran A2 and K only. The archived single-seed trajectory covers C2's
  final layer, and the layer grid covers C2 at 5M.
- Any causal claim. The rank collapse and the accuracy drop co-occur; the ordering in this seed
  (CKA collapse at 2.5M, accuracy low at 5M) is consistent with rank loss preceding readout loss,
  but one seed cannot order causes.
- Whether the effect reproduces at 3 seeds: the queued Kaggle kernel (A2/C2/K × seeds 17/43/59) is
  the test.

## 4. Next

- P1 on Kaggle T4 when the queue releases: `sudeepaaa007/p1-degradation-series`, 9 runs, same
  protocol. It produces the seed distribution and C2 trajectories this document lacks.
- P2 is packaged (`scripts/run_adaptation_budgets.py`, kernel `sudeepaaa007/p2-adaptation-budgets`,
  queued): 100/400/1,000 labels × full/top-layer × init/A2@700k/A2@5M/C2@700k/C2@5M × 3 seeds.
- P3 should now target the discriminating question: is the rotated representation *less
  informative* (token-identity and perturbation probes on the same snapshots) or merely
  *differently parameterised* (nonlinear probe)? The CLS-vs-mean split is the cheapest first test.
