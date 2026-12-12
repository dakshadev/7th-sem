# P1 — where and when frozen transfer degrades

**Status:** complete for the planned P1 grid — 3 seeds x 3 objectives (A2 latent, C2 masked-word,
K constant target), Kaggle Tesla T4, 9 runs, 78 minutes. Artifact:
`results/person1/series_degradation_3seed.json` (written by `scripts/run_degradation_series.py`
through kernel `sudeepaaa007/gpu-run`). Protocol: canonical P0 protocol — AG News 6,000/2,000
stratified seed 42, frozen linear probe (StandardScaler + LR C=1.0, seed 42), masked-mean pooling,
L0 = embedding stack. 8,679 updates, 4,995,100 non-padding tokens; snapshots at
0 / 128 / 1,212 / 4,339 / 8,679 updates.

## 1. The trajectory, mean over seeds 17 / 43 / 59

A2 (latent, final-layer target):

| Updates | L0 | L1 | L2 | L3 | L4 | CKA vs init (L4) | Rank (L4) | Held-out loss |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.6282 | 0.6252 | 0.6248 | 0.6178 | 0.6130 | 1.000 | 199.1 | 1.973 |
| 128 | 0.6283 | 0.6238 | 0.6247 | 0.6165 | 0.6135 | 0.996 | 194.9 | 0.701 |
| 1,212 | 0.6282 | 0.6240 | 0.6162 | 0.6082 | 0.6013 | 0.922 | 157.2 | 0.450 |
| 4,339 | 0.6320 | 0.6205 | 0.6118 | 0.6003 | 0.5867 | 0.487 | 90.5 | 0.358 |
| 8,679 | 0.6337 | 0.6168 | 0.6100 | 0.5895 | 0.5703 | 0.457 | 73.3 | 0.386 |

C2 (masked-word control):

| Updates | L0 | L1 | L2 | L3 | L4 | CKA vs init (L4) | Rank (L4) | Held-out loss |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.6282 | 0.6252 | 0.6248 | 0.6178 | 0.6130 | 1.000 | 199.1 | 10.487 |
| 128 | 0.6278 | 0.6240 | 0.6260 | 0.6193 | 0.6155 | 0.964 | 173.2 | 7.510 |
| 1,212 | 0.6282 | 0.6167 | 0.6038 | 0.5972 | 0.5912 | 0.836 | 80.9 | 7.206 |
| 4,339 | 0.6295 | 0.6132 | 0.5815 | 0.5570 | 0.5470 | 0.820 | 39.0 | 7.041 |
| 8,679 | 0.6307 | 0.6170 | 0.5910 | 0.5650 | 0.5493 | 0.794 | 38.0 | 6.965 |

K (constant target, the "any training" control):

| Updates | L0 | L1 | L2 | L3 | L4 | CKA vs init (L4) | Rank (L4) | Held-out loss |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.6282 | 0.6252 | 0.6248 | 0.6178 | 0.6130 | 1.000 | 199.1 | 0.770 |
| 128 | 0.6280 | 0.6248 | 0.6248 | 0.6150 | 0.6103 | 0.996 | 198.7 | 0.017 |
| 1,212 | 0.6277 | 0.6228 | 0.6215 | 0.6155 | 0.6022 | 0.993 | 196.4 | 0.000 |
| 4,339 | 0.6273 | 0.6193 | 0.6198 | 0.6147 | 0.5963 | 0.991 | 193.0 | 0.000 |
| 8,679 | 0.6273 | 0.6200 | 0.6172 | 0.6112 | 0.5930 | 0.991 | 191.2 | 0.000 |

Per-seed endpoint deltas (L4, init → 5M):

| Arm | s17 | s43 | s59 | Mean ± sd |
|---|---|---|---|---|
| A2 | −0.0505 | −0.0525 | −0.0250 | −0.0427 ± 0.0153 |
| C2 | −0.0580 | −0.0615 | −0.0715 | −0.0637 ± 0.0070 |
| K | −0.0165 | −0.0085 | −0.0350 | −0.0200 ± 0.0136 |

All three arms start from identical weights per seed (identical init rows), so the objective
contrast is matched. Against the random band (0.61565 ± 0.00563), the 5M endpoint means sit
8.0 (A2), 11.7 (C2) and 4.0 (K) band-sd below.

Reproduction check: this grid reproduces the archived endpoints — A2 s17 0.5580 vs 0.5575,
A2 s43 0.5655 vs 0.5645, C2 s17 0.5505 vs 0.5515, C2 s43 0.5565 vs 0.5550.

## 2. What the grid establishes

1. **Both objectives degrade; the masked-word control degrades most.** At every snapshot after
   128 updates C2 is below A2, and C2 loses 6.4 points against A2's 4.3. The latent recipe is
   *less* damaged, not undamaged — both sit far below the random band.
2. **The embeddings never degrade.** L0 rises 0.628 → 0.634 in A2, 0.628 → 0.631 in C2, and is
   flat in K. L1 is stable in all three (−0.1 to −0.8). The effect is entirely in the top two
   layers, which confirms the archived layer grid with a trajectory and a third seed.
3. **Degradation is progressive, not a collapse event.** Nothing changes at 128 updates. By
   700k A2 is −1.2 and C2 −2.2; by 2.5M A2 −2.6 and C2 −6.6; the rest accrues to 5M.
4. **Final-layer rank collapse is the common signature.** Effective rank of the L4 features
   falls 199 → 73 (A2) and → 38 (C2), while K stays at 191. Rank tracks the transfer loss far
   better than rotation does: C2 retains high CKA to init (0.79) yet has the lowest rank and the
   worst transfer.
5. **Rotating away from initialization is not the mechanism.** A2 rotates most (CKA 0.46) and
   loses least of the two trained arms; C2 keeps direction (0.79) and loses most. Whatever the
   objective does, "features moved away from the random init" does not predict the damage.
6. **About 2 points are target-independent.** K — a constant target, no teacher, loss → 0 — still
   loses 2.0 points while its representation is essentially unchanged (CKA 0.991, rank 191).
   Any-training damage exists, is smaller than the objective-specific damage, and is not
   accompanied by rank loss.
7. **The CLS token degrades far more than mean pooling.** Per-seed CLS deltas are −6.6/−8.3/−5.5
   (A2) and −11.1/−14.1/−9.1 (C2), against mean-pooling deltas of −5.1/−5.3/−2.5 and
   −5.8/−6.2/−7.2. The token the objective never supervises is the most damaged one.
8. **Self-supervised loss and transfer decouple.** A2's held-out masked loss falls 1.97 → 0.358
   by 2.5M and then rises to 0.386 while transfer keeps falling; C2's loss falls monotonically
   from 10.49 to 6.97 while transfer falls monotonically.

## 3. Hypothesis status

- **H1/H3 (information becomes less accessible; optimization reshapes features)** — supported in
  a specific form: the final-layer feature space progressively loses rank, and transfer falls
  with it. Rank collapse is the best correlate in this grid. Causality is still not established:
  rank and transfer could both follow from a third process.
- **H2 (harmful invariances)** — untested here. Needs token-identity and perturbation probes on
  the same snapshots.
- **H4 (frozen probe underestimates)** — P2 pending (runner written, not yet run).
- **H5 (evaluation artifact)** — partly exercised: the earlier local CPU replicate landed 2.6
  points away from the GPU/archived endpoint. Cause identified — mask draws use the on-device
  torch RNG, so a CPU run and a CUDA run at the same seed are *different trainings*. The GPU
  grid matches the archive and is authoritative.

## 4. Limitations

- Three seeds, one probe seed (42), one dataset (AG News), one architecture (4x256).
- Rank is measured on 2,048 news features of the final layer only; earlier layers and token-level
  geometry are not in this grid.
- Linear CKA and effective rank describe change, not information; no nonlinear probe yet.
- No adaptation results yet; the claim "these features are worse for a frozen probe" says nothing
  yet about fine-tuning.

## 5. Next

- P2 (`scripts/run_adaptation_budgets.py`): 100/400/1,000 labels x full/top-layer x
  init/A2@700k/A2@5M/C2@700k/C2@5M x 3 seeds. Needs a Kaggle GPU session.
- P3: nonlinear probe and token-identity/perturbation sensitivity on these same snapshots — the
  cheapest discriminator between "less informative" and "differently parameterised", and the only
  way to test H2.
