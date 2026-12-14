# P5.1 preflight — missing checkpoints block the diagnostic

**Date:** 14 December 2026 · **Branch:** `research/representation-degradation` · **Commit:**
`ff341b5` (clean tree, synced with origin).

This note determines whether P5.1 can run against the P5 artifacts. It cannot: **P5 stored no
feature arrays and no encoder weights, and the Kaggle kernels that held them were deleted.** No
P5.1 experiment was run and no result is reported.

## 1. What P5 actually stored

| Artifact | Contents | Weights/features? |
|---|---|---|
| `results/person1/p5_readout_5seed.json` | 360 accuracy/macro-F1 rows + protocol block | no |
| `p5a_out/out/p5.json` | 216 rows, seeds 17/43/59, code commit `39a2aa8` | no |
| `p5b_out/out/p5.json` | 144 rows, seeds 71/89, code commit `f2e5cd0` | no |
| `p5a_out/out/<arm>-s<seed>/metadata.json` | run record, config, counters, `git_commit` | no |
| `p5a_out/out/<arm>-s<seed>/metrics.jsonl` | per-update training loss | no |

Each run directory contains exactly `metadata.json` and `metrics.jsonl`. There are no `.pt`,
`.npz`, `.npy` or feature files anywhere in the downloaded outputs or the repository
(`*.pt` is git-ignored and none exist locally).

The metadata is explicit about the gap: `outputs.checkpoint` points at
`/kaggle/working/out/<run>/checkpoint.pt`, and the P5 runner deleted that file after each
snapshot (`(out / "checkpoint.pt").unlink(missing_ok=True)`) so only the JSON survived. The
Kaggle kernels `sudeepaaa007/p5-readout-a` and `-b` were deleted after download and now return
"permission denied"/not-found, so the working directories cannot be recovered.

## 2. Why this blocks P5.1 specifically

P5.1's work packages A–C all require the frozen features of the P5 checkpoints (init, 4,339,
8,679) to vary MLP initialization, optimisation budget and stopping rules without retraining
encoders. With neither weights nor feature arrays:

- features cannot be re-extracted from the original checkpoints (they do not exist);
- retraining would produce *different* weights (CUDA nondeterminism, different code commit) and
  is explicitly forbidden by the P5.1 protocol;
- reconstructing features, or reporting MLP diagnostics as if they came from the P5 checkpoints,
  would fabricate provenance.

This matches the protocol's own stop condition: "Feature extraction cannot be reproduced or
validated" and "A change would require encoder retraining".

## 3. Provenance that *is* recoverable

- Per-batch code commits: A = `39a2aa8` (seeds 17/43/59, 216 rows), B = `f2e5cd0` (seeds 71/89,
  144 rows). The merged artifact records the two kernels as sources but not their commits; the
  per-batch JSONs do, and both are preserved locally.
- Run metadata: `git_commit 39a2aa8`, `dirty: false`, 8,679 updates, 4,995,100 non-padding
  tokens, 732,807 masked targets, 303.5 s training for `a2-s17`.
- Split: revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`; the P5 train/test row-ID hashes
  match the P4 five-seed artifact exactly (verified earlier).
- Gap: run metadata `data_manifest` is `{"status": "absent"}`, so the in-kernel WikiText batch
  artifact has no hash in the run record. P5's JSON records only its size and seed.

## 4. Validation arrangement, verified

The P5 runner never carves a validation split: `read_sst2` returns the canonical 6,000/2,000
split, and probes use the full training half. The "1,000-example validation carve-out was unused"
statement is correct in the sense that no such partition exists in the artifact. Any P5.1
early-stopping design must create a deterministic carve-out from the 6,000 and document the
effective training size; none can be reused.

## 5. Re-analysis that is legitimate (context only, not P5.1)

From the committed P5 rows, paired by encoder seed (A2−K and C2−K endpoint deltas, probe seed 42,
exploratory intervals):

| Readout | Budget | A2 − K | C2 − K |
|---|---|---|---|
| linear | 500 | −0.0053 [−0.0122, −0.0005] | −0.0102 [−0.0146, −0.0062] |
| linear | 2,000 | −0.0056 [−0.0146, +0.0034] | −0.0113 [−0.0238, +0.0086] |
| linear | 6,000 | −0.0087 [−0.0152, −0.0022] | −0.0113 [−0.0219, +0.0002] |
| MLP | 500 | −0.0292 [−0.0467, −0.0117] | −0.0261 [−0.0349, −0.0168] |
| MLP | 2,000 | −0.0396 [−0.0459, −0.0327] | −0.0566 [−0.0707, −0.0425] |
| MLP | 6,000 | −0.0788 [−0.0846, −0.0704] | −0.0862 [−0.0946, −0.0760] |

This shows the MLP amplification is not only a K-wide shift: both trained arms fall further below
K than under the linear probe. It says nothing about optimisation or initialization sensitivity,
which is exactly what P5.1 was meant to test and cannot without the features.

## 6. Options

1. **Replication with exported checkpoints (recommended, needs owner approval).** Retrain the 15
   encoder runs (3 arms × 5 seeds) with the pinned configs and seeds, export the three checkpoints
   or their frozen features, and run P5.1 against those. Label the result a replication: it is not
   the P5 weights, and the P5 numbers may differ slightly. Cost ≈ 1.5 GPU-hours training plus
   ≈ 0.5–1 h for P5.1 diagnostics; store features (≈ 6,000 × 256 float32 × 3 checkpoints × 15 runs
   ≈ 275 MB) or checkpoints (≈ 38 MB each × 45 ≈ 1.7 GB) outside the repository.
2. **Abandon P5.1.** Keep P5 as the final word; report the MLP amplification as an unexplained
   readout-sensitivity result that was not audited for optimisation or initialisation.

## 7. Decision requested

Option 1 or 2. Until then P5.1 is **BLOCKED**, not "pending": no run can be produced from the
existing artifacts, and none was invented.
