# P5.1 — readout optimisation and stability audit

**Status: BLOCKED (14 December 2026).** The design below is fixed and ready, but P5 stored no
encoder weights or feature arrays and its kernels were deleted, so no P5.1 run can be executed
against the original checkpoints without retraining encoders — which this protocol forbids. See
[`P5_1_PREFLIGHT.md`](P5_1_PREFLIGHT.md) for the evidence and the two options. Nothing in this
document has been run.

## 1. Question

P5's MLP readout lost 10–11 points from initialization to the 5M checkpoint, far more than the
linear probe. Is that amplification a robust representation-dependent effect, or is it materially
explained by the MLP's optimisation, initialization, regularisation or generalisation behaviour?

Five overlapping explanations, tested in this order:

| ID | Explanation | Work package |
|---|---|---|
| H1 | Optimisation sensitivity: 60 epochs does not converge equally across checkpoints/budgets | A, C |
| H2 | Initialization sensitivity: the result depends materially on the MLP seed | B |
| H3 | Generalisation sensitivity: the trained representation has a larger train/validation gap | A |
| H4 | Representation-dependent: the effect persists across reasonable controls | A–D |
| H5 | Control-wide: K degrades too, so part of the drop is readout-wide | D |

## 2. Fixed protocol

- Dataset: SST-2, `nyu-mll/glue` config `sst2`, revision
  `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`; the validated P4/P5 split, row-ID hashes verified
  before any run. Test = the same 2,000-example internal holdout (not the official dev set).
  No test-set tuning, no early stopping on test.
- Encoders: A2, C2, K; seeds 17, 43, 59, 71, 89; checkpoints at updates 0, 4,339, 8,679.
  **Precondition:** exported student weights (or frozen penultimate features) with a SHA-256 per
  file and the producing commit. Encoders are not retrained. Absent this precondition, stop.
- Preprocessing identical to P5: tokenizer `bert-base-uncased`, max length 128, masked-mean
  pooling over valid non-special tokens, final-layer output, `StandardScaler` fit on the
  probe-training subset only.
- Readouts: the P5 linear baseline (`LogisticRegression(C=1.0, max_iter=1000)`) and the P5 MLP
  (`MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, batch_size=128,
  learning_rate_init=1e-3, max_iter=60, solver=adam, random_state=42)`).
- Probe budgets 500 / 2,000 / 6,000, from the same deterministic stratified subsets as P5.

## 3. Validation policy (new in P5.1)

P5 has no validation partition; this protocol creates one and says so.

- A deterministic stratified 1,000-example carve-out is drawn from the matched probe-training
  subset with seed 2027, identical across every arm, seed, checkpoint and MLP seed.
- Fitting then uses N − 1,000 examples (6,000 → 5,000; 2,000 → 1,000; 500 → no carve-out, so
  500-example cells are trained on the full 500 and cannot use validation stopping — recorded as
  a limitation rather than silently resized).
- The carve-out never overlaps the 2,000-example holdout; asserted and tested.

## 4. Work packages

### A. Convergence and generalisation diagnostics
Per encoder condition × checkpoint × budget: training/validation loss and accuracy per epoch,
best epoch and its metrics, final-epoch metrics, generalisation gap, epochs completed, convergence
warnings, `n_iter_`, `loss_curve_`, whether the run hit the limit, and confusion matrix plus
per-class precision/recall/F1 for the selected model.

`MLPClassifier` exposes no per-epoch validation metrics, so the diagnostic uses a transparent
PyTorch loop with the same architecture and hyperparameters (one 256-unit ReLU hidden layer, Adam,
lr 1e-3, L2 1e-3, batch 128, ≤ 60 epochs, no dropout, cross-entropy). It is validated against
`MLPClassifier` on one controlled cell: test accuracy within 0.5 pp and best-epoch agreement
within 5 epochs, or the difference is reported and the sklearn baseline is retained for the
headline comparison.

### B. Initialization sensitivity
MLP seeds 42, 7, 13, 21, 34, 55, 68, 77, 91, 100 (ten, including P5's 42), architecture,
optimiser, preprocessing, data order and budget held fixed. Report mean, sd, median, min, max and
all per-seed values; never report only the best seed. Encoder-seed variation and MLP-seed
variation are reported separately and never pooled.

### C. Optimisation-budget sensitivity
Three policies at the 6,000 budget first, extended only if justified:

1. **Fixed epochs** — reproduce P5 (60 epochs, batch 128).
2. **Fixed steps** — 2,820 optimizer steps in every cell (= 60 epochs × ceil(6,000/128) at the
   largest budget); smaller budgets cycle through shuffled repeats of their subset, so steps are
   matched while data volume is not.
3. **Validation stopping** — patience 10 epochs, maximum 200 epochs, restore the best-validation
   weights; exercised only on cells with a carve-out.

Every run records optimizer steps, epochs, batch size, lr, weight decay and stopping rule.

### D. Objective-versus-control contrasts
Paired by encoder seed: A2−K and C2−K endpoint changes, separately per readout and budget.
Five encoder seeds are the only independent unit; checkpoints, epochs and MLP seeds are not.
Bootstrap intervals resample the five paired seeds and are labelled exploratory.

## 5. Analysis and reporting

- Primary unit: encoder seed. Five seeds shown individually; MLP-seed distributions separate.
- Effects in percentage points, absolute accuracy and change from initialization reported
  together.
- No significance claims from exploratory intervals; no mechanism inferred from accuracy curves.
- Optional feature-space diagnostics (per-feature variance, covariance spectrum, within/between
  class scatter, MLP hidden activations) only if A–D leave a material question, on identical
  features, and reported as descriptive.

## 6. Deviations from P5, declared in advance

| Item | P5 | P5.1 |
|---|---|---|
| Validation data | none | 1,000-example stratified carve-out (seed 2027) where budget allows |
| Fit size | N | N − 1,000 for 2,000/6,000 cells |
| MLP seeds | 42 only | 10 seeds |
| Stopping | fixed 60 epochs | fixed-epoch, fixed-step and validation-stopping policies |
| Trainer | sklearn `MLPClassifier` | sklearn baseline plus a validated torch diagnostic loop |
| Encoders | trained in-kernel | must be exported artefacts; no retraining |

The split, test holdout, labels, revision, pooling and checkpoints are unchanged.

## 7. Required outputs when executable

- `docs/P5_1_PROTOCOL.md` (this file) and `docs/P5_1_RESULTS.md`.
- `results/person1/p5_1_<name>.json`: per-run records with config, seeds, checkpoint IDs, data
  hashes, revision, code commit, timestamps, metrics, convergence diagnostics, status; failures
  explicit; no duplicate keys; expected cell counts asserted.
- `scripts/run_p5_1.py` (features/readouts) and `scripts/analyze_p5_1.py` (contrasts), with tests
  for hash consistency, deterministic subsets, schema, duplicate detection and paired contrasts;
  CPU smoke test on a tiny fixture.
- Status reconciliation in `PROGRESS.md` and a dated clarification in `P4_GATE.md`.

## 8. Stop conditions

Missing checkpoints/features or unverifiable provenance (current state); validation overlapping
the test holdout; inability to reproduce the P5 MLP baseline within tolerance; any change
requiring encoder retraining. Report the blocker instead of proceeding.
