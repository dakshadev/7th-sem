# P4 gate review — 13 December 2026

Branch `research/representation-degradation`, commit `bdc8f93` (validation tooling) plus the
report edits in this change. Evidence is cited per row; anything blocked is marked BLOCKED and is
not counted as passed.

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Dataset revision pinned and recorded | **PASS** | `SST2_REVISION = bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`; loader passes it and raises a clear `RuntimeError` on failure; `tests/test_sst2_task.py::test_sst2_invalid_revision_fails_loudly`; BERT control and smoke artifact both record it. |
| 2 | Internal holdout described accurately | **PASS** | Metadata field `evaluation_design` states "internal holdout sampled from the SST-2 training split; not the official GLUE validation/dev split"; report §Protocol repeats it. |
| 3 | Train/evaluation IDs disjoint | **PASS** | Loader asserts `set(train) & set(test) == ∅`; `test_sst2_split_sizes_classes_and_disjointness` and `test_sst2_start_and_end_ids_are_disjoint`. |
| 4 | Independent hashes correct and tested | **PASS** | Separate `train_row_ids_sha256` / `test_row_ids_sha256`; smoke artifact shows distinct hashes; `test_sst2_metadata_is_independent_and_pinned`. The original 3-seed artifact predates this and carries a combined hash — recorded as historical, not overwritten. |
| 5 | SST-2 tests pass | **PASS** | `tests/test_sst2_task.py` 7 passed; suite 145 passed, 2 skipped. |
| 6 | AG News regression tests pass | **PASS** | `test_agnews_loader_unchanged` (mocked); full suite green; AG News results untouched. |
| 7 | Raw results versioned and reproducible | **PASS** | Seeds 71/89 run (kernel `sudeepaaa007/p4-seeds-71-89`, 6 runs); split hashes match the BERT control exactly; merged artifact `results/person1/series_sst2_5seed.json`; analysis `results/person1/p4_seed_analysis_5seed.json`; original 3-seed artifact preserved. |
| 8 | Seed count and uncertainty disclosed | **PASS** | 3 seeds; per-seed table, mean ± sd, exploratory percentile intervals (`p4_seed_analysis.json`); "one C2 seed improves" and "C2 interval includes zero" stated. |
| 9 | Positive-control result or blocker documented | **PASS** | Frozen `bert-base-uncased@86b5e093…` scores 0.846 (TF-IDF floor 0.793) on the identical split; `control_sst2_bert_5seed_split.json`. |
| 10 | P4 report and progress tracker agree | **PASS** | `docs/P4_RESULTS.md` and the PROGRESS entry both date the validation pass, cite the same artifacts and the same three-seed status. |
| 11 | No unsupported significance/generalization/mechanism claims | **PASS** | "Every trained arm loses" replaced by "mean endpoint decreased / one seed improves"; SST-2 labelled exploratory; no task-general or mechanism claim added. |

## Decision

All eleven criteria **PASS** at five seeds. Provenance is pinned and enforced, split integrity is
asserted and tested, the positive control runs (0.846 vs 0.793), and the seed extension is
complete and merged. **P4 remains explicitly exploratory** in interpretation: five seeds is a
small sample, one C2 seed improves, and the effect magnitudes (A2 −1.3, C2 −1.5, K −0.4 points)
are small with wide intervals.

**P5 design is approved; P5 execution is not.** The protocol is written
([`P5_PROTOCOL.md`](P5_PROTOCOL.md)); launching it is a new experiment that needs an explicit
owner decision.

## Next action

Owner decision on P5 execution; if approved, the protocol's budget × capacity × checkpoint grid is
ready to run (≈2.5–3 GPU-hours).

## Post-gate notes (append-only)

- **13 December 2026 — P5 executed.** The paragraph above is historical. P5 was authorised and run
  after this gate (kernels `p5-readout-a`/`-b`); results are in
  [`P5_RESULTS.md`](P5_RESULTS.md) and the status line in `P5_PROTOCOL.md` was updated. This does
  not change any P4 criterion or decision.
- **14 December 2026 — P5.1 blocked, not pending.** The diagnostic audit cannot run on the P5
  artefacts: no encoder weights or feature arrays were stored and the kernels were deleted. See
  [`P5_1_PREFLIGHT.md`](P5_1_PREFLIGHT.md); the design is fixed in
  [`P5_1_PROTOCOL.md`](P5_1_PROTOCOL.md) and awaits a decision on re-training with exported
  checkpoints.
