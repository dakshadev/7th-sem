# P4 validation audit — confirmed defects and plan

**Date:** 13 December 2026 · **Branch:** `research/representation-degradation` · **Commit:**
`70e5898` (clean tree; original P4 artifact preserved at
`results/person1/series_sst2_3seed.json`).

Scope: the SST-2 arm of the degradation study (P4). Read-only inspection of
`scripts/run_degradation_series.py`, `docs/P4_RESULTS.md`, `docs/PROGRESS.md`, the P4 artifact
and the test suite. No GPU work has been started.

## 1. Confirmed defects

| # | Defect | Evidence |
|---|---|---|
| D1 | SST-2 dataset revision is **not pinned**. | `read_sst2` calls `load_dataset("nyu-mll/glue", "sst2", split="train")` with no `revision`. Resolved revision is `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` (Hub API, 13 Dec 2026). |
| D2 | Split metadata hashes **train-plus-test together** and is copied to both splits. | `meta["row_ids_sha256"] = digest(train_idx + test_idx)`; `main()` does `test_meta = dict(train_meta)`. Both splits therefore carry the combined hash, and neither identifies its own rows. |
| D3 | No train/evaluation **disjointness assertion**. | The current splitter is correct by construction, but nothing verifies it; a future refactor could silently overlap. |
| D4 | No **class-count** record per split. | The metadata has `train_rows`/`test_rows` only. |
| D5 | Evaluation set is not **designated as an internal holdout**. | Meta says `"split": "train (disjoint halves)"`; nothing states that the 2,000 examples come from the training split and are not the GLUE validation split. |
| D6 | **No tests** for the SST-2 task. | `tests/` has no SST-2 reference; `test_degradation_series.py` covers only CKA invariants. |
| D7 | P4 report language is stronger than 3-seed evidence. | "Every trained arm loses frozen transfer…" — one C2 seed (+0.0015) improves; with n=3, intervals include zero. P4 says "± sd" but does not present paired intervals or label them exploratory. |
| D8 | No positive control on SST-2. | AG News has a frozen-BERT ceiling; SST-2 has only the TF-IDF lexical floor (0.793). |

Not defects, recorded for accuracy: the TF-IDF floor is a lexical baseline, not a
representation-matched control; the MLP is a readout, not proof about information content.

## 2. Risks if unfixed

- A moving dataset revision means the 6,000/2,000 sample is not reproducible from the artifact
  alone; the split hashes cannot compensate because they hash row indices, not dataset content.
- A copied combined hash makes it impossible to verify that the evaluation rows are exactly the
  ones the reported scores were computed on.
- Three seeds with a task whose effect is ~1.5 points cannot support "every run degrades".

## 3. Minimal changes proposed

1. Pin `SST2_REVISION = bcdcba79…`; pass it to `load_dataset`; raise a clear `RuntimeError` if
   resolution fails (no silent fallback).
2. Return **separate** `train_meta` and `test_meta`, each with rows, class counts, seed, strategy,
   source split, revision and its own `row_ids_sha256` (row-index hash, not a content hash);
   assert disjointness and label the evaluation set as an internal train-split holdout.
3. Extract `build_parser()` so `--task` dispatch is testable; no behaviour change.
4. Add mocked unit tests (no downloads, no GPU): loader schema, sizes, class counts, disjointness,
   independent hashes, determinism, invalid-revision failure, AG News regression, parser dispatch.
5. Frozen-BERT positive control on the identical split (model and tokenizer revisions pinned:
   `google-bert/bert-base-uncased@86b5e093…`), documented pooling/probe/seed before running.
6. Two additional seeds (71, 89), preselected, in a **new** artifact
   `results/person1/series_sst2_5seed.json`; original 3-seed artifact untouched.
7. Per-seed table, mean/sd, paired initial-to-final changes with a clearly labelled exploratory
   interval; no "every run" claims.
8. Update P4 report with a changelog and a gate table; write the P5 protocol only after the gate.

## 4. Compute needs

| Item | Estimate | Blocked? |
|---|---|---|
| BERT control on 8,000 SST-2 texts (frozen, mean pooling, probe) | 2–4 min T4 | no |
| Additional seeds 71/89 for A2/C2/K (6 runs × ~5M tokens) + diagnostics | ~45–55 min T4 | no |
| Unit tests | seconds, CPU | no |

## 5. Files expected to change

`scripts/run_degradation_series.py` (loader, metadata, parser extraction),
`tests/test_sst2_task.py` (new), `tests/test_degradation_series.py` (if dispatch moves),
`docs/P4_RESULTS.md`, `docs/PROGRESS.md`, new `docs/P5_PROTOCOL.md` and this audit note.

## 6. Gate implication

D1/D2 are provenance/integrity failures: per the plan they block further P4 experiments until
fixed. D6/D7/D8 are evidence-quality gaps: tests must pass, the control must run or be recorded
as blocked, and the report language must be recalibrated. P5 design may be drafted after the
gate; P5 execution stays blocked until the gate passes.
