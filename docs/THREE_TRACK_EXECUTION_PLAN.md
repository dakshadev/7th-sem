# Three-track research execution phases

Base: `a43b512` on `results/why-campaign`. This file operationalizes the three-track plan; it contains
planned steps, not measured results. Never describe a phase as complete until its gate has evidence.
Keep `main` and `person2` untouched. All new training runs are separate from the archived campaigns.

## Shared rules

- Fixed student: 4 layers, width 256, 4 heads, max 128, randomly initialized; BERT tokenizer only for
  student input. Track A's pretrained teacher is an explicitly labelled distillation extension and
  never enters the exported student as initialized weights.
- Student export remains the schema-1, teacher-free `student.pt`. Save separate immutable teacher
  metadata; never commit weights, raw datasets, features or credentials.
- Pin corpus/tokenizer/datasets; hash ordered inputs, masks, labels and checkpoint exports. Same-seed
  student initialization hash must match across arms. Use identical effective batch/update budgets
  within matched pairs; report actual exposure and GPU wall clock.
- Keep the student validation fixed and off the training iterator. Freeze evaluation manifests,
  lexical baselines, success rules and reduction order before inspecting final scores.
- Run CPU fixtures and full tests before any GPU run. Run real-data batch smoke, then short timing
  pilot, then main seeds. A failed submission is infrastructure, not a model result.

## Phase 0 — shared contract and environment (owner: integration lead)

- [ ] Record the teacher scope decision and label A as a separate extension.
- [ ] Create three implementation worktrees plus evaluation worktree from the base commit.
- [ ] Pin Python/CUDA environment, tokenizer, corpus stream, dataset revisions and seeds (17,43,59).
- [ ] Confirm the existing suite baseline (`pytest -q` with pinned offline tokenizer cache);
      record skips, lint findings and dirty pre-existing files without attributing them to new work.
- [ ] Freeze a common manifest: base rows, token input/mask hashes, split names, actual budget.
- Gate: repository and cloud/local paths reproduce; environment asserts real CUDA/T4 at run startup.

## Phase 1 — parallel implementation (owners: tracks A/B/C and evaluation)

### Track A — masked latent distillation

- [ ] Config-gated frozen BERT random/pretrained teacher; detached targets, clean input, seed isolation.
- [ ] One shared 256→768 student projection; projection/target placement, layer normalization in FP32.
- [ ] EMA-free class path; teacher excluded from optimizer/EMA/export. Immutable teacher fingerprint.
- [ ] CPU tests: no-grad, mask alignment, target shape/content, unchanged teacher, checkpoint/export.
- Gate: tiny real batch has finite distinct targets and gradients; both teachers are identical except
      initialization; teacher-free student reloads and scores.

### Track B — joint masked-word and latent target

- [ ] Config-gated hybrid objective with one masked student pass, shared shared-position masks.
- [ ] Span-masked MLM-only comparator without EMA, latent-only and hybrid with paired predictors/heads.
- [ ] Fixed training-only gradient-norm calibration for loss weight; no final-test tuning.
- [ ] CPU tests: numerical parity for selected CE, two independent label sources, zero-target skips,
      EMA updates only once for hybrid, checkpoint roundtrip.
- Gate: one real masked batch and short T4 timing run; no hidden data/vocabulary reduction for one arm.

### Track C — sentence contrastive learning

- [ ] Two-view wrapper: dropout-only vs dropout+light independent span masks (10%).
- [ ] Mean pooling excludes specials/pad and view-corrupted positions; L2 normalized output, no extra
      projection head; in-batch symmetric loss with the two views as the two example banks.
- [ ] Exact duplicate removal from the common stream; tail packing and effective negatives audited.
- [ ] CPU tests: symmetry, labels, filtering, masks, independent dropout, gradients both views, export.
- Gate: real pair preview and one short T4 smoke; fixed-batch overfit works; no NaNs or mask leaks.

### Evaluation

- [ ] Locked AG News (existing manifest), pinned SST-2/STS-B splits, official GLUE validation for
      SST-2/STS-B final evaluation; training-only probe rows and tuning subset.
- [ ] Single frozen scorer: fixed scaler + logistic regression for classification; cosine and
      Spearman/Pearson for STS-B; paired bootstrap by article/pair groups.
- [ ] Baselines: TF-IDF full/matched input, random-init students, frozen BERT teacher; external
      sentence embedding for STS-B. Check disjointness, duplicates and split integrity.
- [ ] JSON evidence schema and prose-table generator with `--check`; independent rescore by Akash.
- Gate: reproduce archived AG News baseline 87.5% on the exact split; fixture scores match hand values.

## Phase 2 — integration and real-data smoke (owner: integration lead)

- [ ] Merge four worktree contributions onto one research integration branch; resolve shared
      config/trainer seams without changing archived configurations.
- [ ] Run Ruff and full pytest; fix failures in the new work, not by weakening tests.
- [ ] Publish immutable private source snapshot/version; run one real data batch through each
      training path; verify exports load using the student-only loader.
- [ ] Measure throughput and peak memory on local RTX 4070 8 GB for seven configs. Report projected
      hours before committing the matrix. Local GPU and free Kaggle T4 runs use the same source and
      manifests; never mix hardware within a matched comparison.
- Gate: seven configs smoke; export hashes and reloads verified; budget ledger recorded.

## Phase 3 — pilots and λ calibration (owner: training lead)

- [ ] Weight calibration from training batches only, logged and frozen before evaluation.
- [ ] Pilots at nominal 700k tokens for both DT arms, EMA/MLM span anchors, hybrid, dropout-contrastive,
      masked-contrastive; seed 17. Audit weights, resume one segment, score a dev split only.
- [ ] Fix wiring bugs by rerunning affected matched arms; never use final test to pick a recipe.
- Gate: no unresolved failure; pilot evidence and limitations recorded.

## Phase 4 — main pretraining matrix (owner: GPU operators)

- [ ] 5M-token, seeds 17/43/59: tracks A and B share EMA-SPAN, MLM-SPAN, DT-RAND, DT-PT, HYBRID-SPAN;
      C adds SC-DROP, SC-MASK (7 configs total). Reuse old EMA-SPAN only if exact source/data/schedule
      matching is proven. Otherwise train it anew.
- [ ] Resume interrupted jobs safely; verify expected cell count, finite metrics, export reload and
      separate teacher provenance. Archive small logs first, private weights separately.
- Gate: complete cell matrix or explicit documented blockers, never silently missing runs.

## Phase 5 — locked evaluation (owners: evaluation lead, independent audit)

- [ ] Score frozen AG News, SST-2, STS-B against baselines on predeclared manifests.
- [ ] Secondary adaptation, only after frozen scores: AG News 400 labels, SST-2 400 then 100;
      fixed starts INIT/EMA-SPAN/MLM-SPAN/DT-PT/HYBRID-SPAN/SC-MASK; drop entire blocks, never
      individual weak arms. No STS-B fine-tuning in v1.
- [ ] Recompute every reported number from predictions; check pairing, bootstrap units, seed direction,
      undefined correlations, coverage and exact counts.
- Gate: independent recomputation and documented deviations; report stays inside approved scope.

## Phase 6 — decision and handoff

- [ ] Apply predeclared thresholds separately per track; report primary and secondary, costs,
      parameter counts, variance and limitations in one table.
- [ ] Update `docs/PROGRESS.md`, an evidence report generated from JSON, and README/handoff entry
      points only for complete verified actions.
- [ ] Stop or continue per track; no fourth sweep or post-hoc headline swap without a new registration.

## Gate status

| Phase | Status | Evidence |
| --- | --- | --- |
| 0 | complete | baseline suite green before and after (`136 passed, 2 skipped` -> `216 passed, 3 skipped`); CUDA checked on RTX 4070 8 GB; pinned corpus manifest `results/person1/transfer_corpus.json` (68,384 records / 6.50M tokens, seeds 17/43/59) |
| 1 | complete | Tracks A/B/C and evaluation implementations merged with tests; test counts at integration `196 passed, 2 skipped` before the adaptation runner (`216 passed, 3 skipped` afterwards, one CUDA-only skip) |
| 2 | complete | seven configs passed real-batch GPU smoke; 700k pilots run; exports reloaded; throughput measured; see `docs/TRANSFER_RESULTS.md` training exposure table |
| 3 | complete | seed-17 700k pilots for all seven configs; training-only hybrid gradient calibration logged `chosen_lambda=2.0674045900453155` in `results/person1/hybrid_lambda.json` |
| 4 | complete | 21 main runs (7 configs x 3 seeds) completed at nominal 5M-token budget; 5,000,508 nonpadding tokens (EMA/MLM/HYBRID/DT arms) and 5,003,144 base tokens (SC arms); hashes in `results/person1/transfer_results.json` |
| 5 | complete | 24 student/reference evaluations independently verified; all primary thresholds not met; 54 secondary adaptation runs independently verified 294/294 checks (`results/person1/transfer_adaptation_verification.json`) |
| 6 | complete | report `docs/TRANSFER_RESULTS.md` and compact evidence `results/person1/transfer_results.json` generated; `docs/PROGRESS.md` appended; optional external STS-B encoder baseline remains explicitly not_run |
