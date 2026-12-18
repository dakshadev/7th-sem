# Verified progress and next actions

## Bootstrap — 27 October 2026

> **Reading this log:** entries are dated and kept as written. A test count or status line
> inside an entry describes that date, not the current tree (the suite is now 104 passed,
> 2 skipped; GPU runs exist). For the current state read README.md.
> `docs/DEVELOPMENT_EVIDENCE.md` and `docs/PERSON1_FINAL_SUMMARY.md` were deleted on
> 27 Oct 2026; entries below that cite them describe the state at the time.

Scope: documentation only. The initial repository was empty. No executable model, data pipeline, training, tests, GPU experiment, dependency environment or results exist at this stage. The bootstrap commit establishes shared context and intended interfaces. Branch publishing must be verified separately by the initiating assistant.

### Person 1 next

Establish the Python environment/config, implement shared encoder plus MLM objective, and prove one synthetic optimization step with tests. Then integrate Person 2's real batch.

### Person 2 next

Prepare a tiny real tokenized batch with masks, document data/tokenizer selection and produce readable examples. Hand the batch to Person 1 before finishing the whole data pipeline. Then implement statistics and geometry tests.

### Shared open decisions

- Active Person 2's name/account and repository access.
- Exact mid-review template and guide expectations.
- Supported Python/dependency versions and tested installation commands.
- FFN width, dropout/norm settings, optimization/EMA settings and predictor details.
- Normalization formula, independent-mask/span policy and packing/truncation policy.
- Measured GPU availability/throughput, feasible token budget and artifact storage.
- Checkpoint schema, geometry definitions and probe split/tuning policy.

## Append after actual work

Copy this format, preserving earlier evidence:

- Date / author / branch / commit:
- Implemented files:
- Exact command and environment:
- Actual test/integration outcome:
- Experiment ID, config and tokens (if any):
- Durable logs/checkpoint/plot locations:
- Known failures or limitations:
- Interface changes agreed with other owner:
- Next action / owner:

Do not mark literature, dataset analysis, training or evaluation completed just because code was drafted. Historical conversation plans are not test evidence.

## Person 1 implementation attempt — 27 October 2026

- Date / author / branch / commit: 27 October 2026 / Daksh (Person 1) / `person1` / working tree, no commit created.
- Implemented files: `pyproject.toml`; `configs/`; `src/config.py`, `src/model.py`, `src/objectives.py`, `src/train.py`, `src/synthetic.py`; deterministic tests in `tests/`; `docs/PERSON1_IMPLEMENTATION.md` and `docs/DEVELOPMENT_EVIDENCE.md` (that second file was deleted on 27 Oct 2026; this log supersedes it).

### CPU verification follow-up

- Exact command and environment: CPython 3.12.10, PyTorch `2.9.1+cpu`, pytest `9.1.1`, ruff `0.14.14`; `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; `python -m ruff format --check src tests`; `python -m ruff check src tests`; `python -m pytest -q`.
- Actual test/integration outcome: ruff formatting and lint passed. Pytest: **25 passed, 1 skipped** in 13.20s; the skipped test requires CUDA and was intentionally not run locally. The subprocess CLI test generated batches, resumed a bounded segment and checked checkpoint/export metadata.
- Experiment ID, config and tokens (if any): CPU synthetic correctness diagnostics only, using two batches of two 128-token rows per C/A/B config (512 submitted nonpadding tokens each). Observed two-step losses: C `10.4706`, `10.4856`; A `2.0319`, `2.0212`; B `0.5723`, `0.5780`. Objectives are incomparable; these numbers are not a research result or transfer evidence.
- Durable logs/checkpoint/plot locations: ephemeral local diagnostic outputs under `%TEMP%\\person1-cpu-smoke-20261027`; deliberately not tracked. No real-data, checkpoint handoff or plots exist.
- Known failures or limitations: local CUDA installation/training was not attempted. Cloud GPU validation, Person 2's real manifested batches, evaluation/geometry/probes and durable artifact storage remain pending.
- Next action / owner: Person 2 provides a manifest and contract-compliant batch. Person 1/owner runs the documented CUDA-only resume test and bounded cloud C/A/B commands in Colab/Kaggle, then records actual cloud evidence.
- Exact command and environment: Python 3.12.10 venv created through `uv 0.12.9` with workspace-local `UV_CACHE_DIR`; see the evidence log for exact commands and complete observed outcomes. `compileall`, config import and config JSON checks passed. `git diff --check` passed.
- Actual test/integration outcome: Required Torch/pytest/ruff commands could not run. Network connections to `download.pytorch.org` and `pypi.org` were refused, leaving the venv without dependencies. No model forward, training step, checkpoint, export, full-size smoke or GPU smoke is claimed.
- Experiment ID, config and tokens (if any): None. No synthetic or real-data optimization was executed.
- Durable logs/checkpoint/plot locations: No runtime artifacts. The source evidence log at the time was `docs/DEVELOPMENT_EVIDENCE.md`, since deleted in favour of this log and `results/person1/`.
- Known failures or limitations: Dependency resolution is blocked; no pinned resolved dependency set exists. CUDA Torch availability is unverified despite host `nvidia-smi` reporting an RTX 4070 Laptop GPU (8188 MiB, driver 610.60). Person 2 data batches, data manifest, real-data integration and evaluation are pending.
- Interface changes agreed with other owner: None; the documented batch contract is preserved.
- Next action / owner: Person 1 — restore access to an official PyTorch wheel and PyPI/approved package mirror; run the recorded test/lint/synthetic/checkpoint/export commands. Person 2 — provide a manifested contract-compliant dictionary batch; no production data loader was added here.

## Person 1 <-> Person 2 integration bridge and offline pilot — 27 October 2026

- Date / author / branch / commit: 27 October 2026 / Daksh (Person 1) / `person1` / commit created with this entry; exact SHA in `git log -1 --format=%H`.
- Implemented files: `scripts/build_batches.py`, `scripts/run_pilot.py`, `scripts/__init__.py`, `src/evaluate_bridge.py`, `tests/test_integration.py`, `docs/COLAB_RUNBOOK.md`; updated `docs/PERSON1.md`, `docs/PERSON1_IMPLEMENTATION.md`, `docs/PROGRESS.md`.
- Exact command and environment: CPython 3.12.10, PyTorch `2.9.1+cpu`, pytest `9.1.1`, ruff `0.14.14`. To exercise Person 2's real modules without merging their branch, the existing `.venv` also received `transformers 5.21.0`, `scikit-learn 1.9.1`, `scipy 1.18.1` and `numpy 2.5.4`. Commands: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/Scripts/python.exe -m pytest -q`; `.venv/Scripts/python.exe -m ruff check src tests scripts`; `.venv/Scripts/python.exe -m ruff format --check src tests scripts`.
- Actual test/integration outcome: **31 passed, 1 skipped in 11.00s**; the skip is the existing CUDA-only resume test. Ruff lint passed and all 15 files passed the format check. The new integration tests are network-free and use local test doubles when `src/data.py`/`src/evaluate.py` are absent. A separate temporary harness (repo `src/` plus Person 2's committed `src/data.py`/`src/evaluate.py` from the read-only audit checkout) ran the real modules against a 4-text offline fixture: independent artifact SHA-256 `d6c057ffcbbf5c4a3d658d2c1978f9deda9cac5b5f5fbd36e3a4b6d95ca4a7b7`, span artifact SHA-256 `b35d7323afbc5617f480d0dd7f2facb62422759f1221230e9000c8ed8ea7aede`; both had 2 batches, 52 nonpadding tokens and 7 masked targets. Tokenizer revision observed as `86b5e0934494bd15c9632b12f734a8a67f723594`.
- Experiment ID, config and tokens (if any): CPU offline-fixture pipeline checks only — not research runs. Each variant used the checked-in config, 2 updates, 52 nonpadding tokens and 7 masked targets. Measured first/last losses: MLM `10.324614524841309` / `9.84308910369873`; A `2.243316411972046` / `2.153714418411255`; B `0.5785879492759705` / `0.5651609301567078`. Objective losses are not comparable. Frozen geometry on the MLM export (`4` samples, dimension `256`) returned `status: "healthy"`, effective rank (singular) `2.9557540497465737`, covariance rank `2.8313450470387855`, mean dimension variance `0.11030661434718309`. A short random-init pilot does not establish non-collapse or transfer.
- Durable logs/checkpoint/plot locations: ephemeral temporary harness under the session scratchpad (`.../harness/out` with per-pilot `metadata.json`, `metrics.jsonl`, `checkpoint.pt`, `student.pt`, `pilot.json` and batch manifests). Deliberately not tracked. No durable cloud/Drive artifact exists. The procedure is `docs/COLAB_RUNBOOK.md`.
- Known failures or limitations: Person 2's `src/data.py`/`src/evaluate.py` are not on `person1`; the scripts fail clearly rather than vendoring them, and the manual harness was not a Git repository (so its manifests record `code_commit: "unavailable"`). Person 2's `load_student_checkpoint` does not recognise Person 1's `"student"` key; `src/evaluate_bridge.py` reads both shapes and can emit a `student_encoder` wrapper, but the durable fix must be agreed and tested on `person2`. No real WikiText subset, GPU run, probe, or cloud execution was performed. No cloud result is claimed.
- Interface changes agreed with other owner: None. The documented batch contract, split isolation and evaluation rules are preserved.
- Next action / owner: Person 1/owner — coordinate with Person 2 on the `"student"` checkpoint-key fix, then execute `docs/COLAB_RUNBOOK.md` on a free GPU runtime and record actual commands, tests, token counts, wall time and artifact hashes. Person 2 — accept the Person 1 export key (or wrapper) with a schema test; keep `src/data.py`/`src/evaluate.py` ownership on `person2`.

## GPU pilot — Kaggle Tesla T4 — 27 October 2026

- Date / author / branch / commit: 2026-10-27 / Person 1 / `integration/person1-person2` / `fbc93db`
- Runtime: Kaggle free tier, Tesla T4 15360 MiB, Torch 2.11.0+cu128, `torch.cuda.is_available() == True`, trainer device `cuda`.
- Colab free tier refused to allocate a backend from this location, so Kaggle was used instead.
- Data: WikiText-2 raw train split, 400 records, 50 batches, 22,833 non-padding tokens, 3,333 masked targets (0.46% of the proposed ~5M-token budget).
- Actual test suite in the cloud runtime: `python -m pytest -q` → 53 passed, 1 skipped.
- Measured pilots (50 updates each): MLM 10.5259 → 9.1832 in 2.73 s; latent A 2.0140 → 1.3318 in 2.66 s; latent B 0.5635 → 0.4343 in 2.23 s. All three report `stop_reason: interrupted` because of the deliberate 50-update segment cap.
- Frozen geometry on WikiText-2 validation (200 records): MLM rank(singular/covariance) 70.36 / 2.76; latent A 85.18 / 4.79; latent B 86.88 / 5.45 — all `healthy`, none degenerate.
- Durable evidence: `docs/PERSON1_GPU_PILOT.md`, `results/person1/kaggle_t4_pilot.json`. Student export SHA-256 values are recorded there.
- Known limitations: single seed, bounded subset, no linear probe, no GPU throughput benchmark, objective losses not comparable.
- Interface changes agreed with other owner: none; the span/independent masking fix (special-token eligibility) needs to land on `person2` — see `docs/PERSON2_REVIEW.md`.
- Next action / owner: Person 1 — run the deferred AG News probe and a second seed; Person 2 — apply the masking fix, stop installing `torch` from `requirements.txt`, re-pin the notebook commit.

## Frozen AG News probe — Kaggle T4 — 27 October 2026

- Date / author / branch / commit: 2026-10-27 / Person 1 / `integration/person1-person2` / `c0f330a`
- Runtime: Kaggle Tesla T4, torch 2.11.0+cu128, `cuda.is_available() == True`.
- Probe: AG News, 4000 probe-train / 1000 held-out, scaler+classifier fit on train only, seed 42, `C=1.0`.
- Measured: MLM 0.603 acc / 0.599 macro-F1; latent A 0.598 / 0.596; latent B 0.602 / 0.600; **random-init same-architecture reference 0.632 / 0.628**; majority baseline 0.274.
- Interpretation: every trained student is BELOW the random reference, so 50 updates on 22,833 tokens produced no transfer improvement. The probe validates the harness, not the variants.
- Evidence: `docs/PERSON1_PROBE.md`, `results/person1/probe_agnews_t4.json`.
- Not run: second seed, probe hyperparameter search, token geometry.
- Next action / owner: Person 1 — longer training budget plus a second seed before any between-variant claim.

## Person 2 fixes landed — 27 October 2026

- Branch `person2` fast-forwarded to `2273c01` (also published as `person2-fixes`).
- `src/data.py`: eligibility now intersects `tokenizer.all_special_ids`; regression test fails without the fix and passes with it (22/22 Person 2 tests pass).
- `notebooks/run_colab.ipynb`: installs dependencies by name instead of `requirements.txt` (which had replaced CUDA torch with `2.11.0+cpu`), asserts `torch.cuda.is_available()` with the accelerator-confirmation hint, pins `PINNED_COMMIT = 00b8dc8`, and the "runtime restart" cell is relabelled as a same-session reload with the real restart requirement documented.
- `requirements.txt`: warns that cloud runtimes must not install torch from it.

## Scaled pilot, ablations, probe and Objective 1 — Kaggle T4 — 27 October 2026

- Date / author / branch / commit: 2026-10-27 / Person 1 / `integration/person1-person2` / `ee8676b`
- Runtime: Kaggle Tesla T4 15360 MiB, torch 2.11.0+cu128, `cuda.is_available() == True`. Total GPU time for the batch ~7 minutes.
- Budget per run: 700,482 non-padding tokens, 1,230 updates, 102,721 masked targets (12,000 WikiText-2 records). Stop reason `budget`.
- Anchors, two seeds: MLM 10.526→7.784 (s17) and 10.444→7.945 (s43); latent A 2.014→0.505 / 2.018→0.519; latent B 0.563→0.150 / 0.576→0.154.
- Ablations D–G (seed 17, one change from A): D 0.358, E 0.513, F 0.902, G 0.239 final loss (objective-specific scale; not comparable to A's 0.505).
- Geometry (validation, 300 records, frozen): MLM rank(singular) 10.23/16.95; A 76.43/80.82; B 67.58/72.63; all `healthy`, none degenerate.
- AG News probe (4,000 train / 1,000 held-out): MLM 0.575/0.577, A 0.589/0.588, B 0.593/0.585 accuracy; **random-init reference 0.632**; majority 0.274. Every trained student remains below the random reference.
- Objective 1 ambiguity (400 records, 26,840 positions, single-position masking): mean 1.277 nats, median 0.602, 30.2% of positions above log 5; rare tokens 1.523 nats vs frequent 1.107. Independent 1.612 vs span 1.633 nats, 191/400 records span-more-ambiguous — the earlier 12-record gap does not reproduce.
- Evidence: `docs/PERSON1_LONG_PILOT.md`, `results/person1/{kaggle_long_runs,probe_agnews_long,geometry_long,ambiguity_wikitext2}.json`.
- Known limitations: 14% of the proposed budget; two seeds; D–G single-seed; probe task easy for random features.
- Fixed in passing: `run_pilot` recorded the deprecated `objective.variant` (always empty) instead of `label`; corrected after these runs, so artifact label fields are empty and labels are derived from config paths.
- Next action / owner: Person 1 — full 5M-token budget, then D–G with probes at that budget.

## Budget sweep — 0.69M vs 5M tokens, annealed — 27 October 2026

- Date / author / commit: 2026-10-27 / Person 1 / `5f20e6a`
- Runtime: Kaggle committed kernel `dakshasubramanya/7th-sem-budget-sweep` (v3), GPU T4 x2, torch 2.11.0+cu128, ~50 minutes.
- Design: 3 objectives × 2 seeds × 2 budgets on WikiText-103 (90k records, seq 128, batch 8, mask 0.15). `max_updates` derived from each budget (`budget/575`) so the linear schedule reaches zero in every run.
- Training: 0.69M runs stop at 692,919 tokens / 1,217 updates; 5M runs at 5,000,623 tokens / 8,668 updates. **Correction (25 Nov 2026):** the six 0.69M runs carry `stop_reason: "interrupted"` — they hit the update cap 7,081 tokens short of 700,000 — and only the 5M tier stops on `budget`. The earlier "all stop_reason `budget`" was wrong.
- Probe (AG News, 4,000/1,000, seed 42, frozen): 0.69M → C 0.579/0.574, A 0.591/0.588, B 0.595/0.577. 5M → C 0.529/0.534, A 0.544/0.554, B 0.524/0.550. Random-init 0.632, majority 0.274.
- Findings: (1) no condition beats the random-init encoder at either budget; (2) a 7× larger budget costs every condition 0.04–0.05 accuracy while training loss improves.
- Hypothesis (not yet tested): longer training specialises the encoder to masked input while the probe consumes clean input.
- Evidence: `results/person1/sweep_annealed.json`, `docs/figures/fig_budget.png`.
- Superseded: `results/person1/sweep_pass1_no_annealing.json` — same sweep with `max_updates=40000` for both budgets, so neither schedule annealed. Do not cite as the budget comparison.
- Bugs found and fixed in the kernel: (a) `run_probe.py` launched as a script puts `scripts/` on `sys.path`, so `import src` failed — `PYTHONPATH` now set per subprocess; (b) probe re-run was moved to a separate kernel (`7th-sem-probe-only`) that mounts the sweep output rather than retraining.

## Audit follow-up — P0 corrections — 25 November 2026

- Date / author / branch / commit: 25 Nov 2026 / audit follow-up / `audit/project-review` / commit containing this entry.
- Implemented files: `docs/DATA_INTEGRITY.md`, `docs/PROGRESS.md`, `docs/PROJECT_CONTEXT.md`, `AGENTS.md`, `requirements.txt`, `src/evaluate_bridge.py`, `src/config.py`, `scripts/build_batches.py`, `scripts/run_pilot.py`, `scripts/run_sweep.py` (new), `notebooks/kaggle_sweep.ipynb` (new), `docs/COLAB_RUNBOOK.md`, `README.md`, `docs/assets/logs/05_geometry.json`, `docs/assets/logs/05_geometry.txt`, `tests/test_config.py`, `tests/test_integration.py`.
- Exact command and environment: CPython 3.14 (Homebrew), torch 2.14.0, pytest 9.1.1, ruff 0.14.14, scikit-learn 1.9.1 installed in an isolated scratch venv; `HF_HUB_OFFLINE=1 python -m pytest -q`; `python -m ruff check src tests scripts`.
- Actual test/integration outcome: **69 passed, 2 skipped** (CUDA-only resume test; person1-only bridge test). Ruff check clean. `ruff format --check` reports pre-existing deviations in 18 files; they were not reformatted to avoid unrelated churn.
- What changed: (1) the 0.69M stopping claim in `DATA_INTEGRITY.md` and `PROGRESS.md` now reads `interrupted` at 692,919 tokens, 7,081 short, and attributes 700,482 to the correct pass; (2) the stale `"student"` compatibility note was corrected and the captured geometry log annotated rather than rewritten; (3) `requirements.txt` warns against GPU installs and pins `torch==2.9.1`, matching `pyproject.toml`; (4) `MaskConfig.max_span_length` was added and both span values now reach the masker and the artifact manifest; (5) `scripts/run_sweep.py` derives and records `max_updates` from the artifact — `derive_max_updates(700000, 575) == 1217` is unit-tested; (6) stale dates and the test count were corrected.
- Known limitations: `scripts/run_sweep.py` reconstructs the recorded configuration, not bit-exact runs; the original Kaggle kernel remains unavailable. No GPU run was executed in this entry.
- Next action: P1 probe redesign (multi-seed random baseline, TF-IDF lexical floor, stratified splits, per-layer by pooling probes, parameter and seconds table).

## Audit follow-up — P1 probe redesign — 25 November 2026

- Date / author / branch / commit: 25 Nov 2026 / audit follow-up / `audit/project-review` / commit containing this entry.
- Implemented files: `scripts/run_probe.py` (schema v2), `scripts/run_sweep.py`, `scripts/build_evidence_tables.py` (new), `docs/EVIDENCE_TABLES.md` (generated), `docs/EXPERIMENT_PROTOCOL.md`, `README.md`, `AGENTS.md`, `tests/test_probe.py` (new).
- Exact command and environment: CPython 3.14, torch 2.14.0, pytest 9.1.1, ruff 0.14.14, scikit-learn 1.9.1 in the isolated scratch venv; `HF_HUB_OFFLINE=1 python -m pytest -q`; `python -m ruff check src tests scripts`; `python scripts/build_evidence_tables.py --out docs/EVIDENCE_TABLES.md`.
- Actual test/integration outcome: **77 passed, 2 skipped**. Ruff check clean. No GPU run was executed, so no new accuracy number is claimed.
- What changed: stratified and shuffled probe splits with a recorded seed and pool size; a TF-IDF (1-2 gram) + logistic-regression lexical floor on the identical splits; the random-init reference is now a mean +/- sd band over `--baseline-seeds` (default 10) with the seed list recorded; a per-layer (1-4) by {mean, CLS} probe grid with the final-layer mean as the headline; `--split-strategy head` retains the old sampling for comparison; `scripts/build_evidence_tables.py` emits parameter and measured-cost tables (parameters measured from the modules, seconds and accuracy read from the recorded JSON).
- Known limitations: the redesigned probe has not been run on AG News in this entry; `docs/EVIDENCE_TABLES.md` therefore contains only the previously recorded runs.
- Next action: run the redesigned probe against the existing 24 student exports on Kaggle, then start the P2 training-path changes.

## Audit follow-up — P2 training path — 25 November 2026

- Date / author / branch / commit: 25 Nov 2026 / audit follow-up / `audit/project-review` / commit containing this entry.
- Implemented files: `src/masking.py` (new), `src/data.py`, `src/train.py`, `src/config.py`, `scripts/build_batches.py`, `scripts/run_pilot.py`, `scripts/run_sweep.py`, all ten `configs/*.json`, `docs/INTERFACES.md`, `docs/EXPERIMENT_PROTOCOL.md`, `README.md`, `AGENTS.md`, `tests/test_masking.py` (new), `tests/test_training.py`, `tests/test_config.py`, `tests/test_integration.py`.
- Exact command and environment: CPython 3.14, torch 2.14.0, pytest 9.1.1, ruff 0.14.14 in the isolated scratch venv; `HF_HUB_OFFLINE=1 python -m pytest -q`; `python -m ruff check src tests scripts`.
- Actual test/integration outcome: **85 passed, 2 skipped**. Ruff check clean.
- What changed: (1) `build_batches` shuffles records before chunking with a separate seeded order generator and records it in the manifest; `--no-shuffle` restores corpus order. (2) `MaskResampler` rebuilds `masked_input_ids` and `prediction_mask` per batch from a seeded generator; `run_batches(remask=...)` stays adapter-neutral; `mask.resample_in_loop` was set in every config, so two seeds no longer share one mask realisation. **Correction (26 Nov 2026):** those config edits were reverted in `5a1c383`; the flag is true only in A2/B2/C2, and A/B/D–I keep artifact masks. (3) `bert_80_10_10` corruption is implemented and recorded in the manifest. (4) `TeacherConfig.ema_decay_end` ramps the teacher decay linearly and metadata records start/end horizons. (5) `ModelConfig.special_token_ids` now includes `[UNK]` (100), matching the data contract and the resampler's eligibility rule.
- Known limitations: the resampler's generator stream is not part of the training checkpoint, so a resumed run draws fresh masks; the batch sequence still makes one pass, so per-epoch resampling matters only once a budget exceeds the artifact. No GPU run was executed in this entry.
- Next action: P3 controls (fixed/random-target, head-capacity, teacher-target geometry), then a GPU run with the new path.

## Audit follow-up — P3 controls — 25 November 2026

- Date / author / branch / commit: 25 Nov 2026 / audit follow-up / `audit/project-review` / commit containing this entry.
- Implemented files: `src/config.py`, `src/objectives.py`, `src/train.py`, `configs/latent_k_constant.json` (new), `configs/latent_l_noise.json` (new), `configs/mlm_m_small_head.json` (new), `scripts/run_pilot.py`, `scripts/build_evidence_tables.py`, `scripts/target_geometry.py` (new), `tests/test_controls.py` (new), `README.md`, `AGENTS.md`, `docs/COLAB_RUNBOOK.md`, `PROJECT_AUDIT.md`.
- Exact command and environment: CPython 3.14, torch 2.14.0, pytest 9.1.1, ruff 0.14.14 in the isolated scratch venv; `HF_HUB_OFFLINE=1 python -m pytest -q`; `python -m ruff check src tests scripts`.
- Actual test/integration outcome: **93 passed, 2 skipped**. Ruff check clean.
- What changed: (1) `teacher.mode` now accepts `constant` (zero targets) and `noise` (Gaussian scaled to the student's own detached representation std); neither constructs a teacher network, so both are negative controls for the target signal. (2) `ObjectiveConfig.mlm_head_width` factorises the MLM decoder; condition M is C with a `256 -> 64 -> 30522` head, 2,066,682 parameters against the full head's 7,910,458, bringing M's trainable total to ~13.1M versus A's 12.7M. (3) `scripts/target_geometry.py` runs the EMA teacher over a manifested artifact and reports the same effective-rank, variance and cosine statistics on the target vectors at masked positions.
- Known limitations: none of K, L or M has been run on real data; `target_geometry.py` refuses checkpoints without a teacher, so conditions J, K and L cannot be measured this way by construction.
- Next action: run K, L and M at one budget with the redesigned probe, then scale the winning comparison; record the results before quoting any control effect.

## Audit of the audit branch — correctness pass — 25 November 2026

- Date / author / branch / commit: 25 Nov 2026 / audit follow-up / `audit/project-review` / commit containing this entry.
- Exact command and environment: CPython 3.13 (system), torch 2.11.0, pytest 9.1.1, ruff 0.14.14; `python3 -m pytest -q`; `python3 -m ruff check src tests scripts`; `HF_HUB_OFFLINE=1 python3 scripts/run_sweep.py --budgets 2000 --variants latent_a,latent_k_constant,mlm_m_small_head --offline-fixture <fixture>`; `python3 scripts/run_pilot.py --variant latent_a --max-updates 3`.
- Actual test/integration outcome: **97 passed, 2 skipped**; ruff clean; both runner entry points executed end to end on a local fixture and wrote a sweep JSON and a run directory. (The suite is 98 now: the sklearn-import test was added in the environment entry below, after this one was written.)
- Defects found and fixed in this pass:
  1. **Checkpoints written on `main` could not resume.** `ModelConfig.special_token_ids` gained `[UNK]` (100), and `_resume_semantics` compared the whole config, so every existing checkpoint was rejected with "checkpoint config is incompatible with this trainer". Fixed: the comparison is now a whitelist of fields that change parameter shapes, after filling defaults, so post-hoc keys (`mask.max_span_length`, `teacher.ema_decay_end`) and eligibility-only fields no longer block a resume while a real architecture or objective mismatch still does. Covered by three new tests in `tests/test_training.py`.
  2. **`scripts/run_sweep.py` aborted on any budget whose derived `max_updates` was below `warmup_updates`.** `OptimizerConfig` rejects `warmup_updates > max_updates`, so a small or smoke budget raised "optimizer learning rate and update counts must be valid" before training. Fixed by shortening the warm-up to fit; covered by a new test in `tests/test_integration.py`.
  3. **The notebook cloned `main`, which has no `scripts/run_sweep.py`**, so the documented entry point failed on its first command. Pinned to the branch that contains it, with an assertion that fails loudly if the file is absent.
  4. **Recipe A itself was silently changed.** `configs/latent_a.json` (and B, D-I) had gained `ema_decay_end: 0.9999` and `resample_in_loop: true`, so the file no longer identified the runs in `results/`, which used a constant 0.996 and artifact masks. Restored those nine configs to the recorded settings; the new training path is now a separate, explicitly named condition (`configs/latent_a2_v2.json`, `configs/mlm_c2_v2.json`, labels A2/C2, never run).
  5. **`docs/EVIDENCE_TABLES.md` printed C's head for M**, defeating the head-capacity control, and omitted every unrun condition. The generator now honours `mlm_head_width`, emits a row for every configured condition with a "never run" marker, and counts runs across both result-file schemas while skipping the superseded pass.
  6. Two wrong numbers: `docs/DATA_INTEGRITY.md` said margins were 0.039-0.107 (true range across files 0.025-0.108; annealed sweep alone 0.037-0.108), and the README's budget effect stated only the seed means without the per-cell spread. The stale test count in the `AGENTS.md` and `PROGRESS.md` banners was also updated.
- Known limitations: no GPU run was executed; K, L, M and A2/C2 have not been run; the resampler's generator stream is still outside the checkpoint, so a resumed run draws fresh masks; `scripts/run_sweep.py` reconstructs the recorded configuration rather than reproducing it bit-exactly.
- Next action: run the redesigned probe and the K/L/M controls on Kaggle, then A2/C2 at 5M x 2 seeds.

### Environment defects found while running that suite — 25 November 2026

Both are pre-existing on `main`; neither was introduced by this branch. They surfaced when a
background `pytest` run picked a different interpreter (`/opt/homebrew/bin/python3`, 3.14.6)
instead of the one with the dependencies, and died at collection.

1. **`pyproject.toml` declared `requires-python = ">=3.12,<3.13"`.** No interpreter in use
   satisfies that: local CPU work ran on 3.13.5 and the cloud runtimes on 3.14. So any
   `pip install .` / `uv sync` refused to install on every machine that actually ran the code,
   and the constraint described nothing real. Widened to `>=3.12`.
2. **`pyproject.toml` declared only `torch`, and `src/evaluate.py` imported sklearn at module
   scope.** transformers, datasets, scikit-learn, scipy and numpy are imported at module scope
   by modules the tests and scripts use directly, so a clean install could not even collect the
   suite. Fixed in two places: the five packages are now declared as runtime dependencies, and
   the sklearn import moved inside `evaluate_frozen_linear_probe`, the one function that uses
   it. Geometry metrics now work on a numpy-only interpreter; the probe fails at its own call
   with a clear import error instead of taking the module down. Covered by
   `test_evaluate_module_imports_without_sklearn`.
3. `torch` is now range-pinned (`>=2.0.0`) rather than `==2.9.1` in both `pyproject.toml` and
   `requirements.txt`, because a fixed wheel version resolves to the CPU build and replaces a
   runtime's CUDA torch — the failure recorded in `docs/PERSON2_REVIEW.md` defect 2.

- Actual test/integration outcome after these fixes: **98 passed, 2 skipped**; ruff clean; the
  two previously-failing modules collect and run on an interpreter with no sklearn installed.
- Next action: pin the interpreter in the documented commands (a `.python-version` or a venv
  bootstrap in `docs/COLAB_RUNBOOK.md`) so a bare `python3` cannot silently select a bare
  interpreter.

### This file's location is `docs/PROGRESS.md` — 26 November 2026

`AGENTS.md` rule 10 and 31 references across the docs point at `docs/PROGRESS.md`. On 26 Nov
2026 a working-tree move put it at the repository root as `PROGRESS.md`, committed as untracked
alongside `docs/PROGRESS.md` showing as deleted. The content was intact and nothing was lost,
but every documented path — including the one `AGENTS.md` tells a new assistant to read first —
resolved to nothing.

Restored to `docs/PROGRESS.md`. If a future session finds a root-level `PROGRESS.md`, that is
the same mistake: move it back rather than updating the 31 references.

## Campaign P0 — instrument and pipeline readiness — 26 November 2026

- Date / author / branch / commit: 26 Nov 2026 / campaign P0 / `audit/project-review` / commit containing this entry.
- Implemented files: `configs/latent_b2_v2.json` (new), `scripts/run_pilot.py`, `scripts/build_evidence_tables.py`, `scripts/run_sweep.py`, `scripts/run_probe.py`, `tests/test_config.py`, `tests/test_integration.py`, `tests/test_probe.py`, `README.md`, `AGENTS.md`, `docs/COLAB_RUNBOOK.md`, `docs/EVIDENCE_TABLES.md` (regenerated).
- Exact command and environment: CPython 3.14, torch 2.14.0, pytest 9.1.1, ruff 0.14.14, scikit-learn 1.9.1 in the isolated scratch venv; `HF_HUB_OFFLINE=1 python -m pytest -q`; `python -m ruff check src tests scripts`; `python scripts/build_evidence_tables.py --out docs/EVIDENCE_TABLES.md`.
- Actual test/integration outcome: **104 passed, 2 skipped**. Ruff check clean. The sweep resume, time-guard and preflight paths are exercised by unit tests, not by a GPU run.
- What changed: (1) B2 added so the fixed path has the same C/A/B coverage as the record; a config test asserts A2/B2/C2 differ from A/B/C only by `mask.resample_in_loop` and, for A2/B2, `teacher.ema_decay_end` (`max_span_length: 5` is explicit but equals the default, so it changes nothing). (2) `run_sweep` writes the report before the first run and after every run, gains `--resume` (skip only when config, derived `max_updates` and artifact hash all match), `--max-seconds` (stop between runs, never mid-run) and a preflight covering writability, free disk, RAM and device. (3) `run_probe` gains `--input-corruption {clean,mask}`, which builds the pooling mask from the original ids so the pooled token set is unchanged, and `--pretrained-baseline MODEL`, a labelled positive control that never enters the project encoder. (4) `AGENTS.md` rule 2 names that instrument exception. (5) `run_probe.py` gained the `sys.path` bootstrap the other entry points already had: running it as a script put `scripts/` first on the path, so `import src.train` failed and the documented probe command could not start. A subprocess regression test now runs the CLI.
- Known limitations: no training run was executed; the positive control has not been downloaded or probed; `CAMPAIGN_PLAN.md` is untracked by request; `run_sweep` still makes one pass over the artifact, so a budget above 6.48M tokens stops at stream end.
- Next action: Stage 0 on Kaggle — BERT ceiling, TF-IDF floor and the 10-seed random band — before any training spend.

## Stage 0 — reference measurements — 28 November 2026

- Date / author / branch / commit: 28 Nov 2026 / campaign Stage 0 / `audit/project-review` / commit containing this entry.
- Command and environment: CPython 3.14, torch 2.14.0, scikit-learn 1.9.1, CPU only (the recording machine has no CUDA); `python scripts/run_probe.py --random-baseline --baseline-seeds 10 --train-limit 4000 --test-limit 1000 --batch-size 32 --seed 42 --device cpu`.
- Measured: TF-IDF (1-2 gram) + logistic regression **0.848** accuracy / 0.847 macro-F1 on 23,597 features. Random-init band over 10 seeds, stratified splits: **0.5929 ± 0.0184**, range [0.564, 0.624]. Head-of-split sampling (the recorded protocol): **0.5991 ± 0.0168**, range [0.579, 0.632].
- Finding: the recorded reference of 0.632 is the **maximum of ten random draws**, not a typical one. Against the measured band, four of six 0.69M students are **inside** it (z -0.24 to -1.20) and the six 5M students are **2.69 to 4.48 sd below** it. So "no trained student beats random init" is too strong at 0.69M; "more budget hurts" survives and is the stronger result.
- Gate G0: **not passed.** TF-IDF 0.848 is just under the 0.85 floor, and the BERT ceiling could not be measured — its weights are not in the local cache and this machine has no Kaggle credentials.
- Artifacts: `results/stage0/references_local.json`, `results/stage0/references_head_sampling.json`, written up in `docs/STAGE0_RESULTS.md`.
- Known limitations: CPU only; the 10 seeds vary encoder initialisation, not the probe fit; TF-IDF was not tuned, so 0.848 is a lower bound.
- Next action: run `notebooks/kaggle_stage0.ipynb` on a Kaggle runtime to add the BERT ceiling and the masked-input references, which is what G0 is waiting on.

**Test count recorded for campaign P0:** 104 passed, 2 skipped (103 `def test_`
functions; parametrisation adds one).

## BERT reference evidence and review revision — 7 December 2026

- Branch: `results/why-campaign`. No new training was started.
- Saved the two training-arm records, batch manifest, and the CPU and GPU endpoint probe JSONs
  in `results/person1/bert_cpt/`. Checked both probe output pairs against their Kaggle log
  summaries; the SHA-256 manifest also records the notebook URLs and producing commits.
- `python -m scripts.build_failure_review` and `python -m scripts.build_failure_review --check`
  regenerated and verified `docs/WHY_LATENT_FAILS.md`. The LSA comparison is now explicitly
  unmatched. The word-swap audit confirmed equal whitespace word counts per pair and found five
  unique normalised originals in both probe splits. The old result is labelled as a pilot.
- `python -m scripts.update_interim_review` created
  `docs/Interim_Project_Presentation_7th-sem_Results_Update.pptx` without touching the original.
  Package validation, master/layout parity, screenshot and GitHub-link preservation, and
  BERT table values passed. Native visual QA of the revised deck was not run because the command
  was not approved before the approval window expired.
- Environment: project CPython 3.12 venv on Windows. Ruff passed on the two generators and review
  tests; `python -m pytest -q tests/test_failure_review.py` passed all four tests.
- Next: re-score the saved A2 and C2 encoders and matched random references at each layer, with
  both the current final-layer average and a position-aware readout on deduplicated swap pairs.
  This is an evaluation change only; use a checkpoint series and fixed held-out text if it does
  not explain the drop.

## Matched layer and swap-site check — 7 December 2026

- Branch: `results/why-campaign` (base `0e5ec4a`). No changes to the two project branches or
  shared model/data interfaces.
- Ran `python -m scripts.probe_word_swap_layers --weights <download>/runs --vocab <vocab.txt>
  --threads 8 --out results/person1/word_swap_layers.json` with PyTorch `2.9.1+cpu`. Verified all
  eight source exports against the original probe's SHA-256 checksums, and re-derived accuracies
  and paired training gains from the saved outcomes. No exact input text or swap-word group
  crossed the readout train/test split. The results and limitations are in
  [WORD_SWAP_FOLLOWUP.md](WORD_SWAP_FOLLOWUP.md).
- Finding: no earlier-layer or swap-site readout cleared the gain gate versus the same-seed
  untrained controls. This does not rule out other forms of order information or identify the
  cause of the small-model news-classification drop.
- The conditional two-recipe training check was submitted as a private
  [free Kaggle GPU job, version 1](https://www.kaggle.com/code/dakshasubramanya/7th-sem-training-trajectory/versions/1).
  Its remote source and metadata matched the staged package. This is a submission, not a
  confirmed training outcome; see the follow-up for recovered measurements.
- Local fixture test confirmed that observing checkpoints preserves the final weights of a
  continuous training run. Full suite: 117 passed, 2 skipped with a pinned BERT tokenizer in a
  scratch cache. Ruff passed on changed Python files.

## Akash handoff and next experiments — 7 December 2026

- Branch: `results/why-campaign`. [AKASH_HANDOFF.md](AKASH_HANDOFF.md) is the current plan. Akash
  owns the exact AG News rows and scoring; Daksh owns the saved model outputs at each layer.
- The handoff's CPU baseline command reproduced 87.5% on AG News. Rechecking against the pinned
  Parquet data produced the same score and number of features as the archived baseline. The
  shared row-ID manifest and trained-versus-untrained layer comparison are not yet completed.
- Both evidence reports regenerated consistently (`scripts.build_failure_review --check` and
  `scripts.build_word_swap_followup --check`). The interim review snapshot passed the package
  validator and all of its slides opened and rendered in native PowerPoint.
- CPU verification: `python -m pytest -q` with a pinned BERT tokenizer cache, **118 passed,
  2 skipped**. Ruff passed on the published Python changes. The repository-wide lint still has
  the two existing findings in `scripts/continue_pretrain.py` and `scripts/why_verdict.py`.
- No new training for this handoff. The separate checkpoint series was still queued when checked.

## Recovered training checkpoint series

- Recovered Kaggle version 1 of `7th-sem-training-trajectory`: two seed-17 recipes on Tesla T4.
  Verified the completion log, exact runner digest, fixed swap examples, ordered training inputs,
  and every prediction-derived swap score. Both runs reached the original update and token counts.
- [WORD_SWAP_FOLLOWUP.md](WORD_SWAP_FOLLOWUP.md#training-trajectory) renders the recovered
  [trajectory JSON](../results/person1/word_swap_trajectory.json) with
  `python -m scripts.build_word_swap_followup`. Both recipes ended with lower held-out prediction
  loss and lower frozen news accuracy than their own starting points. This does not isolate the
  mechanism; sample points can miss short-lived effects, and the trajectory is one seed.

## Locked news layer comparison — 10 December 2026

- Used the pinned [AG News split](../results/person1/ag_news_split.json) and hash-verified saved
  encoders. Verified every label against the original split files; no exact normalized article
  crossed the split. The GPU adaptation plan uses the same ordered test articles.
- Ran `python -m scripts.run_news_layer_grid` twice on CPU. The verification rerun checked all
  tokenizer files and isolated feature exports in a new run directory. Both runs matched every
  archived score and test prediction; the report builder also verified all six retained feature
  checksums. See [NEWS_LAYER_FOLLOWUP.md](NEWS_LAYER_FOLLOWUP.md) for the table and commands.
- The supervised news adaptation and sentence-role capacity checks were submitted on free Kaggle
  GPU. Local smoke checks passed; this entry does not claim cloud results for those two jobs.

## Completed GPU follow-ups

- Both version-1 free Tesla T4 pilots completed. Verified the locked news article IDs, matched
  batch orders and starting checkpoints, and recomputed the news and sentence-role scores from
  saved predictions. For sentence roles, also verified the split and the four checkpoint hashes.
- [GPU_FOLLOWUPS.md](GPU_FOLLOWUPS.md) separates adaptation from frozen news classification.
  The latent start helped under the tested low-label recipe; the masked-word start did not.
  Direct supervision fit training batches but did not beat the frozen-encoder control on new
  sentence patterns. Neither pilot proves why the original frozen news scores dropped.

## Frozen layer diagnostics

- Ran all three CPU checks in [FROZEN_DIAGNOSTICS.md](FROZEN_DIAGNOSTICS.md): validation-selected
  linear versus nonlinear classifiers, training-only IDF versus uniform pooling, and linear
  topic-token decoding on held-out positions. All model weights stayed frozen. The report
  re-derives the scores from saved predictions and records the reused-split and solver limits.
- Neither tested change improved final-layer news accuracy in the trained encoders. The sampled
  token identities remained decodable at every layer; the exact cause of the article-level gap
  is still open. Local suite: 134 passed, 2 skipped; changed Python files passed Ruff.

## Reconstruct topic counts from the final layer

- [DECODED_NEWS_COUNTS.md](DECODED_NEWS_COUNTS.md) compares decoded and actual counts of the
  same selected tokens against the final-layer average on the locked news test articles.
  The decoder scans every eligible position, including background. Decoder training, threshold
  selection, and news classifier fitting use separate article subsets.
- Counts decoded from the trained models were close to actual-count performance. They were
  more useful than the averaged vector in articles containing the selected tokens, but did not
  replace the averaged vector across the full test. This localizes one way the mean readout can
  miss accessible cues; it does not establish the full cause of the original score gap.
- Results, coverage and ordered predictions checked with `scripts.build_decoded_news_counts`.
  The local suite passed 136 tests, with two expected skips; changed Python files passed Ruff.

## Three-track transfer study — 17 December 2026

- Branch `research/transfer-integration`, starting from `adc41e5` and the local evidence
  checkpoint `a43b512`. Four parallel subagents implemented frozen-teacher distillation (A),
  hybrid word/latent prediction (B), sentence contrastive learning (C), and the locked
  evaluation package; a fifth implemented the secondary low-label adaptation runner. The
  teacher scope for Track A was explicitly treated as a separate distillation extension:
  BERT weights are frozen teacher targets only; the exported student stays randomly initialized.
- Pinned WikiText-103 raw train/validation and GLUE/AG News parquet files, BERT config/weights/
  tokenizer, and the 68,384-record / 6,500,005-token **common order** stream built by
  `scripts/build_transfer_stream.py`; manifest: [transfer_corpus.json](../results/person1/transfer_corpus.json).
  Blank, heading and exact-duplicate lines were removed; each seed has its own resampled mask
  stream. All 21 main runs (7 configs x seeds 17/43/59) completed at the budget: 5,000,508
  nonpadding tokens for the paired-position arms (6,564 updates) and 5,003,144 base-span tokens
  for the contrastive arms (1,806 updates). No Kaggle job was needed for this run; all training
  and evaluation used the local RTX 4070 Laptop GPU (8 GB) / CPU. Metadata marks `dirty=True`
  because an unrelated untracked `video/` directory existed; the recorded source file hashes
  identify the actual code and no result reads that directory.
- Locked evaluation [TRANSFER_RESULTS.md](TRANSFER_RESULTS.md) was generated from verified
  evaluator JSONs: all 24 student/reference files passed the independent verifier. Baselines
  reproduced AG News 87.50%, SST-2 71.90% and STS-B Spearman 0.6071. Results are:
  untrained INIT 61.30% / 58.18% / 0.5387; EMA-SPAN 58.12 / 56.12 / 0.1593; MLM-SPAN 54.03 /
  55.89 / 0.1647; HYBRID-SPAN 59.07 / 56.12 / 0.2222; DT-RAND 58.05 / 56.80 / 0.3501;
  DT-PT 60.90 / 56.57 / 0.4069; SC-DROP 61.08 / 57.42 / 0.5189; SC-MASK 60.53 / 57.57 / 0.4026
  (AG News accuracy / SST-2 accuracy / STS-B Spearman, mean of three paired seeds).
- **All three primary thresholds were not met.** A: DT-PT minus DT-RAND on SST-2 was -0.23 pp
  (1/3 positive seeds), minus INIT -1.61 pp (0/3). B: HYBRID-SPAN beat EMA-SPAN by +0.95 pp
  (2/3) and MLM-SPAN by +5.03 pp (3/3) on AG News, but lost to INIT by -2.23 pp (0/3), so neither
  the 3-point over-both nor the INIT requirement held. C: SC-DROP was -0.0198 Spearman below
  INIT and SC-MASK -0.1361; both were below the lexical baseline, and SC-MASK was -0.1164 below
  SC-DROP. These are three-seed descriptive outcomes, not significance tests.
- Secondary [low-label adaptation](../results/person1/transfer_adaptation_verification.json)
  passed 294/294 independent checks over 54 controlled fine-tuning runs. DT-PT was the best
  start at AG News 400 labels (52.35%, +6.15 pp over INIT, positive on 3/3 seeds) and SST-2 400
  (56.19%, +1.87 pp, 2/3); SST-2 100 was essentially tied (51.57% vs 51.45%). This is a
  secondary, fixed-budget/fixed-subset finding, not a threshold result or a general claim.
- Verification: `.venv` CPU suite with pinned offline tokenizer cache **216 passed, 3 skipped**
  (the CUDA-only adaptation test skips on the CPU interpreter); new Python files pass Ruff.
  Raw student exports, predictions and per-run metadata remain in the private scratch tree
  `.../scratch/7th-sem-transfer-work` (do not commit them). `results/person1/transfer_results.json`
  contains hash maps, per-seed records and the generated decision evidence.
- Open items: no external STS-B sentence-encoder baseline was run (explicit `not_run`), no
  hyperparameter or corpus sweep beyond the pre-registered three seeds, and no reason to merge
  the three tracks before a new registered question. The result file records this scope.

## Causal mean-vector auxiliary test — 18 December 2026

- Ran the preregistered one-factor test in [CAUSAL_MEAN_AUX_TEST.md](CAUSAL_MEAN_AUX_TEST.md):
  EMA-SPAN plus one 65k-parameter linear head and a label-free cosine auxiliary target on
  the content-token mean vector (`AUX-BOW`), against a matched shuffled-target control
  (`AUX-SHUF`), with existing seed-matched EMA-SPAN and INIT references. All six new runs
  completed at the 5M-token budget; all eight new/changed evaluations (six students plus
  INIT seeds 71/89) passed the independent verifier, and the initialisation distribution was
  extended to five seeds (60.85–61.80% AG News, mean 61.32%).
- **The preregistered criteria failed** (`results/person1/causal_mean_aux_results.json`,
  [CAUSAL_MEAN_AUX_RESULTS.md](CAUSAL_MEAN_AUX_RESULTS.md)). AG News means: AUX-BOW 58.37%,
  AUX-SHUF 59.05%, EMA-SPAN 58.12%, matched INIT 61.30%. AUX-BOW minus AUX-SHUF is -0.68 pp
  (1/3 seeds positive); minus EMA-SPAN +0.25 pp; the INIT deficit closed only 7.9% (criterion
  50%). SST-2 and STS-B passed the weak safety guard only.
- Important qualification: the fixed auxiliary weight dominated the shared representation.
  The derived latent MSE was 3.07 (AUX-BOW) and 0.87 (AUX-SHUF) versus 0.46 (EMA-SPAN).
  Criterion 4 as preregistered had no numeric latent-loss threshold, so this tradeoff does
  not appear as a criteria failure. The test therefore does **not** support
  objective–readout mismatch for this intervention, but also does not cleanly falsify the
  broader architecture explanation because the intervention damaged the base objective.
  No post-hoc weight tuning was performed.
- Verification: full `.venv` suite with the pinned offline tokenizer cache and Ruff on the
  touched files are rerun after this result; raw checkpoints/predictions remain in scratch.
  The compact evidence JSON and generated report are committed below.
