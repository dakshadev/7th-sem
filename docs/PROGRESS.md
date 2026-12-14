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

## Stage 0 completion — BERT ceiling and masked-input references on Kaggle T4 — 28 November 2026

- Date / author / branch / commit: 28 Nov 2026 / campaign Stage 0, run 2 / `audit/project-review` / kernel cloned exactly `c31317c` (hash present in the kernel log).
- Exact command and environment: `notebooks/kaggle_stage0.ipynb` pushed with `kaggle kernels push` as private kernel `sudeepaaa007/stage-0-instrument-references` (GPU enabled); Kaggle Tesla T4, torch 2.11.0+cu130, CPython 3.13, deps installed by the notebook's by-name pip line. Two `scripts/run_probe.py` invocations, both with `--pretrained-baseline bert-base-uncased --random-baseline --baseline-seeds 10 --train-limit 4000 --test-limit 1000 --batch-size 32 --seed 42 --device auto`, one clean and one with `--input-corruption mask`. Outputs retrieved with `kaggle kernels output`.
- Measured (clean): BERT positive control **0.856** accuracy / 0.855 macro-F1 (final-layer mean pooling; best cell `layer_8_mean` 0.857; `layer_12_cls` 0.825). TF-IDF floor **0.848** — reproduces the local value exactly. Random band **0.5926 ± 0.0184**, range [0.563, 0.624] — within 0.0003 of the local CPU band on identical seeds.
- Measured (masked input): BERT **0.833** / 0.832 (−0.023 vs clean, below the lexical floor); random band **0.5763 ± 0.0122** (−0.016 mean); TF-IDF unchanged by construction.
- Gate G0: 0a = 0.856 ≥ 0.85 **passes**; 0b = 0.848 < 0.85 **misses by 0.002**, so the pre-registered conjunction **does not pass**. The concern G0 exists for — a blind instrument — is disproved: the positive control is ~14.3 sd above the random band. The exposed finding is compression: ceiling−floor headroom is **0.008**, so AG News under this read-out is nearly lexically saturated. Accepting the narrow 0b miss versus changing the read-out is recorded as an owner decision, not silently re-thresholded.
- Artifacts: `results/stage0/references_kaggle_clean.json`, `results/stage0/references_kaggle_masked.json` (schema v2, split/meta/layer-grid/per-seed details self-describing), `results/stage0/kernel_stage0_t4.log` (full kernel log); written up in `docs/STAGE0_RESULTS.md`.
- Known limitations: no training run was executed; K/L/M and A2/B2/C2 remain never run; Kaggle stack (torch 2.11.0+cu130, py3.13) differs from local (torch 2.14.0, py3.14), visible as the ±0.0003 band shift; single classifier probe seed.
- Next action: owner decision on G0's 0.002 miss; then Stage 1 (1a MLM on AG News text, 1b on WikiText-103, 5M tokens) via the now-proven `kaggle kernels push` path — the CLI workflow ran end to end this session.

## Research branch opened — research/representation-degradation — 12 December 2026

- Created `research/representation-degradation` from `origin/results/why-campaign@ecea486` in a separate worktree at `/Users/sukesh/Desktop/7th-sem-research`. `main` and `audit/project-review` are untouched; the audit tree keeps its own uncommitted Stage 0 files.
- Base rationale: `results/why-campaign` is the only branch holding the follow-up implementation (`scripts/run_news_layer_grid.py`, `run_word_swap_trajectory.py`, `run_news_adaptation.py`, `run_sentence_roles.py`, `build_*` report builders), their tests, and the archived result JSONs; [`docs/AKASH_HANDOFF.md`](AKASH_HANDOFF.md) names it as the starting point. It descends from `audit/project-review@c31317c`, which descends from `main@137d114`; `src/`, `configs/` and `requirements.txt` are identical across the three.
- Ported the uncommitted Stage 0 completion from the audit working tree: `docs/STAGE0_RESULTS.md` (identical bytes), `results/stage0/references_kaggle_{clean,masked}.json`, `kernel_stage0_t4.log`, the README dated note, this PROGRESS entry, and the campaign docs (`CAMPAIGN_PLAN.md`, `WORK_LOG.md`, `scripts/markdown_to_pdf.py`; the generated `WORK_LOG.pdf` was left out).
- Verified: `python3 -m pytest -q` → **131 passed, 2 skipped** (torch 2.11.0, CPython 3.14.9). The two skips are the person1-only and CUDA-only integration tests.
- Remaining (P0): reconcile the 61.57% vs 59.29%/59.91% random baselines, produce the result ledger and a single canonical evaluation spec before any new training.
- Next action: run the read-only P0 audit on this branch; no sweep until the protocol discrepancy is resolved.

## P0 closed; P1 series runner added — 12 December 2026

- P0: [`docs/P0_PROTOCOL_AUDIT.md`](P0_PROTOCOL_AUDIT.md). The 61.57% vs 59.29% gap is probe sample size: the 6,000/2,000 band reproduces at **0.615650 ± 0.005679** on this machine, the 4,000/1,000 band at 0.5929 ± 0.0184, and 0.5991 is the head-of-split variant. Code, seeds, tokenizer, pooling, probe and metric are identical; device is ruled out by the archived CPU/T4 agreement. Canonical protocol frozen at 6,000/2,000 with TF-IDF 0.875 and frozen BERT 0.849 (BERT sits *below* the lexical floor at this sample, so G0's 0.85 bar is an owner decision).
- P1/P3: [`scripts/run_degradation_series.py`](../scripts/run_degradation_series.py) trains A2/C2/K from update 0 to 8,679, snapshots at 0/128/1,212/4,339/8,679, and records per-layer frozen probes (L0–L4 mean, L4 CLS), linear CKA vs init, final-layer geometry and held-out masked loss. CPU smoke (4 updates) passes; unit tests in `tests/test_degradation_series.py` (3 passed).
- Next action: run the series on Kaggle T4 (3 seeds × 3 arms) and read the layer/checkpoint tables; then P2 at 100/400/1,000 labels.

## P1 complete — 3 seeds × 3 objectives on Kaggle T4 — 13 December 2026

- Kernel `sudeepaaa007/gpu-run` (script `train.py`, clones `research/representation-degradation`), Tesla T4, torch 2.11.0+cu130, 9 runs in 78 min. Artifact: [`results/person1/series_degradation_3seed.json`](../results/person1/series_degradation_3seed.json); write-up [`docs/P1_RESULTS.md`](P1_RESULTS.md).
- Measured (mean over seeds 17/43/59, L4 mean pooling): A2 0.6130 → 0.5703 (−4.3 ± 1.5), C2 0.6130 → 0.5493 (−6.4 ± 0.7), K 0.6130 → 0.5930 (−2.0 ± 1.4). L0 rises or stays flat in every arm. Final-layer effective rank 199 → 73 (A2), → 38 (C2), → 191 (K). CKA vs init at L4: 0.46 (A2), 0.79 (C2), 0.99 (K).
- Reproduction: the grid matches the archived endpoints (A2 s17 0.5580 vs 0.5575; A2 s43 0.5655 vs 0.5645; C2 s17 0.5505 vs 0.5515; C2 s43 0.5565 vs 0.5550).
- Interpretation: rank collapse of the final layer is the common signature and tracks transfer better than rotation; CLS pooling degrades far more than mean pooling; ~2 points are target-independent (K, representation unchanged). H1/H3 supported in the rank-collapse form, H2 untested, H4 awaiting P2, H5 partly exercised.
- Prior local CPU run (A2/K, seed 17) ended 2.6 points off the GPU endpoint; cause identified — masks are drawn with the on-device torch RNG, so CPU and CUDA runs at the same seed are different trainings. The GPU grid is authoritative; the CPU run is superseded.
- Next action: run P2 on Kaggle GPU (100/400/1,000 labels × full/top-layer × 5 starts × 3 seeds), then P3 nonlinear probe + token identity.

## P3 complete — the loss is information, not re-parameterisation — 13 December 2026

- Kernel `sudeepaaa007/p3-diagnostics` (T4, 84 min, 9 runs), same grid plus three diagnostics per snapshot. Artifact replaced with the superset: [`results/person1/series_degradation_3seed.json`](../results/person1/series_degradation_3seed.json); write-up [`docs/P3_RESULTS.md`](P3_RESULTS.md).
- Measured: at init the MLP probe beats the linear probe by +2.3 pts; at 5M it is *worse* (−4.1 A2, −7.6 C2), so nonlinearity does not recover the lost accuracy. Token identity separation falls 0.481 → 0.181 (A2), → 0.005 (C2), → 0.327 (K). C2's within/between cosines both reach ≈0.91 by 700k — a near-isotropic final layer. The swap-similarity diagnostic saturated at 0.9995 and could not test invariance (pairs too similar).
- Conclusion: training compresses the final layer into a low-rank, near-isotropic space where distinct words stop being separable; the pooled vector loses topic information and no readout recovers it. C2 > A2 > K on every diagnostic — objective-driven, with a smaller target-independent component.
- Next action: P2 adaptation study (kernel `p2-adaptation-budgets`, running) to test whether the damaged features still adapt better than random under few labels (H4).

## P2 complete — the verdict is readout-dependent — 13 December 2026

- Kernel `p2-adaptation-budgets` (T4, 43 min): 5 starts (init, A2@700k, A2@5M, C2@700k, C2@5M) × 100/400/1,000 labels × full/top-layer × 3 seeds. Artifact [`results/person1/adaptation_budgets.json`](../results/person1/adaptation_budgets.json) (108 rows, 90 unique cells — the shared init start was recorded twice; runner fixed); write-up [`docs/P2_RESULTS.md`](P2_RESULTS.md).
- Measured (full fine-tuning, mean over seeds): at 100 labels A2@5M 0.3468 vs init 0.3152 (+3.2, every seed); at 400 0.4730 vs 0.4592; at 1,000 init 0.5652 beats A2@5M 0.5503 (and A2@700k 0.5748 beats both). C2@700k is below init at every budget; C2@5M only wins at 100 labels (+1.8). Top-layer-only adaptation is uniformly worse and C2's collapses (−6 to −19).
- Interpretation: the frozen-linear-probe result stands, but it is readout-dependent — the degraded features remain better than random for 100–400-label full fine-tuning and lose that advantage by 1,000 labels. The usable structure sits below the damaged final layer.
- Next action: close H2 with a genuine word-swap task (the current pairs saturate at cosine 0.9995), and isolate the rank-collapse mechanism (predictor capacity / target redundancy / EMA horizon).

## P3b complete — interventions: EMA contributes, Barlow dissociates geometry from transfer — 13 December 2026

- Kernel `p3b-mechanism` (T4, 79 min, 9 runs): J (no EMA), H (VICReg 0.1), I (Barlow 0.01), same grid + diagnostics + a swap-discrimination probe. Artifact [`results/person1/series_mechanism_3seed.json`](../results/person1/series_mechanism_3seed.json); write-up [`docs/P3B_RESULTS.md`](P3B_RESULTS.md).
- Measured (5M, mean over seeds): ΔL4 A2 −4.3, J −3.6, H −3.1, I −4.7, K −2.0; final rank 73 / 92 / 118 / 156 / 191; identity separation 0.18 / 0.17 / 0.26 / 0.42 / 0.33.
- Decisive nuance: Barlow restores rank and token identity to near-control levels but leaves the transfer loss as bad as A2, so rank collapse is a symptom, not a sufficient cause. Removing EMA shrinks the loss by ~0.7 pt and raises rank by ~19, with identity unchanged.
- Order probe (linear original-vs-swapped discrimination) sits at chance at every snapshot and at init for all arms: training creates no measurable order invariance, and the final-layer pooled features never carried the order contrast. H2 not supported by this measure.
- Next action: P4 second downstream task (non-topic) to test task-generality; then a direction-alignment diagnostic along the initialization-time probe direction.

## P3c complete — stale-probe transfer corrects the P3 wording — 13 December 2026

- Kernel `p3c-direction` (T4, 94 min, 9 runs: A2/C2/I × 3 seeds) with a fixed-init-probe diagnostic and coefficient alignment. Artifact [`results/person1/series_direction_3seed.json`](../results/person1/series_direction_3seed.json); write-up [`docs/P3C_RESULTS.md`](P3C_RESULTS.md).
- Measured: the probe fitted at update 0 falls to 0.39 by 128 updates and 0.28 at 5M in every arm, while a refit probe loses only 2–6 pts. Barlow loses the init directions too (fixed 0.27, cos 0.42) despite preserving rank (156) and identity (0.42).
- Correction: the P3 "information, not re-parameterisation" claim is weakened — the MLP's 5M underperformance may be overfitting, and a refit readout recovers most of the accuracy. What stands: the residual 2–6 pt gap is real, reproducible and objective-ordered; rank, identity and init-direction each dissociate, so no single geometry statistic explains it. P3/P3B carry revision notes.
- Next action: P4 second task; a readout-generalisation check (more labels / capacity sweep) to test whether the residual gap is probe overfitting.

## P4 complete — the effect replicates on SST-2, at a third the size — 13 December 2026

- Kernel `p4-sst2` (T4, 68 min, 9 runs: A2/C2/K × 3 seeds) on SST-2 (6,000/2,000 disjoint halves from the GLUE train split, stratified seed 42). Lexical floor 0.793. Artifact [`results/person1/series_sst2_3seed.json`](../results/person1/series_sst2_3seed.json); write-up [`docs/P4_RESULTS.md`](P4_RESULTS.md).
- Measured: ΔL4 A2 −1.5 ± 0.9, C2 −1.9 ± 1.8, K −0.9 ± 0.8 (vs AG News −4.3 / −6.4 / −2.0). Same ordering C2 > A2 > K; rank 202 → 94 (A2) / 61 (C2) / 179 (K); identity 0.46 → 0.14 / 0.03 / 0.31; embeddings flat; MLP below linear in trained arms and above it for K.
- Conclusion: the degradation is not AG News-specific — the same objectives damage the same layer in the same order on a sentiment task — but its magnitude is task-dependent, about a third as large here. Both tasks sit far below their lexical floors (0.793 SST-2, 0.875 AG News).
- Next action: a frozen-BERT positive control on SST-2 to bound the probe there, and the readout-generalisation check (more probe labels / capacity) to test whether the residual gap is probe overfitting.

## P4 validation hardening — 13 December 2026

- Provenance: `read_sst2` pins `nyu-mll/glue@sst2` to `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, fails loudly on an unresolvable revision, and returns independent per-split metadata (rows, class counts, ordered row-ID hash; evaluation labelled an internal train-split holdout). `build_parser` extracted so `--task` dispatch is testable. Tests: 7 mocked SST-2 tests + 4 analysis tests; suite **145 passed, 2 skipped**. Audit: [`docs/P4_VALIDATION_AUDIT.md`](P4_VALIDATION_AUDIT.md).
- Positive control: frozen `google-bert/bert-base-uncased@86b5e093…` scores **0.846** (macro-F1 0.846) vs the TF-IDF lexical floor **0.793** on the identical split — [`results/person1/control_sst2_bert_5seed_split.json`](../results/person1/control_sst2_bert_5seed_split.json).
- Uncertainty: 3-seed paired deltas with exploratory percentile intervals — A2 [−0.0200, −0.0050], C2 [−0.0305, +0.0015] (includes zero; one seed improves), K [−0.0175, −0.0030] — [`results/person1/p4_seed_analysis.json`](../results/person1/p4_seed_analysis.json). P4 report recalibrated; changelog added.
- Gate: [`docs/P4_GATE.md`](P4_GATE.md) — provenance, split integrity, tests and control **PASS**; additional seeds **BLOCKED** (branch push not authorised, so the Kaggle kernel could not clone). P4 remains explicitly exploratory; P5 execution is not authorised. P5 design drafted: [`docs/P5_PROTOCOL.md`](P5_PROTOCOL.md).
- Next action: authorise the branch push, then run `sudeepaaa007/p4s-seeds-71-89` and re-issue the gate with five seeds.

## P4 five-seed validation — 13 December 2026

- Kernel `p4-seeds-71-89` (T4, 6 runs, seeds 71/89) with the validated loader; split hashes match the BERT control exactly; merged into [`results/person1/series_sst2_5seed.json`](../results/person1/series_sst2_5seed.json) (original 3-seed artifact preserved). Analysis: [`results/person1/p4_seed_analysis_5seed.json`](../results/person1/p4_seed_analysis_5seed.json).
- Five-seed paired deltas: A2 −1.28 ± 0.70 [−1.83, −0.73]; C2 −1.54 ± 1.35 [−2.58, −0.50]; K −0.41 ± 0.95 [−1.17, +0.36]. A2 and C2 intervals now exclude zero; K's includes zero (one K seed +0.9); one C2 seed still improves (+0.15). Ordering C2 > A2 > K preserved; magnitudes smaller than the three-seed estimates.
- Gate re-issued: all eleven criteria **PASS** ([`docs/P4_GATE.md`](P4_GATE.md)). P4 stays explicitly exploratory (five seeds, small effect, wide intervals). P5 design approved ([`docs/P5_PROTOCOL.md`](P5_PROTOCOL.md)); P5 execution awaits an owner decision.
- Next action: owner decision on P5 execution (budget × capacity × checkpoint grid, ≈2.5–3 GPU-hours).

## P5 complete — the deficit is persistent and amplified by capacity — 13 December 2026

- Kernels `p5-readout-a` (seeds 17/43/59) and `p5-readout-b` (71/89); 360 rows; split hashes match the P4 five-seed artifact. Artifact [`results/person1/p5_readout_5seed.json`](../results/person1/p5_readout_5seed.json); analysis [`results/person1/p5_readout_analysis.json`](../results/person1/p5_readout_analysis.json); write-up [`docs/P5_RESULTS.md`](P5_RESULTS.md).
- Linear endpoint deltas (5 seeds): A2 −0.3 / −1.4 / −1.3 pp at 500 / 2,000 / 6,000 probe examples; C2 −0.8 / −2.0 / −1.5; K +0.2 / −0.8 / −0.4. MLP: A2 −3.2 / −5.2 / −9.9; C2 −2.9 / −6.9 / −10.7; K −0.3 / −1.2 / −2.1.
- Interpretation: the deficit is not a small-data readout artifact (it grows then stabilises with probe data), and higher capacity does not rescue it — the MLP starts +6.5 points above the linear probe and loses 10 points, so training destroys the nonlinear structure the untrained encoder had. H-budget and H-capacity rejected; H-persistent supported. Probe-seed variance slice is degenerate (lbfgs deterministic); the validation carve-out was unnecessary and recorded as a deviation.
- Next action: diagnostic on existing checkpoints — is the MLP advantage lost through class-direction rotation or through variance shrinkage along them?

## P5.1 preflight — blocked on missing P5 checkpoints — 14 December 2026

- Preflight only; no experiment was run and no P5.1 result exists. Branch `research/representation-degradation` at `ff341b5`, clean.
- Finding: P5 stored no encoder weights and no feature arrays. Each run directory holds only `metadata.json` and `metrics.jsonl`; `metadata.outputs.checkpoint` names a `checkpoint.pt` the runner deleted after each snapshot, and both Kaggle kernels were deleted after download (`kernels.get` now denied). Nothing is recoverable from the repository or local caches.
- Recoverable provenance: batch A commit `39a2aa8` (seeds 17/43/59, 216 rows), batch B commit `f2e5cd0` (seeds 71/89, 144 rows); run metadata `git_commit 39a2aa8`, `dirty: false`, 8,679 updates / 4,995,100 tokens; split hashes match the P4 five-seed artifact. Gap: run metadata `data_manifest` is absent.
- Verified: P5 contains no validation partition, so the "unused carve-out" is a non-existent partition rather than an untouched one.
- Context re-analysis from existing P5 rows (paired by encoder seed): A2−K and C2−K endpoint deltas under the MLP are −7.9 and −8.6 pp at 6,000 examples (linear −0.9 and −1.1), so the MLP amplification is not only a K-wide shift. This is not P5.1 evidence: optimisation and initialisation sensitivity remain untested.
- Stop condition applied: features cannot be reproduced without retraining encoders, which the protocol forbids. Design fixed in [`P5_1_PROTOCOL.md`](P5_1_PROTOCOL.md); evidence in [`P5_1_PREFLIGHT.md`](P5_1_PREFLIGHT.md).
- Next action: owner decision on option 1 (retrain 15 encoder runs with exported checkpoints as a labelled replication, ≈1.5 GPU-h training plus ≈0.5–1 h diagnostics) or option 2 (keep P5 as final).
