# What we did, and why

**Branch:** `audit/project-review` · **Period:** 25–26 November 2026 · **Base:** `main` @ `137d114`
**Scope:** independent audit of the project, then a staged correction programme (P0–P3) and the
opening round of campaign work (P0).

This document explains what was changed, what each change was for, and what is still open. It
contains no measured result that a run did not produce. Every number either cites the file it
came from or is marked as arithmetic over cited fields.

---

## 1. The situation we started from

The repository was in unusually good documentary shape. `docs/PROGRESS.md` recorded exact
commands, environments and token counts; `results/person1/` held ten JSON files of measured
runs; 24 runs existed across two sweeps. Nothing was fabricated.

But the project had a scientific problem it had not named:

> **No configuration in the record beats a randomly initialised encoder.** Not one, at any
> budget, for any objective, for either seed. The best trained student reached 0.607 against a
> random reference of 0.632.

That result is interesting, but as written it could not be interpreted. Three things blocked
interpretation:

1. **No positive control.** If the measuring instrument cannot detect good features, "the
   objectives don't help" and "the probe is blind" produce the same number. Nothing distinguished
   them.
2. **The reference was one draw.** The random baseline was a single unpinned initialisation
   (`student_sha256: null`), so a comparison against it was a comparison against one arbitrary
   point.
3. **The score had no floor.** AG News is largely separable by topic words. Without a lexical
   baseline there was no way to say whether 0.63 was bad or simply the ceiling for mean-pooled
   features on a topic task.

---

## 2. The audit

`PROJECT_AUDIT.md` (757 lines) was produced first: a claim-by-claim review of the implemented
tree against its own evidence files. Method: re-derive every figure from `results/person1/*.json`
by script, measure parameter counts from the real modules, and execute the test suite. Nothing
was accepted because a document said so.

### What held up

- The pipeline is real and tested: checkpoint/resume parity, RNG restoration, manifests with
  SHA-256, provenance per run.
- The ablations D–G exist as genuine one-change configs.
- "Nothing collapsed" is true for the student representations (effective rank 10–81, all
  `healthy`).

### What did not

| Finding | Evidence |
|---|---|
| A claim contradicted the file it audited: "all 12 runs stop on `budget`" | `sweep_annealed.json` records `interrupted` for all six 0.69M runs at 692,919 tokens, 7,081 short; 700,482 belongs to a *different* pass |
| The headline result had no producer in the repo | `max_updates = budget/575` lived only in prose; configs fell back to `10_000`; the Kaggle kernel was never committed |
| No shuffling anywhere on the pilot path | batches were 8 consecutive WikiText lines from one article, for the entire run |
| Masks were baked into the artifact | two seeds shared one mask realisation, so "two seeds" bounded initialisation only |
| `mask.span_length` was dead config | validated, set in every file, forwarded nowhere |
| No teacher-target geometry | "nothing collapsed" described the student, never the target |
| Objective 1 did not test the premise | it showed token ambiguity, not that a latency target is better posed |

The audit's arithmetic, parameter counts and cited line numbers were all independently verified
before the document was committed.

---

## 3. P0 — correcting the record

**Intent:** fix every factual error first. A programme that builds on wrong claims inherits them.

| Change | Why |
|---|---|
| `DATA_INTEGRITY.md` + `PROGRESS.md` now state the 0.69M tier stopped `interrupted` at 692,919 tokens, 7,081 short | The old text asserted the opposite of the file it audited. Corrected in place with a dated note rather than silently rewritten |
| The stale `"student"` compatibility note was replaced | `src/evaluate.py:277` checks `"student"` **first**; the note claiming otherwise was copied into every geometry report |
| Captured geometry log annotated, not rewritten | The log is evidence of what was run; annotating preserves it while removing the false claim |
| `requirements.txt` gained a GPU warning | `PROGRESS.md` claimed the warning existed; it did not. Installing that file on Kaggle replaces CUDA torch with a CPU wheel — a failure that had actually occurred |
| `MaskConfig.max_span_length` added and both span values forwarded | `span_length: 7` previously did nothing, silently |
| `scripts/run_sweep.py` added | The sweep was reproducible only from a deleted Kaggle session. `derive_max_updates(700000, 575) == 1217` is now a unit test |
| `notebooks/kaggle_sweep.ipynb` added | Runnable GPU entry point, pinned to the branch that contains the script |

**Verified:** 69 passed, 2 skipped; ruff clean.

---

## 4. P1 — rebuilding the measuring instrument

**Intent:** you cannot compare models with a ruler you have not calibrated.

`scripts/run_probe.py` was rewritten (schema v2):

- **Stratified, shuffled splits** with a recorded seed and pool size. The old head-of-split
  sampling produced a 1.53× class imbalance and correlated the sample with dataset order.
  `--split-strategy head` retains the old behaviour for comparison.
- **TF-IDF (1–2 gram) + logistic regression** on the identical splits — the lexical floor the
  probe must clear before any objective comparison means anything.
- **A random-init band**, mean ± sd over 10 seeds with the seed list recorded, replacing a
  single unpinned draw.
- **A per-layer (1–4) × {mean, CLS} probe grid**, so a result that moves features out of the
  final layer is distinguishable from one that destroys them.
- **`scripts/build_evidence_tables.py`** emits parameter and measured-cost tables. Parameters
  are measured from the modules; seconds and accuracy are read from the recorded JSON; cells
  with no measurement print "never run" rather than being left blank.

This produced the numbers that matter most for interpretation:

| Condition | Trainable parameters | Of which extra head | Teacher forward |
|---|---|---|---|
| C — MLM | 18,916,410 | 7,910,458 (`MLMHead`) | no |
| A — latent | 12,684,032 | 1,678,080 (`AttentionPredictor`) | yes |
| B — latent | 11,071,744 | 65,792 (`LinearPredictor`) | yes |

C carried **6.23M more trainable parameters** than A, and A paid a second encoder forward per
step that C did not. Neither asymmetry had ever been tabulated. That is why condition **M**
exists later.

**Verified:** 77 passed, 2 skipped; ruff clean. **No accuracy number changed** — the probe was
not re-run in that interval, and the tables contain only previously recorded runs.

---

## 5. P2 — fixing the training path

**Intent:** remove the mechanical confounds before spending GPU time.

1. **Shuffling.** `build_batches` now shuffles records before chunking, with a separate seeded
   order generator recorded in the manifest. `--no-shuffle` restores corpus order.
2. **In-loop mask resampling.** `src/masking.py:MaskResampler` rebuilds `masked_input_ids` and
   `prediction_mask` from `input_ids` per batch. `run_batches(remask=...)` stays adapter-neutral.
3. **80/10/10 corruption** implemented and recorded in the manifest. `[MASK]`-only corruption had
   been the single untried variant; BERT's mix exists precisely to blunt the train/eval
   mismatch the README names as its leading hypothesis.
4. **Scheduled EMA.** `ema_decay_end` ramps the decay across the run; metadata records both the
   start and end horizons. A constant 0.996 is a ~249-update window — 21% of a 1,217-update run
   but 3% of an 8,668-update one, so the teacher changed character across the budget comparison.
5. **`[UNK]` added to `special_token_ids`.** Predicting it is meaningless, and the resampler
   derives eligibility from that tuple.

**Verified:** 85 passed, 2 skipped; ruff clean.

---

## 6. P3 — the controls that decide the interpretation

**Intent:** make the negative result interpretable, in either direction.

| Condition | What it is | What it decides |
|---|---|---|
| **K** | recipe A with **constant (zero) targets**, no teacher | If K's probe falls as far as A's, the effect is optimisation-induced and says nothing about latent targets |
| **L** | recipe A with **Gaussian noise** scaled to the student's own representation std | Tests whether *any* non-collapsed target would do |
| **M** | MLM with a factorised head (256 → 64 → 30522), 2,066,682 params vs 7,910,458 | If M ≈ A, C's deficit was head capacity, not the objective |
| **J** | A with no teacher (detached student forward) | Whether the EMA earns its place at all |

Plus `scripts/target_geometry.py`: runs the EMA teacher over an artifact and computes the same
effective-rank and variance statistics **on the targets themselves**. Student geometry cannot
distinguish a rich target from a degenerate one.

`AGENTS.md` rule 2 was extended: a frozen pretrained encoder is permitted as a *labelled
evaluation instrument* (the probe's positive control), never as a project condition.

**Verified:** 93 passed, 2 skipped; controls K and M each trained 3 updates offline end-to-end.

---

## 7. The teammate correction pass

`5a1c383` fixed a defect I introduced. In P2 I set `resample_in_loop: true` and
`ema_decay_end: 0.9999` **inside** `configs/latent_a.json` and eight others — which silently
redefined recipe A. The files no longer identified the runs in `results/`.

The fix was correct and is now the project's convention:

- A/B/D–I restored to their recorded settings.
- New-path behaviour moved to **explicitly named new conditions**: `latent_a2_v2.json` (A2),
  `mlm_c2_v2.json` (C2).

The same pass fixed four other things worth recording:

- `_resume_semantics` became a structural whitelist, so checkpoints written before a config key
  was added can still resume.
- `run_sweep` no longer aborts when a small budget derives fewer updates than the warm-up.
- `src/evaluate.py` imports sklearn lazily, so geometry works on a numpy-only interpreter.
- `torch` is range-pinned again — a wheel pin resolves to the CPU build and replaces CUDA.

**Verified:** 98 passed, 2 skipped at that point.

---

## 8. Campaign P0 — preparing to run

Before any GPU spend, three facts had to be established — all verified in the tree, not assumed:

| Fact | Evidence | Consequence |
|---|---|---|
| **No student weights survive** | `*.pt` gitignored, `artifacts/` absent, every recorded path is `/kaggle/working/...` | Every arm must be retrained; nothing may depend on the old exports |
| **The runner makes one pass, ceiling 6.48M tokens** | `run_batches` breaks on `StopIteration`; artifact holds 6,480,948 non-padding tokens | A 20M/50M run is impossible today; it would stop at `exhausted` |
| **Each row is one WikiText line padded to 128** | 6,480,948 / 90,000 = 72.0 real tokens per row | 44% of every forward pass is padding; document-aware chunking is a ~2× throughput lever |

Then:

- **B2 created** so the fixed path has the same C/A/B coverage as the record. A test asserts
  A2/B2/C2 differ from A/B/C only by `mask.resample_in_loop` and, for A2/B2,
  `teacher.ema_decay_end`. That test caught that `max_span_length: 5` is explicit but equals the
  default, so it changes nothing.
- **`run_sweep` hardened**: report written before the first run and after every run; `--resume`
  that skips only when config, derived schedule **and** artifact hash all match; `--max-seconds`
  that stops between runs; and a preflight for writability, disk, RAM and device. Previously a
  session dying at hour five lost the entire sweep.
- **Probe controls**: `--input-corruption {clean,mask}` — the pooling mask is still built from
  the original ids, so the pooled token set is identical and only the encoder's input changes —
  and `--pretrained-baseline` for the labelled positive control.
- **A real bug fixed**: `python scripts/run_probe.py` could not start at all. The file lacked
  the `sys.path` bootstrap every other entry point has, so `import src.train` failed; the Kaggle
  kernel had hidden it with `PYTHONPATH`. A subprocess regression test now runs the CLI.

**Verified:** 104 passed, 2 skipped; ruff clean; both CLIs load.

---

## 9. What exists now

| Measure | Value | Note |
|---|---|---|
| Commits on the branch | 8 | `a94330e` … `661b1c2` |
| Configurations | 16 | A, B, C, D–G, H, I, J, K, L, M, plus A2, B2, C2 |
| Provenance scripts | 16 | including the new sweep, target-geometry and evidence-table generators |
| Test functions | 103 | 104 collected with parametrisation, 2 skipped (CUDA-only, person1-only) |
| Recorded result files | 10 | unchanged; no new result was added |
| Diff vs `main` | 45 files | +4,373 / −163 lines |

**Untracked by request:** `CAMPAIGN_PLAN.md`, `.commandcode/taste/taste.md`.

---

## 10. What is verified and what is not

**Verified by execution:** the test suite (104 passed), ruff, every CLI's `--help`, the offline
end-to-end training of K and M, config parsing for all 16 conditions.

**Verified by re-derivation:** every parameter count, every figure in `docs/EVIDENCE_TABLES.md`,
and the audit's arithmetic against `results/person1/*.json`.

**Not run — and therefore not claimed anywhere:** the redesigned probe on AG News, the
pretrained positive control, K/L/M on real data, A2/B2/C2, any 20M or 50M tier. There is no new
accuracy number in this period, and no document implies one.

> **Dated note (28 Nov 2026):** partly superseded — the redesigned probe has since run on AG
> News for the *references* (TF-IDF floor, 10-seed random band, frozen-BERT positive control,
> clean and masked input; see the addendum below and `docs/STAGE0_RESULTS.md`). No trained
> student has been probed with it — no weights survive. K/L/M, A2/B2/C2 and the 20M/50M tiers
> remain not run.

---

## 11. Why this ordering

1. **Correct the record first.** A programme built on a false claim inherits it.
2. **Calibrate the instrument second.** Otherwise every later comparison is a number without a
   scale.
3. **Fix the pipeline third.** Shuffling and mask resampling change what a seed means.
4. **Add controls fourth.** Only then is a negative result evidence about the objective rather
   than about the setup.
5. **Scale last.** It is the most expensive step and the least informative until 1–4 are done.

The whole campaign is budgeted at ~5.3 GPU-hours against 30/week. The unused quota is deliberate:
a plan with no retry headroom breaks on its first bad session.

---

## 12. The honest bottom line

The project's headline remains negative and uninterpreted. What changed is that it is now
*interpretable*: there is a ruler with a floor and a ceiling, a reference with a spread, a
pipeline where a seed means something, and controls that can distinguish an objective effect
from a training-dynamics effect.

If Stage 0 shows the probe can see a known-good encoder and Stage 1 shows this encoder can
transfer anything at all, then the next negative result will be evidence about the objective. If
either gate fails, we will have found that the measurement was the problem — which is a real
finding, and better than continuing to publish a number nobody can interpret.

---

## Addendum — 28 November 2026: Stage 0 runs, the first new numbers

The period above ended with Stage 0 blocked: the BERT ceiling needed weights the machine did not
have and Kaggle credentials that did not exist. Both were resolved on 28 Nov — Kaggle CLI 2.2.5
installed, OAuth login completed (`kaggle auth login`, credentials cached in
`~/.kaggle/credentials.json`) — and Stage 0 was run to completion. These are the first new
measured numbers of the campaign. All are references; **no trained model was run.**

**Run 1 — local CPU** (commit `c31317c`, torch 2.14.0 / py3.14): TF-IDF (1–2 gram) + logistic
floor **0.848** / 0.847 F1; random-init band, 10 seeds, **0.5929 ± 0.0184** stratified and
**0.5991 ± 0.0168** head-of-split. Finding: the recorded reference **0.632 is the maximum of ten
draws**, not a typical one. Against the band, four of six 0.69M students are *inside* it — "no
student beats random" is too strong at 0.69M — while all six 5M students sit 2.7–4.5 sd below,
so "more budget hurts" survives as the project's strongest result.

**Run 2 — Kaggle T4** (kernel `sudeepaaa007/stage-0-instrument-references`, pushed from
`notebooks/kaggle_stage0.ipynb` via `kaggle kernels push`; cloned exactly `c31317c`, torch
2.11.0+cu130 / py3.13, ~9 min wall, outputs retrieved with `kaggle kernels output`):

| Reference | Clean input | Masked input |
|---|---|---|
| Frozen `bert-base-uncased` — positive control, evaluation instrument only | **0.856** / 0.855 | **0.833** / 0.832 |
| TF-IDF + logistic — lexical floor | **0.848** / 0.847 | 0.848 (unchanged by construction) |
| Random-init band, 10 seeds | **0.5926 ± 0.0184**, [0.563, 0.624] | **0.5763 ± 0.0122**, [0.559, 0.601] |

Layer grid (clean): best cell `layer_8_mean` 0.857, final-layer mean 0.856, `layer_12_cls`
0.825 — CLS pooling is not the fix the plan hypothesised. The T4 band reproduces the local CPU
band within 0.0003 on identical seeds; the TF-IDF number is identical on both machines.

**Gate G0** (pre-registered: 0a ≥ 0.85 **and** 0b ≥ 0.85): 0a = 0.856 **passes**; 0b = 0.848
**misses by 0.002** — two test examples — so G0 **formally does not pass** and the threshold was
not silently re-set; accepting the narrow miss or changing the read-out is logged as an owner
decision (`docs/PROGRESS.md`). What the gate exists to rule out is ruled out: the instrument is
not blind — the positive control sits **14.3 sd** above the random band. What it exposes instead:
ceiling−floor headroom is **0.008** (≈ 8 examples, ≈ 0.5 SE of the difference) — frozen
mean-pooled BERT and bag-of-words are statistically indistinguishable on this read-out, i.e.
AG News at this budget is nearly lexically saturated. The interpretable bar for any student is
the random band (G1: beat its upper bound, 0.624), not "beats TF-IDF".

**Artifacts:** `results/stage0/references_kaggle_clean.json`, `references_kaggle_masked.json`,
`kernel_stage0_t4.log` (full kernel log, contains the cloned commit hash); documented in
`docs/STAGE0_RESULTS.md` and a dated `docs/PROGRESS.md` entry; README §3 carries a dated note
restating the 0.632 reference against the measured band.

**Still not run:** the probe on any trained student (no weights survive), K/L/M on real data,
A2/B2/C2, Stage 1 training, any 20M/50M tier. The next action is the owner's G0 decision, then
Stage 1 via the now-proven `kaggle kernels push` path.

---

## Appendix — commit log

| Commit | Interval | Substance |
|---|---|---|
| `a94330e` | Audit | `PROJECT_AUDIT.md`; 9 findings, each with file:line evidence |
| `69fd978` | P0 | Corrected the false stopping claim; replaced the stale compatibility note; GPU warning; span config wired; `run_sweep.py` + Kaggle notebook |
| `ab26e2d` | P1 | Probe v2: stratified splits, TF-IDF floor, 10-seed band, layer grid; evidence tables |
| `e59d262` | P2 | Shuffling, in-loop mask resampling, 80/10/10, scheduled EMA, `[UNK]` |
| `49c113d` | P3 | Controls K/L, matched head M, `target_geometry.py` |
| `5a1c383` | Correction | Teammate pass: restored recorded configs, added A2/C2, fixed resume/import/torch pinning |
| `7aa94e5` | Docs | Test-count sync and the `PROGRESS.md` location record |
| `661b1c2` | Campaign P0 | B2, hardened sweep (incremental/resume/guard/preflight), probe controls, `sys.path` fix |
