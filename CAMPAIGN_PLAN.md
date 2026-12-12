# Experimental campaign — from an audited harness to a defensible result

**Branch:** `audit/project-review`. **Compute:** Kaggle free T4, ~30 GPU-h/week.
**Goal:** evidence quality, not a positive headline. Core campaign ≈5.3 GPU-h; ~10 h with retries.

---

## 0. What changed since the last draft (verified in the tree)

A correctness pass landed (`5a1c383`, Sudeep) plus uncommitted docs. It changes the campaign:

1. **A/B/D–I configs are back at their recorded settings.** `configs/latent_a.json` again
   has constant 0.996 and artifact masks. My earlier P2 entry had changed those files, which
   silently redefined recipe A; that was a real defect and the revert is correct.
2. **The new training path is a separate condition:** `configs/latent_a2_v2.json` (label A2)
   and `configs/mlm_c2_v2.json` (label C2), both never run. Comparing A2 against C would
   confound path with objective; the correct pairs are A2↔C2.
3. **`latent_b2_v2.json` does not exist.** There is no B on the new path, and comparing B (old
   path) against A2/C2 (new path) would confound path with recipe. **Decided: create it**, so
   the C2/A2/B2 three-way comparison survives on the fixed path.
4. **`torch` is range-pinned again** (`>=2.0.0`) in `pyproject.toml` and `requirements.txt`,
   with `.python-version` = 3.13 and `requires-python = ">=3.12"`. This is the right call: a
   wheel pin resolves to the CPU build and replaces the runtime's CUDA torch. Do not re-pin.
5. **`_resume_semantics` is now a structural whitelist**, so checkpoints written before the
   `[UNK]` / `max_span_length` / `ema_decay_end` additions can resume. No checkpoints exist,
   but this removes a resume trap for the campaign.
6. **The suite is 98 passed, 2 skipped** (97 `def test_` + parametrisation). The runbook's
   earlier "98" is now correct; `AGENTS.md` and both `PROGRESS.md` banners were updated.
7. **Two stale claims remain after the revert** and must be fixed before any run:
   - `README.md:37-38` says "the checked-in configs ramp the decay 0.996 → 0.9999". False now:
     only A2/C2 ramp; A/B/D–I are constant.
   - `docs/PROGRESS.md:166` says "`mask.resample_in_loop` is true in every config". False now.
   These are exactly the class of error the audit exists to catch; leaving them would repeat it.

**Working tree is dirty** (`AGENTS.md`, `README.md`, `docs/PERSON1_GPU_PILOT.md`,
`docs/PERSON2_REVIEW.md`, `docs/PROGRESS.md`, `.commandcode/taste/taste.md`). Commit or stash
before Stage 0 so each stage's diff is attributable. Do not touch the taste file.

---

## 1. The three facts that constrain everything

| Fact | Evidence | Consequence |
|---|---|---|
| **No student weights survive** | `*.pt` gitignored; `artifacts/` absent; every recorded path is `/kaggle/working/...` | Every arm must be retrained. Nothing can depend on recovering the 24 exports. |
| **The runner makes one pass, ceiling 6.48M tokens** | `StatefulBatchSequence` exhausts; `run_batches` breaks on `StopIteration` (`src/train.py:585`); artifact holds 6,480,948 non-padding tokens | A 20M/50M run is impossible today. It would stop at `exhausted`. The "50M ≈ 5 GPU-h" recommendation has no runner behind it. |
| **Each row is one WikiText line padded to 128** | `process_single_text` truncates/pads; 6,480,948 / 90,000 = 72.0 real tokens per row | 44% of every forward pass is padding, and no run has ever seen 128 tokens of real context. Document-aware chunking is a ~2× throughput lever. |

And the scientific gap: **no positive control has ever been run.** Nothing in the record beats a
random-init encoder, so we cannot distinguish "the objectives don't help" from "this probe cannot
detect transfer". Every existing negative is uninterpretable as evidence about objectives until
Stage 0/1 pass.

---

## 2. Decisions

**D1 — Keep the batch-artifact path.** Streaming adds a network dependency at train time and
makes resume non-deterministic. The artifact is hash-pinned and already resumable. Scale by
building a bigger artifact, not by cycling a small one.

**D2 — Document-aware chunking, not arbitrary packing.** Concatenate consecutive lines of the
same WikiText article up to `max_length`; never cross an article boundary. Gets most of the
throughput win, keeps attention inside a document, no contract change. Arbitrary packing is
rejected.

**D3 — Instrument before objective.** Stage 0 proves the probe can see a known-good encoder;
Stage 1 proves this encoder can transfer anything at all. Neither costs appreciable GPU time.

**D4 — The new path is its own condition, not a rewrite of the record.** A2/B2/C2 are compared
to each other; A is the recorded-path reference for a one-factor "pipeline" check. Never A2 vs C,
never B2 vs B across paths in a way that claims an objective effect.

**D5 — Every stage writes incrementally and is skippable.** Per-run JSON, atomic, skip-if-
complete, resume from checkpoint, wall-clock guard. A crash costs one run.

**D6 — Pre-register outcomes before any GPU time** in `docs/CAMPAIGN_PREREGISTRATION.md`.

**D7 — Pretrained weights stay out of the project encoder.** The BERT positive control is an
evaluation-instrument check, labelled as such, exactly like the existing ambiguity analysis.
`AGENTS.md` gets one line making that exception explicit.

---

## 3. Stages and gates

### Stage 0 — Can the instrument see anything? (≈0.3 GPU-h, no training)

| Run | What | Expected |
|---|---|---|
| 0a | Frozen `bert-base-uncased` features through the identical pooling + stratified probe | ≥ 0.90 |
| 0b | TF-IDF (1–2 gram) + logistic on the same splits | ≥ 0.85 |
| 0c | Random-init band, 10 seeds (implemented, never executed) | ≈ 0.63 ± sd |

**G0:** 0a ≥ 0.85 and 0b ≥ 0.85.
- **Pass** → the probe detects good features; record 0a as the ceiling line in every plot.
- **Fail** → stop all training spend. Fix the readout first (layer grid is implemented; try
  CLS, then a wider probe). No stage after this can be interpreted until it passes.

### Stage 1 — Can this encoder transfer at all? (≈0.3 GPU-h)

| Run | What | Why |
|---|---|---|
| 1a | MLM on **AG News train text** (unlabelled), 5M tokens, probe AG News test | In-domain adaptation. If it cannot beat the random band after seeing the probe's domain, the readout is the bottleneck. |
| 1b | MLM on WikiText-103 train text, 5M tokens | Out-of-domain comparison; isolates domain gain from objective gain. |

No new training code: `build_batches` already accepts `--dataset fancyzhx/ag_news --split train`
and reads the `text` field.

**G1:** 1a above the random band's **upper** bound (10-seed max), not merely above the mean.
- **Pass** → the harness can detect learned signal; Stages 2–4 are informative.
- **Fail** → report the instrument finding; do not scale. Re-scope the deliverable to the
  measurement result, which is still a real contribution.

### Stage 2 — New-path reference (≈0.9 GPU-h)

A2, B2, C2 × **3 seeds** (17, 43, 71) × 5M; plus A × 2 seeds for the path-effect comparison.
The 5M run costs ~5–6 min, so three seeds are affordable and give a usable spread.

Probe each student twice: **clean input** and **deterministically masked input**, plus the
layer × pooling grid. Masked-input probing is the direct test of the README's leading
"train/eval mismatch" hypothesis and costs no retraining.

**G2:**
- Determinism: one config run twice with the same seed reproduces within 0.002.
- A2 vs B2 vs C2: state the ordering and whether it is outside the seed spread.
- A vs A2: attribute any move > 0.01 to the path change (resampled masks + EMA ramp).
- Clean vs masked probe: say whether the mismatch hypothesis survives.

### Stage 3 — Controls that decide the interpretation (≈1 GPU-h)

K (constant), L (noise), M (matched 2.07M MLM head), J (no teacher) × 3 seeds × 5M.

**G3 — decisive:**
- **K/L ≈ A2** → the effect is optimisation-induced, not about the target. Report that the
  target content is irrelevant at this scale; do not spend Stage 4.
- **K/L ≪ A2** → the targets carry signal; scale A2 vs B2.
- **M ≫ C2** → the MLM control's deficit was head capacity. Correct the headline.

### Stage 4 — Scale, only if G2 and G3 justify it (≈2.3 GPU-h)

20M tokens for 2–3 surviving conditions × 2 seeds, on a purpose-built ~25M-token artifact
(≈280k records, ≈600 MB file, ≤2 GB peak RAM, preflighted).
Document-aware chunking is tested here as its own arm against A2 at the same token budget, so
the contract change never contaminates the Stage 2/3 comparison.
50M is out of scope for the first week.

### Stage 5 — Reporting

Regenerate `docs/EVIDENCE_TABLES.md`, the budget figure, extend `docs/DATA_INTEGRITY.md` with
whatever new misreading this campaign creates, and update `docs/PROGRESS.md`, README and the
deck/synopsis payloads. Every not-run cell stays marked.

**Budget:** 0.3 + 0.3 + 0.9 + 1 + 2.3 + 0.5 ≈ **5.3 GPU-h**, ~10 h with retries and re-probing,
against 30/week. The unused quota is deliberate; it is what makes the plan survive one bad week.

---

## 4. Code changes, in stage order

### P0 — before Stage 0 (all small, all tested)
0. Commit or stash the dirty tree.
1. Fix the two stale claims in `README.md` and `docs/PROGRESS.md` (item 7 above).
2. Create `configs/latent_b2_v2.json`: identical to `latent_b.json` plus
   `ema_decay_end: 0.9999`, `max_span_length: 5`, `resample_in_loop: true`, label B2 — the
   same delta that turned A into A2. Add B2 to `run_pilot.CONFIG_BY_VARIANT`/`VARIANT_LABEL`
   and `build_evidence_tables.CONFIG_FOR_LABEL`, with a config test asserting the delta is
   exactly those three fields.
3. `scripts/run_sweep.py` — the robustness item, highest priority:
   - write the report after **every** run (currently only at `scripts/run_sweep.py:356`);
   - `--resume`: skip a (variant, seed, budget) whose run dir has a completed `metadata.json`
     with a matching artifact hash;
   - `--max-seconds`: stop cleanly between runs, never mid-run;
   - preflight before any training: artifact exists and hash matches, disk free, RAM headroom,
     dataset reachable, tokenizer cached, CUDA present.
4. `scripts/run_probe.py` — add `--pretrained-baseline MODEL` (labelled evaluation diagnostic)
   and `--input-corruption {clean,mask}` so the mismatch hypothesis can be tested on the same
   students. Both off by default; both recorded in the JSON.
5. `AGENTS.md` — one line: pretrained encoders are permitted only as labelled evaluation
   instruments, never as a project condition.

### P1 — before Stage 4
6. `scripts/build_batches.py` — `--chunk documents` with `packing` and `mean_tokens_per_row`
   in the manifest. Default stays `single_line`.
7. `scripts/build_batches.py` — sharded build for the ~25M-token artifact, plus a
   `--max-artifact-bytes` guard that refuses instead of OOMing.

---

## 5. Failure modes

| Failure | Mitigation |
|---|---|
| Kaggle session dies mid-sweep | Incremental per-run JSON + `--resume` skip-if-complete |
| 12 h session limit truncates a stage | `--max-seconds`; every stage sized ≤2.5 h |
| Artifact build OOMs | Preflight RAM/disk; sharded build; fallback to multi-pass with unique vs seen tokens recorded |
| Dataset/tokenizer unavailable | Preflight check before training; tokenizer shipped in the runtime image |
| G0 fails | Stop; fix the readout; no training spend |
| G1 fails | Report the instrument finding; do not scale |
| Results disagree with the record | G2 requires attributing any >0.01 move to a named change |
| Someone runs `main` without the fixes | Notebook pins `audit/project-review`; merge only after Stage 2 |
| Config/report drift (the P2 mistake) | Stage 0 item 1; and never edit a recorded config to carry a new condition — add a new file |

---

## 6. Commit discipline

One commit per stage: code + stage JSON + `PROGRESS.md` entry with exact command, environment,
outcome and hashes. Push after every stage. Never write a result into `results/` that lacks a
commit and artifact hash.

---

## 7. Explicitly not doing

| Not doing | Reason |
|---|---|
| 50M tokens this week | No runner support; a full week of quota; only meaningful after an ordering exists |
| Arbitrary packing | Cross-document attention and a silent contract change |
| Streaming loader | Non-deterministic resume and a train-time network dependency |
| Re-pinning torch | It resolves to the CPU build and replaces CUDA (PERSON2_REVIEW defect 2) |
| Comparing A2 to C, or B to A2/C2 | Confounds path with objective; that is the defect the revert just fixed |
| Tuning probe hyperparameters for a win | Makes the null unfalsifiable; `C=1.0` stays fixed and recorded |
| Claiming "random init beats pretraining" | One probe, one task, one encoder scale |

---

## 8. Definition of done

A report containing, for the same encoder/data/budget: a measured ceiling (BERT) and lexical
floor (TF-IDF) beside every student; a random-init band rather than one draw; a positive control
proving the harness can detect learned signal, or an explicit finding that it cannot; K/L/M
controls that say whether the target matters; every confound named and controlled or quantified;
and every not-run cell marked not-run.

A negative result that satisfies that list is the deliverable.
