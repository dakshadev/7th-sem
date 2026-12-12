# Stage 0 — reference measurements

**Date:** 28 November 2026 · **Branch:** `audit/project-review`
**Run 1 (local):** CPU only (no CUDA on the recording machine) · torch 2.14.0, scikit-learn
1.9.1, Python 3.14 · `python scripts/run_probe.py --random-baseline --baseline-seeds 10
--train-limit 4000 --test-limit 1000 --batch-size 32 --seed 42 --device cpu`
**Run 2 (Kaggle):** Tesla T4 · torch 2.11.0+cu130, Python 3.13 · `notebooks/kaggle_stage0.ipynb`
pushed as kernel `sudeepaaa007/stage-0-instrument-references` at commit `c31317c`, adding
`--pretrained-baseline bert-base-uncased`, once clean and once with `--input-corruption mask`.

Three references through one identical probe. No project student weights were needed, so these
ran before any training spend.

## Results

| Reference | Accuracy | Macro-F1 | Gate |
|---|---|---|---|
| **TF-IDF (1–2 gram) + logistic regression** | **0.848** | 0.847 | floor, G0 needs ≥ 0.85 |
| **Frozen `bert-base-uncased` ceiling (clean, T4)** | **0.856** | 0.855 | G0 needs ≥ 0.85 — passes by 0.006 |
| Frozen `bert-base-uncased` (masked input, T4) | 0.833 | 0.832 | −0.023 vs clean |
| **Random-init band, 10 seeds, stratified (local CPU)** | 0.5929 ± 0.0184 | — | range [0.564, 0.624] |
| Random-init band, 10 seeds, stratified (T4 rerun) | 0.5926 ± 0.0184 | — | range [0.563, 0.624] |
| Random-init band, 10 seeds, masked input (T4) | 0.5763 ± 0.0122 | — | range [0.559, 0.601] |
| **Random-init band, 10 seeds, head-of-split** | 0.5991 ± 0.0168 | — | range [0.579, 0.632] |

Files: `references_local.json` (stratified), `references_head_sampling.json` (head sampling),
`references_kaggle_clean.json` (T4, clean), `references_kaggle_masked.json` (T4, masked input),
`kernel_stage0_t4.log` (full kernel log).

The T4 rerun of the seeded random band reproduces the local band to ±0.0003 of the mean with an
identical sd — encoder initialisation is pinned by seed, and device changes only forward-pass
arithmetic. The TF-IDF number is byte-identical across the clean and masked files because the
lexical baseline always reads the original text; `--input-corruption` changes only the encoder
path, by design.

## Gate G0

Pre-registered rule: **0a ≥ 0.85 and 0b ≥ 0.85**.

- **0a — BERT ceiling: 0.856 → passes**, by 0.006. The probe detects known-good features:
  the positive control sits **14.3 sd above the random band** (0.856 vs 0.5926 ± 0.0184), so
  the instrument is not blind. The plan's *expected* ≥ 0.90 was not reached; mean-pooled
  BERT on 4,000 AG News labels simply does not get there. The layer grid shows why CLS was
  not the fix: `layer_12_cls` = 0.825, below every mean-pooled top layer
  (`layer_8_mean` = 0.857 is the best cell, final-layer mean 0.856).
- **0b — TF-IDF floor: 0.848 → misses by 0.002.** By the pre-registered AND, **G0 formally
  does not pass.** The miss is at the threshold, not in the instrument: 0a passed, the band
  reproduces across CPU and T4, and the TF-IDF configuration was not tuned (0.848 is a lower
  bound). Whether "the lexical floor is 0.85, not 0.9 as assumed" is accepted as satisfying
  0b's intent is a **project-owner decision**, not something to silently re-threshold here.
- **The finding G0 exposes either way:** headroom between the lexical floor (0.848) and the
  frozen-BERT ceiling (0.856) is **0.008**. On this readout, AG News at this budget is nearly
  saturated by bag-of-words; "beats TF-IDF" is a near-empty target for any student. Stage 1's
  G1 bar (above the random band's upper bound, 0.624) is unaffected and remains the meaningful
  first test.

## The finding that matters

The recorded reference of **0.632 is the maximum of ten random draws**, not a typical one. The
band is 0.579–0.632 with a mean of 0.599.

Against the band, the recorded students separate cleanly:

| Budget | Students | Position |
|---|---|---|
| 0.69M | A s17/s43, B s17, C s17 | **inside** the band (z −0.24 to −1.20) |
| 0.69M | B s43, C s43 | just below (z −1.32, −1.50) |
| 5M | all six | **far below** (z −2.69 to −4.48) |

So the project's two headline claims need restating:

1. **"No trained student beats random init"** — at 0.69M it is too strong. Four of six students
   are statistically indistinguishable from a random encoder. The correct statement is that
   none *exceeded* the band.
2. **"More budget hurts"** — this survives, and it is the stronger result. A 7× larger budget
   moves every condition from inside the band to 2.7–4.5 sd below it. That is a large,
   consistent, well-separated degradation and it is the most defensible finding the project has.

The comparison was previously made against the luckiest of ten draws, which made every student
look worse than it is at the low budget. Against a proper band the low-budget result is
"indistinguishable", and the high-budget result is the real effect.

## Masked-input references

The same references probed on deterministically masked input (`--input-corruption mask`; the
pooling mask is built from the original ids, so the pooled token set is unchanged):

- Frozen BERT: 0.856 → **0.833** (−0.023) — it drops *below* the 0.848 lexical floor.
- Random-init band: 0.5926 ± 0.0184 → **0.5763 ± 0.0122** (mean −0.016, tighter spread).
- TF-IDF is unaffected by construction (it always scores the clean text).

When Stage 2 probes students both ways, these are the reference deltas to compare against:
−0.023 for a strong encoder, −0.016 for a random one. A clean-vs-masked gap in trained
students far larger than these would be evidence for the README's train/eval mismatch
hypothesis; a gap of this size is what input corruption costs even BERT.

## What is still needed

| Item | Blocker |
|---|---|
| ~~BERT ceiling (0a)~~ | **Measured 28 Nov on Kaggle T4**: 0.856 clean / 0.833 masked |
| ~~Masked-input probe of the same references~~ | **Measured 28 Nov on Kaggle T4**: `references_kaggle_masked.json` |
| Formal G0 verdict (0b misses the bar by 0.002) | project-owner decision: accept the narrow miss or change the read-out |
| K/L/M on real data, A2/B2/C2 | need GPU training runs (Stage 1+); not attempted |

## Limitations

- References were measured on two devices (local CPU, Kaggle T4) that agree to ±0.0003 on the
  seeded band, but with different stacks (torch 2.14.0/py3.14 vs 2.11.0+cu130/py3.13); single
  probe seed for the classifier throughout (the 10 seeds vary the encoder, not the probe fit).
- `random_baseline` scores each seed with the probe seed fixed at `seeds[0]`, so the band
  reflects encoder initialisation variance only.
- The TF-IDF number is with `min_df=2`, `max_features=200k`, `sublinear_tf`; it was not tuned,
  so 0.848 is a lower bound on what a lexical baseline can reach.
