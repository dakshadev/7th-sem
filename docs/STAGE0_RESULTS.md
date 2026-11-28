# Stage 0 — reference measurements

**Date:** 28 November 2026 · **Branch:** `audit/project-review` · **Device:** CPU only
(no CUDA on the recording machine) · torch 2.14.0, scikit-learn 1.9.1, Python 3.14
**Command:** `python scripts/run_probe.py --random-baseline --baseline-seeds 10
--train-limit 4000 --test-limit 1000 --batch-size 32 --seed 42 --device cpu`

Three references through one identical probe. No project student weights were needed, so these
ran before any training spend.

## Results

| Reference | Accuracy | Macro-F1 | Gate |
|---|---|---|---|
| **TF-IDF (1–2 gram) + logistic regression** | **0.848** | 0.847 | floor, G0 needs ≥ 0.85 |
| **Random-init band, 10 seeds, stratified** | 0.5929 ± 0.0184 | — | range [0.564, 0.624] |
| **Random-init band, 10 seeds, head-of-split** | 0.5991 ± 0.0168 | — | range [0.579, 0.632] |
| Frozen `bert-base-uncased` ceiling | **not measured** | — | blocked: weights not cached, no Kaggle credentials |

Files: `references_local.json` (stratified), `references_head_sampling.json` (head sampling).

## Gate G0

- **TF-IDF 0.848** falls *just* below the 0.85 bar. It is a floor and it is close, but by the
  pre-registered rule this is a **fail**, and it fails narrowly enough that the honest reading
  is "the lexical floor is 0.85, not 0.9 as assumed".
- **The BERT ceiling is missing**, and G0 requires it. So **G0 is not passed** — not because
  the probe is broken, but because one of its two required references does not exist yet.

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

## What is still needed

| Item | Blocker |
|---|---|
| BERT ceiling (0a) | `bert-base-uncased` weights not in the local cache; needs network or Kaggle |
| Masked-input probe of the same references | interrupted mid-run on this machine |
| K/L/M on real data, A2/B2/C2 | need a GPU runtime; not attempted |

## Limitations

- CPU-only, one machine, single probe seed for the classifier (the 10 seeds vary the encoder,
  not the probe fit).
- `random_baseline` scores each seed with the probe seed fixed at `seeds[0]`, so the band
  reflects encoder initialisation variance only.
- The TF-IDF number is with `min_df=2`, `max_features=200k`, `sublinear_tf`; it was not tuned,
  so 0.848 is a lower bound on what a lexical baseline can reach.
