# P0 — evidence and evaluation audit

**Status:** closed 12 December 2026 on `research/representation-degradation` (base
`results/why-campaign@ecea486`). Read-only audit plus one reproduction run; no training.

Purpose: establish one trustworthy evaluation protocol before any new experiment, and explain the
two conflicting random-initialisation baselines cited in the direction document.

## 1. Protocol comparison: 0.6157 vs 0.5929 / 0.5991

Both numbers come from `scripts/run_probe.py` (unchanged since `c31317c`, an ancestor of both
artifacts) and the same probe in `src/evaluate.py:337`.

| Property | `probe_clean.json` (0.61565) | `references_local.json` (0.5929) | Verdict |
|---|---|---|---|
| Dataset | `fancyzhx/ag_news` | `fancyzhx/ag_news` | same name; revision **unknown** in both (see §5) |
| Split strategy | stratified | stratified | same |
| Sampling seed | 42 | 42 | same |
| Probe-train rows | 6,000 | 4,000 | **different** |
| Probe-test rows | 2,000 | 1,000 | **different** |
| Tokenizer | `bert-base-uncased` | `bert-base-uncased` | same name; revision unknown |
| Max length / batch | 128 / 32 | 128 / 32 | same |
| Pooling | masked mean, pad+special excluded | same | same |
| Probe | StandardScaler + LR(C=1.0, max_iter=1000) | same | same |
| Probe seed | 42 for every encoder in the band | same | same |
| Encoder seeds | 42–51 (10 draws) | 42–51 (10 draws) | same |
| Device | Tesla T4, torch 2.11.0+cu130 | CPU (2.14.0) and T4 (2.11.0+cu130) | device is not an explanation: T4 reproduced CPU to ±0.0003 |

`references_head_sampling.json` (0.5991) differs in exactly one further setting:
`--split-strategy head`, which the code documents as an unbalanced, dataset-order-correlated
sampling kept only for reproducing the old runs.

The two sample sizes are nested: `stratified_indices` draws the first `limit/4` rows per class
from one seeded shuffle, so the 4,000/1,000 sample is a subset of the 6,000/2,000 sample.

## 2. Reproduction (the decisive check)

```bash
python3 scripts/run_probe.py --random-baseline --baseline-seeds 10 \
  --train-limit 6000 --test-limit 2000 --batch-size 32 --seed 42 --device cpu \
  --no-lexical-baseline --out <scratch>/band_6000_cpu.json
```

| Band | Archived | Rerun today |
|---|---|---|
| mean | 0.61565 | **0.615650** |
| population sd | 0.005630 | 0.005679 |
| min / max | 0.603 / 0.625 | 0.6025 / 0.625 |

Conclusion: the 2.3-point gap is fully attributable to the probe-train/test size. Code, seed,
device, preprocessing and metric are identical; nothing is broken in either artifact. The numbers
answer different questions — a 4,000/1,000 probe and a 6,000/2,000 probe — and must not be pooled
or quoted as one baseline.

## 3. References are protocol-conditional

| Reference | 4,000 / 1,000 | 6,000 / 2,000 | Artifact |
|---|---|---|---|
| TF-IDF (1–2 gram) + LR | 0.848 | **0.875** | `references_local.json`, `probe_clean.json` |
| Frozen `bert-base-uncased`, mean pooling | 0.856 clean / 0.833 masked | **0.849** | `references_kaggle_{clean,masked}.json`, `probe_clean.json` |
| Random-init band, 10 seeds | 0.5929 ± 0.0184 | **0.61565 ± 0.00563** | same |

Under the 6,000/2,000 protocol — the one every student probe and the layer grid use — frozen BERT
sits **below** the lexical floor and **below** the 0.85 gate. The earlier "G0 headroom is 0.008,
BERT passes" statement is a property of the 4,000/1,000 sample, not of the task. The instrument
claim that survives either way: the positive control is ~15–16 band-sd above the random band, so
the probe detects known-good features.

## 4. Result ledger

| Group | Artifact | Design | Protocol | Headline | Status |
|---|---|---|---|---|---|
| Pilot | `kaggle_t4_pilot.json` | 50 updates, WikiText-2 | — | pipeline runs; no design claim | measured (`fbc93db`) |
| Ablations D–G | `kaggle_long_runs.json` | 6 conditions, 700k, seed 17 | loss only | component effects, single seed | measured (`ee8676b`) |
| Geometry | `geometry_long.json` | 6 students, held-out WikiText | rank/variance | no collapse; MLM lower rank | measured |
| Budget sweep | `sweep_annealed.json` | A/B/C, 0.69M & 5M, 2 seeds | probe 4,000/1,000, single 0.632 draw | every student below 0.632 | measured, superseded reference |
| Superseded pass | `sweep_pass1_no_annealing.json` | same grid, unannealed | — | must not be cited | marked superseded |
| Anti-collapse | `sweep_anticollapse.json` | H/I/J, 0.69M & 5M | probe 4,000/1,000 | no variant above 0.632 | measured |
| Campaign sweep | `sweep_why_campaign.json` | 6 conditions × 2 seeds × 2 budgets | 700,030 / 4,995,100 tokens | 24 runs, losses and tokens recorded | measured (`c31317c`) |
| Clean probe | `probe_clean.json` | 24 students, 6,000/2,000 | band + TF-IDF + BERT | 0.6157 band; 0.875 TF-IDF; 0.849 BERT | measured |
| Masked probe | `probe_masked.json` | same students, masked input | same split | student clean−masked +0.2…+4.3 pts | measured |
| Old probes | `probe_agnews_t4.json`, `probe_agnews_long.json` | 3 / 6 students, 4,000/1,000 | single 0.632 draw | historical only | measured |
| Layer grid | `news_layer_grid.json` | init/A2/C2 × 2 seeds, L0–L4 + L1+final | 6,000/2,000, hash-verified weights | L0 ≈ 0.61–0.64; L4 0.55–0.62 | measured (`54dc686`) |
| Swap layers | `word_swap_layers.json` | 4 checkpoints × layers × pooling | synthetic swap task | near chance; CIs cross zero | measured |
| Swap pilot | `word_order_probe.json` | 6 students | 6,400/1,600 pairs | 0.494–0.504 vs 0.5 chance | measured |
| Trajectory | `word_swap_trajectory.json` | A2/C2, seed 17, 5 snapshots | final layer only | val loss falls, news falls | measured, one seed |
| Adaptation | `news_adaptation.json` | init/A2/C2 × 2 seeds, 400 labels | 65 updates, matched order | init 44.07, A2 47.17, C2 39.88 | measured |
| Sentence roles | `sentence_roles.json` | end-to-end vs frozen control | 2 comparisons | gains −9.17 and −2.50 pts | measured, one recipe |
| Target geometry | `target_geometry_a2_5m.json` | A2 teacher, 1,757 targets | rank/variance | rank 157.9/256, 0 dead dims | measured |
| Diagnostics | `representation_diagnostic.json` | 4 students, 500 sentences | token-identity cosines | C2 separation −0.020 | measured |
| Stage 0 refs | `references_*.json` | band/TF-IDF/BERT, clean+masked | 4,000/1,000 | see §3 | measured |

## 5. Unresolved comparability issues

1. **Dataset and tokenizer revisions are not recorded** in any probe output. `run_probe.py` calls
   `load_dataset` unpinned. Only `ag_news_split.json` pins the news revision
   (`eb185aade…`). The reproduction suggests the data did not drift, but a hash, not a
   reproduction, is the right evidence.
2. **Probe seed is fixed at 42** for every encoder draw, so the band reflects encoder-init
   variance only; it is not a probe-fit distribution.
3. **Two encoder seeds** (17, 43) in every sweep; the direction document's "multiple seeds" is not
   yet satisfied.
4. **Nominal budgets are not tokens consumed.** The 5M runs stop at 4,995,100 tokens (stream end);
   the earlier 700k pass stopped on an update cap at 692,919. Quote actuals.
5. **The random reference is not hash-pinned.** It is generated inside each probe run, so it
   cannot be rederived from a saved artifact; reproducibility rests on the seed list and code.
6. **Checkpoints are not in the repository.** `*.pt` is ignored; saved weights live in Kaggle
   kernel outputs. Any P1–P3 extension on the archived weights depends on that recovery.

## 6. Canonical protocol (frozen)

- **Data:** `fancyzhx/ag_news`, revision `eb185aade064a813bc0b7f42de02595523103ca4`;
  `stratified_indices(labels, limit, 42)`; train 6,000 / test 2,000; manifest
  `results/person1/ag_news_split.json` (row-id and record hashes).
- **Text path:** `bert-base-uncased`, `max_length=128`, right truncation, `padding=max_length`,
  batch 32; student frozen, eval mode, uncorrupted input.
- **Features:** masked mean over valid, non-special tokens; L0 = embedding stack, L1–L4 = encoder
  layers; headline = `L4` mean; `L4_cls` reported as secondary.
- **Probe:** StandardScaler + LogisticRegression(C=1.0, max_iter=1000), fit on probe-train only,
  `random_state=42`; predictions on the held-out split once.
- **References at this protocol:** TF-IDF 0.875, frozen BERT 0.849 (instrument only), random band
  0.61565 ± 0.00563 over encoder seeds 42–51.
- **Reporting:** accuracy and macro-F1 to four decimals; differences below 0.002 treated as noise
  (`DATA_INTEGRITY.md` §6); no test-set tuning; seeds and tokens reported as actuals.

## 7. Owner decisions this audit exposes

1. **G0's 0.85 bar** cannot be met by the positive control on the canonical sample (0.849). Either
   keep the gate and record a formal fail, or restate the gate relative to the lexical floor
   (0.875) — do not silently move the threshold.
2. **Older sweeps** (`sweep_annealed`, `sweep_anticollapse`) were probed at 4,000/1,000 with a
   single 0.632 draw. Re-probing them at the canonical split requires their weights; if the
   weights are unavailable, they stay historical and are cited only for within-pass comparisons.

## 8. What P1–P3 need from this base

P1 extends the layer grid to checkpoint trajectories and a third encoder seed using
`scripts/run_degradation_series.py` (train → snapshot at 0/128/1,212/4,339/8,679 updates →
per-layer frozen probes, linear CKA vs init, geometry). P2 extends the adaptation pilot to
100/400/1,000 labels. P3 chooses among mechanisms only after P1 and P2 report. No package starts
before this protocol is recorded.
