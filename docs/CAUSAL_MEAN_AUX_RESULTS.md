# Causal mean-vector auxiliary test — results

**Status: not_supported_or_falsified.** Preregistered criteria were fixed in `CAUSAL_MEAN_AUX_TEST.md`.

Locked probe results (mean of seeds 17/43/59; AG News / SST-2 / STS-B Spearman):

| Arm | AG News | SST-2 | STS-B | AG range |
| --- | ---: | ---: | ---: | ---: |
| EMA-SPAN | 58.12% | 56.12% | 0.1593 | 57.45%–59.30% |
| AUX-BOW | 58.37% | 56.38% | 0.2269 | 56.40%–60.50% |
| AUX-SHUF | 59.05% | 55.47% | 0.1848 | 58.50%–59.45% |
| INIT (matched 3 seeds) | 61.30% | 58.18% | 0.5387 | 60.85%–61.80% |
| INIT (5-seed AG distribution) | 61.32% | — | — | 60.85%–61.80% |

## Preregistered criteria

| Criterion | Pass |
| --- | --- |
| 1_bow_beats_shuffled_3pp_and_2of3_seeds | no |
| 2_bow_beats_ema_3pp | no |
| 3_bow_reduces_init_deficit_by_half | no |
| 4_masked_objective_safety_guards | yes |

- AUX-BOW minus AUX-SHUF on AG News: -0.68 pp; positive paired seeds 1/3.
- AUX-BOW minus EMA-SPAN on AG News: +0.25 pp; EMA-to-INIT deficit -3.18 pp, AUX-BOW-to-INIT -2.93 pp; reduction 7.9%.

**Important qualification.** Criterion 4 only required finite training loss and bounded
SST-2/STS-B degradation; it had no numeric threshold on the original latent loss. The
derived last latent MSE averaged 3.07 for AUX-BOW and 0.87 for AUX-SHUF, versus 0.46 for EMA-SPAN. The auxiliary target therefore
dominated the shared representation and damaged the masked objective. The primary
criteria fail, so objective–readout mismatch is **not supported** by this test; because
the intervention was not a clean readout-only change, it is also not a definitive
falsification of the architecture hypothesis.

## Per-seed AG News / auxiliary loss

| Arm / seed | AG News | SST-2 | STS-B | last mean-aux loss | last latent MSE | tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EMA-SPAN s17 | 57.45% | 55.05% | 0.1398 | — | 0.4373 | 5,000,508 |
| EMA-SPAN s43 | 57.60% | 55.73% | 0.1903 | — | 0.4430 | 5,000,508 |
| EMA-SPAN s59 | 59.30% | 57.57% | 0.1477 | — | 0.4853 | 5,000,508 |
| AUX-BOW s17 | 56.40% | 54.13% | 0.2231 | 0.1877 | 2.9944 | 5,000,508 |
| AUX-BOW s43 | 60.50% | 57.34% | 0.2206 | 0.1907 | 2.9337 | 5,000,508 |
| AUX-BOW s59 | 58.20% | 57.68% | 0.2368 | 0.1907 | 3.2694 | 5,000,508 |
| AUX-SHUF s17 | 59.20% | 52.52% | 0.1804 | 0.2726 | 0.7848 | 5,000,508 |
| AUX-SHUF s43 | 58.50% | 56.42% | 0.1771 | 0.2721 | 0.8912 | 5,000,508 |
| AUX-SHUF s59 | 59.45% | 57.45% | 0.1970 | 0.2735 | 0.9373 | 5,000,508 |

## Training-run exposure

| Arm | Updates | Nonpadding tokens | Training seconds |
| --- | ---: | ---: | ---: |
| AUX-BOW | 6564 | 5,000,508 | 914 |
| AUX-SHUF | 6564 | 5,000,508 | 895 |

All 6 new runs used the same stream, budget, encoder, masks/EMA objective, optimizer,
initialisation seeds and current source as the existing verified EMA-SPAN baseline.
Raw weights and evaluation predictions are scratch evidence; this file and its JSON
summary are the tracked evidence.
