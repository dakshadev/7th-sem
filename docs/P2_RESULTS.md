# P2 — does the damaged representation still adapt better than random?

**Status:** complete 13 December 2026. Kernel `sudeepaaa007/p2-adaptation-budgets` (Tesla T4),
43 min. Artifact: `results/person1/adaptation_budgets.json` — 90 unique cells (5 starts ×
3 label budgets × 2 modes × 3 seeds); the file contains 108 rows because the shared random start
was recorded once per arm instead of once per seed. The means below dedupe by
(mode, labels, arm, seed); the runner is fixed to record it once.

Design: full fine-tuning or top-layer-only fine-tuning from five starts — random init, A2 at 700k,
A2 at 5M, C2 at 700k, C2 at 5M — on 100 / 400 / 1,000 labelled examples (25/100/250 per class),
same subset, same batch order, 5 epochs, AdamW lr 3e-4, evaluation on the canonical 2,000-example
test split. Seeds 17/43/59, matched between pretraining and adaptation.

## 1. Results (mean over seeds)

Full fine-tuning:

| Labels | init | A2@700k | A2@5M | C2@700k | C2@5M |
|---|---|---|---|---|---|
| 100 | 0.3152 | 0.3187 | **0.3468** | 0.2757 | 0.3328 |
| 400 | 0.4592 | 0.4638 | **0.4730** | 0.4112 | 0.3967 |
| 1,000 | **0.5652** | **0.5748** | 0.5503 | 0.5385 | 0.4807 |

Top-layer-only fine-tuning:

| Labels | init | A2@700k | A2@5M | C2@700k | C2@5M |
|---|---|---|---|---|---|
| 100 | 0.3125 | 0.2828 | **0.3327** | 0.2523 | 0.3137 |
| 400 | **0.4223** | 0.3917 | 0.4055 | 0.2658 | 0.3503 |
| 1,000 | **0.5295** | 0.4780 | 0.4238 | 0.2962 | 0.3462 |

Per-seed, full fine-tuning, A2@5M vs init:

- 100 labels: init 0.300 / 0.304 / 0.342, A2@5M 0.337 / 0.342 / 0.362 — every seed improves.
- 400 labels: init 0.436 / 0.454 / 0.489, A2@5M 0.467 / 0.471 / 0.482 — two seeds improve.
- 1,000 labels: init 0.510 / 0.570 / 0.616, A2@5M 0.511 / 0.547 / 0.593 — one seed ties, two fall.

## 2. What this establishes

1. **The frozen-probe verdict is readout-dependent.** At 100 labels A2@5M adapts better than random
   init by +3.2 points (every seed), at 400 by +1.4, and at 1,000 random init wins by 1.5. The
   statement "trained features are worse than random" holds for a *linear readout at every budget*
   (P1) but not for *full fine-tuning with scarce labels*.
2. **The advantage is a low-label prior, not better features.** As labels grow the random encoder
   catches up and passes: with 1,000 labels, gradient descent can build features from scratch, and
   the compressed representation becomes a liability.
3. **More pretraining hurts again under fine-tuning.** At 1,000 labels A2@700k (0.5748) beats
   A2@5M (0.5503) and random init. The 5M checkpoint's extra damage is visible through a different
   readout, which is a stronger form of the original finding: it is not the probe's fault.
4. **C2 is worse under almost every regime.** C2@700k is below init at all budgets and modes;
   C2@5M only clears init at 100 labels (+1.8). Its 5M checkpoint loses 8.5 points at 1,000 labels.
5. **The damage is concentrated where the diagnostic said it is.** Top-layer-only adaptation — which
   freezes the lower layers and trains the final layer and head — is uniformly worse than full
   fine-tuning, and C2's top-layer adaptation collapses (−6 to −19 points). Training the damaged
   layer cannot repair it; the usable structure lives below it.

## 3. Combined answer (P1 + P2 + P3)

A trained masked-latent encoder transfers worse than a random one under a frozen linear probe
because training progressively compresses its final layer into a low-rank, near-isotropic space in
which distinct words stop being separable (P1 rank 199 → 73 for A2, → 38 for C2; P3 token-identity
separation 0.48 → 0.18 / 0.005). The pooled sentence vector loses topic information, and a nonlinear
probe does not recover it (MLP −4.1 at 5M), so this is information loss, not re-parameterisation.
About 2 points of the drop are target-independent (constant-target control). Masked-word prediction
damages the representation more than latent prediction at every checkpoint.

The damage does not make the features useless: with 100–400 labels, full fine-tuning from A2@5M
still beats random init, and the advantage reverses by 1,000 labels. So the correct statement is
not "pretraining made the encoder worse than random" but "pretraining destroyed the linear
accessibility of the final layer while retaining some structure that low-label fine-tuning can
still exploit".

## 4. Limitations

- Three seeds, one dataset, one architecture, 5 epochs of adaptation, one learning rate; no
  hyperparameter search on the adaptation recipe.
- The 700k start is a snapshot inside the 5M schedule, not the archived annealed 700k run.
- Init rows are duplicated in the artifact (108 vs 90 cells); means above dedupe them.
- Adaptation seeds equal pretraining seeds, so seed-level pairing is matched but the two sources
  of variance are not separated.

## 5. Open items

- H2 (harmful invariances) is still untested: the swap diagnostic saturated at cosine 0.9995.
  It needs a task with genuinely different strings (the `word_swap_layers.json` pairs), not the
  near-identical pairs in `word_order_task.json`.
- The mechanism behind rank collapse (predictor capacity vs target redundancy vs EMA horizon) is
  not isolated; that is a P3 follow-up with controlled predictor/teacher switches.
