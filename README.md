# A Lightweight Self-Supervised Framework for Text Representation Learning Using Masked Latent Prediction

An undergraduate research project (7th semester, MSRUAS) that asks a narrow, testable question:
**when the training signal is a masked latent prediction rather than masked-token prediction, does
a small text encoder learn better or worse representations — and what, specifically, about the
recipe causes that?**

The experiments share a 4-layer Transformer and data/evaluation pipelines. Some recipes differ in
masking and predictor as well as in objective; individual controls test specific choices. The
project encoder starts from random weights. We use the `bert-base-uncased` tokenizer and label all
experiments with released BERT weights as external references, not project students.

**Joining the current work?** Start with the [Akash and Daksh handoff](docs/AKASH_HANDOFF.md) for
the updated plan, what each person owns, and a CPU check you can run without model weights. The
[failure review](docs/WHY_LATENT_FAILS.md) and [swap-site follow-up](docs/WORD_SWAP_FOLLOWUP.md)
explain the latest results. The early pilots below are historical comparisons.

## Current status (14 December 2026)

This branch, `research/representation-degradation`, carries a follow-up investigation into the
project's most uncomfortable result: a trained masked-latent encoder transfers **worse** than a
randomly initialised one under a frozen linear probe. Six phases are complete (P0–P5); a seventh
(P5.1, a readout-optimisation audit) is **blocked** because P5 retained no encoder checkpoints or
feature arrays. Suite: **145 passed, 2 skipped**.

| Phase | Question | Result |
|---|---|---|
| P0 | Is the random baseline consistent? | 61.57% vs 59.29% is probe sample size; canonical 6,000/2,000 band **0.6157 ± 0.0056**, TF-IDF 0.875, frozen BERT 0.849 |
| P1 | Where and when does transfer degrade? | Embeddings untouched; loss in top two layers; **A2 −4.3 ± 1.5**, **C2 −6.4 ± 0.7**, **K −2.0 ± 1.4** pp; rank 199 → 73 / 38 |
| P2 | Does it matter with fine-tuning? | At 100 labels A2@5M **0.3468** vs random init **0.3152**; by 1,000 labels init wins |
| P3 | What changes in the representation? | Token identity collapses (0.48 → 0.18 / 0.005); Barlow restores rank and identity yet still loses accuracy |
| P4 | Does it replicate? | SST-2, five seeds: **A2 −1.28 [−1.83, −0.73]**, **C2 −1.54 [−2.58, −0.50]**, K −0.41 [−1.17, +0.36]; BERT control 0.846 vs TF-IDF 0.793 |
| P5 | Is it a readout artefact? | No: it survives 500 → 6,000 probe examples and an MLP readout; the MLP amplifies it (A2 −9.9, C2 −10.7 at full budget) |

Narrow reading: training costs the final layer 1–6 points of frozen-linear transfer, ordered
C2 ≥ A2 > K, on two tasks; a refit readout recovers most of the accuracy; and low-label fine-tuning
still beats random initialisation. No single geometry statistic explains the residual gap, and the
MLP amplification is not yet audited for optimisation or initialisation sensitivity.

Start with [`docs/P5_RESULTS.md`](docs/P5_RESULTS.md) for the latest evidence and
[`docs/P5_1_PREFLIGHT.md`](docs/P5_1_PREFLIGHT.md) for the blocker.

## Research question

Masked-token prediction spends its capacity on lexical identity. A masked-latent objective instead
predicts the encoder's *own* hidden states, teacher-side, which promises semantic rather than
lexical targets — but only if the target does not collapse to a constant. This project measures
that trade-off directly, at a scale it can afford, and reports the failure modes (including the
negative ones) rather than only the best cell of the table.

## Conditions

| ID | Signal | Target | Predictor | Loss | Masking |
|---|---|---|---|---|---|
| **C** | token identity (MLM control) | input token | linear head | cross-entropy | independent |
| **A** | masked latent | final teacher layer | attention | MSE | span |
| **B** | masked latent | mean of top-2 normalized teacher layers | linear | Smooth L1 | independent |
| **D–G** | one-at-a-time variants of A | top-2 target (D), span→independent (E), linear predictor (F), Smooth L1 (G) | | | |
| **H** | A + VICReg auxiliary | variance hinge on per-dimension std (0.1) and off-diagonal covariance (0.04) | | | |
| **I** | A + Barlow auxiliary | off-diagonal correlation penalty, weight 0.01 | | | |
| **J** | A, no teacher | targets from the student's own detached forward pass | | | |
| **K** | control | constant (zero) targets, no teacher | attention | MSE | span |
| **L** | control | Gaussian targets scaled to the student's own representation std, no teacher | attention | MSE | span |
| **M** | control | MLM with a factorised head (256 → 64 → 30522), ~13.1M trainable vs C's ~18.9M | — | cross-entropy | independent |

**A2, B2 and C2 use the updated training path** with masks resampled per batch. The latent
variants A2 and B2 also ramp EMA decay from 0.996 to 0.9999; C2 has no teacher. The
[why-campaign sweep](results/person1/sweep_why_campaign.json) records the completed comparisons.
The original A/B/C configs keep their recorded settings for reproducibility.

The teacher is a frozen EMA copy of the encoder whose targets are detached; EMA is applied after
the optimizer step, so the teacher never receives gradients. The earlier `configs/latent_a.json`
uses a constant 0.996.
`teacher.mode: "self"` removes the teacher network entirely (condition J), so "no EMA" means no
second copy of the model rather than a decay of 1.

**H and I are anti-collapse auxiliaries, not reproductions.** VICReg and Barlow Twins are two-view
methods whose statistics terms pair with an invariance term. Here the masked-latent loss supplies
invariance and only the statistics are added, which isolates the guard with everything else fixed.
The Barlow weight is 0.01 rather than 0.1 because its raw term measures ~0.58 at initialisation
against VICReg's ~0.08; equal nominal weights would let it contribute about seven times more.

## What is built

| Component | State |
|---|---|
| Shared encoder (4 layers, width 256, 4 heads, seq 128), padding-aware attention | Implemented, tested |
| MLM control, latent recipes A/B, EMA teacher, detached targets | Implemented, tested |
| Component ablations D–G as explicit configs (one change from A each) | Implemented, run |
| Data pipeline, independent + span masking, corpus statistics | Implemented (Person 2) |
| Geometry metrics (effective rank), frozen linear probe, ambiguity analysis | Implemented, run |
| Checkpoint save/resume with exact state parity, standalone student export | Implemented, tested |
| Automated tests and lint | See dated runs and any exceptions in [docs/PROGRESS.md](docs/PROGRESS.md) |

**New to the project?** Read [docs/PROJECT_EXPLAINED.pdf](docs/PROJECT_EXPLAINED.pdf) first — eight
pages in plain language, covering the idea, the six conditions, how they are judged, what came out,
and what is inside the presentation and the draft paper.

## Results so far (all bounded pilots)

> **Dated note (14 December 2026):** sections 1–4 below use the **earlier 4,000/1,000 probe
> protocol** and the single 0.632 random draw. They are kept as the historical record. The
> canonical protocol is 6,000/2,000 (band 0.6157 ± 0.0056), and every number in the current
> investigation uses it — see the status table above and
> [`docs/P0_PROTOCOL_AUDIT.md`](docs/P0_PROTOCOL_AUDIT.md) for the reconciliation.

### 1. Scaled pilot — 700,482 tokens per run, two seeds (free Kaggle T4)

12,000 WikiText-2 records, sequence length 128, batch 8, mask ratio 0.15, stop reason `budget`.
Each run is 1,230 updates and 102,721 masked targets, i.e. **14% of the proposed 5M-token budget**.

| Condition | Seed 17 | Seed 43 |
|---|---|---|
| C — MLM | 10.526 → 7.784 | 10.444 → 7.945 |
| A — latent | 2.014 → 0.505 | 2.018 → 0.519 |
| B — latent | 0.563 → 0.150 | 0.576 → 0.154 |

Seed-to-seed spread is small (A: 0.505 vs 0.519). **Losses are objective-specific and are not
comparable across rows** — a lower number does not mean a better model.

### 2. Are the representations collapsed or usable?

Effective rank of the frozen representation on held-out WikiText-2 (300 records):

| Student | Rank (singular) | Rank (covariance) | Status |
|---|---|---|---|
| C — MLM | 10.23 / 16.95 | 1.09 / 1.47 | healthy |
| A — latent | 76.43 / 80.82 | 3.62 / 5.15 | healthy |
| B — latent | 67.58 / 72.63 | 2.87 / 3.57 | healthy |

Nothing collapsed. The MLM control learns a markedly **lower-rank** space than either latent
recipe at this budget. Whether that is caused by the objective or by the MLM head consuming a
larger share of the update budget is not established here.

### 3. The uncomfortable result — frozen linear probe on AG News

4,000 probe-train / 1,000 held-out, identical probe and identical seed for every student.

**Budget sweep, learning rate annealed to zero in every run** (`results/person1/sweep_annealed.json`):

| Budget | C — MLM | A — latent | B — latent | Random-init |
|---|---|---|---|---|
| 0.69M tokens (seed 17 / 43) | 0.579 / 0.574 | 0.591 / 0.588 | 0.595 / 0.577 | **0.632** |
| 5.00M tokens (seed 17 / 43) | 0.529 / 0.534 | 0.544 / 0.554 | 0.524 / 0.550 | **0.632** |

Mean of the two seeds, 0.69M → 5M: C 0.577 → 0.532, A 0.589 → 0.549, B 0.586 → 0.537.
Majority-class baseline: 0.274.

> **Dated note (28 Nov 2026, Stage 0 — `docs/STAGE0_RESULTS.md`):** the 0.632 random-init
> reference above is a single unpinned draw. The 10-seed band on the recorded head-of-split
> protocol measures **0.5991 ± 0.0168**, range [0.579, 0.632] — 0.632 was its *maximum*.
> Against the band, finding 1 is too strong at 0.69M: four of six students sit **inside** the
> band and none *exceeded* it. Finding 2 survives and strengthens: all six 5M students are
> 2.7–4.5 sd below the band. Stage 0 also pins this probe's two references: a TF-IDF lexical
> floor of **0.848** and a frozen `bert-base-uncased` ceiling of **0.856** (Kaggle T4,
> evaluation instrument only). Ceiling−floor headroom is 0.008 — about 8 test examples,
> within measurement noise — so on this read-out "beats the lexical floor" is out of reach
> for every encoder in these tables; the interpretable bar is the random band.

**Two findings, both negative and both consistent across every condition and both seeds:**

1. **No trained student ever beats a randomly initialised encoder.** The best run reaches 0.595
   against 0.632 for the untrained model.
2. **More pretraining makes transfer worse, not better.** A 7× larger budget costs every
   condition 0.04–0.05 accuracy on the two-seed mean (C 0.045, A 0.041, B 0.049), while the
   training losses improve over the same range (MLM 7.22 → 7.25, latent B 0.146 → 0.088).
   Individual seed cells move by 0.027 to 0.071 — wider than the mean suggests, but every one
   of the six degrades, and the anti-collapse sweep's six cells degrade by 0.013 to 0.047 too.

**Does a collapse guard, or removing the teacher, fix it? No** (`results/person1/sweep_anticollapse.json`,
same probe, same seeds, same batch artifacts as the sweep above):

| Condition | Accuracy 0.69M | Accuracy 5M | Eff. rank (singular) 0.69M | 5M |
|---|---|---|---|---|
| A — latent + EMA (baseline) | 0.589 | 0.549 | 76.4 | not recovered |
| H — + VICReg auxiliary | 0.593 | 0.567 | 102.0 | 90.0 |
| I — + Barlow auxiliary | 0.597 | 0.567 | 113.8 | 107.5 |
| J — no EMA teacher | 0.597 | 0.573 | 71.2 | 48.6 |
| Random init, never pretrained | **0.632** | **0.632** | — | — |

A's 5M rank is missing because the annealed sweep's geometry output could not be downloaded from
Kaggle; the earlier 700k geometry (`geometry_long.json`) is the only verified A measurement.
Reporting the gap rather than guessing at it.

Three things follow, and the third is the awkward one:

1. The guards help a little at 5M (H and I gain 0.018 over A) but at 0.69M all four conditions are
   within seed noise of each other.
2. The guards raise effective rank sharply (A 76 → H 102 → I 114 at 0.69M) while accuracy does not
   move with them, and J has the lowest rank of the four yet the best accuracy at 5M. "Not
   collapsed" and "transfers well" are not the same property, so rank is not the mechanism.
3. **Removing the EMA teacher is the most effective of the three changes** (J 0.573 vs A 0.549 at
   5M). At this scale the teacher is not earning its place, which is a result against our own
   original design rather than for it.

We then tested a possible train/evaluation mismatch by giving the same saved encoders masked as
well as clean input. Masked input did not rescue the large-budget latent runs in that test. See
the [failure review](docs/WHY_LATENT_FAILS.md) for the comparison and its limits.

An independent audit re-derived every number above from the raw JSON and cross-checked it; the
verified points and the six legitimate ways to misread these files are in
[docs/DATA_INTEGRITY.md](docs/DATA_INTEGRITY.md). Two of them matter when quoting results:
differences below 0.002 accuracy are probe noise (the budget effect is 20–30× that), and
WikiText-2 is a prefix of WikiText-103, so the 0.69M tier is the same data under either label.

An earlier pass of this sweep (`results/person1/sweep_pass1_no_annealing.json`) compared both
budgets with `max_updates=40000`, so neither run's learning-rate schedule reached zero. That
confounded budget with schedule; it is kept for the record and must not be cited as the budget
comparison.

### 4. Objective 1 — how ambiguous is masked text, really?

400 records, 26,840 positions, **one position masked at a time** with the surrounding context
intact (masking every position at once destroys the context and yields uniform entropy — an
earlier bug, now fixed). `google-bert/bert-base-uncased` serves only as an ambiguity estimator;
its weights never enter the project encoder.

| Measurement | Value |
|---|---|
| Mean predictive entropy | 1.277 nats |
| Median | 0.602 nats |
| 90th percentile | 3.740 nats |
| Positions above log 5 (≥5 plausible tokens) | 30.2% |
| Positions below 1 nat (near-deterministic) | 60.1% |
| Rare tokens (1–2 occurrences) | 1.523 nats |
| Frequent tokens (> 20) | 1.107 nats |

Rarer tokens are more ambiguous, as expected, and ~30% of positions genuinely have several
plausible fillers — the premise that masked text is not a deterministic target holds.

**But span masking is not more ambiguous than independent masking at this scale:** 1.633 vs 1.612
nats, with 191 of 400 records span-more-ambiguous. An earlier 12-record smoke run suggested a
large gap; with 400 records it disappears. The 400-record result is the one we report.

## Limitations (stated up front)

- Even 5M tokens is three orders of magnitude below BERT-scale pretraining; nothing here speaks
  to what these objectives do at scale.
- Three seeds bound run-to-run stability on AG News and five on SST-2; the reported intervals are
  exploratory, not significance tests.
- Ablations D–G are single-seed, so their differences cannot be separated from seed noise.
- A random 4-layer encoder is a strong baseline on an easy 4-class task.
- The ambiguity estimate comes from a different (pretrained) model than the project encoder.

## Repository layout

```text
configs/                  # one JSON per condition: mlm_c, latent_a, latent_b, ablation_d..g
src/
  model.py                # shared encoder, intermediate hidden states
  objectives.py           # MLM, latent A, latent B, ablation wiring
  train.py                # Trainer, EMA teacher, checkpoints, provenance, run_batches
  config.py               # dataclass configs + runtime validation
  data.py                 # Person 2: tokenization, masking policies, loaders
  evaluate.py             # Person 2: geometry metrics, frozen linear probe
  evaluate_bridge.py      # Person 1 ↔ Person 2 evaluation glue
scripts/
  build_batches.py        # dataset → batch artifact + manifest
  run_pilot.py            # one bounded run with the real trainer
  run_sweep.py            # budget sweep, schedule derived from the artifact
  run_probe.py            # frozen AG News linear probe
  run_degradation_series.py  # per-layer, per-snapshot degradation (AG News / SST-2) + diagnostics
  run_adaptation_budgets.py  # low-label fine-tuning grid
  run_p5_readout.py          # readout budget x capacity x checkpoint
  analyze_p5_readout.py      # paired seed-level analysis of the readout grid
  run_sst2_bert_control.py   # frozen-BERT positive control on the SST-2 split
  analyze_sst2_seeds.py      # five-seed paired analysis
  target_geometry.py      # rank and variance of the latent targets
  ambiguity_analysis.py   # Objective 1, single-position masking
  build_midreview_deck.py # regenerates docs/mid-project-review.pptx from results/
tests/                    # unit + integration, split by subsystem
results/person1/          # measured evidence, JSON
docs/                     # protocol, interfaces, reviews, runbook, deck
```

## How to reproduce

```bash
git clone --branch research/representation-degradation --single-branch https://github.com/dakshadev/7th-sem.git
cd 7th-sem
python -m pytest -q                        # 145 passed, 2 skipped
python scripts/build_batches.py --help    # dataset → batch artifact + manifest
python scripts/run_pilot.py --help        # one bounded pilot
python scripts/run_sweep.py --help        # budget sweep with a derived schedule
python scripts/run_probe.py --help        # frozen AG News probe
python scripts/target_geometry.py --help  # geometry of the latent targets
python scripts/ambiguity_analysis.py --help
python scripts/build_midreview_deck.py    # rebuild the deck from results/
python scripts/build_synopsis.py          # rebuild the draft paper from results/
python scripts/audit_documents.py         # re-verify references and every printed number
```

Investigation runners added on this branch (P1–P5):

```bash
# per-layer, per-snapshot degradation series (AG News); --diagnostics adds MLP/identity/swap
python -m scripts.run_degradation_series --out out --arms a2,c2,k --seeds 17,43,59 --diagnostics
# SST-2 replication and its positive control
python -m scripts.run_degradation_series --out out --arms a2,c2,k --seeds 17,43,59 --task sst2 --diagnostics
python -m scripts.run_sst2_bert_control --out results/person1/control_sst2_bert_5seed_split.json
python -m scripts.analyze_sst2_seeds --artifacts <3seed> <extension> --out <analysis>
# readout sensitivity (budget x capacity x checkpoint) and its analysis
python -m scripts.run_p5_readout --out out --arms a2,c2,k --seeds 17,43,59
python -m scripts.analyze_p5_readout --artifacts <a>/p5.json <b>/p5.json --out <analysis>
```

CPU smoke runs use `--smoke`; full series require CUDA unless `ALLOW_CPU=1` is set. The 700k and
5M tiers are counted tokens (700,030 and 4,995,100), not stream sizes.

Compute: **free GPU only** — a Kaggle T4 is sufficient (30 GPU-hours/week). Colab's free tier
refused to allocate a backend from our location, which is why the runbook targets Kaggle. On a GPU
runtime do **not** `pip install -r requirements.txt`: it pins a CPU wheel over the CUDA build.

Full run instructions: [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md). Every run records its
commit, device, token budget, wall-clock time and artifact hashes; runs that were interrupted are
labelled as such rather than reported as finished.

## Ownership and branches

| Branch | Owner | Responsibility |
|---|---|---|
| `main` | both, integration only | shared reviewed source and earlier evidence |
| `person1` | Daksh | encoder, objectives, training, configs, model tests |
| `person2` | teammate | data, masking, evaluation, plots, data/evaluation tests |
| `results/why-campaign` | earlier research handoff | evidence and code that this branch builds on |
| `research/representation-degradation` | current research branch | P0–P5 investigation, additive scripts, blocked P5.1 audit |

One shared encoder and one runner; never two incompatible models. Changes to shared code go to
`main` and are reported to the other owner, who replicates them on their branch.

## Documentation map

- [AGENTS.md](AGENTS.md) — instructions for any AI assistant working in this repo.
- [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) — proposal, scope, deadlines.
- [docs/INTERFACES.md](docs/INTERFACES.md) — the batch/evaluation contract both owners code against.
- [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) — what counts as a valid run.
- [docs/PROGRESS.md](docs/PROGRESS.md) — chronological, measured evidence log.
- [docs/PERSON1_LONG_PILOT.md](docs/PERSON1_LONG_PILOT.md) — scaled pilot, ablations, probe, ambiguity.
- [docs/PERSON2_REVIEW.md](docs/PERSON2_REVIEW.md) — review of the data/evaluation modules.
- [docs/DATA_INTEGRITY.md](docs/DATA_INTEGRITY.md) — independent audit of every reported number, plus the six ways these files can be misread.
- [docs/P0_PROTOCOL_AUDIT.md](docs/P0_PROTOCOL_AUDIT.md) — reconciles the 61.57% and 59.29% baselines; defines the canonical 6,000/2,000 protocol.
- [docs/P1_RESULTS.md](docs/P1_RESULTS.md) — where in the stack and when during training transfer degrades.
- [docs/P2_RESULTS.md](docs/P2_RESULTS.md) — low-label fine-tuning grid; the verdict is readout-dependent.
- [docs/P3_RESULTS.md](docs/P3_RESULTS.md) — nonlinear probe, token identity, swap probe (with revision note).
- [docs/P3B_RESULTS.md](docs/P3B_RESULTS.md) — VICReg, Barlow and no-EMA interventions.
- [docs/P3C_RESULTS.md](docs/P3C_RESULTS.md) — fixed-init probe and direction alignment; corrects P3's wording.
- [docs/P4_RESULTS.md](docs/P4_RESULTS.md), [docs/P4_GATE.md](docs/P4_GATE.md), [docs/P4_VALIDATION_AUDIT.md](docs/P4_VALIDATION_AUDIT.md) — SST-2 replication, five seeds, positive control and gate.
- [docs/P5_PROTOCOL.md](docs/P5_PROTOCOL.md), [docs/P5_RESULTS.md](docs/P5_RESULTS.md) — readout sensitivity: the deficit persists and is amplified by capacity.
- [docs/P5_1_PREFLIGHT.md](docs/P5_1_PREFLIGHT.md), [docs/P5_1_PROTOCOL.md](docs/P5_1_PROTOCOL.md) — the blocked optimisation audit and its fixed design.
- [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md) — GPU runbook (Kaggle).
- [docs/mid-project-review.pptx](docs/mid-project-review.pptx) — mid-project deck, generated from results.

## Roadmap to the final submission

The updated experimental roadmap is in [docs/AKASH_HANDOFF.md](docs/AKASH_HANDOFF.md). First,
compare trained and untrained models at each layer on the same news articles. Then test whether
the saved models give a useful starting point when allowed to adapt to news classification. A
direct sentence-role task is a separate proposed capacity check. The Kaggle checkpoint series is
tracked in [docs/WORD_SWAP_FOLLOWUP.md](docs/WORD_SWAP_FOLLOWUP.md).

## Collaboration rules

Work on your own branch, commit focused changes, open a PR to `main`; the other owner reviews
interfaces and tests. Do not force-push shared branches. Keep datasets, checkpoints, virtual
environments and credentials out of Git. Record durable artifacts (and their hashes) outside
ephemeral GPU runtimes — a Kaggle or Colab runtime is wiped when the session ends.

The repository is public, so Colab and Kaggle can clone it without a token. Never commit a token.
