# Why masked latent prediction fails here

Campaign: `dakshasubramanya/7th-sem-why-campaign`, 6 conditions × 2 budgets × 2 seeds = 24 runs,
1.11 GPU-hours on a T4, commit `c31317c`, AG News frozen linear probe on stratified splits with
6000 train / 2000 test rows.

## The short answer

**It is not a property of the latent objective.** Once the pipeline is fixed and the controls are
run, masked prediction against a real target damages the representation *exactly as much as masked
language modelling does*, and both end up below an untrained model. The thing that predicts damage
is not which target you choose, but whether the target carries information at all.

At 5M tokens:

| Condition | Target | Clean probe |
|---|---|---|
| init | none (random weights) | **0.6157** (band 0.603–0.625) |
| K | constant, zero information | 0.6008 |
| L | noise, no learnable signal | 0.5958 |
| A2 | final layer, attention predictor | 0.5610 |
| M | MLM, head cut to 2.07M | 0.5540 |
| C2 | MLM, full head | 0.5533 |
| B2 | normalised top-2, linear predictor | 0.5493 |

The two conditions whose targets carry **no information** sit at random init. The four that carry
real information all fall about six points below it, and are indistinguishable from each other:
the spread from 0.5493 to 0.5610 is roughly the seed noise. **A2 beats C2 by 0.008, which is not a
result.** The claim "latent prediction underperforms MLM" does not survive this campaign.

At 700k tokens nothing has happened yet: all six sit at 0.608–0.623, i.e. at init. So the damage
appears between 700k and 5M, in the regime where the model starts fitting the target.

## What it is not

**Not collapse.** The EMA teacher's targets at 5M are healthy: effective rank 157.9 by singular
values and 64.0 by covariance against a width of 256, rank ratio 0.617, zero dead dimensions, mean
pairwise cosine −0.0005, norms 12–45. `target_geometry_a2_5m.json`.

**Not the target being degenerate.** K is the degenerate-target control and it is the *best*
condition in the study. That is the cleanest single fact here: give the model a target with no
information and it does no harm, because there is nothing to fit.

**Not teacher/baseline mismatch** — my own earlier hypothesis, now refuted. If the student had
learned only the damaged-input pathway, masked-view probing would beat clean-view probing. It does
not: masked view is worse for every condition, by 0.008 to 0.039. `why_verdict.json`,
`hypotheses.mismatch.supported = false`.

**Not head capacity.** M (2.07M-parameter head) scores 0.5540 against C2's 0.5533, a difference of
0.0007. The 6.2M-parameter advantage of the MLM head buys nothing.

**Not token-identity loss at the position level.** A linear probe recovers the input token from the
hidden state at that position with accuracy 1.000 for init and K, 0.992 for A2, 0.994 for C2. The
information is still there. `token_identity_*.json`.

## What it is

The damage is in the **sentence vector the probe reads**, not in the per-token states. The probe
mean-pools the last layer across positions; what matters is how much word identity survives that
pooling, and how much the vectors have been forced onto a common direction.

| Model | vector norm | same word, cosine | different words, cosine | separation |
|---|---|---|---|---|
| init-like (K, 5M) | 3.46 | 0.362 | 0.030 | **0.332** |
| A2, 700k | 4.67 | 0.312 | 0.013 | 0.300 |
| A2, 5M | 8.42 | 0.230 | 0.066 | 0.165 |
| C2, 5M | 91.72 | 0.706 | 0.726 | **−0.020** |

Separation is same-word similarity minus different-word similarity. At init a word looks much more
like itself than like other words, which is precisely the signal a lexical task like AG News rewards.
Training on a real target erodes it: A2 halves it, and C2 destroys it outright, because MLM drives
*every* token vector onto nearly the same direction (cosine 0.71–0.73 between unrelated words, norm
inflated to 91.7). `representation_diagnostic.json`.

So the mechanism is: at this scale the model has enough capacity and enough data to disturb the
"free" lexical structure a random init already provides, but nowhere near enough to learn semantics
that replace it. It trades a strong shallow cue for a weak deep one.

## The uncomfortable part

This probe cannot tell "learned bad features" from "learned features that are not lexical". The
positive control says so: frozen BERT scores 0.849 while plain TF-IDF scores 0.875. On AG News, a bag
of words beats BERT. So the benchmark mostly measures word identity, and the measurement we have
been treating as the ground truth rewards exactly the property that pretraining is supposed to
replace.

That means the honest conclusion is narrower than "latent prediction fails":

1. At 5M tokens on this architecture, no objective produces a representation that beats random init
   on a lexical probe, and all four informative objectives are equivalent.
2. The failure is measurable and mechanistic: sentence-vector word-identity separation collapses as
   training fits the target.
3. Whether the learned representation is genuinely worse, or merely non-lexical, needs a probe that
   is not dominated by word identity. AG News cannot answer that question.

## Limitations

Two seeds per cell. One probe dataset. 24 runs in one session on one T4. Probe train/test sizes
(6000/2000) differ from the Stage-0 references (4000/1000), so absolute numbers are not comparable
to `references_local.json`; the comparisons within this table are. The 5M runs reused one artifact
per variant, and the 700k runs stopped at 1212 of 1215 derived updates because they hit the token
budget, not starvation.

## Reproduction

```
python scripts/run_sweep.py --output runs --out out/sweep.json \
  --budgets 700000,5000000 --seeds 17,43 --device cuda --resume \
  --variants mlm_c2_v2,latent_a2_v2,latent_b2_v2,latent_k_constant,latent_l_noise,mlm_m_small_head
python scripts/run_probe.py --students runs/*/student.pt --input-corruption clean|mask ...
python scripts/why_verdict.py out
```
