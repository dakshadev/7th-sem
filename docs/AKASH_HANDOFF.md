# Akash and Daksh: next experiments

**Start here:** Use the `results/why-campaign` branch. Akash can start with the news test on a CPU. He does not need the saved model files, Kaggle access, or the full training history for his first task.

```bash
git clone --branch results/why-campaign --single-branch https://github.com/dakshadev/7th-sem.git
cd 7th-sem
```

If you already have a clone with local changes, use a separate checkout rather than overwriting them. Work on separate branches from the same commit and review changes together. Don't push directly to `main` or to each other's branches.

## What happened

We trained the same small text encoder from scratch with two different targets. `A2` predicts a numerical representation of hidden text; `C2` predicts the hidden words. On the larger training runs, a simple news classifier got about 61–62% from the **first layer** of either model, but only 55–56% from the **last layer**. Those are the two-seed averages in [`probe_clean.json`](../results/person1/probe_clean.json), under `students` → `layer_pooling`. This tells us where topic information was easier to read in the saved models. It does not tell us whether the layer-by-layer drop was already present before training.

We also checked whether either model got better at spotting swapped words. Looking at earlier layers and directly at the moved words did not show a reliable gain over the untrained models. The [GPU checkpoint series](WORD_SWAP_FOLLOWUP.md#training-trajectory) is complete: prediction loss on held-out WikiText fell, but the news scores ended worse than at the start in both recipes. That tells us when the loss of news accuracy became visible, not why it happened.

## 1. Find where the news score drops (first task, CPU only)

The [locked AG News row manifest](../results/person1/ag_news_split.json) is available. It contains
the exact ordered IDs, labels, dataset revision, and file checksums. The first complete CPU
comparison ran; the verification rerun uses a fully pinned tokenizer and isolates each feature
export. Do not recreate the split independently for the adaptation pilot.

| Owner | What to do | Hand over |
| --- | --- | --- |
| **Akash: data and scoring** | Start with [`scripts/run_probe.py`](../scripts/run_probe.py). Lock the AG News sample and rerun its word-based baseline. Use one classifier setup for all model outputs. | `ag_news_split.json` with dataset revision, ordered row IDs, labels, split names and sampling seed; the baseline score and command. |
| **Daksh: models and features** | Use the saved 5M-budget A2/C2 checkpoints for seeds 17 and 43 and fresh untrained copies with those seeds. Export a vector per article from the word embeddings before the first layer, then from each of the four layers. Use the same tokenizer, padding rules and averaging for every model. | Features keyed by the same ordered IDs, and the recipe, seed, layer and weight checksum for each export. No GPU or retraining for this task. |

Use `fancyzhx/ag_news`, **6,000** stratified classifier-training rows from `train` and **2,000** test rows from `test`, with sampling seed **42**. Record the exact dataset revision and indices; the old file records the seed and counts, not the row IDs. If the rows cannot be verified against the old run, label this a new matched comparison instead of claiming an exact reproduction. Don't fit the scaler or classifier on test rows.

**Quick check for Akash.** In the project environment (Python 3.12+, CPU dependencies in [`requirements.txt`](../requirements.txt)), run the existing word-based scorer; it needs access to the public dataset, not model weights:

```bash
python -c "from scripts.run_probe import load_splits, lexical_baseline; tr, te = load_splits(train_limit=6000, test_limit=2000, seed=42); print(lexical_baseline(train=tr, test=te, seed=42)['accuracy'])"
```

This checks the scorer, but does not write the ID manifest. It reproduced **87.5%** on the AG News data used for the handoff check. Reuse `stratified_indices` in `scripts/run_probe.py` when recording the locked split. Start with a tiny shared batch to confirm that feature rows and labels line up, then score the whole sample.

**Done when:** One table shows news accuracy for embeddings and layers 1–4, with A2, C2 and same-seed untrained results side by side. Record the evaluation split, command and per-seed scores. If most of the gap is in later layers, also compare the first layer alone with first-plus-last layer features, using identical choices for the untrained controls. Pick any tuning settings on training/validation data, not the test split.

## After the first table

2. **Check whether training gives a head start.** The [adaptation runner](../scripts/run_news_adaptation.py) gives each model the same 400 labelled articles and fixed training budget, and scores the same 2,000 held-out articles. The [free-GPU job](https://www.kaggle.com/code/dakshasubramanya/7th-sem-news-adaptation/versions/1) was submitted and queued when checked; no GPU score is reported yet.
3. **Try teaching the skill directly.** The [sentence-role runner](../scripts/run_sentence_roles.py) teaches the same small architecture to identify who did the action, then tests on unseen sentence templates and name pairs. Its [free-GPU job](https://www.kaggle.com/code/dakshasubramanya/7th-sem-sentence-roles/versions/1) was submitted and queued when checked. This is a narrow capacity test: a cue such as `by` can help on passive sentences, so it is not a general language understanding test.

Do not start another large sweep while this comparison is unresolved. Keep any new research training on free Kaggle/Colab GPU. Do not commit raw datasets, checkpoints, credentials, or large feature arrays. The [original Kaggle campaign, version 3](https://www.kaggle.com/code/dakshasubramanya/7th-sem-why-campaign/versions/3) holds the saved weights; Daksh handles their recovery. The checksum for each tracked checkpoint is in [`probe_clean.json`](../results/person1/probe_clean.json).

## Read only what you need

| File | What's in it |
| --- | --- |
| [`WHY_LATENT_FAILS.md`](WHY_LATENT_FAILS.md) | Main findings, controls, and what they did not prove. |
| [`WORD_SWAP_FOLLOWUP.md`](WORD_SWAP_FOLLOWUP.md) | The newer layer and swapped-word check and its evidence links. |
| [`PROGRESS.md`](PROGRESS.md) | Dated run log, verification and pending work. |
| [`scripts/run_probe.py`](../scripts/run_probe.py) and [`src/evaluate.py`](../src/evaluate.py) | The current news scoring code and shared evaluation functions. |
| [`results/person1/`](../results/person1/) | Raw experiment summaries, including the BERT reference results. |
| [Interim review deck](Interim_Project_Presentation_7th-sem_Results_Update.pptx) | Presentation snapshot of the earlier review; this handoff, not the slides, defines the current plan. |
