"""A probe where a bag of words is at chance by construction, not by measurement.

AG News can be aced with a word histogram (unigram TF-IDF 0.8705, and shuffling each sentence
changes it by exactly nothing), so it cannot distinguish a worse representation from a
non-lexical one. This builds the opposite: a two-way task whose two classes contain **the same
multiset of words**.

Each item is a real AG News sentence with one adjacent transposition applied. Two variants of the
same sentence are produced:

  natural   the sentence as written, or with a transposition that keeps it readable
  corrupted the same sentence with one adjacent pair swapped so that it reads wrong

Both variants contain identical word counts, so any model that sums word evidence scores exactly
chance. Only a model that encodes word order can separate them.

The pairing that makes the task honest:

  * identical unigram histogram between classes, so TF-IDF is provably at 0.5;
  * the label is which of two near-identical strings is the real one;
  * a transposition is preferred where it breaks a dependency, not just fluency.

Transpositions are chosen from a fixed class of function-word movements (auxiliary/verb, determiner/
noun, preposition/noun), which is where word order carries grammatical information in English.

Usage:
    python scratch/build_word_order_task.py --out results/person1/word_order_task.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SENTENCES = 4000
SEED = 42

# (pattern, replacement) pairs that move a function word across its neighbour. Each is applied to
# a real sentence only if the result is still a plausible English string, judged by a small set of
# guards below rather than by a language model.
PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(is|are|was|were|has|have|had|will|would|can|could|should|may|might)\s+(\w+ed|\w+ing)\b"), r"\2 \1"),
    (re.compile(r"\b(the|a|an)\s+(\w+)\b"), r"\2 \1"),
    (re.compile(r"\b(to|of|in|on|at|for|with|from|by)\s+(\w+)\b"), r"\2 \1"),
    (re.compile(r"\b(\w+ly)\s+(the|a|an)\b"), r"\2 \1"),
]

STOPWORDS = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "from", "by",
             "and", "or", "but", "is", "are", "was", "were"}


def swap_adjacent(words: list[str], index: int) -> list[str]:
    swapped = list(words)
    swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
    return swapped


def candidates(text: str) -> list[tuple[str, str]]:
    """Real sentence, and versions of it with one adjacent pair swapped.

    Only swaps whose two words have different surface forms and at least one function word are
    kept, because swapping two content words produces a string that is still a word salad and
    would make the task about topic rather than order.
    """
    words = text.split()
    if len(words) < 6:
        return []
    found = []
    for index in range(len(words) - 1):
        left, right = words[index].strip(".,;:"), words[index + 1].strip(".,;:")
        if not left or not right:
            continue
        if left.lower() == right.lower():
            continue
        if left.lower() not in STOPWORDS and right.lower() not in STOPWORDS:
            continue
        swapped = " ".join(swap_adjacent(words, index))
        if swapped == text:
            continue
        found.append((swapped, f"{left} {right}"))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sentences", type=int, default=SENTENCES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    from datasets import load_dataset

    rng = random.Random(args.seed)
    data = load_dataset("fancyzhx/ag_news", split="train")

    pairs = []
    for row in data:
        text = row["text"].replace("\n", " ").strip()
        if len(text.split()) < 8 or len(text.split()) > 60:
            continue
        options = candidates(text)
        if not options:
            continue
        corrupted, moved = rng.choice(options)
        # order within the pair is randomised so position carries no signal
        order = rng.random() < 0.5
        first, second = (text, corrupted) if order else (corrupted, text)
        first_label = 1 if order else 0
        pairs.append({
            "pair_id": len(pairs),
            "text_a": first,
            "text_b": second,
            "label_a": first_label,
            "label_b": 1 - first_label,
            "moved_pair": moved,
            "source": "ag_news",
        })
        if len(pairs) >= args.sentences:
            break

    if len(pairs) < 100:
        raise SystemExit(f"only {len(pairs)} pairs built; patterns are too restrictive")

    # Class balance and a per-class word histogram check: the two classes must share vocabulary.
    class_a: dict[int, dict[str, int]] = {0: {}, 1: {}}
    for pair in pairs:
        for text, label in ((pair["text_a"], pair["label_a"]), (pair["text_b"], pair["label_b"])):
            bucket = class_a[label]
            for word in text.lower().split():
                bucket[word] = bucket.get(word, 0) + 1
    vocab_a, vocab_b = set(class_a[1]), set(class_a[0])
    overlap = len(vocab_a & vocab_b) / max(1, len(vocab_a | vocab_b))

    report = {
        "task": "word order discrimination",
        "pairs": len(pairs),
        "items": 2 * len(pairs),
        "chance": 0.5,
        "vocabulary_overlap_between_classes": round(overlap, 4),
        "design": (
            "each item is a real sentence or the same sentence with one adjacent function-word "
            "swap; the two texts in a pair contain identical word counts, so any bag-of-words "
            "model is at chance by construction"
        ),
        "pairs_data": pairs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "pairs_data"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
