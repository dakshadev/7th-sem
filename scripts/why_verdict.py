"""Turn the why-campaign results into the verdict on why latent prediction degrades.

The campaign trains six conditions at two budgets and probes every student twice: once on clean
AG News text and once on the same text with its masks in place. Reading the two probe files
against each other decides between the competing explanations.

``run_probe`` keys its students by run-directory name (``b5000000-s17-a2``), not by objective
label, so every comparison here first splits that name into budget, seed and condition.

Hypotheses and the signature that would confirm each:

  mismatch     masked-view accuracy above clean-view accuracy for a latent condition. The
               student learned the damaged input pathway while the probe asked the clean one,
               so the objective was never the thing being measured.
  no signal    constant-target K at or above informative A at equal budget: the target content
               never mattered.
  any target   noise-target L matching A: non-degeneracy was never the binding constraint.
  capacity     matched-head MLM M losing its edge over C: the earlier gap was parameter count.
  optimisation none of the above but the loss falls while geometry flatlines.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = RESULTS / "why_verdict.json"
RUN = re.compile(r"^b(?P<budget>\d+)-s(?P<seed>\d+)-(?P<condition>[a-z0-9_]+)$")


def load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def accuracy(entry: dict) -> float | None:
    value = entry.get("accuracy")
    if isinstance(value, (int, float)):
        return float(value)
    probe = entry.get("probe")
    if isinstance(probe, dict) and isinstance(probe.get("accuracy"), (int, float)):
        return float(probe["accuracy"])
    return None


def parse(name: str) -> dict:
    match = RUN.match(name)
    if match is None:
        return {"name": name, "condition": name.upper(), "budget": None, "seed": None}
    return {
        "name": name,
        "condition": match["condition"].upper(),
        "budget": int(match["budget"]),
        "seed": int(match["seed"]),
    }


def table(probe: dict | None) -> dict[str, dict]:
    """run name -> {condition, budget, seed, accuracy, macro_f1}."""
    if not probe:
        return {}
    students = probe.get("students") or {}
    entries = students.items() if isinstance(students, dict) else enumerate(students)
    result = {}
    for name, entry in entries:
        if not isinstance(entry, dict):
            continue
        acc = accuracy(entry)
        if acc is None:
            continue
        row = parse(str(name))
        row["accuracy"] = acc
        row["macro_f1"] = entry.get("macro_f1")
        result[str(name)] = row
    return result


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def at(table_: dict[str, dict], condition: str, budget: int | None = None) -> dict:
    rows = [
        row for row in table_.values()
        if row["condition"] == condition and (budget is None or row["budget"] == budget)
    ]
    return {
        "n": len(rows),
        "mean": mean([row["accuracy"] for row in rows]),
        "values": sorted(round(row["accuracy"], 4) for row in rows),
    }


def main() -> int:
    clean_raw, masked_raw = load("probe_clean.json"), load("probe_masked.json")
    clean, masked = table(clean_raw), table(masked_raw)

    references = {}
    for view, probe in (("clean", clean_raw), ("masked", masked_raw)):
        for key in ("random_baseline", "lexical_baseline", "positive_control"):
            if probe and isinstance(probe.get(key), dict):
                entry = dict(probe[key])
                entry["view"] = view
                references[f"{key}:{view}"] = entry

    budgets = sorted({row["budget"] for row in clean.values() if row["budget"]})
    conditions = sorted({row["condition"] for row in clean.values()})
    verdict: dict = {
        "budgets": budgets,
        "conditions": conditions,
        "per_condition": {},
        "paired": {},
        "references": references,
        "hypotheses": {},
        "missing": [
            name for name in ("probe_clean.json", "probe_masked.json", "sweep.json")
            if not (RESULTS / name).exists()
        ],
    }

    for budget in budgets:
        block = {}
        for condition in conditions:
            clean_stats = at(clean, condition, budget)
            masked_stats = at(masked, condition, budget)
            if clean_stats["n"] == 0 and masked_stats["n"] == 0:
                continue
            entry = {"clean": clean_stats, "masked": masked_stats}
            if clean_stats["mean"] is not None and masked_stats["mean"] is not None:
                entry["clean_minus_masked"] = clean_stats["mean"] - masked_stats["mean"]
            block[condition] = entry
        verdict["per_condition"][str(budget)] = block

    # paired per-seed differences: a claim about the clean pathway needs matched pairs
    pairs: dict[str, list[dict]] = {}
    for name, clean_row in clean.items():
        if name not in masked:
            continue
        key = f"{clean_row['condition']}-b{clean_row['budget']}"
        pairs.setdefault(key, []).append(
            {
                "seed": clean_row["seed"],
                "clean": round(clean_row["accuracy"], 4),
                "masked": round(masked[name]["accuracy"], 4),
                "difference": round(clean_row["accuracy"] - masked[name]["accuracy"], 4),
            }
        )
    verdict["paired"] = pairs

    worst = budgets[-1] if budgets else None
    top = verdict["per_condition"].get(str(worst), {})

    def value(condition: str, view: str = "clean", budget=None) -> float | None:
        bucket = verdict["per_condition"].get(str(budget or worst), {})
        return ((bucket.get(condition) or {}).get(view) or {}).get("mean")

    random_entry = references.get("random_baseline:clean") or {}
    random_mean = random_entry.get("accuracy")
    random_max = random_entry.get("accuracy_max")
    lexical = (references.get("lexical_baseline:clean") or {}).get("accuracy")

    if top:
        gaps = {
            condition: entry["clean_minus_masked"]
            for condition, entry in top.items()
            if entry.get("clean_minus_masked") is not None
        }
        latent = {k: v for k, v in gaps.items() if k in {"A", "A2", "B", "B2"}}
        verdict["hypotheses"]["mismatch"] = {
            "question": "does the student do better on masked input than on clean input?",
            "clean_minus_masked": gaps,
            "latent_only": latent,
            "supported": bool(latent) and all(v < -0.01 for v in latent.values()),
        }

    a, k, l, m, c = (value(x) for x in ("A2", "K", "L", "M", "C2"))
    if k is not None and a is not None:
        verdict["hypotheses"]["no_signal"] = {
            "question": "does a constant target do as well as the real target?",
            "K": k, "A2": a, "difference": round(a - k, 4),
            "supported": k >= a - 0.01,
        }
    if l is not None and a is not None:
        verdict["hypotheses"]["any_target"] = {
            "question": "does a noise target do as well as the real target?",
            "L": l, "A2": a, "difference": round(a - l, 4),
            "supported": abs(a - l) <= 0.01,
        }
    if m is not None and c is not None:
        verdict["hypotheses"]["capacity"] = {
            "question": "does the matched-size MLM head erase MLM's advantage?",
            "M": m, "C2": c, "difference": round(m - c, 4),
            "supported": m <= c + 0.01,
        }

    if random_mean is not None:
        below = {
            condition: entry["clean"]["mean"]
            for condition, entry in top.items()
            if entry.get("clean", {}).get("mean") is not None
            and random_max is not None
            and entry["clean"]["mean"] < random_max
        }
        verdict["reference"] = {
            "random_mean": random_mean,
            "random_max": random_max,
            "lexical": lexical,
            "below_random_max": below,
            "note": "rank against random_max, not random_mean: the mean is the middle of ten draws",
        }

    OUT.write_text(json.dumps(verdict, indent=1), encoding="utf8")
    print(json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
