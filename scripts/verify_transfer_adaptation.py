# ruff: noqa: E501
"""Independent verification of the secondary low-label adaptation JSON reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sklearn.metrics import f1_score


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def expected_rows(manifest: dict, task: str, budget: int) -> tuple[list[int], list[int]]:
    probe = manifest["benchmarks"][task]["probe_fit"]
    per_class = 100 if (task == "ag_news" and budget == 400) else (50 if budget == 100 else 200)
    selected_ids, selected_labels = [], []
    counts: dict[int, int] = {}
    for row_id, label in zip(probe["row_ids"], probe["labels"], strict=True):
        if counts.get(label, 0) < per_class:
            counts[label] = counts.get(label, 0) + 1
            selected_ids.append(row_id)
            selected_labels.append(label)
    if any(count != per_class for count in counts.values()) or len(selected_ids) != budget:
        raise ValueError(f"cannot form balanced expected rows for {task} {budget}")
    return selected_ids, selected_labels


def verify(manifest: dict, manifest_path: Path, adapt_dir: Path) -> dict:
    checks = []
    manifest_sha = sha256(manifest_path)

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    files = {}
    summaries = {}
    for task, budget in (("ag_news", 400), ("sst2", 400), ("sst2", 100)):
        path = adapt_dir / f"{task}-{budget}.json"
        check(f"{task}-{budget}.file_exists", path.is_file(), str(path))
        if not path.is_file():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        files[path.name] = sha256(path)
        check(f"{task}-{budget}.completed", doc.get("status") == "completed")
        check(f"{task}-{budget}.not_smoke", doc.get("smoke_only") is False and doc.get("not_a_research_result") is False)
        check(f"{task}-{budget}.task_budget", doc.get("task") == task and doc.get("label_budget") == budget)
        check(f"{task}-{budget}.manifest_hash", doc.get("manifest", {}).get("sha256") == manifest_sha,
              str(doc.get("manifest", {}).get("sha256")))
        disjoint = manifest["benchmarks"][task]["disjointness"]["probe_fit_vs_evaluation"]
        check(f"{task}-{budget}.split_disjoint",
              disjoint.get("split_names_disjoint") is True and disjoint.get("exact_text_intersection") == 0)
        labels = manifest["benchmarks"][task]["evaluation"]["labels"]
        expected_ids, expected_labels = expected_rows(manifest, task, budget)
        runs = doc.get("runs", [])
        starts = sorted({run["start_label"] for run in runs})
        seeds = sorted({run["seed"] for run in runs})
        check(f"{task}-{budget}.complete_grid", len(runs) == 18 and len(starts) == 6 and seeds == [17, 43, 59],
              f"runs={len(runs)} starts={starts} seeds={seeds}")
        check(f"{task}-{budget}.unique_pairs", len({(r["seed"], r["start_label"]) for r in runs}) == len(runs))
        for run in runs:
            prefix = f"{task}-{budget}.{run['start_label']}.s{run['seed']}"
            preds = run.get("predictions")
            check(f"{prefix}.prediction_count", isinstance(preds, list) and len(preds) == len(labels))
            if not isinstance(preds, list) or len(preds) != len(labels):
                continue
            accuracy = sum(int(p) == int(t) for p, t in zip(preds, labels, strict=True)) / len(labels)
            macro_f1 = float(f1_score(labels, preds, average="macro"))
            check(f"{prefix}.accuracy_recomputed", abs(accuracy - run["accuracy"]) < 1e-12,
                  f"{accuracy} vs {run['accuracy']}")
            check(f"{prefix}.macro_f1_recomputed", abs(macro_f1 - run["macro_f1"]) < 1e-12,
                  f"{macro_f1} vs {run['macro_f1']}")
            train_ids = run.get("train_row_ids")
            check(f"{prefix}.train_rows_set", isinstance(train_ids, list) and set(train_ids) == set(expected_ids) and len(train_ids) == budget)
            check(f"{prefix}.train_rows_from_probe_fit", set(expected_ids) <= set(manifest["benchmarks"][task]["probe_fit"]["row_ids"]))
        summaries[f"{task}-{budget}"] = {
            "n_runs": len(runs), "starts": starts, "seeds": seeds,
            "by_start": {
                start: {
                    str(seed): next(r["accuracy"] for r in runs if r["start_label"] == start and r["seed"] == seed)
                    for seed in seeds
                } for start in starts
            },
        }
    failures = [c for c in checks if not c["passed"]]
    return {"schema_version": 1, "status": "passed" if not failures else "failed",
            "checks_run": len(checks), "checks_passed": len(checks) - len(failures),
            "checks_failed": len(failures), "failures": failures, "files_sha256": files, "summaries": summaries}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("results/person1/transfer_eval_manifest.json"))
    parser.add_argument("--adapt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = verify(manifest, args.manifest, args.adapt_dir)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "summaries"}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
