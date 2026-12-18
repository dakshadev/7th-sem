# ruff: noqa: E501
"""Score every main-run student export and the matched-initialisation references.

Each job is one subprocess of the locked evaluator followed by its independent verifier.
Raw prediction files are scratch evidence (large); compact summary rows are produced separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = (
    "ema_span",
    "mlm_span",
    "hybrid_span",
    "distill_random",
    "distill_pretrained",
    "sc_drop",
    "sc_mask",
    "aux_bow",
    "aux_shuffled",
)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--init-exports", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, Path]] = []
    for path in args.init_exports:
        jobs.append((path.stem.replace("_", "-"), path))
    for run_dir in args.run_dirs:
        if not run_dir.is_dir():
            continue
        name = run_dir.name
        if not any(name.startswith(v + "-s") for v in VARIANTS):
            continue
        student = run_dir / "student.pt"
        if not student.is_file():
            continue
        jobs.append((name, student))
    # De-duplicate labels while preserving order.
    seen: set[str] = set()
    unique_jobs = []
    for label, path in jobs:
        if label not in seen:
            seen.add(label)
            unique_jobs.append((label, path))
    print(json.dumps({"jobs": [label for label, _ in unique_jobs]}), flush=True)

    def evaluate(label: str, student: Path) -> dict:
        output_path = args.output_dir / f"{label}.json"
        verify_path = args.output_dir / f"{label}.verification.json"
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_HUB_CACHE"] = str(args.hf_cache)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        log_path = args.output_dir / f"{label}.log"
        if output_path.is_file() and verify_path.is_file():
            try:
                existing = json.loads(output_path.read_text(encoding="utf-8"))
                verification = json.loads(verify_path.read_text(encoding="utf-8"))
                if (verification.get("status") == "passed"
                        and existing.get("student", {}).get("source_sha256") == sha256(student)):
                    return {"label": label, "status": "skipped_verified", "student_sha256": sha256(student)}
            except (json.JSONDecodeError, OSError):
                pass
        with log_path.open("w", encoding="utf-8") as log_handle:
            cmd = [
                args.python, "-E", "-u", "-m", "scripts.evaluate_transfer",
                "--manifest", str(args.manifest), "--data-root", str(args.data_root),
                "--tokenizer-dir", str(args.tokenizer_dir), "--student", str(student),
                "--out", str(output_path), "--device", "cpu",
                "--batch-size", str(args.batch_size),
            ]
            started = time.perf_counter()
            result = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log_handle, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                return {"label": label, "status": "evaluate_failed", "returncode": result.returncode,
                        "seconds": time.perf_counter() - started, "log": str(log_path)}
            verify_cmd = [
                args.python, "-E", "-m", "scripts.verify_transfer_scores",
                "--manifest", str(args.manifest), "--predictions", str(output_path),
                "--scope", "full", "--out", str(verify_path),
            ]
            verify = subprocess.run(verify_cmd, cwd=str(ROOT), env=env, stdout=log_handle, stderr=subprocess.STDOUT)
            status = "verified" if verify.returncode == 0 and output_path.is_file() and verify_path.is_file() else "verify_failed"
            return {"label": label, "status": status, "student_sha256": sha256(student),
                    "run_seconds": time.perf_counter() - started, "log": str(log_path)}

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate, label, student) for label, student in unique_jobs]
        for future in as_completed(futures):
            report = future.result()
            print(json.dumps(report), flush=True)
            if report["status"] not in {"verified", "skipped_verified"}:
                failures.append(report)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
