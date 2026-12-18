"""Run the three-track matrix sequentially or with a bounded number of local workers.

The script is a thin orchestration layer over the existing runners. It never rewrites results:
each run directory is inspectable, completed runs are skipped on restart, and interrupted
runs are resumed from their checkpoint when the runner supports it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AB_VARIANTS = (
    "ema_span",
    "mlm_span",
    "hybrid_span",
    "distill_random",
    "distill_pretrained",
    "aux_bow",
    "aux_shuffled",
)
C_VARIANTS = ("sc_drop", "sc_mask")
ALL_VARIANTS = AB_VARIANTS + C_VARIANTS


def is_complete(out: Path, variant: str) -> bool:
    if variant in C_VARIANTS:
        metadata = out / "metadata.json"
        if not metadata.is_file() or not (out / "student.pt").is_file():
            return False
        data = json.loads(metadata.read_text())
        return (
            data.get("lifecycle", {}).get("status") == "completed"
            and data.get("lifecycle", {}).get("stop_reason") == "budget"
        )
    pilot = out / "pilot.json"
    if not pilot.is_file() or not (out / "student.pt").is_file():
        return False
    data = json.loads(pilot.read_text())
    return data.get("status") == "completed" and data.get("stop_reason") == "budget"


def run_one(
    variant: str,
    seed: int,
    *,
    python: str,
    stream_dir: Path,
    output_root: Path,
    token_budget: int,
    build_dir: Path,
    hf_cache: Path,
) -> dict:
    out = output_root / f"{variant}-s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if is_complete(out, variant):
        return {"variant": variant, "seed": seed, "status": "skipped_complete", "output": str(out)}
    env = os.environ.copy()
    env["HF_HUB_CACHE"] = str(hf_cache)
    env["HF_HUB_OFFLINE"] = "1"
    log_path = out / "run.log"
    if variant in C_VARIANTS:
        config = ROOT / "configs" / f"{variant}.json"
        command = [
            python, "-E", "-u", "-m", "scripts.run_contrastive",
            "--config", str(config),
            "--offline-fixture", str(stream_dir / "base_texts.json"),
            "--tokenizer", str(build_dir / "bert"),
            "--local-files-only", "--device", "cuda",
            "--output", str(out), "--token-budget", str(token_budget),
            "--max-updates", "100000", "--seed", str(seed),
        ]
        checkpoint = out / "checkpoint.pt"
        if checkpoint.is_file():
            command += ["--resume", str(checkpoint)]
    else:
        command = [
            python, "-E", "-u", "-m", "scripts.run_pilot",
            "--variant", variant, "--device", "cuda",
            "--batches", str(stream_dir / f"seed_{seed}" / "batches.pt"),
            "--output", str(out), "--max-updates", "100000",
            "--max-tokens", str(token_budget), "--seed", str(seed),
        ]
        checkpoint = out / "checkpoint.pt"
        if checkpoint.is_file():
            command += ["--resume", str(checkpoint)]
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT
        )
    status = "completed" if result.returncode == 0 and is_complete(out, variant) else "failed"
    return {
        "variant": variant, "seed": seed, "status": status, "returncode": result.returncode,
        "output": str(out), "seconds": time.perf_counter() - started, "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, help="GPU Python interpreter")
    parser.add_argument("--stream-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=list(ALL_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 43, 59])
    parser.add_argument("--token-budget", type=int, default=5_000_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    jobs = [(variant, seed) for variant in args.variants for seed in args.seeds]
    if args.dry_run:
        print(json.dumps({"jobs": [{"variant": v, "seed": s} for v, s in jobs]}))
        return 0
    args.output_root.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                run_one, variant, seed, python=args.python, stream_dir=args.stream_dir,
                output_root=args.output_root, token_budget=args.token_budget,
                build_dir=args.build_dir, hf_cache=args.hf_cache,
            )
            for variant, seed in jobs
        ]
        for future in as_completed(futures):
            report = future.result()
            print(json.dumps(report), flush=True)
            if report["status"] == "failed":
                failures.append(report)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
