"""Package a private Kaggle cell from checked endpoint evidence and original run manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/dakshadev/7th-sem.git"
BASE = "0e5ec4aa67f87da0b4fc0d433b63bc78caa2ccb2"
ORIGINAL = "c31317cd23e302f22706a302c4647ac005bfed39"
PARENT_KERNEL = "dakshasubramanya/7th-sem-why-campaign"
KERNEL = "dakshasubramanya/7th-sem-training-trajectory"
TASK = "results/person1/word_order_task.json"
FILES = ("scripts/probe_word_swap_layers.py", "scripts/run_word_swap_trajectory.py")
RUN_IDS = ("b5000000-s17-a2", "b5000000-s17-c2")
CORE = ("src/config.py", "src/data.py", "src/model.py", "src/train.py", "src/objectives.py",
        "src/masking.py", "src/evaluate.py")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _git_blob(name: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{BASE}:{name}"], cwd=ROOT)


def task_hashes(task: bytes, cloud: bytes, archived: str) -> tuple[str, str]:
    """Match the frozen input on clones using either Git checkout newline convention."""
    lf = task.replace(b"\r\n", b"\n")
    if lf != cloud.replace(b"\r\n", b"\n"):
        raise ValueError("The Git task blob and locally probed task differ beyond line endings")
    if archived not in {_sha(lf), _sha(lf.replace(b"\n", b"\r\n"))}:
        raise ValueError("The archived task digest does not match either checkout format")
    return archived, _sha(cloud)


def _plan(endpoint: Path, metadata: Path) -> dict[str, Any]:
    raw = endpoint.read_bytes()
    evidence = json.loads(raw)
    if (evidence["stage"] != "saved-checkpoint-probe" or len(evidence["runs"]) != 8
            or set(evidence["primary_final_layer"]) != {"A2", "C2"}):
        raise ValueError("Need the full matched endpoint probe first")
    minimum = evidence["rules"]["min_gain_each_seed"]
    if any(min(row["by_seed"]) >= minimum and row["interval"][0] > 0
           for tier in evidence["gains_vs_matched_init"].values() for row in tier.values()):
        raise ValueError("A reliable gain was observed; do not launch the conditional trajectory")
    data = evidence["dataset"]
    train_ids, test_ids = set(data["train_ids"]), set(data["test_ids"])
    if not train_ids or not test_ids or train_ids & test_ids:
        raise ValueError("Endpoint split is empty or overlapping")
    archive_sha, cloud_sha = task_hashes(
        (ROOT / TASK).read_bytes(), _git_blob(TASK), evidence["source"]["task_sha256"],
    )
    probe_sha = _sha((ROOT / FILES[0]).read_bytes())
    if probe_sha != evidence["code_sha256"]:
        raise ValueError("The current paired readout differs from the one that produced the result")
    code = {name: _sha(_git_blob(name)) for name in CORE}
    arms: dict[str, Any] = {}
    for run in RUN_IDS:
        older = json.loads((metadata / "runs" / run / "metadata.json").read_bytes())
        expected = evidence["runs"][run]
        if (older["git_commit"] != ORIGINAL or older["dirty"]
                or not older["config"]["mask"]["resample_in_loop"]
                or older["config"]["run"]["seed"] != 17
                or older["config"]["optimizer"]["max_updates"] != 8679
                or any(older["source"]["files"][k] != v for k, v in code.items())
                or any(older["counters"][k] != expected[k]
                       for k in ("updates", "nonpadding_tokens"))):
            raise ValueError(f"Original run provenance mismatch: {run}")
        if older["data_manifest"]["external"]["source"]["split"] != "train":
            raise ValueError(f"Training artifact is not from the train split: {run}")
        arms[run] = {k: older[k] for k in ("config", "counters", "data_manifest")}
    return {
        "code_commit": BASE, "original_training_commit": ORIGINAL, "train_code_sha256": code,
        "probe_code_sha256": probe_sha, "endpoint_evidence_sha256": _sha(raw),
        "vocab_sha256": evidence["source"]["vocab_sha256"], "task_sha256": archive_sha,
        "remote_task_sha256": cloud_sha,
        "swap_split": {k: data[k] for k in ("seed", "train_ids", "test_ids")}, "runs": arms,
    }


def package(out: Path, endpoint: Path, metadata: Path) -> None:
    plan = _plan(endpoint, metadata)
    sources = {name: (ROOT / name).read_bytes().decode("utf-8") for name in FILES}
    header = "# Private bounded trajectory; exact inputs validated by the runner.\n"
    trailer = '''
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

print(f"torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}",
      flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("Free Kaggle GPU was requested, but no CUDA device is present")
print(torch.cuda.get_device_name(0), flush=True)

from huggingface_hub import snapshot_download

mount = Path("/kaggle/input/notebooks") / PARENT_KERNEL
if not mount.is_dir():
    matches = [p for p in Path("/kaggle/input").rglob("7th-sem-why-campaign") if p.is_dir()]
    if len(matches) != 1:
        raise RuntimeError(f"Original Kaggle output mount was not found: {matches}")
    mount = matches[0]
print(f"Training input: {mount}", flush=True)
for name in ("batches-A2.pt", "batches-C2.pt"):
    matches = list(mount.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one mounted {name}, got {matches}")
    print(matches[0], matches[0].stat().st_size, flush=True)

tokenizer = snapshot_download(
    "google-bert/bert-base-uncased", revision="86b5e0934494bd15c9632b12f734a8a67f723594",
    allow_patterns=["vocab.txt", "tokenizer.json", "tokenizer_config.json", "config.json"],
)
with tempfile.TemporaryDirectory(prefix="word-swap-trajectory-") as temporary:
    root = Path(temporary)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "fetch", "-q", "--depth=1", REPOSITORY, BASE], cwd=root, check=True)
    subprocess.run(["git", "-c", "advice.detachedHead=false", "checkout", "-q", BASE],
                   cwd=root, check=True)
    for name, text in SOURCES.items():
        (root / name).write_bytes(text.encode("utf-8"))
    (root / "trajectory_plan.json").write_text(PLAN, encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "scripts.run_word_swap_trajectory", "--plan", "trajectory_plan.json",
        "--mount", str(mount), "--tokenizer-dir", tokenizer, "--out", "/kaggle/working/trajectory",
    ], cwd=root, check=True)
'''
    declarations = {"SOURCES": sources, "REPOSITORY": REPOSITORY, "BASE": BASE,
                    "PARENT_KERNEL": PARENT_KERNEL, "PLAN": json.dumps(plan)}
    payload = header + "\n".join(f"{name} = {value!r}" for name, value in declarations.items())
    payload += "\n" + trailer
    compile(payload, "script.py", "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "script.py").write_text(payload, encoding="utf-8", newline="\n")
    props = {"id": KERNEL, "title": "7th sem training trajectory", "code_file": "script.py",
             "language": "python", "kernel_type": "script", "is_private": True,
             "enable_gpu": True, "enable_internet": True, "dataset_sources": [],
             "competition_sources": [], "kernel_sources": [PARENT_KERNEL]}
    (out / "kernel-metadata.json").write_text(json.dumps(props, indent=2) + "\n", encoding="utf-8")
    print(f"Validated A2/C2 plan and packaged private GPU kernel at {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--endpoint", type=Path,
                        default=ROOT / "results" / "person1" / "word_swap_layers.json")
    args = parser.parse_args()
    package(args.out, args.endpoint, args.metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
