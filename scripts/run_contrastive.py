"""Train Track C sentence-contrastive arms (SC-DROP / SC-MASK) on CPU or GPU.

Sources: an ordered offline JSON text fixture, streaming WikiText rows, or an existing
tokenized batch artifact (list[dict] with input_ids/attention_mask). The runner builds the
common ordered base-span stream, removes exact duplicates, packs logical batches of 32 base
spans (repacking a partial tail) and runs one symmetric two-view loss per logical batch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.config import ExperimentConfig, load_config
from src.contrastive import ContrastiveTrainer
from src.contrastive_data import (
    StatefulLogicalBatchStream,
    build_stream_manifest,
    examples_from_artifact,
    examples_from_texts,
    pack_logical_batches,
    remove_exact_duplicates,
    stream_sha256,
)
from src.train import _source_fingerprint


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, cwd=repo_root()
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def dirty_tree() -> bool:
    try:
        return bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
                cwd=repo_root(),
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return False


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_fixture_texts(path: str | Path) -> list[str]:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(value, dict):
        if isinstance(value.get("texts"), list):
            value = value["texts"]
        elif isinstance(value.get("records"), list):
            value = [
                item.get("text") if isinstance(item, dict) else item for item in value["records"]
            ]
        elif isinstance(value.get("data"), list):
            value = value["data"]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("offline fixture must be a JSON list of strings or texts/records/data")
    return value


def load_streaming_texts(
    dataset: str, config_name: str, split: str, max_records: int
) -> tuple[list[str], dict[str, Any]]:
    if any(separator in split for separator in (",", "+")):
        raise ValueError("exactly one split may be read")
    from datasets import load_dataset

    stream = load_dataset(dataset, config_name, split=split, streaming=True)
    texts: list[str] = []
    seen = 0
    scan_limit = max(max_records * 20, max_records + 100)
    for row in stream:
        seen += 1
        if not isinstance(row, dict) or "text" not in row:
            raise ValueError("dataset rows must contain a 'text' field")
        text = row["text"]
        if isinstance(text, str) and text.strip():
            texts.append(text)
            if len(texts) >= max_records:
                break
        if seen >= scan_limit:
            break
    return texts, {
        "kind": "datasets-streaming",
        "dataset": dataset,
        "config": config_name,
        "split": split,
        "requested_max_records": max_records,
        "seen_rows": seen,
        "revision": "not_pinned_by_streaming_loader",
    }


def load_tokenizer(tokenizer_name: str, local_files_only: bool) -> Any:
    from transformers import BertTokenizerFast

    return BertTokenizerFast.from_pretrained(tokenizer_name, local_files_only=local_files_only)


def apply_overrides(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    model = config.model
    optimizer = config.optimizer
    run = config.run
    contrastive = config.contrastive
    if args.max_length is not None:
        if args.max_length < 4:
            raise ValueError("--max-length must be at least 4")
        model = replace(model, max_length=args.max_length)
    if args.max_updates is not None:
        if args.max_updates < 1:
            raise ValueError("--max-updates must be positive")
        warmup = min(optimizer.warmup_updates, args.max_updates)
        optimizer = replace(optimizer, max_updates=args.max_updates, warmup_updates=warmup)
    if args.token_budget is not None:
        if args.token_budget < 1:
            raise ValueError("--token-budget must be positive")
        run = replace(run, token_budget=args.token_budget)
    if args.logical_batch_size is not None:
        if args.logical_batch_size < 2:
            raise ValueError("--logical-batch-size must be at least 2")
        contrastive = replace(contrastive, logical_batch_size=args.logical_batch_size)
    if args.device is not None:
        run = replace(run, device=args.device)
    return replace(
        config,
        model=model,
        optimizer=optimizer,
        run=run,
        contrastive=contrastive,
    )


def assert_device(device: torch.device) -> dict[str, Any]:
    report = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "requested_device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    print(
        f"device={device} torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"device_name={report['device_name']}",
        flush=True,
    )
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        report["device_name"] = torch.cuda.get_device_name(device)
    return report


def build_data(
    args: argparse.Namespace, config: ExperimentConfig
) -> tuple[list[Any], dict[str, Any]]:
    special_ids = tuple(int(item) for item in config.model.special_token_ids)
    if args.artifact:
        examples, source = examples_from_artifact(args.artifact, special_token_ids=special_ids)
        source["kind"] = "tokenized-artifact"
        tokenizer_meta: dict[str, Any] = {"id": "artifact-provided", "revision": "not_applicable"}
    else:
        if args.offline_fixture:
            texts = load_fixture_texts(args.offline_fixture)
            if args.max_records is not None:
                texts = texts[: args.max_records]
            source = {
                "kind": "offline-fixture",
                "fixture": str(args.offline_fixture),
                "fixture_sha256": hashlib.sha256(
                    Path(args.offline_fixture).read_bytes()
                ).hexdigest(),
                "requested_max_records": args.max_records,
            }
        else:
            texts, source = load_streaming_texts(
                args.dataset, args.config_name, args.split, args.max_records
            )
        tokenizer = load_tokenizer(args.tokenizer, args.local_files_only)
        examples, token_stats = examples_from_texts(
            texts,
            tokenizer,
            max_length=config.model.max_length,
            special_token_ids=special_ids,
        )
        source.update(token_stats)
        tokenizer_meta = {
            "id": args.tokenizer,
            "vocab_size": int(tokenizer.vocab_size),
            "mask_token_id": int(tokenizer.mask_token_id),
            "special_token_ids": [int(item) for item in tokenizer.all_special_ids],
        }
        source["source_texts_count"] = len(texts)

    ordered_hash = stream_sha256(examples)
    unique, dedupe_stats = remove_exact_duplicates(examples)
    batches, audit = pack_logical_batches(
        unique,
        batch_size=config.contrastive.logical_batch_size,
        pad_token_id=config.model.pad_token_id,
    )
    manifest = build_stream_manifest(
        unique,
        ordered_sha256=ordered_hash,
        source_stats={**source, **dedupe_stats},
    )
    manifest["tokenizer"] = tokenizer_meta
    manifest["batching"] = audit
    manifest["max_length"] = config.model.max_length
    manifest["arm"] = config.contrastive.arm
    return batches, manifest


def run_experiment(
    config: ExperimentConfig,
    batches: list[Any],
    manifest: dict[str, Any],
    output_dir: str | Path,
    *,
    resume: str | None = None,
    segment_updates: int | None = None,
) -> dict[str, Any]:
    if segment_updates is not None and segment_updates <= 0:
        raise ValueError("segment_updates must be positive")
    device = torch.device(config.run.device)
    device_report = assert_device(device)
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    metadata_path = path / "metadata.json"
    checkpoint_path = path / "checkpoint.pt"
    stream = StatefulLogicalBatchStream(batches)
    trainer = ContrastiveTrainer(config, device=device)
    if resume:
        data_state = trainer.load_checkpoint(resume)
        if data_state is not None:
            stream.load_state_dict(data_state)

    started_segment, initial_updates = time.perf_counter(), trainer.counters.updates
    device_hash = hashlib.sha256(str(device).encode()).hexdigest()[:8]
    record: dict[str, Any] = {
        "run_id": f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{device_hash}",
        "started_at": datetime.now(UTC).isoformat(),
        "config": config.to_dict(),
        "git_commit": git_commit(),
        "dirty": dirty_tree(),
        "source": _source_fingerprint(),
        "python": sys.version,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "hardware": device_report["device_name"],
        "precision": "fp32 (cosine logits explicitly FP32)",
        "token_counting": (
            "nonpadding base-span tokens (attention_mask sum) presented per logical batch, "
            "counted once over the base spans (two views encode the same spans); view masks, "
            "pooled positions and active spans logged separately"
        ),
        "data_manifest": manifest,
        "lifecycle": {"status": "running", "stop_reason": None},
    }
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        record["run_id"] = previous.get("run_id", record["run_id"])
        record["segments"] = [*previous.get("segments", []), previous.get("lifecycle", {})]
    else:
        record["segments"] = []
    _atomic_json(metadata_path, record)
    rows: list[dict[str, Any]] = []
    stop_reason = "exhausted"
    try:
        with (path / "metrics.jsonl").open("a", encoding="utf-8") as log:
            iterator = iter(stream)
            while True:
                if trainer.counters.updates >= config.optimizer.max_updates:
                    stop_reason = "complete"
                    break
                if trainer.counters.nonpadding_tokens >= config.run.token_budget:
                    stop_reason = "budget"
                    break
                if (
                    segment_updates is not None
                    and trainer.counters.updates - initial_updates >= segment_updates
                ):
                    stop_reason = "interrupted"
                    break
                batch = next(iterator)
                epoch_position = stream.state_dict()
                started = time.perf_counter()
                result = trainer.step(batch)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                stream.commit()
                trainer.counters.training_seconds += elapsed
                row = {
                    "split": "train",
                    "step": trainer.counters.updates,
                    "epoch": epoch_position["epoch"],
                    "batch_position": epoch_position["position"],
                    **asdict(result),
                    "elapsed_seconds": elapsed,
                    "cumulative_training_seconds": trainer.counters.training_seconds,
                }
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if (
                    result.updated
                    and trainer.counters.updates % config.run.checkpoint_every_updates == 0
                ):
                    trainer.save_checkpoint(checkpoint_path, stream.state_dict())
    except KeyboardInterrupt:
        trainer.save_checkpoint(checkpoint_path, stream.state_dict())
        record.update(
            {
                "completed_at": datetime.now(UTC).isoformat(),
                "counters": asdict(trainer.counters),
                "lifecycle": {"status": "interrupted", "stop_reason": "interrupted"},
            }
        )
        _atomic_json(metadata_path, record)
        raise
    except BaseException as error:
        trainer.save_checkpoint(checkpoint_path, stream.state_dict())
        record.update(
            {
                "completed_at": datetime.now(UTC).isoformat(),
                "counters": asdict(trainer.counters),
                "exception": repr(error),
                "lifecycle": {"status": "failed", "stop_reason": "failed"},
            }
        )
        _atomic_json(metadata_path, record)
        raise
    trainer.save_checkpoint(checkpoint_path, stream.state_dict())
    student_path = path / "student.pt"
    trainer.export_student(student_path)
    record.update(
        {
            "completed_at": datetime.now(UTC).isoformat(),
            "segment_seconds": time.perf_counter() - started_segment,
            "counters": asdict(trainer.counters),
            "outputs": {
                "checkpoint": str(checkpoint_path),
                "metrics": str(path / "metrics.jsonl"),
                "student_export": str(student_path),
                "student_export_sha256": hashlib.sha256(student_path.read_bytes()).hexdigest(),
            },
            "lifecycle": {
                "status": "completed"
                if stop_reason in {"complete", "budget", "exhausted"}
                else "interrupted",
                "stop_reason": stop_reason,
            },
        }
    )
    _atomic_json(metadata_path, record)
    return {
        "run_id": record["run_id"],
        "stop_reason": stop_reason,
        "updates": trainer.counters.updates,
        "first_loss": rows[0]["loss"] if rows else None,
        "last_loss": rows[-1]["loss"] if rows else None,
        "rows": len(rows),
        "counters": asdict(trainer.counters),
        "student_export": str(student_path),
        "student_export_sha256": record["outputs"]["student_export_sha256"],
        "data_manifest": manifest,
        "device": device_report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an SC-DROP or SC-MASK contrastive arm.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    parser.add_argument("--resume")
    parser.add_argument("--segment-updates", type=int)
    parser.add_argument("--artifact", help="existing tokenized batch artifact (.pt)")
    parser.add_argument("--offline-fixture", help="JSON text fixture path")
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--config-name", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-records", type=int, default=500)
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--token-budget", type=int)
    parser.add_argument("--logical-batch-size", type=int)
    parser.add_argument("--seed", type=int)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.artifact and args.offline_fixture:
        raise ValueError("choose either --artifact or --offline-fixture, not both")
    if args.max_records < 1:
        raise ValueError("--max-records must be positive")
    config = apply_overrides(load_config(args.config), args)
    if args.seed is not None:
        config = replace(config, run=replace(config.run, seed=args.seed))
    batches, manifest = build_data(args, config)
    output = args.output or config.run.output_dir
    summary = run_experiment(
        config,
        batches,
        manifest,
        output,
        resume=args.resume,
        segment_updates=args.segment_updates,
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
