"""Build the pinned common WikiText training stream for the three-track study.

Reads pinned local Parquet files (no network), removes blank/header/duplicate lines, selects a
deterministic ordered prefix with enough tokens for the budget, writes per-seed compatible batch
artifacts for the A/B trainer, and writes clean base/validation text JSON for the C runner.
No raw corpus text or model weights are written to the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq
import torch
from transformers import BertTokenizerFast

from scripts.build_batches import import_data_module, make_batches, write_json_atomic


def file_sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def is_usable_line(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    if text.startswith(" = ") and text.endswith(" = "):
        return None
    return text


def read_selected_train(
    parquets: list[Path], tokenizer: BertTokenizerFast, max_length: int, pool_tokens: int
) -> tuple[list[str], list[int], list[int]]:
    """Return ordered texts, source row ids, and nonpadding token counts (CLS/SEP included)."""
    texts: list[str] = []
    row_ids: list[int] = []
    counts: list[int] = []
    seen: set[str] = set()
    total = 0
    row_offset = 0
    for path in parquets:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=4096, columns=["text"]):
            for raw in batch.column("text").to_pylist():
                row_offset += 1
                text = is_usable_line(raw if isinstance(raw, str) else "")
                if text is None or text in seen:
                    continue
                seen.add(text)
                encoded = tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    max_length=max_length,
                    truncation=True,
                )
                count = len(encoded)
                texts.append(text)
                row_ids.append(row_offset - 1)
                counts.append(count)
                total += count
                if total >= pool_tokens:
                    return texts, row_ids, counts
    if total < pool_tokens:
        raise ValueError(f"only {total} tokens available from pinned train parquets")
    raise AssertionError("unreachable")


def read_validation(
    parquet: Path, tokenizer: BertTokenizerFast, max_length: int, rows: int
) -> tuple[list[str], list[int], list[int]]:
    texts: list[str] = []
    ids: list[int] = []
    counts: list[int] = []
    seen: set[str] = set()
    offset = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=512, columns=["text"]):
        for raw in batch.column("text").to_pylist():
            offset += 1
            text = is_usable_line(raw if isinstance(raw, str) else "")
            if text is None or text in seen:
                continue
            seen.add(text)
            ids.append(offset - 1)
            texts.append(text)
            counts.append(
                len(
                    tokenizer.encode(
                        text, add_special_tokens=True, max_length=max_length, truncation=True
                    )
                )
            )
            if len(texts) >= rows:
                return texts, ids, counts
    if len(texts) < rows:
        raise ValueError(f"only {len(texts)} usable validation rows available")
    raise AssertionError("unreachable")


def build_seed(
    texts: list[str],
    tokenizer: Any,
    seed: int,
    out_dir: Path,
    max_length: int,
    batch_size: int,
    policy: str,
    ratio: float,
    mean_span: int,
    max_span: int,
    corruption: str,
    source_meta: dict[str, Any],
) -> dict[str, Any]:
    data_module = import_data_module()
    batches, counts = make_batches(
        texts,
        data_module,
        tokenizer,
        max_length=max_length,
        policy=policy,
        mask_ratio=ratio,
        seed=seed,
        batch_size=batch_size,
        mean_span_length=mean_span,
        max_span_length=max_span,
        corruption=corruption,
        shuffle=False,
    )
    destination = out_dir / "batches.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(batches, temporary)
    temporary.replace(destination)
    manifest_path = destination.with_suffix(".manifest.json")
    manifest = {
        "schema_version": 1,
        "produced_by": "scripts/build_transfer_stream.py",
        "artifact": {
            "path": str(destination),
            "sha256": file_sha(destination),
            "bytes": destination.stat().st_size,
        },
        "source": source_meta,
        "tokenizer": {
            "id": source_meta["tokenizer_id"],
            "vocab_size": int(tokenizer.vocab_size),
            "special_token_ids": [int(x) for x in tokenizer.all_special_ids],
        },
        "masking": {
            "policy": policy,
            "ratio": ratio,
            "seed": seed,
            "mean_span_length": mean_span,
            "max_span_length": max_span,
            "corruption": corruption,
            "sampler": "src.data.process_single_text",
        },
        "batch_size": batch_size,
        "max_length": max_length,
        "counts": counts,
        "shuffle": {"enabled": False, "base_order_sha256": source_meta["base_order_sha256"]},
        "limitations": [
            "Common base order across seeds; masks use the run seed.",
            "All lines are truncated to max_length or padded to it by the dataset module.",
        ],
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--budget-tokens", type=int, default=5_000_000)
    parser.add_argument("--pool-tokens", type=int, default=6_500_000)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--policy", default="span")
    parser.add_argument("--ratio", type=float, default=0.15)
    parser.add_argument("--mean-span", type=int, default=3)
    parser.add_argument("--max-span", type=int, default=5)
    parser.add_argument("--corruption", default="mask")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 59])
    parser.add_argument("--validation-rows", type=int, default=512)
    args = parser.parse_args(argv)
    if args.budget_tokens < 1 or args.pool_tokens <= args.budget_tokens:
        parser.error("pool-tokens must exceed budget-tokens")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = BertTokenizerFast.from_pretrained(str(args.tokenizer), local_files_only=True)
    if tokenizer.vocab_size != 30_522 or tokenizer.mask_token_id != 103:
        raise ValueError("unexpected BERT tokenizer configuration")
    train_files = [
        args.dataset_dir / "wikitext-103-raw-v1" / "train-00000-of-00002.parquet",
        args.dataset_dir / "wikitext-103-raw-v1" / "train-00001-of-00002.parquet",
    ]
    # Accept flattened layout used by the download helper as well.
    if not all(p.is_file() for p in train_files):
        train_files = [
            args.dataset_dir / "wikitext" / "train-00000.parquet",
            args.dataset_dir / "wikitext" / "train-00001.parquet",
        ]
    if not all(p.is_file() for p in train_files):
        raise FileNotFoundError(f"missing pinned train parquets: {train_files}")
    val_file = args.dataset_dir / "wikitext" / "validation.parquet"
    if not val_file.is_file():
        val_file = args.dataset_dir / "wikitext-103-raw-v1" / "validation-00000-of-00001.parquet"
    started = time.perf_counter()
    texts, row_ids, counts = read_selected_train(
        train_files, tokenizer, args.max_length, args.pool_tokens
    )
    val_texts, val_ids, val_counts = read_validation(
        val_file, tokenizer, args.max_length, args.validation_rows
    )
    base_texts_path = args.out_dir / "base_texts.json"
    write_json_atomic(base_texts_path, {"texts": texts, "row_ids": row_ids, "token_counts": counts})
    validation_path = args.out_dir / "validation_texts.json"
    write_json_atomic(
        validation_path, {"texts": val_texts, "row_ids": val_ids, "token_counts": val_counts}
    )
    base_order_sha = canonical_sha({"row_ids": row_ids, "texts": texts})
    source_meta = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "dataset_files": [{"path": str(p), "sha256": file_sha(p)} for p in train_files],
        "validation_file_sha256": file_sha(val_file),
        "tokenizer_id": "google-bert/bert-base-uncased",
        "tokenizer_revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
        "tokenizer_files": {
            p.name: file_sha(p) for p in sorted(args.tokenizer.glob("*")) if p.is_file()
        },
        "filter": "strip; drop empty, WikiText heading lines, and exact duplicate texts",
        "base_order_sha256": base_order_sha,
        "selected_rows": len(texts),
        "selected_tokens_CLS_SEP_included": sum(counts),
        "validation_rows": len(val_texts),
        "validation_tokens_CLS_SEP_included": sum(val_counts),
    }
    # Keep the full ordered row manifest for reproduction; do not publish raw text.
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "prepared",
        "producer": "scripts/build_transfer_stream.py",
        "time_seconds": None,
        "source": source_meta,
        "row_ids": row_ids,
        "token_counts": counts,
        "budget_tokens": args.budget_tokens,
        "pool_tokens": args.pool_tokens,
        "policy": args.policy,
        "ratio": args.ratio,
        "base_texts_sha256": canonical_sha({"texts": texts}),
        "validation_texts_sha256": canonical_sha({"texts": val_texts}),
        "seeds": {},
    }
    for seed in args.seeds:
        seed_dir = args.out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base_texts_path, seed_dir / "base_texts.json")
        manifest["seeds"][str(seed)] = build_seed(
            texts,
            tokenizer,
            seed,
            seed_dir,
            args.max_length,
            args.batch_size,
            args.policy,
            args.ratio,
            args.mean_span,
            args.max_span,
            args.corruption,
            source_meta,
        )
    manifest["time_seconds"] = time.perf_counter() - started
    manifest["status"] = "completed"
    manifest["batch_artifact_dir"] = str(args.out_dir)
    write_json_atomic(args.manifest, manifest)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "selected_rows": len(texts),
                "selected_tokens": sum(counts),
                "validation_rows": len(val_texts),
                "seeds": args.seeds,
                "time_seconds": manifest["time_seconds"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
