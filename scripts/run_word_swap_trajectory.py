"""Trace A2/C2 from update zero under the original 5M-token schedule on free Kaggle GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from tokenizers import BertWordPieceTokenizer
from transformers import BertTokenizerFast

from scripts.build_batches import make_batches, write_json_atomic
from scripts.probe_word_swap_layers import (
    _code_outcomes,
    _digest,
    _read_task,
    encode_pairs,
    pair_probe,
    split_pairs,
    swap_features,
)
from scripts.run_probe import Split, extract_feature_matrix, probe_features, stratified_indices
from scripts.target_geometry import collect_targets
from src import data
from src.config import ExperimentConfig
from src.evaluate import compute_representation_geometry
from src.masking import MaskResampler
from src.train import StatefulBatchSequence, Trainer, run_batches

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "results" / "person1" / "word_order_task.json"
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
NEWS_REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
VALIDATION_SEED = 17001
VALIDATION_RECORDS = 512
SNAPSHOTS = (128, 1212, 4339, 8679)
RUN_IDS = ("b5000000-s17-a2", "b5000000-s17-c2")
Batch = dict[str, torch.Tensor]


def _geometry(vectors: np.ndarray) -> dict[str, Any]:
    stats = compute_representation_geometry(vectors[:2048])
    return {
        "width": stats["dimension"], "vectors": stats["num_samples"],
        "effective_rank": stats["effective_rank_singular"],
        "mean_dimension_variance": stats["mean_dimension_variance"],
        "dead_dimensions": stats["dead_dimension_count"], "status": stats["status"],
    }


@torch.no_grad()
def validation_measurements(trainer: Trainer, heldout: list[Batch]) -> dict[str, Any]:
    """Keep validation masks and geometry sampling fixed within each recipe."""
    vals = [trainer.validate(batch) for batch in heldout]
    targets = sum(row.targets for row in vals)
    if not targets:
        raise ValueError("Validation has no masked targets")
    trainer.student.eval()
    special = torch.tensor(trainer.config.model.special_token_ids, device=trainer.device)
    clean = []
    for batch in heldout[:8]:
        ids, attn = (batch[key].to(trainer.device) for key in ("input_ids", "attention_mask"))
        hidden = trainer.student(ids, attn).last_hidden_state
        clean.append(hidden[attn & ~torch.isin(ids, special)].cpu().numpy())
    teacher = None
    if trainer.teacher is not None:
        teacher = _geometry(collect_targets(trainer.teacher, trainer.config, heldout, 8,
                                            trainer.device))
    return {"validation": {
        "loss": sum(row.loss * row.targets for row in vals if row.loss is not None) / targets,
        "targets": targets, "batches": len(heldout),
        "student": _geometry(np.concatenate(clean)), "teacher": teacher,
    }}


def capture_series(
    config: ExperimentConfig, batches: list[Batch], *, out: Path, stops: tuple[int, ...],
    observe: Callable[[Trainer], dict[str, Any]], manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Observe a single continuous trainer without restarting its scheduler or mask RNG."""
    if not stops or stops[-1] != config.optimizer.max_updates or not all(
        a < b for a, b in zip((0, *stops[:-1]), stops, strict=True)
    ):
        raise ValueError("Expected ordered positive sample updates through the original horizon")
    out.mkdir(parents=True, exist_ok=False)
    trainer = Trainer(config)
    sequence = StatefulBatchSequence(batches)
    sampler = MaskResampler.from_config(config) if config.mask.resample_in_loop else None
    snapshots = []
    window: list[dict[str, Any]] = []
    for update in (0, *stops):
        if update:
            window = run_batches(
                trainer, sequence, out, segment_updates=update - trainer.counters.updates,
                data_state=sequence.state_dict, data_manifest=manifest,
                remask=None if sampler is None else lambda batch: sampler(dict(batch)),
            )[-128:]
            if trainer.counters.updates != update:
                raise ValueError(f"Training ended before the intended sample at update {update}")
        start = perf_counter()
        stamp = out / f"student-{update:05d}.pt"
        trainer.export_student(stamp)
        with torch.random.fork_rng(devices=[trainer.device.index or 0]
                                   if trainer.device.type == "cuda" else []):
            values = observe(trainer)
        row = {
            **asdict(trainer.counters), "learning_rate": trainer.optimizer.param_groups[0]["lr"],
            "train_loss_last_window": float(np.mean([w["loss"] for w in window
                                                     if w["loss"] is not None]))
            if window else None,
            "student": {"path": stamp.name, "sha256": _digest(stamp)},
            "observation_seconds": perf_counter() - start, **values,
        }
        snapshots.append(row)
        write_json_atomic(out / "series.json", {"snapshots": snapshots})
        print("TRAJECTORY_POINT " + json.dumps({"label": config.objective.label, **row}),
              flush=True)
    return snapshots


def _object_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _file_in(root: Path, basename: str) -> Path:
    paths = list(root.rglob(basename))
    if len(paths) != 1 or not paths[0].is_file():
        raise ValueError(f"Expected one mounted {basename}; found: {paths}")
    return paths[0]


def _read_news(split: str, limit: int) -> Split:
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news", split=split, revision=NEWS_REVISION)
    labels = list(ds["label"])
    idx = stratified_indices(labels, limit, 42)
    selected = ds.select(idx)
    texts, labels = list(selected["text"]), list(selected["label"])
    return texts, labels, {
        "split": split, "rows": len(idx), "indices_sha256": _object_sha(idx),
        "ordered_records_sha256": _object_sha(list(zip(texts, labels, strict=True))),
    }


def _validation_texts() -> list[str]:
    from datasets import load_dataset

    stream = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation",
                          streaming=True, revision=WIKI_REVISION)
    texts = []
    for row in stream:
        if row["text"].strip():
            texts.append(row["text"])
        if len(texts) == VALIDATION_RECORDS:
            return texts
    raise ValueError("WikiText validation split was shorter than expected")


def _main(plan: dict[str, Any], mount: Path, tokenizer_dir: Path, out: Path) -> dict[str, Any]:
    started = perf_counter()
    vocab = tokenizer_dir / "vocab.txt"
    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_dir, local_files_only=True)
    if _digest(vocab) != plan["vocab_sha256"] or tokenizer.vocab_size != 30522:
        raise ValueError("Kaggle tokenizer differs from the frozen endpoint probe")
    if _digest(TASK) != plan["remote_task_sha256"]:
        raise ValueError("Kaggle task differs from the frozen endpoint probe")
    for file, sha in plan["train_code_sha256"].items():
        if _digest(ROOT / file) != sha:
            raise ValueError(f"Training source differs from the original campaign: {file}")
    dataset = plan["swap_split"]
    pairs, _ = _read_task(TASK)
    wp = BertWordPieceTokenizer(str(vocab), lowercase=True)
    encoded, _ = encode_pairs(pairs, wp, max_length=128)
    pair_train, pair_test = split_pairs(encoded, seed=dataset["seed"])
    for key, subset in (("train_ids", pair_train), ("test_ids", pair_test)):
        if [p.pair.pair_id for p in subset] != dataset[key]:
            raise ValueError(f"Split drift in {key}")
    train_texts, train_y, train_meta = _read_news("train", 6000)
    test_texts, test_y, test_meta = _read_news("test", 2000)
    wiki = _validation_texts()
    report: dict[str, Any] = {
        "stage": "single-seed-training-trajectory", "code_commit": plan["code_commit"],
        "code_sha256": _digest(Path(__file__)), "probe_code_sha256": plan["probe_code_sha256"],
        "endpoint_evidence_sha256": plan["endpoint_evidence_sha256"],
        "original_training_commit": plan["original_training_commit"],
        "environment": {"python": sys.version, "torch": str(torch.__version__),
                        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                        "transformers": version("transformers"), "datasets": version("datasets"),
                        "sklearn": version("scikit-learn")},
        "probe": {"swap": {"train_pairs": len(pair_train), "test_pairs": len(pair_test),
                           "task_sha256": plan["task_sha256"],
                           "kaggle_task_sha256": plan["remote_task_sha256"],
                           "test_ids": dataset["test_ids"]},
                  "news": {"train": train_meta, "test": test_meta, "revision": NEWS_REVISION}},
        "validation": {"dataset": "Salesforce/wikitext", "config": "wikitext-103-raw-v1",
                       "revision": WIKI_REVISION, "split": "validation", "records": len(wiki),
                       "ordered_records_sha256": _object_sha(wiki), "mask_seed": VALIDATION_SEED},
        "runs": {},
    }

    def observe(trainer: Trainer, val: list[Batch]) -> dict[str, Any]:
        cfg = trainer.config.model
        device = trainer.device
        state = validation_measurements(trainer, val)
        options = {"max_length": cfg.max_length, "batch_size": 64, "device": device,
                   "special_token_ids": cfg.special_token_ids, "layer_grid": False}
        feature = f"layer_{cfg.layers}_mean"
        matrices = [extract_feature_matrix(trainer.student, tokenizer, split, **options)[feature]
                    for split in (train_texts, test_texts)]
        news = probe_features(matrices[0], np.asarray(train_y), matrices[1], np.asarray(test_y),
                              seed=42)
        swaps = swap_features(trainer.student, pair_train + pair_test, batch_size=64, device=device)
        outcomes = {}
        for mode in ("mean", "site"):
            vec = swaps[f"L{cfg.layers}.{mode}"]
            outcomes[mode] = pair_probe(vec[:len(pair_train)], vec[len(pair_train):])
        return {
            **state, "news_accuracy": news["accuracy"],
            "swap_accuracy": {mode: float(p.mean()) for mode, p in outcomes.items()},
            "swap_outcomes": {mode: _code_outcomes(p) for mode, p in outcomes.items()},
        }

    out.mkdir(parents=True, exist_ok=True)
    for run_id in RUN_IDS:
        original = plan["runs"][run_id]
        cfg = ExperimentConfig.from_dict(original["config"])
        manifest = original["data_manifest"]
        artifact_meta = manifest["batch_artifact"]
        artifact = _file_in(mount, Path(artifact_meta["path"]).name)
        if _digest(artifact) != artifact_meta["sha256"]:
            raise ValueError(f"Wrong file mounted as original training artifact: {artifact}")
        batches = torch.load(artifact, map_location="cpu", weights_only=True)
        if not isinstance(batches, list) or not all(isinstance(batch, dict) for batch in batches):
            raise ValueError("Original training artifact does not contain batches")
        expected = original["counters"]
        ordered_train_sha = hashlib.sha256()
        for batch in batches[:expected["updates"] + expected["skipped_batches"]]:
            ordered_train_sha.update(batch["input_ids"].numpy().tobytes())
            ordered_train_sha.update(batch["attention_mask"].numpy().tobytes())
        sequence_hash = ordered_train_sha.hexdigest()
        if any(prior["ordered_input_ids_and_attention_sha256"] != sequence_hash
               for prior in report["runs"].values()):
            raise ValueError("The two recipes did not use the same ordered training examples")
        heldout, stats = make_batches(
            wiki, data, tokenizer, max_length=cfg.model.max_length, policy=cfg.mask.policy,
            mask_ratio=cfg.mask.ratio, seed=VALIDATION_SEED, batch_size=8,
            mean_span_length=cfg.mask.span_length, max_span_length=cfg.mask.max_span_length,
            corruption=cfg.mask.corruption, shuffle=False,
        )
        snapshots = capture_series(cfg, batches, out=out / cfg.objective.label, stops=SNAPSHOTS,
                                   observe=lambda tr, v=heldout: observe(tr, v), manifest=manifest)
        for k in ("nonpadding_tokens", "updates"):
            if snapshots[-1][k] != expected[k]:
                raise ValueError(f"Rerun {run_id} differs from original training on {k}")
        report["runs"][cfg.objective.label] = {
            "original_run": run_id, "config": cfg.to_dict(),
            "training_artifact_sha256": artifact_meta["sha256"],
            "ordered_input_ids_and_attention_sha256": sequence_hash,
            "fixed_validation_counts": stats,
            "fixed_validation_masks_sha256": _object_sha([
                [batch[k].tolist() for k in ("input_ids", "prediction_mask")] for batch in heldout
            ]),
            "snapshots": snapshots,
        }
        write_json_atomic(out / "trajectory.json", {**report, "status": "partial"})
        del batches
    report.update(status="complete", elapsed_seconds=perf_counter() - started)
    write_json_atomic(out / "trajectory.json", report)
    print("TRAJECTORY_COMPLETE " + json.dumps({k: len(v["snapshots"])
                                               for k, v in report["runs"].items()}), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "mount", "tokenizer-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    available = torch.cuda.is_available()
    print(f"torch={torch.__version__} cuda={torch.version.cuda} available={available}", flush=True)
    if not Path("/kaggle/input").is_dir() or not available:
        raise SystemExit("This training campaign requires a Kaggle GPU; use CPU fixtures in tests")
    print(f"device={torch.cuda.get_device_name(0)}", flush=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        _main(json.loads(args.plan.read_bytes()), args.mount, args.tokenizer_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
