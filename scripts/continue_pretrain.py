"""Continue pretraining a released encoder on this project's corpus and budget.

The project's students start from random weights, so every negative result has two possible
causes: the objective, or starting from nothing. This removes the second cause. A released
encoder, already good, is given the same corpus and the same token budget under the same masked-LM
objective, and then probed exactly like a student.

Two arms, and the second one is the control that matters:

  our_data   the artifact as built
  shuffled   the same sentences with their word order destroyed, which keeps the token statistics
             and removes the discourse structure

If ``our_data`` and ``shuffled`` come out the same, the corpus carries no learnable signal beyond
word frequency, and no objective could have succeeded on it.

Usage:
    python scripts/continue_pretrain.py --model google-bert/bert-base-uncased \
        --batches batches.pt --out-dir cpt --token-budget 5000000 --arms our_data,shuffled
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch


def load_batches(path: Path) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, list):
        return payload, {}
    if not isinstance(payload, dict):
        raise ValueError("batch artifact must hold a list or a manifest object")
    batches = payload.get("batches") or payload.get("data")
    if not isinstance(batches, list):
        raise ValueError("batch artifact has no batch list")
    manifest = {k: v for k, v in payload.items() if k != "batches"}
    return batches, manifest


def tokens_per_update(batches: list[dict[str, torch.Tensor]]) -> float:
    counts = [
        int(batch["attention_mask"].sum().item())
        for batch in batches
        if "attention_mask" in batch
    ]
    if not counts:
        raise ValueError("batches carry no attention_mask")
    return sum(counts) / len(counts)


def shuffle_words(batch: dict[str, torch.Tensor], generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Destroy word order inside each example, keeping its token multiset and length."""
    ids = batch["input_ids"].clone()
    mask = batch["attention_mask"].bool()
    for row in range(ids.shape[0]):
        valid = mask[row]
        count = int(valid.sum().item())
        if count < 3:
            continue
        positions = torch.nonzero(valid, as_tuple=False).flatten()
        # keep the first and last positions (CLS/SEP) so the sequence shape stays familiar
        middle = positions[1:-1] if count > 3 else positions
        if len(middle) < 2:
            continue
        permuted = middle[torch.randperm(len(middle), generator=generator)]
        ids[row, middle] = ids[row, permuted]
    batch = dict(batch)
    batch["input_ids"] = ids
    # the mask targets were computed against the original ids, so recompute them below
    batch.pop("prediction_mask", None)
    return batch


def masked_lm_batch(
    batch: dict[str, torch.Tensor],
    tokenizer: Any,
    mask_probability: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick fresh mask positions and build (inputs, attention, labels)."""
    ids = batch["input_ids"]
    attention = batch["attention_mask"].bool()
    special = set(tokenizer.all_special_ids)
    labels = torch.full_like(ids, -100)
    inputs = ids.clone()

    draw = torch.rand(ids.shape, generator=generator)
    choose = (draw < mask_probability) & attention
    for token_id in special:
        choose &= ids != token_id
    labels[choose] = ids[choose]

    replace = torch.rand(ids.shape, generator=generator)
    masked = choose & (replace < 0.8)
    randomed = choose & (replace >= 0.8) & (replace < 0.9)
    inputs[masked] = tokenizer.mask_token_id
    random_tokens = torch.randint(
        len(tokenizer), ids.shape, generator=generator, dtype=ids.dtype
    )
    inputs[randomed] = random_tokens[randomed]
    return inputs, attention, labels, choose


def cosine_with_warmup(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train_arm(
    *,
    model_name: str,
    batches: list[dict[str, torch.Tensor]],
    out_dir: Path,
    token_budget: int,
    seed: int,
    device: torch.device,
    arm: str,
    per_update: float,
    learning_rate: float = 5e-5,
) -> dict[str, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    torch.manual_seed(seed)
    random.seed(seed)
    generator = torch.Generator().manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
    model.train()

    max_updates = max(1, int(round(token_budget / per_update)))
    warmup = max(1, min(200, max_updates // 20))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    arm_dir = out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    step = 0
    losses: list[float] = []
    order = list(range(len(batches)))

    while step < max_updates:
        random.shuffle(order)
        for index in order:
            if step >= max_updates:
                break
            batch = batches[index]
            if arm == "shuffled":
                batch = shuffle_words(batch, generator)

            inputs, attention, labels, chosen = masked_lm_batch(
                batch, tokenizer, 0.15, generator
            )
            if int(chosen.sum().item()) == 0:
                continue
            inputs = inputs.to(device)
            attention = attention.to(device)
            labels = labels.to(device)

            for group in optimizer.param_groups:
                group["lr"] = cosine_with_warmup(step, max_updates, warmup, learning_rate)

            output = model(input_ids=inputs, attention_mask=attention, labels=labels)
            loss = output.loss
            if not torch.isfinite(loss):
                raise SystemExit(f"{arm}: non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            losses.append(float(loss.item()))
            step += 1
            if step % 200 == 0:
                recent = sum(losses[-200:]) / len(losses[-200:])
                print(json.dumps({"arm": arm, "step": step, "of": max_updates,
                                  "loss": round(recent, 4)}), flush=True)

    model.save_pretrained(arm_dir / "model")
    tokenizer.save_pretrained(arm_dir / "model")

    record = {
        "arm": arm,
        "model": model_name,
        "updates": step,
        "max_updates": max_updates,
        "token_budget": token_budget,
        "tokens_per_update": round(per_update, 4),
        "nonpadding_tokens": int(round(step * per_update)),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "mean_last_200": sum(losses[-200:]) / len(losses[-200:]) if losses else None,
        "seconds": round(time.time() - started, 1),
        "seed": seed,
        "learning_rate": learning_rate,
        "model_path": str(arm_dir / "model"),
    }
    (arm_dir / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record), flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google-bert/bert-base-uncased")
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--token-budget", type=int, default=5_000_000)
    parser.add_argument("--arms", default="our_data,shuffled")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    batches, manifest = load_batches(args.batches)
    per_update = tokens_per_update(batches)
    print(json.dumps({"batches": len(batches), "tokens_per_update": round(per_update, 2),
                      "manifest_max_records": manifest.get("max_records")}), flush=True)

    records = []
    for arm in [item.strip() for item in args.arms.split(",") if item.strip()]:
        records.append(train_arm(
            model_name=args.model,
            batches=batches,
            out_dir=args.out_dir,
            token_budget=args.token_budget,
            seed=args.seed,
            device=device,
            arm=arm,
            per_update=per_update,
            learning_rate=args.learning_rate,
        ))

    (args.out_dir / "arms.json").write_text(json.dumps(records, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
