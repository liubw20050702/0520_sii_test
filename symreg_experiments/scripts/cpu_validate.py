#!/usr/bin/env python3
"""CPU validation for generated JSONL files and Slime SFT data flow."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from symreg.reward import extract_expression, score_expression


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_schema(rows: list[dict], expect_assistant: bool) -> None:
    errors = []
    for i, row in enumerate(rows):
        messages = row.get("messages")
        if not isinstance(messages, list):
            errors.append((i, "messages is not a list"))
            continue
        expected_len = 2 if expect_assistant else 1
        if len(messages) != expected_len:
            errors.append((i, f"expected {expected_len} messages, got {len(messages)}"))
        if messages[0].get("role") != "user":
            errors.append((i, "first role is not user"))
        if "<image>" not in messages[0].get("content", ""):
            errors.append((i, "missing <image> placeholder"))
        if expect_assistant and messages[1].get("role") != "assistant":
            errors.append((i, "second role is not assistant"))
        if not row.get("tools"):
            errors.append((i, "missing tools"))
        for image in row.get("images") or []:
            if not Path(image).exists():
                errors.append((i, f"missing image {image}"))
        if not row.get("metadata", {}).get("test_points"):
            errors.append((i, "missing metadata.test_points"))
    if errors:
        raise SystemExit(f"schema errors: {errors[:10]}")


def validate_teacher_rewards(sft_rows: list[dict]) -> None:
    scores = []
    for row in sft_rows:
        expr = extract_expression(row["messages"][1]["content"])
        info = score_expression(expr, row["metadata"]["test_points"])
        scores.append(info["score"])
    print(f"teacher_acc@0.99={sum(scores) / max(len(scores), 1):.4f}")
    if sum(scores) != len(scores):
        raise SystemExit("teacher tool calls do not reproduce all labels")


def slime_sft_check(sft_path: Path, model_path: Path) -> None:
    from slime.utils.data import Dataset
    from slime.utils.mask_utils import MultiTurnLossMaskGenerator
    from slime.utils.processing_utils import load_processor, load_tokenizer

    tokenizer = load_tokenizer(str(model_path), trust_remote_code=True, local_files_only=True)
    processor = load_processor(str(model_path), trust_remote_code=True, local_files_only=True)
    dataset = Dataset(
        str(sft_path),
        tokenizer=tokenizer,
        processor=processor,
        max_length=None,
        prompt_key="messages",
        multimodal_keys={"image": "images"},
        tool_key="tools",
        apply_chat_template=False,
    )
    generator = MultiTurnLossMaskGenerator(tokenizer, tokenizer_type="qwen3")
    lengths = []
    loss_lengths = []
    for sample in dataset.origin_samples:
        token_ids, loss_mask = generator.get_loss_mask(sample.prompt, tools=sample.metadata.get("tools"))
        lengths.append(len(token_ids))
        loss_lengths.append(sum(loss_mask))
    print(f"slime_dataset_len={len(dataset.origin_samples)}")
    print(f"token_len min/mean/max={min(lengths)}/{statistics.mean(lengths):.2f}/{max(lengths)}")
    print(f"loss_len min/mean/max={min(loss_lengths)}/{statistics.mean(loss_lengths):.2f}/{max(loss_lengths)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args()

    sft_rows = load_jsonl(args.data_dir / "sft_train.jsonl")
    rl_rows = load_jsonl(args.data_dir / "rl_train.jsonl")
    print(f"sft_rows={len(sft_rows)} rl_rows={len(rl_rows)}")
    validate_schema(sft_rows, expect_assistant=True)
    validate_schema(rl_rows, expect_assistant=False)
    validate_teacher_rewards(sft_rows)
    slime_sft_check(args.data_dir / "sft_train.jsonl", args.model_path)


if __name__ == "__main__":
    main()

