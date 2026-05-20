#!/usr/bin/env python3
"""Self-test the custom reward module without Slime or GPUs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from symreg.reward import extract_expression, score_expression


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-jsonl", type=Path, required=True)
    args = parser.parse_args()

    total = 0
    correct = 0
    for line in args.sft_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        expr = extract_expression(row["messages"][1]["content"])
        info = score_expression(expr, row["metadata"]["test_points"])
        total += 1
        correct += int(info["score"] == 1.0)
    print(f"total={total} acc@0.99={correct / max(total, 1):.4f}")


if __name__ == "__main__":
    main()

