#!/usr/bin/env python3
"""Self-test the format-only reward module without Slime or GPUs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from symreg.reward import extract_expression, score_format


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, required=True)
    args = parser.parse_args()

    total = 0
    valid = 0
    for line in args.jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("messages", [])
        raw = ""
        if len(messages) > 1:
            raw = messages[1].get("content", "")
            if not raw and messages[1].get("tool_calls"):
                call = messages[1]["tool_calls"][0].get("function", {})
                args = call.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                raw = "<tool_call>" + json.dumps(
                    {"name": call.get("name"), "arguments": args},
                    ensure_ascii=False,
                ) + "</tool_call>"
        expr = extract_expression(raw)
        info = score_format(expr)
        total += 1
        valid += int(info["score"] > 0.0)
    print(f"total={total} format_acc={valid / max(total, 1):.4f}")


if __name__ == "__main__":
    main()
