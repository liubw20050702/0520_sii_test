#!/usr/bin/env python3
"""Build SFT and RL JSONL files for the symbolic-regression task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TOOL_SUBMIT = {
    "type": "function",
    "function": {
        "name": "submit_expression",
        "description": "Submit the inferred numpy expression for f(x).",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Numpy expression for f(x), e.g. '2 * np.sin(3 * x + 1)'",
                }
            },
            "required": ["expression"],
        },
    },
}


# PROMPT_TEMPLATE = """<image>
# You are a symbolic regression expert. Given a function curve plot and reference information, call submit_expression with the inferred numpy expression.

# {function_hints}{data_points}{axis_note}
# Rules:
# - Use only numpy (np.) functions.
# - The variable must be named x.
# - Return exactly one expression through the submit_expression tool.
# - Prefer a simple closed-form formula that matches the global curve.
# - If the function is nearly constant, submit a constant expression such as 3.5 + 0*x."""

PROMPT_TEMPLATE = """You are a symbolic regression expert. Infer f(x) from the plot, reference points, and hints, then call submit_expression with one NumPy expression.

{function_hints}{data_points}{axis_note}

Think silently. Match the global curve first, then use the points to choose simple constants.

Rules:
- Use the simplest closed-form expression that fits both the shape and points.
- Hints are candidate bases and may contain distractors.
- Prefer constants from [0, 0.5, 1, 1.5, 2, 3, 4, 5, -0.5, -1, -1.5, -2, -3, np.pi].
- For sin/cos, fit amplitude, offset, phase, and frequency; common frequencies are 0.5, 1, 2, 3, 4, 5.
- For near constants, use c + 0*x.
- Expression must eval using only x and np. Use np. prefixes. No variables, imports, statements, explanations, or interpolation.

Call submit_expression exactly once. Output nothing except the tool call."""

def render_user_prompt(sample: dict) -> str:
    hints = sample.get("function_hints", [])
    function_hints = ("Available functions: " + ", ".join(hints) + "\n") if hints else ""

    pts = sample.get("data_points_text", [])
    data_points = ""
    if pts:
        data_points = "Reference points: " + "  ".join(f"({x:.4f}, {y:.4f})" for x, y in pts) + "\n"

    return PROMPT_TEMPLATE.format(function_hints=function_hints, data_points=data_points, axis_note="")


def build_rows(samples_path: Path, limit: int | None = None):
    base_dir = samples_path.parent
    with samples_path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            if not line.strip():
                continue
            sample = json.loads(line)
            image_path = str((base_dir / sample["image_path"]).resolve())
            prompt = render_user_prompt(sample)
            metadata = {
                "id": sample["id"],
                "split": sample.get("split"),
                "difficulty": Path(sample["image_path"]).name.split("_")[1],
                "expression_numpy": sample["expression_numpy"],
                "function_hints": sample.get("function_hints", []),
                "test_points": sample.get("test_points", []),
            }
            yield sample, image_path, prompt, metadata


def assistant_tool_call(expression: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {
                    "name": "submit_expression",
                    "arguments": json.dumps(
                        {"expression": expression}, ensure_ascii=False
                    ),
                },
            }
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.out_dir / "sft_train.jsonl"
    rl_path = args.out_dir / "rl_train.jsonl"
    prompt_preview_path = args.out_dir / "prompt_preview.txt"

    count = 0
    first_prompt = None
    with sft_path.open("w", encoding="utf-8") as sft_f, rl_path.open("w", encoding="utf-8") as rl_f:
        for sample, image_path, prompt, metadata in build_rows(args.samples, limit=args.limit):
            if first_prompt is None:
                first_prompt = prompt

            common = {
                "messages": [{"role": "user", "content": prompt}],
                "images": [image_path],
                "tools": [TOOL_SUBMIT],
                "metadata": metadata,
            }
            rl_f.write(json.dumps(common, ensure_ascii=False) + "\n")

            sft = dict(common)
            sft["messages"] = common["messages"] + [
                assistant_tool_call(sample["expression_numpy"])
            ]
            sft_f.write(json.dumps(sft, ensure_ascii=False) + "\n")
            count += 1

    prompt_preview_path.write_text(first_prompt or "", encoding="utf-8")
    print(f"wrote {count} samples")
    print(f"sft: {sft_path}")
    print(f"rl:  {rl_path}")
    print(f"preview: {prompt_preview_path}")


if __name__ == "__main__":
    main()

