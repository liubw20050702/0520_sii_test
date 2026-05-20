#!/usr/bin/env python3
"""Build SFT/RL JSONL files from samples.jsonl using one prompt template."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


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


def format_points(points: list[list[float]]) -> str:
    return "  ".join(f"({x:.4f}, {y:.4f})" for x, y in points)


def render_prompt(template: str, sample: dict[str, Any]) -> str:
    hints = sample.get("function_hints") or []
    points = sample.get("data_points_text") or []
    return template.format(
        function_hints=", ".join(hints) if hints else "none provided",
        reference_points=format_points(points) if points else "none provided",
    )


def assistant_tool_call(expression: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {
                    "name": "submit_expression",
                    "arguments": json.dumps({"expression": expression}, ensure_ascii=False),
                },
            }
        ],
    }


def difficulty_from_sample(sample: dict[str, Any]) -> str:
    image_name = Path(sample["image_path"]).name
    parts = image_name.split("_")
    if len(parts) >= 3 and parts[0] == "ood":
        return parts[1]
    return str(sample.get("difficulty", "unknown"))


def build_sft_rl(samples_path: Path, prompt_path: Path, out_dir: Path, image_root: Path) -> None:
    template = prompt_path.read_text(encoding="utf-8").rstrip() + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_path = out_dir / "sft_train.jsonl"
    rl_path = out_dir / "rl_train.jsonl"
    preview_path = out_dir / "prompt_preview.txt"
    first_prompt = ""
    count = 0

    with samples_path.open("r", encoding="utf-8") as samples_f, sft_path.open(
        "w", encoding="utf-8"
    ) as sft_f, rl_path.open("w", encoding="utf-8") as rl_f:
        for line in samples_f:
            if not line.strip():
                continue
            sample = json.loads(line)
            prompt = render_prompt(template, sample).rstrip()
            if not first_prompt:
                first_prompt = prompt

            metadata = {
                "id": sample["id"],
                "split": sample.get("split"),
                "difficulty": difficulty_from_sample(sample),
                "expression_numpy": sample["expression_numpy"],
                "function_hints": sample.get("function_hints", []),
                "test_points": sample.get("test_points", []),
            }
            common = {
                "messages": [{"role": "user", "content": prompt}],
                "images": [str((image_root / sample["image_path"]).resolve())],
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

    preview_path.write_text(first_prompt, encoding="utf-8")
    print(f"[INFO] wrote {count} rows to {sft_path}")
    print(f"[INFO] wrote {count} rows to {rl_path}")
    print(f"[INFO] wrote preview to {preview_path}")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    default_ood_v2 = root / "output" / "ood_v2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=default_ood_v2 / "samples.jsonl")
    parser.add_argument("--prompt", type=Path, default=default_ood_v2 / "sft_rl" / "prompt.txt")
    parser.add_argument("--out-dir", type=Path, default=default_ood_v2 / "sft_rl")
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Directory that image_path values are relative to. Defaults to samples.jsonl parent.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples_path = args.samples.resolve()
    prompt_path = args.prompt.resolve()
    out_dir = args.out_dir.resolve()
    image_root = args.image_root.resolve() if args.image_root else samples_path.parent.resolve()
    build_sft_rl(samples_path, prompt_path, out_dir, image_root)


if __name__ == "__main__":
    main()
