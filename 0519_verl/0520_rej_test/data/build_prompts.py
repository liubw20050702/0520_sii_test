"""Build prompts.parquet for Stage A (verl.trainer.main_generation_server).

Source: ind_v4 rl_train.jsonl with shape
  {messages, images, tools, metadata}

main_generation_server expects a single `prompt` column whose value is an
OpenAI-style chat-completions `messages` list. It does NOT read `tools` or
`images` columns directly — both must be baked into `prompt`.

Encoding:
  - `images[i]` is read from disk and embedded as a base64 data-URL inside
    a multimodal content block on the user turn.
  - `tools` (the JSON spec) is rendered as a textual preamble prepended to
    the user turn so that even without server-side tool injection the model
    sees the tool name + schema. The model is Qwen3-VL-Thinking, which is
    trained to emit `<tool_call>{...}</tool_call>` blocks — Stage C will
    parse them back out.

Extra columns kept on the parquet so downstream stages can use them:
  - `metadata`: original metadata dict (test_points, expression_numpy, ...)
  - `image_paths`: original image paths (so Stage C can re-read bytes
                   without going through the data-URL).
  - `tools_orig`: original tools spec (for Stage C's SFT reconstruction).
"""

import argparse
import base64
import json
import mimetypes
import os
import random
from pathlib import Path

import pandas as pd


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def img_to_data_url(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    if mime is None:
        mime = "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def render_tools_preamble(tools: list[dict]) -> str:
    if not tools:
        return ""
    lines = ["You have access to the following tools. Reply via a single "
             "<tool_call>{...}</tool_call> block whose JSON contains "
             "`name` and `arguments`."]
    for t in tools:
        lines.append(json.dumps(t, ensure_ascii=False))
    return "\n".join(lines) + "\n\n"


def build_prompt(row: dict) -> list[dict]:
    """Construct OpenAI multimodal `messages` from one raw RL sample."""
    user_text = row["messages"][0]["content"]
    if user_text.startswith("<image>\n"):
        user_text = user_text[len("<image>\n") :]
    elif user_text.startswith("<image>"):
        user_text = user_text[len("<image>") :]

    preamble = render_tools_preamble(row.get("tools") or [])
    text_block = preamble + user_text

    content = []
    for img_path in row.get("images") or []:
        content.append(
            {"type": "image_url",
             "image_url": {"url": img_to_data_url(img_path)}}
        )
    content.append({"type": "text", "text": text_block})

    return [{"role": "user", "content": content}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        default="/inspire/qb-ilm2/project/26summer-camp-21/26210880"
        "/0518_dataBuilder_liubw/in_domain/output/ind_v4/sft_rl/rl_train.jsonl",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "prompts.parquet"),
    )
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_jsonl(args.src)
    print(f"loaded {len(rows)} rows from {args.src}")

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(rows)

    if args.max_samples > 0:
        rows = rows[: args.max_samples]
        print(f"truncated to {len(rows)}")

    records = []
    for row in rows:
        records.append(
            {
                "prompt": build_prompt(row),
                "metadata": row.get("metadata", {}),
                "image_paths": row.get("images") or [],
                "tools_orig": row.get("tools") or [],
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
