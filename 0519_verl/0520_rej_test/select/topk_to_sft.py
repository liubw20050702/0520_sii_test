"""Stage C: scored.parquet -> raft_train.parquet (verl SFT schema).

For each row pick the top-K responses by score, parse Qwen3-VL-Thinking
`<tool_call>{...}</tool_call>` blocks back into structured tool_calls, and
emit one SFT example per (row, kept response). Output schema matches
`verl/utils/dataset/multiturn_sft_dataset.py`:
  - messages: [user_turn, assistant_turn_with_tool_calls]
  - images:   [{"bytes": <png>}]   (re-read from row["image_paths"])
  - tools:    original tools spec
"""

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def read_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Strip <tool_call>...</tool_call> blocks out of `text`.

    Returns:
      (residual_text_with_blocks_removed, list_of_tool_call_dicts)

    Each tool_call dict is OpenAI-style:
      {"id": "...", "type": "function",
       "function": {"name": "...", "arguments": "<json string>"}}
    Failed JSON parses make the whole sample invalid (caller should drop).
    """
    tool_calls = []
    for i, m in enumerate(TOOL_CALL_RE.finditer(text)):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return text, []
        name = obj.get("name", "")
        args = obj.get("arguments", obj.get("parameters", {}))
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        tool_calls.append(
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    residual = TOOL_CALL_RE.sub("", text).strip()
    return residual, tool_calls


def reconstruct_user_turn(prompt_messages: list[dict]) -> dict:
    """The prompt for generation was multimodal (image_url + text). For SFT
    we replace it with the conventional `<image>\\n<text>` Qwen format —
    this matches the existing 0519_sft_test/data parquet exactly. The image
    bytes are attached separately via the `images` column.
    """
    user_msg = prompt_messages[0]
    text_parts = []
    for blk in user_msg["content"]:
        if isinstance(blk, dict) and blk.get("type") == "text":
            text_parts.append(blk["text"])
    text = "\n".join(text_parts)
    return {"role": "user", "content": "<image>\n" + text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scored",
        default=str(Path(__file__).resolve().parent.parent / "data" / "scored.parquet"),
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "data" / "raft_train.parquet"),
    )
    parser.add_argument("--k", type=int, default=1, help="Top-K responses per prompt.")
    parser.add_argument("--min_score", type=float, default=None)
    parser.add_argument("--keep_above_mean", action="store_true",
                        help="Keep responses scoring strictly above the per-row mean.")
    args = parser.parse_args()

    df = pd.read_parquet(args.scored)
    print(f"loaded {len(df)} rows from {args.scored}")

    out_records = []
    n_dropped_parse = 0
    n_dropped_score = 0
    for _, row in df.iterrows():
        responses = list(row["responses"])
        scores = list(row["scores"])
        assert len(responses) == len(scores)

        ranked = sorted(zip(scores, responses), key=lambda x: x[0], reverse=True)
        if args.keep_above_mean:
            mean_s = sum(scores) / max(1, len(scores))
            ranked = [(s, r) for s, r in ranked if s > mean_s]
        if args.min_score is not None:
            ranked = [(s, r) for s, r in ranked if s >= args.min_score]
        ranked = ranked[: args.k]

        if not ranked:
            n_dropped_score += 1
            continue

        user_turn = reconstruct_user_turn(list(row["prompt"]))
        tools = list(row.get("tools_orig", []) or [])
        image_paths = list(row.get("image_paths", []) or [])
        images = [{"bytes": read_image_bytes(p)} for p in image_paths]

        for score, resp in ranked:
            content_text, tool_calls = parse_tool_calls(resp)
            if not tool_calls:
                n_dropped_parse += 1
                continue
            assistant_turn = {
                "role": "assistant",
                "content": content_text or "",
                "tool_calls": tool_calls,
            }
            out_records.append(
                {
                    "messages": [user_turn, assistant_turn],
                    "images": images,
                    "tools": tools,
                }
            )

    print(f"kept {len(out_records)} sft examples; "
          f"dropped {n_dropped_parse} (parse), {n_dropped_score} (score filter)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_records).to_parquet(out_path, index=False)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
