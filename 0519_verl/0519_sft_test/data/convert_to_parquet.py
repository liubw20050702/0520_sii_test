# Convert ind_v4 SFT JSONL into a verl-compatible parquet for MultiTurnSFTDataset.
#
# Source format (per line):
#   {
#     "messages": [
#       {"role": "user",      "content": "<image>\n..."},
#       {"role": "assistant", "content": "", "tool_calls": [{"id": "...", "type": "function",
#                                                            "function": {"name": "...",
#                                                                         "arguments": "{...}"}}]}
#     ],
#     "images": ["/abs/path/to/img.png"],
#     "tools":  [{"type": "function", "function": {...}}],
#     "metadata": {...}
#   }
#
# Target parquet columns (verl MultiTurnSFTDataset):
#   - messages: list[dict]
#   - images:   list[{"bytes": <png bytes>}]   (loadable by qwen_vl_utils.fetch_image)
#   - tools:    list[dict]

import argparse
import json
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


def read_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def normalize_messages(messages):
    out = []
    for m in messages:
        nm = {"role": m["role"], "content": m.get("content", "") or ""}
        if "tool_calls" in m and m["tool_calls"]:
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", "")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                tcs.append(
                    {
                        "id": tc.get("id", ""),
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args,
                        },
                    }
                )
            nm["tool_calls"] = tcs
        out.append(nm)
    return out


def convert(rows, image_root: str | None, max_samples: int = -1):
    if max_samples > 0:
        rows = rows[:max_samples]
    out = []
    for row in rows:
        messages = normalize_messages(row["messages"])

        images = []
        for img_path in row.get("images", []) or []:
            p = img_path
            if image_root and not os.path.isabs(p):
                p = os.path.join(image_root, p)
            images.append({"bytes": read_image_bytes(p)})

        tools = row.get("tools", []) or []

        out.append(
            {
                "messages": messages,
                "images": images,
                "tools": tools,
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        default="/inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_dataBuilder_liubw"
        "/in_domain/output/ind_v4/sft_rl/sft_train.jsonl",
        help="Path to source SFT JSONL.",
    )
    parser.add_argument(
        "--image_root",
        default=None,
        help="Root for relative image paths. JSONL already has absolute paths, leave None.",
    )
    parser.add_argument(
        "--out_dir",
        default=str(Path(__file__).resolve().parent),
        help="Directory to write {train,val}.parquet.",
    )
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.src)
    print(f"loaded {len(rows)} rows from {args.src}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    if args.max_samples > 0:
        rows = rows[: args.max_samples]
        print(f"truncated to {len(rows)} samples")

    n_val = max(1, int(len(rows) * args.val_ratio)) if args.val_ratio > 0 else 0
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]
    print(f"split: train={len(train_rows)}, val={len(val_rows)}")

    train_records = convert(train_rows, args.image_root)
    val_records = convert(val_rows, args.image_root) if val_rows else []

    train_df = pd.DataFrame(train_records)
    train_path = out_dir / "train.parquet"
    train_df.to_parquet(train_path, index=False)
    print(f"wrote {train_path} ({len(train_df)} rows)")

    if val_records:
        val_df = pd.DataFrame(val_records)
        val_path = out_dir / "val.parquet"
        val_df.to_parquet(val_path, index=False)
        print(f"wrote {val_path} ({len(val_df)} rows)")


if __name__ == "__main__":
    main()
