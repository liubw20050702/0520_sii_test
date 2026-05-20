"""Stage B driver: read gen.parquet, score each (prompt, response) pair via
reward_fn.compute_reward, write scored.parquet with a new `scores` column
(parallel to `responses`).

Reward fn lives in reward/reward_fn.py and can be swapped via --reward_fn.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd


def load_reward_fn(path: str, name: str = "compute_reward"):
    spec = importlib.util.spec_from_file_location("reward_fn_module", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reward_fn_module"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    fn = getattr(mod, name)
    return fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gen",
        default=str(Path(__file__).resolve().parent.parent / "data" / "gen.parquet"),
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "data" / "scored.parquet"),
    )
    parser.add_argument(
        "--reward_fn",
        default=str(Path(__file__).resolve().parent / "reward_fn.py"),
    )
    parser.add_argument("--reward_name", default="compute_reward")
    args = parser.parse_args()

    df = pd.read_parquet(args.gen)
    print(f"loaded {len(df)} rows from {args.gen}; columns: {list(df.columns)}")

    if "responses" not in df.columns:
        raise SystemExit("expected `responses` column from Stage A; not found.")

    compute_reward = load_reward_fn(args.reward_fn, args.reward_name)

    all_scores = []
    for idx, row in df.iterrows():
        prompt = row["prompt"]
        responses = list(row["responses"])
        metadata = row.get("metadata", {}) or {}
        tools = list(row.get("tools_orig", []) or [])
        scores = []
        for s_idx, resp in enumerate(responses):
            score = compute_reward(
                prompt=prompt,
                response=resp,
                metadata=metadata,
                tools=tools,
                index=int(idx),
                sample=s_idx,
            )
            scores.append(float(score))
        all_scores.append(scores)

    df = df.copy()
    df["scores"] = all_scores

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
