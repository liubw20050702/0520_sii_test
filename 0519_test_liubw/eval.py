#!/usr/bin/env python3
"""
eval.py -- Symbolic regression evaluation via OpenAI-compatible Chat Completions API.

Calls an OpenAI-style endpoint using the `openai` Python SDK, e.g.

    from openai import OpenAI
    client = OpenAI(base_url='https://api.openai-proxy.org/v1', api_key='sk-xxx')
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": "..."}],
        model="gpt-3.5-turbo",
    )

Usage:
    python eval.py --api-key sk-xxx
    python eval.py --api-key sk-xxx --model deepseek-v4-pro
    python eval.py --api-key sk-xxx --base-url https://api.openai-proxy.org/v1
    python eval.py --api-key sk-xxx --split dev --concurrency 16
    python eval.py --api-key sk-xxx --max-samples 3

Auth: pass --api-key, or set OPENAI_API_KEY / API_KEY.

Prompt: read from <script_dir>/<model_name>/prompt.txt.
        Placeholders supported: {function_hints} {data_points} {axis_note}

Results:
    <script_dir>/eval_outputs/<model_safe>/eval_results[_<split>].jsonl
    <script_dir>/eval_outputs/<model_safe>/eval_summary[_<split>].json
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    from openai import OpenAI
except ImportError:
    print("[ERROR] openai SDK not installed. Run: pip install openai", file=sys.stderr)
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it


SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "0518_test_liubw" / "data"

DEFAULT_BASE_URL = "https://api.openai-proxy.org/v1"
DEFAULT_MODEL = "claude-sonnet-4-6"

N_TEST_MAX = 50
R2_THRESHOLDS = [0.99, 0.95, 0.90, 0.80]

DEFAULT_PROMPT = """\
You are a symbolic regression expert. Given reference (x, y) points and \
optional candidate basis functions, infer the numpy expression for f(x).

{function_hints}{data_points}{axis_note}

Use only numpy functions with the np. prefix. The variable must be named x.

Return ONLY a compact JSON object: {{"expression":"<numpy expression>"}}
No markdown, no explanation, no code fences.
"""

PLAIN_JSON_OUTPUT_INSTRUCTION = """\

Important output rule:
No tool calls are available in this request.
Return ONLY a compact JSON object: {"expression":"<numpy expression>"}
Use only numpy functions with the np. prefix. The variable must be named x.
No markdown, explanation, or code fences.
"""
def load_samples(data_dir: Path) -> list[dict[str, Any]]:
    samples = []
    for path in sorted(data_dir.rglob("samples.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                sample["_data_dir"] = str(path.parent)
                samples.append(sample)
    return samples


def build_prompt_text(sample: dict[str, Any], template: str) -> str:
    hints = sample.get("function_hints", [])
    function_hints = (
        "Available functions: " + ", ".join(hints) + "\n" if hints else ""
    )

    pts = sample.get("data_points_text", [])
    if pts:
        data_points = "Reference points: " + "  ".join(
            f"({x:.4f}, {y:.4f})" for x, y in pts
        ) + "\n"
    else:
        data_points = ""

    text = template.format(
        function_hints=function_hints,
        data_points=data_points,
        axis_note="",
    ).strip()

    if '"expression"' not in text or "tool" in text.lower() or "submit_expression" in text:
        text += PLAIN_JSON_OUTPUT_INSTRUCTION

    return text


def build_messages(sample: dict[str, Any], template: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": build_prompt_text(sample, template)}]
def extract_expression_from_completion(chat_completion: Any) -> tuple[Optional[str], str]:
    raw_text = ""
    try:
        choice = chat_completion.choices[0]
        msg = choice.message
        raw_text = (getattr(msg, "content", None) or "").strip()
    except Exception:
        raw_text = ""
    return _extract_from_text(raw_text), raw_text


def _extract_from_text(text: str) -> Optional[str]:
    if not text:
        return None

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    fence_matches = re.findall(
        r"```(?:json|python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE,
    )
    for fence in fence_matches:
        expr = _extract_from_json_like_text(fence.strip())
        if expr:
            return expr

    expr = _extract_from_json_like_text(text)
    if expr:
        return expr

    for m in re.finditer(r'\{[^{}]*"expression"\s*:\s*"([^"]+)"[^{}]*\}', text):
        expr = m.group(1).strip()
        if expr:
            return expr

    m = re.search(r"(?:expression|expr)\s*[:=]\s*`?([^\n`]+)`?", text, flags=re.IGNORECASE)
    if m:
        expr = m.group(1).strip().strip('"').strip("'").strip()
        if expr and "x" in expr:
            return expr

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) == 1:
        line = lines[0].strip().strip('"').strip("'").strip()
        if "x" in line and not line.lower().startswith(("here", "the ")):
            return line

    return None


def _extract_from_json_like_text(text: str) -> Optional[str]:
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            expr = data.get("expression")
            if isinstance(expr, str) and expr.strip():
                return expr.strip()
    except json.JSONDecodeError:
        pass
    return None


def compute_metrics(expr: Optional[str], test_points: list) -> dict[str, Optional[float]]:
    fail = {"mse": None, "r2": None}
    if not expr or not test_points:
        return fail

    x = np.array([p[0] for p in test_points[:N_TEST_MAX]])
    y = np.array([p[1] for p in test_points[:N_TEST_MAX]])

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred = eval(expr, {"x": x, "np": np, "__builtins__": {}})
        y_pred = np.asarray(y_pred, dtype=float)
        if y_pred.shape == ():
            y_pred = np.full_like(x, float(y_pred))
        if y_pred.shape != x.shape or not np.all(np.isfinite(y_pred)):
            return fail
    except Exception:
        return fail

    ss_res = float(np.sum((y_pred - y) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    mse = ss_res / len(y)

    if ss_tot < 1e-12:
        r2 = 1.0 if ss_res < 1e-8 else -1.0
    else:
        r2 = 1.0 - ss_res / ss_tot

    return {"mse": round(mse, 6), "r2": round(r2, 6)}
def call_one(
    *,
    client: OpenAI,
    model: str,
    sample: dict[str, Any],
    template: str,
    max_retries: int,
    timeout: float,
    max_tokens: Optional[int],
    temperature: Optional[float],
) -> dict[str, Any]:
    messages = build_messages(sample, template)

    last_err = None
    for attempt in range(max_retries):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "timeout": timeout,
            }
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            if temperature is not None:
                kwargs["temperature"] = temperature

            chat_completion = client.chat.completions.create(**kwargs)
            expr, raw_text = extract_expression_from_completion(chat_completion)
            metrics = compute_metrics(expr, sample.get("test_points", []))

            return {
                "id": sample["id"],
                "true_expr": sample.get("expression_numpy"),
                "predicted_expr": expr,
                "raw_output": raw_text,
                "mse": metrics["mse"],
                "r2": metrics["r2"],
            }
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    return {
        "id": sample["id"],
        "true_expr": sample.get("expression_numpy"),
        "predicted_expr": None,
        "raw_output": None,
        "error": f"api_failed: {last_err}",
        "mse": None,
        "r2": None,
    }
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Symbolic regression eval via OpenAI-compatible Chat Completions API"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help=f"OpenAI-compatible endpoint (default: {DEFAULT_BASE_URL})")
    parser.add_argument("--api-key", default='sk-dI3BzOirH2rvFkM8sbI3QNLNlb1NN4e0BCFCf1cqtl7Yp3XM',
                        help="API key. Else read OPENAI_API_KEY / API_KEY.")
    parser.add_argument("--prompt-dir", default=None,
                        help="Override directory containing prompt.txt. "
                             "Default: <script_dir>/<model>/")
    parser.add_argument("--split", default=None, choices=["dev", "test"],
                        help="Single split under data/task/. Default: all data.")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Parallel in-flight requests.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap number of samples for debugging.")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Optional. If omitted, temperature is not sent.")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Optional. If omitted, max_tokens is not sent.")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-warmup", action="store_true",
                        help="Skip the single-sample warmup probe.")
    args = parser.parse_args()

    api_key = (
        args.api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("API_KEY")
    )
    if not api_key:
        print("[ERROR] No API key. Pass --api-key or set OPENAI_API_KEY / API_KEY.",
              file=sys.stderr)
        sys.exit(1)

    prompt_dir = Path(args.prompt_dir) if args.prompt_dir else SCRIPT_DIR / args.model
    prompt_file = prompt_dir / "prompt.txt"
    if prompt_file.exists():
        template = prompt_file.read_text(encoding="utf-8").strip()
        print(f"[INFO] Prompt: custom ({prompt_file})")
    else:
        template = DEFAULT_PROMPT
        print(f"[INFO] Prompt: default (no file at {prompt_file})")

    data_dir = DATA_DIR / "task" / args.split if args.split else DATA_DIR
    if not data_dir.exists():
        print(f"[ERROR] Data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    samples = load_samples(data_dir)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"[INFO] Loaded {len(samples)} samples"
          + (f" (split={args.split})" if args.split else ""))

    client = OpenAI(base_url=args.base_url, api_key=api_key)

    print(f"[INFO] Model: {args.model}")
    print(f"[INFO] Endpoint: {args.base_url}")
    print(f"[INFO] Concurrency: {args.concurrency}")
    print(f"[INFO] Max tokens sent: {args.max_tokens is not None}")
    print(f"[INFO] Temperature sent: {args.temperature is not None}")

    suffix = f"_{args.split}" if args.split else ""
    model_safe = args.model.replace("/", "_")
    output_dir = SCRIPT_DIR / "eval_outputs" / model_safe
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"eval_results{suffix}.jsonl"
    summary_path = output_dir / f"eval_summary{suffix}.json"
    print(f"[INFO] Per-sample records -> {results_path}")

    if samples and not args.no_warmup:
        print("[INFO] Warmup request ...", flush=True)
        wt0 = time.time()
        warm = call_one(
            client=client, model=args.model, sample=samples[0], template=template,
            max_retries=args.retries, timeout=args.timeout,
            max_tokens=args.max_tokens, temperature=args.temperature,
        )
        print(
            f"[INFO] Warmup done in {time.time() - wt0:.1f}s "
            f"(predicted_expr={warm.get('predicted_expr')!r}, r2={warm.get('r2')})",
            flush=True,
        )
        if warm.get("error"):
            print(f"[ERROR] Warmup failed: {warm['error']}", file=sys.stderr)
            sys.exit(2)
    results: list[dict[str, Any]] = []
    t0 = time.time()

    with open(results_path, "w", encoding="utf-8") as results_fh:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(
                    call_one,
                    client=client,
                    model=args.model,
                    sample=sample,
                    template=template,
                    max_retries=args.retries,
                    timeout=args.timeout,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                ): sample
                for sample in samples
            }

            pbar = tqdm(
                total=len(samples), desc=f"eval[{args.model}]", unit="req",
                dynamic_ncols=True, smoothing=0.1,
            )
            n_ok = 0
            n_err = 0
            n_r2_99 = 0

            try:
                for fut in as_completed(futures):
                    rec = fut.result()
                    results.append(rec)
                    results_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    results_fh.flush()

                    if rec.get("error"):
                        n_err += 1
                    else:
                        n_ok += 1
                    if rec.get("r2") is not None and rec["r2"] >= 0.99:
                        n_r2_99 += 1

                    pbar.update(1)
                    pbar.set_postfix(ok=n_ok, err=n_err, **{"r2>=.99": n_r2_99})
            finally:
                pbar.close()

    results.sort(key=lambda r: r["id"])

    total = len(results)
    r2s = [r["r2"] for r in results]
    n_null = sum(1 for v in r2s if v is None)
    valid_r2s = [v for v in r2s if v is not None]

    accs = {
        threshold: (
            sum(1 for v in r2s if v is not None and v >= threshold) / total
            if total else 0.0
        )
        for threshold in R2_THRESHOLDS
    }
    mean_r2 = float(np.mean(valid_r2s)) if valid_r2s else float("nan")
    med_r2 = float(np.median(valid_r2s)) if valid_r2s else float("nan")
    elapsed = time.time() - t0

    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "split": args.split,
        "total": total,
        "null": n_null,
        **{f"acc@{t}": round(accs[t], 4) for t in R2_THRESHOLDS},
        "mean_r2": round(mean_r2, 6) if np.isfinite(mean_r2) else None,
        "median_r2": round(med_r2, 6) if np.isfinite(med_r2) else None,
        "elapsed_sec": round(elapsed, 3),
    }

    tau_labels = "  ".join(f"{'acc@' + str(t):>8}" for t in R2_THRESHOLDS)
    print()
    print(f"{'total':>5}  {tau_labels}  {'null%':>6}  {'mean_R2':>8}  {'med_R2':>8}")
    print("-" * 70)
    acc_str = "  ".join(f"{accs[t]:>8.1%}" for t in R2_THRESHOLDS)
    print(f"{total:>5}  {acc_str}  {n_null / max(total, 1):>5.1%}  "
          f"{mean_r2:>8.4f}  {med_r2:>8.4f}")

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[INFO] Summary -> {summary_path}")
    print(f"[INFO] Per-sample records -> {results_path}")
    print(f"[INFO] Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()






