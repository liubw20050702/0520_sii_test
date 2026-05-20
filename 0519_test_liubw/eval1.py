#!/usr/bin/env python3
"""
eval.py -- Symbolic regression evaluation via direct Claude Messages-style HTTP API.

This version:
  - does NOT use OpenAI SDK
  - does NOT use OpenAI-compatible / OFOX API format
  - does NOT send tools/tool_choice
  - directly calls https://www.right.codes/claude/v1/messages
  - uses x-api-key header
  - sends messages[].content as Claude-style text blocks
  - supports stream=true by default
  - asks model to return plain JSON: {"expression": "..."}

Usage:
    python eval.py --api-key YOUR_KEY
    python eval.py --api-key YOUR_KEY --model claude-sonnet-4-5-20250929
    python eval.py --api-key YOUR_KEY --split dev
    python eval.py --api-key YOUR_KEY --concurrency 16
    python eval.py --api-key YOUR_KEY --no-stream
    python eval.py --api-key YOUR_KEY --max-samples 3

Auth:
    pass --api-key, or set:
        RIGHT_CODES_API_KEY
        CLAUDE_API_KEY
        API_KEY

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
import requests

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it


# ==============================================================================
# Constants
# ==============================================================================

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "0518_test_liubw" / "data"

RIGHT_CODES_MESSAGES_URL = "https://www.right.codes/claude/v1/messages"

N_TEST_MAX = 50
R2_THRESHOLDS = [0.99, 0.95, 0.90, 0.80]

DEFAULT_PROMPT = """\
You are a symbolic regression expert. Given reference (x, y) points and \
optional candidate basis functions, infer the numpy expression for f(x).

{function_hints}{data_points}{axis_note}

Use only numpy functions with the np. prefix.
The variable must be named x.

Return ONLY a compact JSON object in this exact format:
{"expression":"<numpy expression>"}

Do not include markdown.
Do not include explanation.
Do not include code fences.
"""

PLAIN_JSON_OUTPUT_INSTRUCTION = """\

Important output rule:
No tool calls are available in this request.
Return ONLY a compact JSON object in this exact format:
{"expression":"<numpy expression>"}

Use only numpy functions with the np. prefix.
The variable must be named x.
Do not include markdown, explanation, or code fences.
"""


# ==============================================================================
# Data loading
# ==============================================================================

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


# ==============================================================================
# Message building
# ==============================================================================

def build_prompt_text(sample: dict[str, Any], template: str) -> str:
    hints = sample.get("function_hints", [])
    function_hints = (
        "Available functions: " + ", ".join(hints) + "\n"
        if hints
        else ""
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

    # Custom prompt.txt 里可能还写着 submit_expression/tool_call。
    # 这里强行追加纯 JSON 输出约束，避免模型等待不存在的 tool。
    if '"expression"' not in text or "tool" in text.lower() or "submit_expression" in text:
        text += PLAIN_JSON_OUTPUT_INSTRUCTION

    return text


def build_messages(
    sample: dict[str, Any],
    template: str,
    use_cache_control: bool = True,
) -> list[dict[str, Any]]:
    text = build_prompt_text(sample, template)

    block = {
        "type": "text",
        "text": text,
    }

    if use_cache_control:
        block["cache_control"] = {"type": "ephemeral"}

    return [
        {
            "role": "user",
            "content": [block],
        }
    ]


# ==============================================================================
# HTTP helpers
# ==============================================================================

def decode_response_text(resp: requests.Response) -> str:
    """
    Some proxies return UTF-8 JSON with a bad/missing charset.
    resp.text may become mojibake, so prefer explicit UTF-8 decode.
    """

    try:
        return resp.content.decode("utf-8", errors="replace")
    except Exception:
        return resp.text


def _iter_sse_events(resp: requests.Response):
    """
    Parse SSE stream:

        event: message_start
        data: {...}

        event: content_block_delta
        data: {...}
    """

    event = None
    data_lines = []

    for raw_line in resp.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue

        line = raw_line.rstrip("\r")

        if not line:
            if data_lines:
                yield event, "\n".join(data_lines)

            event = None
            data_lines = []
            continue

        if line.startswith(":"):
            continue

        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].lstrip())

    if data_lines:
        yield event, "\n".join(data_lines)


def request_messages_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    timeout: float,
    max_tokens: int,
    stream: bool,
    temperature: Optional[float],
    anthropic_version: Optional[str],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
    }

    # 为了尽量贴近你给的 curl，默认不发送 temperature。
    # 只有用户显式传 --temperature 时才发。
    if temperature is not None:
        payload["temperature"] = temperature

    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
    }

    # right.codes 示例没带这个头，所以默认不发。
    # 如果某个代理要求 Anthropic 官方风格，可用 --anthropic-version 2023-06-01。
    if anthropic_version:
        headers["anthropic-version"] = anthropic_version

    resp = requests.post(
        base_url,
        headers=headers,
        json=payload,
        timeout=timeout,
        stream=stream,
    )

    if resp.status_code >= 400:
        body = decode_response_text(resp)
        raise RuntimeError(f"HTTP {resp.status_code}: {body[:3000]}")

    if not stream:
        return resp.json()

    return parse_streaming_response(resp)


def parse_streaming_response(resp: requests.Response) -> dict[str, Any]:
    blocks: dict[int, dict[str, Any]] = {}
    message_meta: dict[str, Any] = {}

    for event, data in _iter_sse_events(resp):
        if not data or data == "[DONE]":
            continue

        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue

        typ = obj.get("type") or event

        if typ == "error":
            raise RuntimeError(json.dumps(obj, ensure_ascii=False))

        if typ == "message_start":
            message = obj.get("message", {}) or {}
            if isinstance(message, dict):
                message_meta.update(message)

        elif typ == "content_block_start":
            idx = obj.get("index")
            if idx is None:
                idx = len(blocks)

            block = obj.get("content_block", {}) or {}
            blocks[int(idx)] = dict(block)

        elif typ == "content_block_delta":
            idx = obj.get("index")
            if idx is None:
                idx = len(blocks)

            idx = int(idx)
            block = blocks.setdefault(idx, {})

            delta = obj.get("delta", {}) or {}
            delta_type = delta.get("type")

            if delta_type == "text_delta":
                block["type"] = "text"
                block["text"] = block.get("text", "") + delta.get("text", "")

            elif "text" in delta:
                block["type"] = "text"
                block["text"] = block.get("text", "") + str(delta.get("text", ""))

        elif typ == "message_delta":
            delta = obj.get("delta", {}) or {}
            if isinstance(delta, dict):
                message_meta.update(delta)

            usage = obj.get("usage")
            if usage:
                message_meta["usage"] = usage

        elif typ == "message_stop":
            break

    content = [blocks[idx] for idx in sorted(blocks)]

    result = dict(message_meta)
    result["content"] = content
    return result


# ==============================================================================
# Expression extraction
# ==============================================================================

def extract_expression_from_response(response: dict[str, Any]) -> tuple[Optional[str], str]:
    raw_chunks = []

    content = response.get("content", []) or []

    # Claude Messages response format:
    # {
    #   "content": [
    #       {"type": "text", "text": "..."}
    #   ]
    # }
    for block in content:
        if not isinstance(block, dict):
            continue

        if block.get("type") == "text":
            text = block.get("text", "") or ""
            if text:
                raw_chunks.append(text)

    raw_text = "\n".join(raw_chunks).strip()
    expr = _extract_from_text(raw_text)

    return expr, raw_text


def _extract_from_text(text: str) -> Optional[str]:
    if not text:
        return None

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # ```json {"expression": "..."} ```
    fence_matches = re.findall(
        r"```(?:json|python)?\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    for fence in fence_matches:
        expr = _extract_from_json_like_text(fence.strip())
        if expr:
            return expr

    # Raw JSON
    expr = _extract_from_json_like_text(text)
    if expr:
        return expr

    # Embedded JSON object
    for m in re.finditer(r'\{[^{}]*"expression"\s*:\s*"([^"]+)"[^{}]*\}', text):
        expr = m.group(1).strip()
        if expr:
            return expr

    # expression: ...
    m = re.search(
        r"(?:expression|expr)\s*[:=]\s*`?([^\n`]+)`?",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        expr = m.group(1).strip()
        expr = expr.strip('"').strip("'").strip()
        if expr and "x" in expr:
            return expr

    # 最后兜底：如果只有一行，看起来像 numpy 表达式
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) == 1:
        line = lines[0].strip()
        line = line.strip('"').strip("'").strip()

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


# ==============================================================================
# Metrics
# ==============================================================================

def compute_metrics(expr: Optional[str], test_points: list) -> dict[str, Optional[float]]:
    fail = {
        "mse": None,
        "r2": None,
    }

    if not expr or not test_points:
        return fail

    x = np.array([p[0] for p in test_points[:N_TEST_MAX]])
    y = np.array([p[1] for p in test_points[:N_TEST_MAX]])

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred = eval(
                expr,
                {
                    "x": x,
                    "np": np,
                    "__builtins__": {},
                },
            )

        y_pred = np.asarray(y_pred, dtype=float)

        if y_pred.shape == ():
            y_pred = np.full_like(x, float(y_pred))

        if y_pred.shape != x.shape:
            return fail

        if not np.all(np.isfinite(y_pred)):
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

    return {
        "mse": round(mse, 6),
        "r2": round(r2, 6),
    }


# ==============================================================================
# One sample
# ==============================================================================

def call_one(
    *,
    model: str,
    sample: dict[str, Any],
    template: str,
    max_retries: int,
    api_key: str,
    base_url: str,
    timeout: float,
    max_tokens: int,
    stream: bool,
    temperature: Optional[float],
    anthropic_version: Optional[str],
    use_cache_control: bool,
) -> dict[str, Any]:
    messages = build_messages(
        sample,
        template,
        use_cache_control=use_cache_control,
    )

    last_err = None

    for attempt in range(max_retries):
        try:
            response = request_messages_api(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                timeout=timeout,
                max_tokens=max_tokens,
                stream=stream,
                temperature=temperature,
                anthropic_version=anthropic_version,
            )

            expr, raw_text = extract_expression_from_response(response)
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


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Symbolic regression eval via direct Claude Messages HTTP API"
    )

    parser.add_argument(
        "--model",
        default="claude-sonnet-4-5-20250929",
        help="Model id, e.g. claude-sonnet-4-5-20250929",
    )

    parser.add_argument(
        "--base-url",
        default=RIGHT_CODES_MESSAGES_URL,
        help="Claude Messages endpoint.",
    )

    parser.add_argument(
        "--api-key",
        default=None,
        help="API key. Else read RIGHT_CODES_API_KEY / CLAUDE_API_KEY / API_KEY.",
    )

    parser.add_argument(
        "--split",
        default=None,
        choices=["dev", "test"],
        help="Single split under data/task/. Default: all data.",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Parallel in-flight requests.",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap number of samples for debugging.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional. If omitted, temperature is not sent.",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32000,
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming response.",
    )

    parser.add_argument(
        "--no-cache-control",
        action="store_true",
        help="Do not send cache_control in content text block.",
    )

    parser.add_argument(
        "--anthropic-version",
        default=None,
        help="Optional header, e.g. 2023-06-01. Default: not sent.",
    )

    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the single-sample warmup probe before the main run.",
    )

    args = parser.parse_args()

    api_key = (
        args.api_key
        or os.environ.get("RIGHT_CODES_API_KEY")
        or os.environ.get("CLAUDE_API_KEY")
        or os.environ.get("API_KEY")
    )

    if not api_key:
        print(
            "[ERROR] No API key. Pass --api-key or set "
            "RIGHT_CODES_API_KEY / CLAUDE_API_KEY / API_KEY.",
            file=sys.stderr,
        )
        sys.exit(1)

    prompt_file = SCRIPT_DIR / args.model / "prompt.txt"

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

    print(
        f"[INFO] Loaded {len(samples)} samples"
        + (f" (split={args.split})" if args.split else "")
    )

    stream = not args.no_stream
    use_cache_control = not args.no_cache_control

    print(f"[INFO] Model: {args.model}")
    print(f"[INFO] Endpoint: {args.base_url}")
    print(f"[INFO] Concurrency: {args.concurrency}")
    print(f"[INFO] Stream: {stream}")
    print(f"[INFO] Max tokens: {args.max_tokens}")
    print(f"[INFO] Cache control: {use_cache_control}")
    print(f"[INFO] Temperature sent: {args.temperature is not None}")
    print(f"[INFO] Anthropic-Version sent: {bool(args.anthropic_version)}")

    suffix = f"_{args.split}" if args.split else ""
    model_safe = args.model.replace("/", "_")

    output_dir = SCRIPT_DIR / "eval_outputs" / model_safe
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / f"eval_results{suffix}.jsonl"
    summary_path = output_dir / f"eval_summary{suffix}.json"

    print(f"[INFO] Per-sample records -> {results_path}")

    # Warmup
    if samples and not args.no_warmup:
        print("[INFO] Warmup request ...", flush=True)

        wt0 = time.time()

        warm = call_one(
            model=args.model,
            sample=samples[0],
            template=template,
            max_retries=args.retries,
            api_key=api_key,
            base_url=args.base_url,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            stream=stream,
            temperature=args.temperature,
            anthropic_version=args.anthropic_version,
            use_cache_control=use_cache_control,
        )

        print(
            f"[INFO] Warmup done in {time.time() - wt0:.1f}s "
            f"(predicted_expr={warm.get('predicted_expr')!r}, r2={warm.get('r2')})",
            flush=True,
        )

        if warm.get("error"):
            print(f"[ERROR] Warmup failed: {warm['error']}", file=sys.stderr)
            print(
                "[HINT] This request now sends no tools/tool_choice. "
                "If it still fails, try: --no-stream --no-cache-control --max-samples 1",
                file=sys.stderr,
            )
            sys.exit(2)

    results = []
    t0 = time.time()

    with open(results_path, "w", encoding="utf-8") as results_fh:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(
                    call_one,
                    model=args.model,
                    sample=sample,
                    template=template,
                    max_retries=args.retries,
                    api_key=api_key,
                    base_url=args.base_url,
                    timeout=args.timeout,
                    max_tokens=args.max_tokens,
                    stream=stream,
                    temperature=args.temperature,
                    anthropic_version=args.anthropic_version,
                    use_cache_control=use_cache_control,
                ): sample
                for sample in samples
            }

            pbar = tqdm(
                total=len(samples),
                desc=f"eval[{args.model}]",
                unit="req",
                dynamic_ncols=True,
                smoothing=0.1,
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
                    pbar.set_postfix(
                        ok=n_ok,
                        err=n_err,
                        **{"r2>=.99": n_r2_99},
                    )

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
            if total
            else 0.0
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

    print(
        f"{total:>5}  {acc_str}  {n_null / max(total, 1):>5.1%}  "
        f"{mean_r2:>8.4f}  {med_r2:>8.4f}"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[INFO] Summary -> {summary_path}")
    print(f"[INFO] Per-sample records -> {results_path}")
    print(f"[INFO] Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
