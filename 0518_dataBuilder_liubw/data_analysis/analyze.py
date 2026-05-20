"""Distribution analysis for symbolic-regression samples.jsonl.

Usage:
    python data_analysis/analyze.py <samples.jsonl>
    python data_analysis/analyze.py <gen.jsonl> --compare <ref.jsonl>
    python data_analysis/analyze.py <jsonl> --json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

KNOWN_FUNCS = (
    "sin", "cos", "exp", "sqrt", "log", "abs",
    "tanh", "arctan", "arcsin", "arccos", "sinh", "tan", "cosh",
)
_NP_FN_RE = re.compile(r"np\.(" + "|".join(KNOWN_FUNCS) + r")\b")
_CONST_RE = re.compile(r"(?<![\w\.])\d+(?:\.\d+)?(?![\w\.])")


def _difficulty(image_path: str) -> str:
    name = Path(image_path).name
    parts = name.split("_")
    return parts[1] if len(parts) >= 3 else "?"


def _max_depth(expr: str) -> int:
    d = 0
    cur = 0
    for ch in expr:
        if ch == "(":
            cur += 1
            d = max(d, cur)
        elif ch == ")":
            cur -= 1
    return d


def _top_terms(expr: str) -> int:
    """Count top-level + or - separated terms (depth-0 splits)."""
    depth = 0
    n = 1
    prev = " "
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch in "+-" and prev not in "*+-/(^ ":
            n += 1
        if ch != " ":
            prev = ch
    return n


def _r2(expr: str, points: list[list[float]]) -> float:
    pts = points[:50]
    if not pts:
        return float("nan")
    x = np.array([p[0] for p in pts], dtype=float)
    y_true = np.array([p[1] for p in pts], dtype=float)
    try:
        with np.errstate(all="ignore"):
            y_pred = eval(expr, {"x": x, "np": np, "__builtins__": {}})
        if np.isscalar(y_pred):
            y_pred = np.full_like(x, float(y_pred))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    except Exception:
        return float("nan")


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _stats_for_group(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    lens = [len(r["expression_numpy"]) for r in rows]
    depths = [_max_depth(r["expression_numpy"]) for r in rows]
    terms = [_top_terms(r["expression_numpy"]) for r in rows]
    pow_pct = sum(1 for r in rows if "**" in r["expression_numpy"]) / len(rows)
    refs = [r.get("data_points_text", []) for r in rows]
    tests = [r.get("test_points", []) for r in rows]
    ref_n = [len(p) for p in refs] or [0]
    test_n = [len(p) for p in tests] or [0]
    ref_spans, test_spans = [], []
    for p in refs:
        if p:
            xs = [x for x, _ in p]
            ref_spans.append(max(xs) - min(xs))
    for p in tests:
        if p:
            xs = [x for x, _ in p]
            test_spans.append(max(xs) - min(xs))
    hints_n = [len(r.get("function_hints", [])) for r in rows]
    expr_freq: Counter = Counter()
    true_hint_freq: Counter = Counter()
    prompt_hint_freq: Counter = Counter()
    const_freq: Counter = Counter()
    for r in rows:
        # set semantics: count one sample once even if it has 2× np.sin
        funcs_in_expr = {
            "np." + m.group(1) for m in _NP_FN_RE.finditer(r["expression_numpy"])
        }
        for fn in funcs_in_expr:
            expr_freq[fn] += 1
        for fn in set(r.get("true_function_hints") or []):
            true_hint_freq[fn] += 1
        for fn in set(r.get("function_hints") or []):
            prompt_hint_freq[fn] += 1
        for m in _CONST_RE.finditer(r["expression_numpy"]):
            const_freq[m.group(0)] += 1
    r2s = [_r2(r["expression_numpy"], r.get("test_points", [])) for r in rows]
    r2s_clean = [v for v in r2s if not np.isnan(v)]
    n = len(rows)
    return {
        "n": n,
        "avg_len": float(np.mean(lens)),
        "avg_depth": float(np.mean(depths)),
        "avg_terms": float(np.mean(terms)),
        "pow_pct": float(pow_pct),
        "ref_n_mean": float(np.mean(ref_n)),
        "ref_span_mean": float(np.mean(ref_spans)) if ref_spans else 0.0,
        "test_n_mean": float(np.mean(test_n)),
        "test_span_mean": float(np.mean(test_spans)) if test_spans else 0.0,
        "hints_n_mean": float(np.mean(hints_n)),
        "expr_n_distinct": len(expr_freq),
        "prompt_hint_n_distinct": len(prompt_hint_freq),
        "expr_freq":        {k: v / n for k, v in expr_freq.items()},
        "true_hint_freq":   {k: v / n for k, v in true_hint_freq.items()},
        "prompt_hint_freq": {k: v / n for k, v in prompt_hint_freq.items()},
        "constant_freq_top": dict(const_freq.most_common(15)),
        "eval_r2_mean": float(np.mean(r2s_clean)) if r2s_clean else float("nan"),
        "eval_r2_min": float(np.min(r2s_clean)) if r2s_clean else float("nan"),
    }


def analyze(path: Path) -> dict[str, dict[str, Any]]:
    rows = _load(path)
    by_diff: dict[str, list[dict]] = {}
    for r in rows:
        by_diff.setdefault(_difficulty(r.get("image_path", "")), []).append(r)
    out: dict[str, dict[str, Any]] = {"__overall__": _stats_for_group(rows)}
    for d in sorted(by_diff):
        out[d] = _stats_for_group(by_diff[d])
    return out


SCALAR_KEYS = (
    "n", "avg_len", "avg_depth", "avg_terms", "pow_pct",
    "ref_n_mean", "ref_span_mean", "test_n_mean", "test_span_mean",
    "hints_n_mean", "expr_n_distinct", "prompt_hint_n_distinct",
    "eval_r2_mean", "eval_r2_min",
)

FREQ_KEYS = (
    ("expr_freq",        "function appears in expression_numpy"),
    ("true_hint_freq",   "function listed in true_function_hints"),
    ("prompt_hint_freq", "function listed in function_hints (prompt 池)"),
)


def _print_one(stats: dict[str, dict[str, Any]]) -> None:
    rows = list(stats.keys())
    headers = ["bucket"] + list(SCALAR_KEYS)
    widths = [max(len(h), 10) for h in headers]
    for i, k in enumerate(SCALAR_KEYS, start=1):
        for b in rows:
            v = stats[b].get(k, "")
            widths[i] = max(widths[i], len(_fmt(v)))
    widths[0] = max(widths[0], max(len(b) for b in rows))
    sep = "  "
    print(sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print(sep.join("-" * widths[i] for i in range(len(headers))))
    for b in rows:
        cells = [b.ljust(widths[0])]
        for i, k in enumerate(SCALAR_KEYS, start=1):
            cells.append(_fmt(stats[b].get(k, "")).ljust(widths[i]))
        print(sep.join(cells))
    print()
    for key, title in FREQ_KEYS:
        print(f"== {title} ({key}) ==")
        _print_function_matrix(stats, key)
        print()


def _print_function_matrix(stats: dict[str, dict[str, Any]], freq_key: str) -> None:
    """Per-bucket × per-function frequency matrix (% of samples containing it)."""
    buckets = list(stats.keys())
    overall = stats.get("__overall__", {}).get(freq_key, {})
    funcs = sorted(
        {f for b in buckets for f in stats[b].get(freq_key, {})},
        key=lambda f: -overall.get(f, 0.0),
    )
    if not funcs:
        print("  (empty)")
        return
    fn_w = max(len("function"), max(len(f) for f in funcs))
    col_w = max(8, *(len(b) for b in buckets))
    print("function".ljust(fn_w), end="  ")
    print("  ".join(b.ljust(col_w) for b in buckets))
    print("-" * fn_w, end="  ")
    print("  ".join("-" * col_w for _ in buckets))
    for fn in funcs:
        cells = []
        for b in buckets:
            v = stats[b].get(freq_key, {}).get(fn)
            cells.append(("--" if v is None else f"{v:.0%}").ljust(col_w))
        print(fn.ljust(fn_w), end="  ")
        print("  ".join(cells))


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if np.isnan(v):
            return "nan"
        if abs(v) >= 100:
            return f"{v:.1f}"
        return f"{v:.3f}"
    if isinstance(v, int):
        return str(v)
    return str(v)


def _print_compare(ref: dict, cand: dict) -> None:
    buckets = sorted(set(ref) | set(cand))
    headers = ("bucket", "field", "reference", "candidate", "delta")
    print("  ".join(h.ljust(14) for h in headers))
    print("  ".join("-" * 14 for _ in headers))
    for b in buckets:
        for k in SCALAR_KEYS:
            r = ref.get(b, {}).get(k)
            c = cand.get(b, {}).get(k)
            if r is None and c is None:
                continue
            d = ""
            if isinstance(r, (int, float)) and isinstance(c, (int, float)) \
                    and not (np.isnan(r) or np.isnan(c)):
                d = _fmt(c - r)
            print(f"{b:<14}  {k:<14}  {_fmt(r):<14}  {_fmt(c):<14}  {d:<14}")
    print()
    for key, title in FREQ_KEYS:
        print(f"== {title} ({key}) — ref / cand / Δ ==")
        _print_function_matrix_compare(ref, cand, key)
        print()


def _print_function_matrix_compare(
    ref: dict, cand: dict, freq_key: str,
) -> None:
    buckets = ["__overall__"] + [
        b for b in sorted(set(ref) | set(cand)) if b != "__overall__"
    ]
    funcs = sorted(
        {
            f
            for b in buckets
            for src in (ref, cand)
            for f in src.get(b, {}).get(freq_key, {})
        },
        key=lambda f: -max(
            ref.get("__overall__", {}).get(freq_key, {}).get(f, 0.0),
            cand.get("__overall__", {}).get(freq_key, {}).get(f, 0.0),
        ),
    )
    if not funcs:
        print("  (empty)")
        return
    fn_w = max(len("function"), max(len(f) for f in funcs))
    col_w = max(18, *(len(b) for b in buckets))
    print("function".ljust(fn_w), end="  ")
    print("  ".join(b.ljust(col_w) for b in buckets))
    print("-" * fn_w, end="  ")
    print("  ".join("-" * col_w for _ in buckets))
    for fn in funcs:
        cells = []
        for b in buckets:
            r = ref.get(b, {}).get(freq_key, {}).get(fn, 0.0)
            c = cand.get(b, {}).get(freq_key, {}).get(fn, 0.0)
            cells.append(f"{r:>4.0%} / {c:>4.0%} / {c - r:+5.0%}".ljust(col_w))
        print(fn.ljust(fn_w), end="  ")
        print("  ".join(cells))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("samples", type=Path)
    p.add_argument("--compare", type=Path, default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    stats = analyze(args.samples)
    if args.compare:
        ref_stats = analyze(args.compare)
        if args.json:
            print(json.dumps({"reference": ref_stats, "candidate": stats}, indent=2))
        else:
            print(f"reference: {args.compare}")
            print(f"candidate: {args.samples}\n")
            _print_compare(ref_stats, stats)
        return
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(f"file: {args.samples}\n")
        _print_one(stats)


if __name__ == "__main__":
    main()
