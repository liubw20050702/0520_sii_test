#!/usr/bin/env python3
"""Add supervised CoT to the current symbolic-regression SFT jsonl.

Input rows must follow the current Slime SFT format:
{
  "messages": [{"role": "user", ...}, {"role": "assistant", ...}],
  "images": [...],
  "tools": [...],
  "metadata": {"expression_numpy": ..., "test_points": ...}
}

The output keeps the same training schema. Only the assistant target is changed
to:
<think>...</think><tool_call>{"name":"submit_expression", ...}</tool_call>
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT
    / "0518_dataBuilder_liubw"
    / "in_domain"
    / "output"
    / "ind_v4"
    / "sft_rl"
    / "sft_train.jsonl"
)
DEFAULT_OUT_DIR = ROOT / "data_indomain_cot"
DEFAULT_MODEL_PATH = ROOT / "ours_public" / "Qwen3.6-35B-A3B-FP8"
DEFAULT_PROMPT_PATH = DEFAULT_OUT_DIR / "prompt.txt"
EVAL_ALIGNED_MAX_NEW_TOKENS = 16384
EVAL_ALIGNED_MAX_MODEL_LEN = 32768
COT_PROMPT_TEMPLATE = """<image>
You are a symbolic regression expert. Given a function curve plot and reference information, infer the underlying mathematical function.

{function_hints}
{data_points}
{axis_note}

You must reason briefly inside <think>...</think>, then call submit_expression exactly once with the inferred numpy expression for f(x).

Reasoning guidance:
- Use the plot as the primary signal and the reference points as numerical checks.
- Identify the likely function family from curve shape, periodicity, monotonicity, symmetry, saturation, peaks, valleys, intercepts, and crossings.
- Keep the reasoning concise and focused on evidence that supports the final expression.

Rules:
- Use only valid numpy syntax.
- Use numpy functions with the np. prefix.
- The variable must be named x.
- Prefer a simple closed-form formula that matches both the global curve and the reference points.
- If the function is nearly constant, submit a constant expression such as 3.5 + 0*x.
- Do not output text after the tool call."""

POINT_RE = re.compile(
    r"\((-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?),\s*"
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)"
)
NP_FUNC_RE = re.compile(
    r"np\.(sin|cos|exp|log|sqrt|abs|tanh|tan|sinh|cosh|arctan|arcsin|arccos)\b"
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
CONTAMINATION_RE = re.compile(
    r"\b("
    r"the user wants|assistant target|target expression|i need to|draft mentions|"
    r"draft provided|output exactly|category:|stats:|diff_pos|diff_neg|"
    r"json|metadata|system prompt|reasoning trace"
    r")\b|```|<think>|</think>|<tool_call>|</tool_call>",
    re.I,
)


def fmt_num(v: float, digits: int = 4) -> str:
    if not math.isfinite(v):
        return "nan"
    if abs(v) < 0.5 * 10 ** (-digits):
        v = 0.0
    s = f"{v:.{digits}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def load_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_prompt_template(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    if path == DEFAULT_PROMPT_PATH:
        return COT_PROMPT_TEMPLATE
    raise FileNotFoundError(f"prompt template not found: {path}")


def assistant_tool_call(expression: str) -> str:
    payload = {"name": "submit_expression", "arguments": {"expression": expression}}
    return "<tool_call>" + json.dumps(payload, ensure_ascii=False) + "</tool_call>"


def extract_expression(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    expr = metadata.get("expression_numpy")
    if expr:
        return str(expr)

    for msg in row.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        m = re.search(r"<tool_call>(.*?)</tool_call>", msg.get("content", ""), re.S)
        if not m:
            continue
        try:
            payload = json.loads(m.group(1))
            return str(payload["arguments"]["expression"])
        except (KeyError, TypeError, json.JSONDecodeError):
            pass
    raise ValueError("row has no metadata.expression_numpy or assistant tool_call")


def extract_user_prompt(row: dict[str, Any]) -> str:
    for msg in row.get("messages", []):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


def parse_reference_points(prompt: str) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in POINT_RE.findall(prompt)]


def metadata_points(row: dict[str, Any]) -> list[tuple[float, float]]:
    pts = (row.get("metadata") or {}).get("test_points") or []
    out: list[tuple[float, float]] = []
    for item in pts:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((float(item[0]), float(item[1])))
    return out


def sorted_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return sorted(points, key=lambda p: p[0])


def interpolate(points: list[tuple[float, float]], x: float) -> float | None:
    pts = sorted_points(points)
    if not pts or x < pts[0][0] or x > pts[-1][0]:
        return None
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= x <= x1:
            if x1 == x0:
                return y0
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def local_extrema(points: list[tuple[float, float]], span: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    pts = sorted_points(points)
    peaks: list[tuple[float, float]] = []
    valleys: list[tuple[float, float]] = []
    if len(pts) < 3:
        return peaks, valleys
    tol = max(span * 1e-4, 1e-9)
    prev_sign = 0
    for i in range(1, len(pts)):
        dy = pts[i][1] - pts[i - 1][1]
        sign = 1 if dy > tol else -1 if dy < -tol else 0
        if sign == 0:
            continue
        if prev_sign > 0 and sign < 0:
            peaks.append(pts[i - 1])
        elif prev_sign < 0 and sign > 0:
            valleys.append(pts[i - 1])
        prev_sign = sign
    return peaks, valleys


def zero_crossings(points: list[tuple[float, float]]) -> list[float]:
    pts = sorted_points(points)
    xs: list[float] = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 == 0:
            xs.append(x0)
        elif y0 * y1 < 0:
            t = -y0 / (y1 - y0)
            xs.append(x0 + t * (x1 - x0))
    return xs


def symmetry_scores(points: list[tuple[float, float]], centers: list[float]) -> dict[str, Any]:
    pts = sorted_points(points)
    if len(pts) < 8:
        return {"even": None, "odd": None}
    ys = [p[1] for p in pts]
    scale = max(max(ys) - min(ys), 1e-9)
    xmin, xmax = pts[0][0], pts[-1][0]
    results: dict[str, tuple[float, float]] = {}

    for kind in ("even", "odd"):
        best: tuple[float, float] | None = None
        for c in centers:
            radius = min(c - xmin, xmax - c)
            if radius <= 0:
                continue
            offsets = [radius * (0.15 + 0.8 * i / 8.0) for i in range(9)]
            yc = interpolate(pts, c)
            if yc is None:
                continue
            errs = []
            for d in offsets:
                y_left = interpolate(pts, c - float(d))
                y_right = interpolate(pts, c + float(d))
                if y_left is None or y_right is None:
                    continue
                if kind == "even":
                    errs.append(abs(y_left - y_right) / scale)
                else:
                    errs.append(abs((y_left - yc) + (y_right - yc)) / scale)
            if not errs:
                continue
            score = float(sum(errs) / len(errs))
            if best is None or score < best[1]:
                best = (float(c), score)
        results[kind] = best
    return {"even": results.get("even"), "odd": results.get("odd")}


def point_stats(points: list[tuple[float, float]], source: str) -> dict[str, Any]:
    pts = sorted_points(points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    y_min = min(ys)
    y_max = max(ys)
    i_min = ys.index(y_min)
    i_max = ys.index(y_max)
    span = y_max - y_min
    amp = span / 2.0
    diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    tol = max(span * 1e-4, 1e-9)
    pos = sum(d > tol for d in diffs)
    neg = sum(d < -tol for d in diffs)
    flat = len(diffs) - pos - neg
    if len(diffs) == 0:
        monotonicity = "insufficient"
    elif pos / len(diffs) > 0.9:
        monotonicity = "mostly increasing"
    elif neg / len(diffs) > 0.9:
        monotonicity = "mostly decreasing"
    elif pos > 0 and neg > 0:
        monotonicity = "mixed with turning points"
    else:
        monotonicity = "nearly flat"
    peaks, valleys = local_extrema(pts, span)
    centers = [0.0, (xs[0] + xs[-1]) / 2.0, xs[i_max], xs[i_min]]
    sym = symmetry_scores(pts, centers)
    return {
        "source": source,
        "n": len(pts),
        "x_min": xs[0],
        "x_max": xs[-1],
        "y_min": y_min,
        "y_max": y_max,
        "x_at_min": xs[i_min],
        "x_at_max": xs[i_max],
        "y_mid": (y_max + y_min) / 2.0,
        "y_mean": float(sum(ys) / len(ys)),
        "amplitude": amp,
        "span": span,
        "monotonicity": monotonicity,
        "diff_pos": pos,
        "diff_neg": neg,
        "diff_flat": flat,
        "peaks": peaks[:4],
        "valleys": valleys[:4],
        "zero_crossings": zero_crossings(pts)[:5],
        "symmetry": sym,
    }


class MathNamespace:
    sin = staticmethod(math.sin)
    cos = staticmethod(math.cos)
    tan = staticmethod(math.tan)
    tanh = staticmethod(math.tanh)
    sinh = staticmethod(math.sinh)
    cosh = staticmethod(math.cosh)
    exp = staticmethod(math.exp)
    log = staticmethod(math.log)
    sqrt = staticmethod(math.sqrt)
    abs = staticmethod(abs)
    arctan = staticmethod(math.atan)
    arcsin = staticmethod(math.asin)
    arccos = staticmethod(math.acos)


def safe_eval_expression(expr: str, xs: list[float]) -> list[float] | None:
    out: list[float] = []
    try:
        for xv in xs:
            value = eval(expr, {"__builtins__": {}, "np": MathNamespace, "x": float(xv)})
            out.append(float(value))
    except Exception:
        return None
    return out


def validation_points(expr: str, visible_points: list[tuple[float, float]], stats_points: list[tuple[float, float]]) -> list[dict[str, float]]:
    pts = sorted_points(visible_points or stats_points)
    if not pts:
        return []
    idxs = sorted(set([0, len(pts) // 2, len(pts) - 1]))
    chosen = [pts[i] for i in idxs]
    preds = safe_eval_expression(expr, [p[0] for p in chosen])
    out: list[dict[str, float]] = []
    for i, (x, y) in enumerate(chosen):
        pred = preds[i] if preds is not None else float("nan")
        out.append({"x": x, "y": y, "pred": pred, "err": abs(pred - y) if math.isfinite(pred) else float("nan")})
    return out


def expression_profile_points(
    expr: str,
    ref_points: list[tuple[float, float]],
    test_points: list[tuple[float, float]],
    count: int = 160,
) -> list[tuple[float, float]]:
    available = ref_points + test_points
    if len(available) < 2:
        return []
    xs = [p[0] for p in available]
    xmin = min(xs)
    xmax = max(xs)
    if xmax <= xmin:
        return []
    grid = [xmin + (xmax - xmin) * i / (count - 1) for i in range(count)]
    ys = safe_eval_expression(expr, grid)
    if ys is None:
        return []
    pts = [(x, y) for x, y in zip(grid, ys) if math.isfinite(y)]
    if len(pts) < 2:
        return []
    return pts


def ast_parse(expr: str) -> ast.AST | None:
    try:
        return ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None


def unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "?"


def collect_top_terms(node: ast.AST | None) -> list[str]:
    if node is None:
        return []

    def walk(n: ast.AST, sign: int) -> list[str]:
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return walk(n.left, sign) + walk(n.right, sign)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub):
            return walk(n.left, sign) + walk(n.right, -sign)
        text = unparse(n)
        return [text if sign > 0 else "-(" + text + ")"]

    return walk(node, 1)


def contains_call(node: ast.AST | None, names: set[str]) -> bool:
    if node is None:
        return False
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if f"{func.value.id}.{func.attr}" in names:
                return True
    return False


def contains_power_of_x(node: ast.AST | None, exponent: int) -> bool:
    if node is None:
        return False
    for child in ast.walk(node):
        if not isinstance(child, ast.BinOp) or not isinstance(child.op, ast.Pow):
            continue
        left = child.left
        right = child.right
        if isinstance(left, ast.Name) and left.id == "x":
            if isinstance(right, ast.Constant) and right.value == exponent:
                return True
    return False


def collect_top_factors(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return collect_top_factors(node.left) + collect_top_factors(node.right)
    return [unparse(node)]


def is_nonconstant_factor(text: str) -> bool:
    if "x" not in text:
        return False
    try:
        ast.literal_eval(text)
        return False
    except Exception:
        return True


def classify_expression(expr: str) -> dict[str, Any]:
    node = ast_parse(expr)
    terms = collect_top_terms(node)
    factors = collect_top_factors(node)
    nonconst_factors = [f for f in factors if is_nonconstant_factor(f)]
    funcs = ["np." + m.group(1) for m in NP_FUNC_RE.finditer(expr)]
    has_gaussian = bool(re.search(r"np\.exp\s*\(\s*-[^)]*x\s*\*\*\s*2", expr))
    has_wrapper = contains_call(node, {"np.log", "np.sqrt", "np.abs"})
    has_inverse_trig = contains_call(node, {"np.arctan", "np.arcsin", "np.arccos"})
    has_hyperbolic = contains_call(node, {"np.tanh", "np.sinh", "np.cosh"})
    has_tan = contains_call(node, {"np.tan"})
    has_quadratic_phase = contains_power_of_x(node, 2) and (
        contains_call(node, {"np.sin", "np.cos"}) or "np.sin" in expr or "np.cos" in expr
    )

    if len(terms) > 1:
        category = "sum"
    elif len(nonconst_factors) >= 2:
        category = "product"
    elif has_gaussian:
        category = "gaussian"
    elif has_wrapper:
        category = "log_sqrt_abs"
    elif has_inverse_trig:
        category = "inverse_trig"
    elif has_hyperbolic:
        category = "hyperbolic"
    elif has_tan:
        category = "tan"
    elif "np.sin" in expr or "np.cos" in expr:
        category = "sin_cos"
    elif "np.exp" in expr:
        category = "exp"
    else:
        category = "generic"
    return {
        "category": category,
        "terms": terms,
        "factors": factors,
        "nonconstant_factors": nonconst_factors,
        "functions": funcs,
        "has_gaussian": has_gaussian,
        "has_wrapper": has_wrapper,
        "has_inverse_trig": has_inverse_trig,
        "has_hyperbolic": has_hyperbolic,
        "has_tan": has_tan,
        "has_quadratic_phase": has_quadratic_phase,
    }


def describe_extrema(stats: dict[str, Any]) -> str:
    peak = f"peak ({fmt_num(stats['x_at_max'])}, {fmt_num(stats['y_max'])})"
    valley = f"valley ({fmt_num(stats['x_at_min'])}, {fmt_num(stats['y_min'])})"
    return peak + "; " + valley


def describe_symmetry(stats: dict[str, Any]) -> str:
    sym = stats.get("symmetry") or {}
    even = sym.get("even")
    odd = sym.get("odd")
    candidates = [(name, value) for name, value in (("even", even), ("odd", odd)) if value]
    if not candidates:
        return "no strong symmetry"
    name, (center, score) = min(candidates, key=lambda item: item[1][1])
    return f"{name} symmetry near x={fmt_num(center)} (err {fmt_num(score, 3)})"


def describe_validation(vals: list[dict[str, float]]) -> str:
    chunks = []
    for item in vals[:1]:
        chunks.append(
            f"x={fmt_num(item['x'])}: y={fmt_num(item['y'])}, "
            f"pred={fmt_num(item['pred'])}, err={fmt_num(item['err'], 5)}"
        )
    return "; ".join(chunks)


def choose_validation(vals: list[dict[str, float]]) -> dict[str, float] | None:
    finite = [
        item
        for item in vals
        if math.isfinite(item.get("x", float("nan")))
        and math.isfinite(item.get("y", float("nan")))
        and math.isfinite(item.get("pred", float("nan")))
    ]
    if not finite:
        return None
    return min(finite, key=lambda item: abs(item["x"]))


def validation_sentence(vals: list[dict[str, float]]) -> str:
    item = choose_validation(vals)
    if item is None:
        return "The expression is then submitted as the simplest formula consistent with the sampled curve."
    return (
        f"At the reference point x={fmt_num(item['x'])}, it predicts {fmt_num(item['pred'])} "
        f"against y={fmt_num(item['y'])}, so the visible data support the final expression."
    )


def intercept_sentence(points: list[tuple[float, float]]) -> str | None:
    if not points:
        return None
    y0 = interpolate(points, 0.0)
    if y0 is None:
        return None
    return f"the y-intercept is about {fmt_num(y0)}"


def x_crossing_phrase(stats: dict[str, Any]) -> str | None:
    xs = stats.get("zero_crossings") or []
    if not xs:
        return None
    return "x-intercepts near " + ", ".join(fmt_num(x) for x in xs[:3])


def extrema_phrase(stats: dict[str, Any]) -> str:
    return (
        f"a high point near ({fmt_num(stats['x_at_max'])}, {fmt_num(stats['y_max'])}) "
        f"and a low point near ({fmt_num(stats['x_at_min'])}, {fmt_num(stats['y_min'])})"
    )


def midline_phrase(stats: dict[str, Any]) -> str:
    return f"midline about {fmt_num(stats['y_mid'])}"


def shape_sentence(facts: dict[str, Any]) -> str:
    stats = facts["stats"]
    category = facts["classification"]["category"]
    if category == "sin_cos":
        return (
            f"The curve is oscillatory, spanning y from {fmt_num(stats['y_min'])} to "
            f"{fmt_num(stats['y_max'])} around a {midline_phrase(stats)}."
        )
    if category == "exp":
        direction = "rises" if stats["diff_pos"] >= stats["diff_neg"] else "decays"
        return (
            f"The curve {direction} smoothly across the window, moving from about "
            f"{fmt_num(stats['y_min'])} to {fmt_num(stats['y_max'])} without repeated turns."
        )
    if category == "gaussian":
        return (
            f"The curve forms a single rounded peak with symmetric falloff, reaching about "
            f"{fmt_num(stats['y_max'])} near x={fmt_num(stats['x_at_max'])}."
        )
    if category == "product":
        return (
            f"The curve mixes a changing envelope with internal oscillation, with values from "
            f"{fmt_num(stats['y_min'])} to {fmt_num(stats['y_max'])}."
        )
    if category == "sum":
        return (
            f"The curve shows more than one behavior at once: the range is "
            f"{fmt_num(stats['y_min'])} to {fmt_num(stats['y_max'])} and the trend is {stats['monotonicity']}."
        )
    if category == "log_sqrt_abs":
        return (
            f"The curve has a one-sided or compressed shape, with endpoint behavior and curvature not matching a plain trig wave."
        )
    if category == "inverse_trig":
        return "The curve changes smoothly and bends toward saturation, which is typical of an inverse-trigonometric transform."
    if category == "hyperbolic":
        return "The curve shows saturation or steep hyperbolic growth rather than a simple periodic wave."
    if category == "tan":
        return "The curve has tangent-like steepening, so local slope and sign changes are more informative than amplitude alone."
    return (
        f"The curve has y range {fmt_num(stats['y_min'])} to {fmt_num(stats['y_max'])} "
        f"with a {stats['monotonicity']} trend."
    )


def family_sentence(facts: dict[str, Any]) -> str:
    expr = facts["expression"]
    stats = facts["stats"]
    cls = facts["classification"]
    hints = facts.get("hints") or cls.get("functions") or []
    hint_text = ", ".join(hints) if hints else "the available functions"
    category = cls["category"]
    if category == "sin_cos":
        if "np.sin" in hints and "np.cos" not in hints:
            trig_family = "sine"
        elif "np.cos" in hints and "np.sin" not in hints:
            trig_family = "cosine"
        else:
            trig_family = "sine or cosine"
        return f"The allowed functions point to a {trig_family} family; {extrema_phrase(stats)} fix the amplitude, frequency, and phase."
    if category == "exp":
        return f"Given {hint_text}, a one-sided exponential is the simplest family because the curve is monotone rather than periodic."
    if category == "gaussian":
        return "The symmetry around the peak selects an exp(-c*x**2) form rather than a one-sided exponential."
    if category == "product":
        factors = ", ".join(cls["nonconstant_factors"][:3])
        return f"The expression should combine factors rather than use one basis alone; the visible envelope and carrier correspond to {factors}."
    if category == "sum":
        terms = ", ".join(cls["terms"][:3])
        return f"An additive model is needed because no single allowed basis explains all bends; the main terms are {terms}."
    if category == "log_sqrt_abs":
        wrappers = ", ".join(f for f in ("np.log", "np.sqrt", "np.abs") if f in expr)
        return f"The wrapper {wrappers or 'term'} explains the compression or boundary behavior, while the inner x-dependence sets the curve's position."
    if category == "inverse_trig":
        funcs = ", ".join(f for f in ("np.arctan", "np.arcsin", "np.arccos") if f in expr)
        return f"The inverse-trigonometric component {funcs or 'term'} matches the bounded bend better than a pure polynomial-like trend."
    if category == "hyperbolic":
        funcs = ", ".join(f for f in ("np.tanh", "np.sinh", "np.cosh") if f in expr)
        return f"The hyperbolic component {funcs or 'term'} accounts for the saturation or steep growth visible in the curve."
    if category == "tan":
        return "The tangent family explains the steep local change, while scale and phase are constrained by the reference points."
    return f"Among {hint_text}, the chosen family is the simplest one consistent with the observed range and turning behavior."


def constraint_sentence(facts: dict[str, Any]) -> str:
    stats = facts["stats"]
    category = facts["classification"]["category"]
    pieces: list[str] = []
    intercept = intercept_sentence(facts.get("stats_points") or facts.get("reference_points") or [])
    crossings = x_crossing_phrase(stats)
    if intercept:
        pieces.append(intercept)
    if crossings:
        pieces.append(crossings)
    if category == "sin_cos":
        if not pieces:
            pieces.append("the peak-trough spacing fixes phase and frequency")
    elif category == "gaussian":
        pieces.append("the peak height and symmetric decay set scale and width")
    elif category in {"product", "sum"}:
        pieces.append(extrema_phrase(stats))
    elif category == "exp":
        pieces.append(f"the endpoint ratio over x=[{fmt_num(stats['x_min'])}, {fmt_num(stats['x_max'])}] fixes the exponent scale")
    else:
        pieces.append(f"the sampled endpoints and curvature fix the scale and shift")
    return "Together, " + "; ".join(pieces[:3]) + "."


def facts_for_row(row: dict[str, Any]) -> dict[str, Any]:
    expr = extract_expression(row)
    prompt = extract_user_prompt(row)
    ref_points = parse_reference_points(prompt)
    test_pts = metadata_points(row)
    profile_pts = expression_profile_points(expr, ref_points, test_pts)
    stats_pts = profile_pts or (test_pts if len(test_pts) >= 8 else ref_points)
    if len(stats_pts) < 2:
        raise ValueError("not enough points for CoT statistics")
    if profile_pts:
        stats_source = "expression_profile"
    elif stats_pts is test_pts:
        stats_source = "test_points"
    else:
        stats_source = "data_points_text"
    stats = point_stats(stats_pts, stats_source)
    vals = validation_points(expr, ref_points, stats_pts)
    cls = classify_expression(expr)
    hints = (row.get("metadata") or {}).get("function_hints") or []
    return {
        "expression": expr,
        "difficulty": (row.get("metadata") or {}).get("difficulty"),
        "hints": hints,
        "reference_points": ref_points,
        "stats_points": stats_pts,
        "classification": cls,
        "stats": stats,
        "validation": vals,
    }


def base_fact_sentence(facts: dict[str, Any]) -> str:
    s = facts["stats"]
    return (
        f"Range: x=[{fmt_num(s['x_min'])}, {fmt_num(s['x_max'])}], "
        f"y=[{fmt_num(s['y_min'])}, {fmt_num(s['y_max'])}], "
        f"half-range {fmt_num(s['amplitude'])}, trend {s['monotonicity']}."
    )


def filter_sentence(facts: dict[str, Any], keep: str, reject: str) -> str:
    hints = facts.get("hints") or facts["classification"].get("functions") or []
    hint_text = ", ".join(hints) if hints else "the available functions"
    return f"From {hint_text}, keep {keep}; reject {reject}."


def build_template_cot(facts: dict[str, Any]) -> str:
    expr = facts["expression"]
    return " ".join(
        [
            shape_sentence(facts),
            family_sentence(facts),
            constraint_sentence(facts),
            f"These constraints lead to {expr}. {validation_sentence(facts['validation'])}",
        ]
    )


def render_user_prompt(row: dict[str, Any], facts: dict[str, Any], template: str) -> str:
    metadata = row.get("metadata") or {}
    hints = metadata.get("function_hints") or facts.get("hints") or []
    function_hints = (
        "Available functions: " + ", ".join(str(h) for h in hints) + "\n"
        if hints
        else ""
    )

    ref_points = facts.get("reference_points") or []
    data_points = (
        "Reference points: "
        + "  ".join(f"({x:.4f}, {y:.4f})" for x, y in ref_points)
        + "\n"
        if ref_points
        else ""
    )

    return template.format(
        function_hints=function_hints,
        data_points=data_points,
        axis_note="",
    )


def local_model_messages(facts: dict[str, Any], draft: str) -> list[dict[str, str]]:
    compact = {
        "expression": facts["expression"],
        "difficulty": facts.get("difficulty"),
        "function_hints": facts.get("hints"),
        "category": facts["classification"]["category"],
        "functions": facts["classification"].get("functions"),
        "terms": facts["classification"].get("terms")[:5],
        "factors": facts["classification"].get("nonconstant_factors")[:5],
        "stats": {
            k: facts["stats"][k]
            for k in (
                "source",
                "n",
                "x_min",
                "x_max",
                "y_min",
                "y_max",
                "x_at_min",
                "x_at_max",
                "y_mid",
                "amplitude",
                "monotonicity",
                "diff_pos",
                "diff_neg",
                "peaks",
                "valleys",
                "zero_crossings",
                "symmetry",
            )
        },
        "validation": facts["validation"],
        "draft": draft,
    }
    return [
        {
            "role": "system",
            "content": (
                "Rewrite the provided symbolic-regression reasoning into clean training text. "
                "Use four short English sentences in this order: curve shape, function family, numeric constraints, final formula with one reference-point check. "
                "Do not mention prompts, JSON, metadata, drafts, categories, token counts, instructions, or data-generation process. "
                "Keep the final formula unchanged. Return only the reasoning text, with no tags and no tool call."
            ),
        },
        {
            "role": "user",
            "content": (
                "Facts:\n"
                + json.dumps(compact, ensure_ascii=False)
                + "\n\nDraft reasoning to rewrite:\n"
                + draft
            ),
        },
    ]


def _load_vllm_runtime() -> tuple[Any, Any]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "vllm is required for --backend local_vllm. Install vllm first."
        ) from exc
    return LLM, SamplingParams


def _chat_template_kwargs_for_model(model_path: str) -> dict[str, Any]:
    return {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "preserve_thinking": True,
        },
        "chat_template": None,
    }


_VLLM_CACHE: dict[str, Any] = {}


def get_vllm_client(
    model_path: str,
    tensor_parallel_size: int,
    enforce_eager: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    kv_cache_memory_bytes: int | None,
) -> tuple[Any, Any]:
    cache_key = (
        f"{model_path}|tp={tensor_parallel_size}|eager={int(enforce_eager)}"
        f"|maxlen={max_model_len}|gpuutil={gpu_memory_utilization:.3f}"
        f"|kvcache={kv_cache_memory_bytes if kv_cache_memory_bytes is not None else 'none'}"
    )
    cached = _VLLM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    LLM, SamplingParams = _load_vllm_runtime()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="auto",
        max_model_len=max_model_len,
        tensor_parallel_size=tensor_parallel_size,
        enforce_eager=enforce_eager,
        gpu_memory_utilization=gpu_memory_utilization,
        kv_cache_memory_bytes=kv_cache_memory_bytes,
        language_model_only=True,
    )
    _VLLM_CACHE[cache_key] = (llm, SamplingParams)
    return llm, SamplingParams


def call_local_vllm(
    messages: list[dict[str, str]],
    model_path: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    tensor_parallel_size: int,
    enforce_eager: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    kv_cache_memory_bytes: int | None,
) -> str:
    llm, SamplingParams = get_vllm_client(
        model_path,
        tensor_parallel_size,
        enforce_eager,
        max_model_len,
        gpu_memory_utilization,
        kv_cache_memory_bytes,
    )
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    extra_kwargs = _chat_template_kwargs_for_model(model_path)
    outputs = llm.chat(
        [messages],
        sampling_params=sampling_params,
        add_generation_prompt=True,
        **extra_kwargs,
    )
    text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
    return str(text)


def normalize_think(text: str) -> str:
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    m = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    if m:
        text = m.group(1).strip()
    text = text.replace("<think>", "").replace("</think>", "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def has_contamination(text: str) -> bool:
    return bool(CONTAMINATION_RE.search(text))


def usable_cot(text: str) -> bool:
    return bool(text) and not CJK_RE.search(text) and not has_contamination(text)


def make_cot(
    facts: dict[str, Any],
    backend: str,
    model_path: Path,
    temperature: float,
    max_tokens: int,
    timeout: float,
    max_retries: int,
    tensor_parallel_size: int,
    enforce_eager: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    kv_cache_memory_bytes: int | None,
) -> str:
    draft = build_template_cot(facts)
    if backend == "template":
        if not usable_cot(draft):
            raise ValueError("template CoT is not usable")
        return draft
    if backend != "local_vllm":
        raise ValueError(f"unsupported backend: {backend}")
    if not model_path.exists():
        raise FileNotFoundError(f"local model path not found: {model_path}")

    messages = local_model_messages(facts, draft)
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            cot = normalize_think(
                call_local_vllm(
                    messages=messages,
                    model_path=str(model_path),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    tensor_parallel_size=tensor_parallel_size,
                    enforce_eager=enforce_eager,
                    max_model_len=max_model_len,
                    gpu_memory_utilization=gpu_memory_utilization,
                    kv_cache_memory_bytes=kv_cache_memory_bytes,
                )
            )
            return cot if usable_cot(cot) else draft
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"local vLLM generation failed after {max_retries} attempts: {last_error}")


def build_output_rows(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    sft_rows: list[dict[str, Any]] = []
    rl_rows: list[dict[str, Any]] = []
    first_prompt = ""
    model_path = args.model_path.resolve()
    prompt_template = None
    if not args.keep_input_prompt:
        prompt_template = load_prompt_template(args.prompt_file)

    for idx, row in enumerate(rows):
        facts = facts_for_row(row)
        cot = make_cot(
            facts=facts,
            backend=args.backend,
            model_path=model_path,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            max_retries=args.max_retries,
            tensor_parallel_size=args.tensor_parallel_size,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        )
        expr = facts["expression"]
        input_user_messages = [
            m for m in row.get("messages", []) if m.get("role") != "assistant"
        ]
        if args.keep_input_prompt:
            user_messages = copy.deepcopy(input_user_messages)
        else:
            assert prompt_template is not None
            user_messages = [
                {"role": "user", "content": render_user_prompt(row, facts, prompt_template)}
            ]
        if user_messages and not first_prompt:
            first_prompt = str(user_messages[0].get("content", ""))

        sft = copy.deepcopy(row)
        sft["messages"] = copy.deepcopy(user_messages) + [
            {"role": "assistant", "content": f"<think>{cot}</think>{assistant_tool_call(expr)}"}
        ]
        metadata = copy.deepcopy(sft.get("metadata") or {})
        metadata["cot"] = {
            "backend": args.backend,
            "model_path": str(model_path) if args.backend == "local_vllm" else None,
            "category": facts["classification"]["category"],
            "stats_source": facts["stats"]["source"],
        }
        sft["metadata"] = metadata
        sft_rows.append(sft)

        rl = copy.deepcopy(row)
        rl["messages"] = copy.deepcopy(user_messages)
        rl_metadata = copy.deepcopy(rl.get("metadata") or {})
        rl_metadata["cot"] = metadata["cot"]
        rl["metadata"] = rl_metadata
        rl_rows.append(rl)

        if args.sleep > 0 and idx + 1 < len(rows):
            time.sleep(args.sleep)
        if args.progress and (idx + 1) % args.progress == 0:
            print(f"processed {idx + 1}/{len(rows)}", file=sys.stderr, flush=True)

    return sft_rows, rl_rows, first_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CoT-augmented SFT data in the current Slime training format."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="current sft_train.jsonl input")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="output directory")
    parser.add_argument(
        "--backend",
        choices=("template", "local_vllm"),
        default="template",
        help="template deterministically builds clean CoT; local_vllm optionally rewrites it and falls back on validation failure",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="local Qwen3.6 model path",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=DEFAULT_PROMPT_PATH,
        help="prompt template used to rewrite the user message",
    )
    parser.add_argument(
        "--keep-input-prompt",
        action="store_true",
        help="preserve input user messages instead of rendering --prompt-file",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=EVAL_ALIGNED_MAX_NEW_TOKENS,
        help="local_vllm generation token limit; aligned with eval.py MAX_NEW_TOKENS",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--tensor-parallel-size", type=int, default=8, help="vLLM tensor parallel size")
    parser.add_argument("--enforce-eager", action="store_true", help="pass enforce_eager=True to vLLM")
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=EVAL_ALIGNED_MAX_MODEL_LEN,
        help="vLLM max model length; aligned with eval.py",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.7,
        help="fraction of GPU memory vLLM may use",
    )
    parser.add_argument(
        "--kv-cache-memory-bytes",
        type=int,
        default=None,
        help="manual KV cache size in bytes; when set, vLLM skips memory profiling",
    )
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between generation calls")
    parser.add_argument("--progress", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true", help="print one generated row and do not write files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input, args.limit)
    if not rows:
        raise SystemExit(f"no rows loaded from {args.input}")

    sft_rows, rl_rows, first_prompt = build_output_rows(rows, args)
    if args.dry_run:
        print(json.dumps(sft_rows[0], ensure_ascii=False, indent=2))
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.out_dir / "sft_train.jsonl"
    rl_path = args.out_dir / "rl_train.jsonl"
    dump_jsonl(sft_path, sft_rows)
    dump_jsonl(rl_path, rl_rows)
    (args.out_dir / "prompt_preview.txt").write_text(
        COT_PROMPT_TEMPLATE + "\n", encoding="utf-8"
    )
    config = {
        "input": str(args.input),
        "backend": args.backend,
        "model_path": str(args.model_path.resolve()),
        "prompt_file": str(args.prompt_file.resolve()) if args.prompt_file.exists() else str(args.prompt_file),
        "keep_input_prompt": args.keep_input_prompt,
        "limit": args.limit,
        "tensor_parallel_size": args.tensor_parallel_size,
        "enforce_eager": args.enforce_eager,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
        "cot_language": "en",
        "aligned_eval_max_new_tokens": EVAL_ALIGNED_MAX_NEW_TOKENS,
        "aligned_eval_max_model_len": EVAL_ALIGNED_MAX_MODEL_LEN,
        "schema": "messages/images/tools/metadata; assistant=<think>...</think><tool_call>...</tool_call>",
    }
    (args.out_dir / "cot_generation_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(sft_rows)} rows")
    print(f"sft: {sft_path}")
    print(f"rl:  {rl_path}")


if __name__ == "__main__":
    main()
