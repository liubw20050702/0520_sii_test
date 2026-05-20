#!/usr/bin/env python3
"""Generate OOD symbolic-regression data.

Outputs a dev-compatible `samples.jsonl` + `images/` tree, plus SFT/RL JSONL
files with the same outer format as the existing training data.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-ood")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter


DIFFICULTIES = ("easy", "medium", "hard", "expert", "extreme")
DEFAULT_TOTAL = 300
DEFAULT_SEED = 20260519
DEFAULT_RETRIES = 300
TEST_N = 50
Y_ABS_MAX = 1e5
Y_VAR_MIN = 1e-7

EVAL_GLOBALS = {"np": np, "__builtins__": {}}

ALL_HINTS = [
    "np.sin",
    "np.cos",
    "np.tan",
    "np.exp",
    "np.log",
    "np.sqrt",
    "np.abs",
    "np.tanh",
    "np.arctan",
    "np.arcsin",
    "np.arccos",
    "np.sinh",
    "np.cosh",
]

_NP_FN_RE = re.compile(
    r"np\.(sin|cos|tan|exp|log|sqrt|abs|tanh|arctan|arcsin|arccos|sinh|cosh)\b"
)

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


PROMPT_TEMPLATES = [
    """<image>
You are a symbolic regression expert. Given a function curve plot and reference information, call submit_expression with the inferred numpy expression.

{function_hints}{data_points}Rules:
- Use only numpy (np.) functions.
- The variable must be named x.
- Return exactly one expression through the submit_expression tool.
- Prefer a simple closed-form formula that matches the global curve.
- If the function is nearly constant, submit a constant expression such as 3.5 + 0*x.""",
    """<image>
Infer the closed-form numpy expression for the plotted scalar function f(x). Use the reference observations as numeric checks, then call submit_expression.

{data_points}{function_hints}Rules:
- Use only numpy (np.) functions.
- The variable must be named x.
- Return exactly one expression through the submit_expression tool.
- Prefer the simplest formula that explains the entire curve.""",
    """<image>
Find a numpy expression for this curve. The figure style, axis range, and point placement may differ from the usual examples; the plotted curve and reference values describe the same f(x).

{function_hints}{data_points}Rules:
- Use only numpy (np.) functions and variable x.
- Return exactly one expression through submit_expression.
- Hints may contain distractors or omit a needed basis function.""",
    """<image>
Solve this symbolic-regression task from the curve image and the rounded reference samples.

{data_points}{function_hints}Output rule:
- Call submit_expression once with a single numpy expression in variable x.
- Do not introduce variables other than x.
- Match the global curve rather than only the listed samples.""",
]


def fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-10:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def signed(rng: np.random.Generator, mag: float) -> float:
    return -mag if rng.random() < 0.5 else mag


def choice(rng: np.random.Generator, vals: list[float]) -> float:
    return float(vals[int(rng.integers(0, len(vals)))])


def coeff(rng: np.random.Generator, lo: float, hi: float, step: float = 0.05) -> float:
    n = int(round((hi - lo) / step))
    return float(lo + step * int(rng.integers(0, n + 1)))


def extract_true_hints(expr_numpy: str) -> list[str]:
    seen: list[str] = []
    for match in _NP_FN_RE.finditer(expr_numpy):
        name = "np." + match.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def to_plain(expr_numpy: str) -> str:
    return re.sub(r"\bnp\.", "", expr_numpy)


def sample_expression(diff: str, rng: np.random.Generator) -> tuple[str, str, list[str], str]:
    expr = {
        "easy": _expr_easy,
        "medium": _expr_medium,
        "hard": _expr_hard,
        "expert": _expr_expert,
        "extreme": _expr_extreme,
    }[diff](rng)
    return expr, to_plain(expr), extract_true_hints(expr), _shape_tag(expr)


def _shape_tag(expr: str) -> str:
    if "x ** 2" in expr and "np.sin" in expr:
        return "chirp_or_quadratic_phase"
    if "np.exp" in expr and "np.sin" in expr:
        return "localized_oscillation"
    if "/" in expr:
        return "rational_or_peak"
    if "np.arctan" in expr or "np.tanh" in expr:
        return "step_or_saturation"
    if "np.sqrt" in expr or "np.abs" in expr:
        return "kink_or_cusp"
    return "composite"


def _expr_easy(rng: np.random.Generator) -> str:
    a = signed(rng, choice(rng, [0.6, 0.8, 1.1, 1.4, 1.8]))
    b = choice(rng, [0.25, 0.35, 0.45, 0.6, 0.8])
    c = coeff(rng, -2.4, 2.4, 0.2)
    d = signed(rng, choice(rng, [0.05, 0.1, 0.15, 0.2]))
    e = signed(rng, choice(rng, [0.0, 0.2, 0.4, 0.7]))
    k = choice(rng, [0.55, 0.7, 0.9, 1.1])
    p = coeff(rng, -1.2, 1.2, 0.2)
    templates = [
        f"{fmt_num(a)} * np.arctan({fmt_num(k)} * (x - {fmt_num(c)})) + {fmt_num(d)} * x + {fmt_num(e)}",
        f"{fmt_num(a)} / (1 + {fmt_num(b)} * (x - {fmt_num(c)}) ** 2) + {fmt_num(d)} * x + {fmt_num(e)}",
        f"{fmt_num(a)} * np.sqrt(np.abs(x - {fmt_num(c)}) + {fmt_num(b)}) + {fmt_num(d)} * x + {fmt_num(e)}",
        f"{fmt_num(a)} * np.tanh({fmt_num(k)} * x + {fmt_num(p)}) + {fmt_num(d)} * x + {fmt_num(e)}",
        f"{fmt_num(a)} * np.exp(-{fmt_num(b)} * (x - {fmt_num(c)}) ** 2) + {fmt_num(d)} * x + {fmt_num(e)}",
    ]
    return str(rng.choice(templates))


def _expr_medium(rng: np.random.Generator) -> str:
    a = signed(rng, choice(rng, [0.7, 1.0, 1.3, 1.7, 2.1]))
    b = choice(rng, [0.12, 0.18, 0.25, 0.35, 0.5])
    c = coeff(rng, -2.5, 2.5, 0.25)
    k = choice(rng, [1.4, 1.8, 2.2, 2.8, 3.4])
    q = choice(rng, [0.45, 0.65, 0.85, 1.15])
    p = coeff(rng, -1.5, 1.5, 0.25)
    m = signed(rng, choice(rng, [0.04, 0.08, 0.12, 0.18]))
    templates = [
        f"{fmt_num(a)} * np.exp(-{fmt_num(b)} * (x - {fmt_num(c)}) ** 2) * np.sin({fmt_num(k)} * x + {fmt_num(p)}) + {fmt_num(m)} * x",
        f"{fmt_num(a)} * np.log(1 + {fmt_num(q)} * (x - {fmt_num(c)}) ** 2) + {fmt_num(m)} * np.cos({fmt_num(k)} * x + {fmt_num(p)})",
        f"{fmt_num(a)} * np.arcsin(np.tanh({fmt_num(q)} * x + {fmt_num(p)})) + {fmt_num(m)} * x + {fmt_num(0.35 * np.sign(a))}",
        f"{fmt_num(a)} * np.sin({fmt_num(k)} * x) / (1 + {fmt_num(q)} * (x - {fmt_num(c)}) ** 2) + {fmt_num(m)} * x",
        f"{fmt_num(a)} * np.cosh({fmt_num(b)} * (x - {fmt_num(c)})) + {fmt_num(m)} * np.sin({fmt_num(k)} * x + {fmt_num(p)})",
    ]
    return str(rng.choice(templates))


def _expr_hard(rng: np.random.Generator) -> str:
    a = signed(rng, choice(rng, [0.8, 1.2, 1.6, 2.0]))
    b = choice(rng, [0.08, 0.12, 0.18, 0.25])
    c = coeff(rng, -2.8, 2.8, 0.2)
    k = choice(rng, [1.2, 1.7, 2.3, 3.1])
    q = choice(rng, [0.5, 0.8, 1.1, 1.4])
    r = choice(rng, [0.18, 0.25, 0.33, 0.4])
    p = coeff(rng, -1.6, 1.6, 0.2)
    m = signed(rng, choice(rng, [0.03, 0.06, 0.09, 0.14]))
    templates = [
        f"{fmt_num(a)} * np.sin({fmt_num(k)} * x + {fmt_num(q)} * np.cos({fmt_num(r + 0.4)} * x + {fmt_num(p)})) + {fmt_num(m)} * x",
        f"{fmt_num(a)} * np.exp(-{fmt_num(b)} * (x - {fmt_num(c)}) ** 2) * np.sin({fmt_num(k)} * x ** 2 + {fmt_num(p)}) + {fmt_num(m)} * x",
        f"{fmt_num(a)} / (1 + {fmt_num(q)} * (x - {fmt_num(c)}) ** 2) + {fmt_num(0.55 * a)} * np.tanh({fmt_num(r + 0.3)} * (x + {fmt_num(p)}))",
        f"{fmt_num(a)} * np.arccos(np.tanh({fmt_num(q)} * (x - {fmt_num(c)}))) + {fmt_num(m)} * x + {fmt_num(0.2)} * np.cos({fmt_num(k)} * x)",
        f"{fmt_num(a)} * np.sqrt(np.abs(np.sin({fmt_num(k)} * x + {fmt_num(p)})) + {fmt_num(b)}) + {fmt_num(m)} * x",
    ]
    return str(rng.choice(templates))


def _expr_expert(rng: np.random.Generator) -> str:
    a = signed(rng, choice(rng, [0.8, 1.1, 1.5, 1.9]))
    b = choice(rng, [0.06, 0.1, 0.14, 0.2])
    c1 = coeff(rng, -3.0, 0.0, 0.25)
    c2 = coeff(rng, 0.4, 3.4, 0.25)
    k = choice(rng, [1.6, 2.1, 2.7, 3.6, 4.4])
    q = choice(rng, [0.45, 0.7, 0.95, 1.25])
    p = coeff(rng, -1.4, 1.4, 0.2)
    m = signed(rng, choice(rng, [0.02, 0.05, 0.08, 0.12]))
    templates = [
        f"{fmt_num(a)} * np.exp(-{fmt_num(b)} * (x - {fmt_num(c1)}) ** 2) - {fmt_num(0.7 * a)} * np.exp(-{fmt_num(b + 0.08)} * (x - {fmt_num(c2)}) ** 2) + {fmt_num(m)} * np.sin({fmt_num(k)} * x)",
        f"{fmt_num(a)} * np.sin({fmt_num(k)} * x) * np.arctan({fmt_num(q)} * (x - {fmt_num(c1)})) + {fmt_num(m)} * x",
        f"{fmt_num(a)} * np.log(1 + np.abs(np.sin({fmt_num(k)} * x + {fmt_num(p)}))) + {fmt_num(0.7 * a)} * np.sqrt(np.abs(x - {fmt_num(c2)}) + {fmt_num(b)})",
        f"{fmt_num(a)} * np.sinh({fmt_num(b)} * (x - {fmt_num(c1)})) + {fmt_num(0.5 * a)} * np.cos({fmt_num(k)} * x + {fmt_num(p)}) / (1 + {fmt_num(q)} * x ** 2)",
        f"{fmt_num(a)} * np.tan({fmt_num(0.14 + b)} * x + {fmt_num(p * 0.3)}) + {fmt_num(0.5 * a)} * np.exp(-{fmt_num(q)} * np.sin({fmt_num(0.6)} * x) ** 2)",
    ]
    return str(rng.choice(templates))


def _expr_extreme(rng: np.random.Generator) -> str:
    a = signed(rng, choice(rng, [0.7, 1.0, 1.4, 1.8]))
    b = choice(rng, [0.05, 0.08, 0.12, 0.16])
    c = coeff(rng, -2.5, 2.5, 0.25)
    k = choice(rng, [2.5, 3.2, 4.0, 4.8, 5.6])
    q = choice(rng, [0.45, 0.75, 1.05, 1.35])
    p = coeff(rng, -1.5, 1.5, 0.25)
    m = signed(rng, choice(rng, [0.02, 0.04, 0.07, 0.1]))
    templates = [
        f"{fmt_num(a)} * np.exp(-{fmt_num(b)} * (x - {fmt_num(c)}) ** 2) * np.sin({fmt_num(k)} * x + {fmt_num(q)} * x ** 2) + {fmt_num(0.6 * a)} * np.tanh({fmt_num(q)} * (x + {fmt_num(p)}))",
        f"{fmt_num(a)} * np.sin({fmt_num(k)} * np.tanh({fmt_num(q)} * x) + {fmt_num(p)}) + {fmt_num(0.5 * a)} * np.arccos(np.tanh({fmt_num(0.35)} * (x - {fmt_num(c)})))",
        f"{fmt_num(a)} * np.log(1 + {fmt_num(q)} * (x - {fmt_num(c)}) ** 2) * np.cos({fmt_num(k)} * x + {fmt_num(p)}) + {fmt_num(m)} * x",
        f"{fmt_num(a)} * np.exp(-{fmt_num(q)} * np.sin({fmt_num(0.55)} * x + {fmt_num(p)}) ** 2) * np.cos({fmt_num(k)} * x) + {fmt_num(m)} * x",
        f"{fmt_num(a)} * np.sqrt(np.abs(np.sin({fmt_num(k)} * x) / (1 + {fmt_num(q)} * (x - {fmt_num(c)}) ** 2)) + {fmt_num(b)}) + {fmt_num(m)} * x",
    ]
    return str(rng.choice(templates))


def pick_ref_window(diff: str, rng: np.random.Generator) -> tuple[float, float]:
    base = {
        "easy": 5.2,
        "medium": 6.2,
        "hard": 7.0,
        "expert": 7.6,
        "extreme": 8.2,
    }[diff]
    span = base * rng.uniform(0.65, 1.35)
    center = rng.uniform(-3.8, 4.8)
    if rng.random() < 0.2:
        center += signed(rng, rng.uniform(1.5, 3.0))
    lo = max(-8.0, center - span / 2)
    hi = min(8.0, center + span / 2)
    if hi - lo < 2.0:
        hi = min(8.0, lo + 2.0)
    return float(lo), float(hi)


def pick_test_window(
    diff: str, ref_window: tuple[float, float], rng: np.random.Generator
) -> tuple[float, float]:
    rmin, rmax = ref_window
    rspan = rmax - rmin
    span_scale = {
        "easy": (0.26, 0.42),
        "medium": (0.28, 0.46),
        "hard": (0.30, 0.50),
        "expert": (0.32, 0.52),
        "extreme": (0.34, 0.56),
    }[diff]
    span = rspan * rng.uniform(*span_scale)
    mode = rng.choice(["inside", "left_edge", "right_edge", "left_extrap", "right_extrap"])
    if mode == "inside" or rspan <= span:
        x_min = rng.uniform(rmin, max(rmin, rmax - span))
    elif mode == "left_edge":
        x_min = rmin - 0.12 * span
    elif mode == "right_edge":
        x_min = rmax - 0.88 * span
    elif mode == "left_extrap":
        x_min = rmin - rng.uniform(0.25, 0.75) * span
    else:
        x_min = rmax - rng.uniform(0.25, 0.75) * span
    x_max = x_min + span
    if x_min < -8.5:
        x_min = -8.5
        x_max = x_min + span
    if x_max > 8.5:
        x_max = 8.5
        x_min = x_max - span
    return float(x_min), float(x_max)


def make_ref_xs(
    x_min: float, x_max: float, n: int, rng: np.random.Generator
) -> list[float]:
    span = x_max - x_min
    mode = rng.choice(["uniform", "left_heavy", "right_heavy", "clustered", "edge_dense"])
    if mode == "uniform":
        xs = rng.uniform(x_min, x_max, size=n)
    elif mode == "left_heavy":
        xs = x_min + span * rng.beta(1.2, 3.0, size=n)
    elif mode == "right_heavy":
        xs = x_min + span * rng.beta(3.0, 1.2, size=n)
    elif mode == "edge_dense":
        t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
        jitter = rng.normal(0.0, 0.015, size=n)
        xs = x_min + span * np.clip(t + jitter, 0.0, 1.0)
    else:
        centers = rng.uniform(x_min + 0.15 * span, x_max - 0.15 * span, size=2)
        picks = rng.integers(0, 2, size=n)
        xs = centers[picks] + rng.normal(0.0, 0.12 * span, size=n)
        xs = np.clip(xs, x_min, x_max)
    xs = sorted(float(v) for v in xs)
    return [float(round(v, 6)) for v in xs]


def make_test_xs(x_min: float, x_max: float, n: int = TEST_N) -> list[float]:
    return [float(v) for v in np.linspace(x_min, x_max, n)]


def eval_expr(expr_numpy: str, xs: list[float] | np.ndarray) -> np.ndarray:
    x = np.asarray(xs, dtype=float)
    with np.errstate(all="ignore"):
        y = eval(expr_numpy, {"x": x, **EVAL_GLOBALS})
    y = np.asarray(y, dtype=float)
    if y.shape == ():
        y = np.full_like(x, float(y))
    return y


def validate(expr_numpy: str, ref_xs: list[float], test_xs: list[float], ref_window: tuple[float, float]) -> bool:
    plot_x = np.linspace(ref_window[0], ref_window[1], 650)
    try:
        ys = [eval_expr(expr_numpy, xs) for xs in (ref_xs, test_xs, plot_x)]
    except Exception:
        return False
    for y in ys:
        if y.shape == ():
            return False
        if not np.all(np.isfinite(y)):
            return False
        if float(np.max(np.abs(y))) > Y_ABS_MAX:
            return False
    if float(np.var(ys[1])) <= Y_VAR_MIN or float(np.var(ys[2])) <= Y_VAR_MIN:
        return False
    return True


def sample_hints(true_hints: list[str], rng: np.random.Generator) -> list[str]:
    if rng.random() < 0.08:
        return []
    hints = list(true_hints)
    if hints and rng.random() < 0.22:
        drop_idx = int(rng.integers(0, len(hints)))
        hints.pop(drop_idx)
    target_len = int(rng.integers(max(1, len(hints)), min(len(ALL_HINTS), len(hints) + 5) + 1))
    distractors = [h for h in ALL_HINTS if h not in hints]
    rng.shuffle(distractors)
    hints.extend(distractors[: max(0, target_len - len(hints))])
    rng.shuffle(hints)
    return hints


def render_prompt(sample: dict, rng: np.random.Generator) -> str:
    hints = sample.get("function_hints", [])
    function_hints = ("Available functions: " + ", ".join(hints) + "\n") if hints else ""
    pts = sample.get("data_points_text", [])
    data_points = ""
    if pts:
        data_points = "Reference points: " + "  ".join(f"({x:.4f}, {y:.4f})" for x, y in pts) + "\n"
    template = str(rng.choice(PROMPT_TEMPLATES))
    return template.format(function_hints=function_hints, data_points=data_points)


def sample_style(rng: np.random.Generator) -> dict:
    sizes = [(590, 390), (640, 420), (512, 512), (720, 360), (560, 430), (620, 380)]
    colors = ["steelblue", "#276FBF", "#C44536", "#2E8B57", "#6D597A", "#E07A5F"]
    linestyles = ["-", "-", "-", "--", "-.", ":"]
    grid_styles = ["solid", "dashed", "none", "light_minor"]
    w, h = sizes[int(rng.integers(0, len(sizes)))]
    return {
        "width": w,
        "height": h,
        "dpi": 100,
        "line_color": str(rng.choice(colors)),
        "line_width": float(rng.choice([1.5, 1.8, 2.0, 2.3, 2.6])),
        "line_style": str(rng.choice(linestyles)),
        "grid_style": str(rng.choice(grid_styles)),
        "background": str(rng.choice(["white", "white", "#fbfbfb", "#f7f7f2"])),
        "mark_ref": bool(rng.random() < 0.22),
        "zero_spines": bool(rng.random() < 0.24),
        "hide_top_right": bool(rng.random() < 0.55),
        "tick_density": str(rng.choice(["normal", "sparse", "dense"])),
        "noise_sigma": float(rng.choice([0.0, 0.0, 0.0, 1.5, 2.5, 4.0])),
        "blur_radius": float(rng.choice([0.0, 0.0, 0.0, 0.25, 0.4])),
    }


def render_png(
    expr_numpy: str,
    ref_window: tuple[float, float],
    ref_pts: list[list[float]],
    out_path: Path,
    rng: np.random.Generator,
) -> dict:
    style = sample_style(rng)
    width, height, dpi = style["width"], style["height"], style["dpi"]
    x_min, x_max = ref_window
    x = np.linspace(x_min, x_max, 700)
    y = eval_expr(expr_numpy, x)

    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor(style["background"])
    ax.set_facecolor(style["background"])

    grid_style = style["grid_style"]
    if grid_style == "solid":
        ax.grid(True, color="#ededed", linewidth=1.0, zorder=0)
    elif grid_style == "dashed":
        ax.grid(True, color="#e1e1e1", linestyle="--", linewidth=0.8, zorder=0)
    elif grid_style == "light_minor":
        ax.minorticks_on()
        ax.grid(True, color="#eeeeee", linewidth=0.9, zorder=0)
        ax.grid(True, which="minor", color="#f4f4f4", linewidth=0.55, zorder=0)

    ax.plot(
        x,
        y,
        linewidth=style["line_width"],
        linestyle=style["line_style"],
        color=style["line_color"],
        zorder=2,
    )

    if style["mark_ref"] and ref_pts:
        ref_arr = np.asarray(ref_pts, dtype=float)
        ax.scatter(
            ref_arr[:, 0],
            ref_arr[:, 1],
            s=14,
            color=style["line_color"],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )

    ax.set_xlim(x_min, x_max)
    ax.margins(y=0.08)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    if style["tick_density"] == "sparse":
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    elif style["tick_density"] == "dense":
        ax.xaxis.set_major_locator(plt.MaxNLocator(9))
        ax.yaxis.set_major_locator(plt.MaxNLocator(8))

    y_min, y_max = float(np.min(y)), float(np.max(y))
    if style["zero_spines"] and x_min < 0 < x_max and y_min < 0 < y_max:
        ax.spines["left"].set_position("zero")
        ax.spines["bottom"].set_position("zero")
        ax.spines["right"].set_color("none")
        ax.spines["top"].set_color("none")
    elif style["hide_top_right"]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
    ax.tick_params(labelsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=dpi)
    plt.close(fig)

    if style["noise_sigma"] > 0 or style["blur_radius"] > 0:
        postprocess_png(out_path, rng, style["noise_sigma"], style["blur_radius"])
    return style


def postprocess_png(path: Path, rng: np.random.Generator, sigma: float, blur: float) -> None:
    img = Image.open(path).convert("RGBA")
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    if sigma > 0:
        arr = np.array(img).astype(np.int16)
        noise = rng.normal(0.0, sigma, size=arr[:, :, :3].shape)
        arr[:, :, :3] = np.clip(arr[:, :, :3] + noise, 0, 255)
        img = Image.fromarray(arr.astype(np.uint8))
    img.save(path)


def build_one(diff: str, sample_id: int, rng: np.random.Generator, out_dir: Path, max_retries: int) -> dict:
    n_ref_ranges = {
        "easy": (5, 9),
        "medium": (7, 12),
        "hard": (8, 14),
        "expert": (10, 17),
        "extreme": (12, 20),
    }
    last_expr = ""
    for _ in range(max_retries):
        expr_np, expr_str, true_hints, shape_tag = sample_expression(diff, rng)
        last_expr = expr_np
        ref_window = pick_ref_window(diff, rng)
        test_window = pick_test_window(diff, ref_window, rng)
        n_lo, n_hi = n_ref_ranges[diff]
        n_ref = int(rng.integers(n_lo, n_hi + 1))
        ref_xs = make_ref_xs(*ref_window, n=n_ref, rng=rng)
        test_xs = [float(round(v, 6)) for v in make_test_xs(*test_window)]
        if not validate(expr_np, ref_xs, test_xs, ref_window):
            continue

        y_ref = eval_expr(expr_np, ref_xs)
        y_test = eval_expr(expr_np, test_xs)
        ref_pts = [[float(xv), float(round(yv, 6))] for xv, yv in zip(ref_xs, y_ref.tolist())]
        test_pts = [[float(round(xv, 6)), float(round(yv, 6))] for xv, yv in zip(test_xs, y_test.tolist())]
        function_hints = sample_hints(true_hints, rng)
        img_rel = f"images/ood_{diff}_{sample_id:04d}.png"
        style = render_png(expr_np, ref_window, ref_pts, out_dir / img_rel, rng)
        sample = {
            "id": sample_id,
            "split": "ood",
            "expression_str": expr_str,
            "expression_numpy": expr_np,
            "true_function_hints": true_hints,
            "function_hints": function_hints,
            "data_points_text": ref_pts,
            "image_path": img_rel,
            "test_points": test_pts,
            "ood_tags": {
                "shape": shape_tag,
                "image_size": [style["width"], style["height"]],
                "grid_style": style["grid_style"],
                "line_style": style["line_style"],
                "noise_sigma": style["noise_sigma"],
            },
        }
        sample["prompt"] = render_prompt(sample, rng)
        return sample
    raise RuntimeError(f"failed to build {diff} sample {sample_id}; last expr: {last_expr}")


def parse_counts(spec: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in spec.split(","):
        if not chunk.strip():
            continue
        key, raw = chunk.split("=", 1)
        key = key.strip()
        if key not in DIFFICULTIES:
            raise argparse.ArgumentTypeError(f"unknown difficulty: {key}")
        counts[key] = int(raw)
    for diff in DIFFICULTIES:
        counts.setdefault(diff, 0)
    return {d: counts[d] for d in DIFFICULTIES}


def resolve_counts(total: int, spec: str | None) -> dict[str, int]:
    if spec:
        return parse_counts(spec)
    per = total // len(DIFFICULTIES)
    rem = total - per * len(DIFFICULTIES)
    counts = {d: per for d in DIFFICULTIES}
    for diff in DIFFICULTIES[:rem]:
        counts[diff] += 1
    return counts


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
                    "arguments": json.dumps({"expression": expression}, ensure_ascii=False),
                },
            }
        ],
    }


def write_sft_rl(samples: list[dict], out_dir: Path) -> None:
    sft_dir = out_dir / "sft_rl"
    sft_dir.mkdir(parents=True, exist_ok=True)
    sft_path = sft_dir / "sft_train.jsonl"
    rl_path = sft_dir / "rl_train.jsonl"
    preview_path = sft_dir / "prompt_preview.txt"
    first_prompt = ""
    with sft_path.open("w", encoding="utf-8") as sft_f, rl_path.open("w", encoding="utf-8") as rl_f:
        for sample in samples:
            image_path = str((out_dir / sample["image_path"]).resolve())
            prompt = sample["prompt"]
            if not first_prompt:
                first_prompt = prompt
            difficulty = Path(sample["image_path"]).name.split("_")[1]
            metadata = {
                "id": sample["id"],
                "split": sample.get("split"),
                "difficulty": difficulty,
                "expression_numpy": sample["expression_numpy"],
                "function_hints": sample.get("function_hints", []),
                "test_points": sample.get("test_points", []),
            }
            common = {
                "messages": [{"role": "user", "content": prompt}],
                "images": [image_path],
                "tools": [TOOL_SUBMIT],
                "metadata": metadata,
            }
            rl_f.write(json.dumps(common, ensure_ascii=False) + "\n")
            sft = dict(common)
            sft["messages"] = common["messages"] + [assistant_tool_call(sample["expression_numpy"])]
            sft_f.write(json.dumps(sft, ensure_ascii=False) + "\n")
    preview_path.write_text(first_prompt, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_TOTAL)
    parser.add_argument("--counts", type=str, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=root / "output" / "ood_v1")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--no-sft-rl", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = resolve_counts(args.n, args.counts)
    total = sum(counts.values())
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    samples: list[dict] = []
    t0 = time.time()
    sid = 0
    print(f"[INFO] output: {out_dir}")
    print(f"[INFO] counts: {counts}")
    for diff in DIFFICULTIES:
        for _ in range(counts[diff]):
            sample = build_one(diff, sid, rng, out_dir, args.max_retries)
            samples.append(sample)
            sid += 1
            if sid % 25 == 0 or sid == total:
                elapsed = time.time() - t0
                rate = sid / max(elapsed, 1e-9)
                eta = (total - sid) / max(rate, 1e-9)
                print(f"  [{sid}/{total}] {elapsed:.1f}s ETA={eta:.1f}s")

    samples_path = out_dir / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")

    manifest = {
        "seed": args.seed,
        "counts": counts,
        "total": total,
        "outputs": {
            "samples": str(samples_path),
            "images": str(out_dir / "images"),
            "sft_rl": str(out_dir / "sft_rl"),
        },
        "ood_dimensions": [
            "function families include arctan/arcsin/arccos/sinh/cosh/tan/rational/localized bumps",
            "expression structures include nesting, products, envelopes, rational peaks, chirps, and kinks",
            "plots vary image size, color, line style, grid style, axis spines, markers, blur, and pixel noise",
            "reference x coordinates vary across uniform, skewed, clustered, and edge-dense distributions",
            "test windows include interior, edge, and extrapolation regions",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_sft_rl:
        write_sft_rl(samples, out_dir)
    print(f"[INFO] wrote samples: {samples_path}")
    print(f"[INFO] wrote images: {out_dir / 'images'}")
    if not args.no_sft_rl:
        print(f"[INFO] wrote sft/rl: {out_dir / 'sft_rl'}")


if __name__ == "__main__":
    main()
