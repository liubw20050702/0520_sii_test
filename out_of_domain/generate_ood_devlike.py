#!/usr/bin/env python3
"""Generate dev-like OOD symbolic-regression data.

This version intentionally keeps expression difficulty close to
public/data/task/dev:
  - mostly reuses the in-domain expression sampler calibrated from dev
  - lightly adds a few simple OOD families: tanh, arctan, rational peaks,
    and shifted Gaussian bumps
  - varies plot color, resolution, aspect ratio, grid, and light noise

Output schema matches task/dev samples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-ood-devlike")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
BUILDER_ROOT = ROOT / "0518_dataBuilder_liubw"
sys.path.insert(0, str(BUILDER_ROOT))

from in_domain import expressions as ind_expr  # noqa: E402
from in_domain import sampling as ind_samp  # noqa: E402


DIFFICULTIES = ("easy", "medium", "hard", "expert", "extreme")
DEFAULT_TOTAL = 100
DEFAULT_SEED = 20260520
DEFAULT_RETRIES = 100
Y_ABS_MAX = 1e6
Y_VAR_MIN = 1e-6
EVAL_GLOBALS = {"np": np, "__builtins__": {}}
ALL_HINTS = [
    "np.sin",
    "np.cos",
    "np.tan",
    "np.exp",
    "np.log",
    "np.sqrt",
    "np.tanh",
    "np.arctan",
]
_NP_FN_RE = re.compile(r"np\.(sin|cos|tan|exp|log|sqrt|abs|tanh|arctan)\b")


def fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-10:
        return str(int(round(v)))
    return f"{v:g}"


def signed(rng: np.random.Generator, v: float) -> float:
    return -v if rng.random() < 0.5 else v


def extract_true_hints(expr: str) -> list[str]:
    seen: list[str] = []
    for m in _NP_FN_RE.finditer(expr):
        name = "np." + m.group(1)
        if name == "np.abs":
            continue
        if name not in seen:
            seen.append(name)
    return seen


def to_plain(expr: str) -> str:
    return re.sub(r"\bnp\.", "", expr)


def sample_ood_light_expression(diff: str, rng: np.random.Generator) -> tuple[str, str, list[str], str]:
    """Simple new families, kept near dev complexity."""
    amp = signed(rng, float(rng.choice([0.5, 1, 1.5, 2, 3])))
    scale = float(rng.choice([0.3, 0.5, 0.8, 1, 1.5, 2]))
    shift = float(rng.choice([-3, -2, -1, -0.5, 0.5, 1, 2, 3]))
    offset = signed(rng, float(rng.choice([0, 0.5, 1, 1.5])))
    slope = signed(rng, float(rng.choice([0, 0.2, 0.5, 1])))
    width = float(rng.choice([0.2, 0.3, 0.5, 0.8, 1]))

    base = [
        (f"{fmt(amp)} * np.tanh({fmt(scale)} * x + {fmt(shift)})", "tanh_saturation"),
        (f"{fmt(amp)} * np.arctan({fmt(scale)} * (x - {fmt(shift)}))", "arctan_saturation"),
        (f"{fmt(amp)} / (1 + {fmt(width)} * (x - {fmt(shift)}) ** 2)", "rational_peak"),
        (f"{fmt(amp)} * np.exp(-{fmt(width)} * (x - {fmt(shift)}) ** 2)", "shifted_gaussian"),
    ]
    expr, tag = base[int(rng.integers(0, len(base)))]

    # Keep easy mostly single-family; add one dev-style tail for harder bins.
    if diff in {"medium", "hard", "expert", "extreme"} and rng.random() < 0.55:
        tail = f"{fmt(slope)} * x" if abs(slope) > 0 else fmt(offset)
        expr = f"{expr} + {tail}"
    if diff in {"expert", "extreme"} and rng.random() < 0.25:
        trig = str(rng.choice(["np.sin", "np.cos"]))
        k = float(rng.choice([1, 2, 3]))
        expr = f"{expr} + {fmt(signed(rng, 0.5))} * {trig}({fmt(k)} * x)"
        tag += "_plus_small_trig"

    return expr, to_plain(expr), extract_true_hints(expr), tag


def sample_expression(diff: str, rng: np.random.Generator) -> tuple[str, str, list[str], str]:
    # Light OOD is deliberately sparse: enough to test generalization, not enough
    # to turn the set into the much harder ood_v2 distribution.
    p_ood = {"easy": 0.15, "medium": 0.18, "hard": 0.20, "expert": 0.22, "extreme": 0.25}[diff]
    if rng.random() < p_ood:
        return sample_ood_light_expression(diff, rng)
    expr_np, expr_str, true_hints = ind_expr.sample_expression(diff, rng)
    return expr_np, expr_str, true_hints, "dev_distribution"


def sample_hints(true_hints: list[str], rng: np.random.Generator, diff: str) -> list[str]:
    if not true_hints:
        return ind_expr.make_function_hints(true_hints, rng, diff)
    hints = list(true_hints)
    if rng.random() < 0.18 and len(hints) > 1:
        hints.pop(int(rng.integers(0, len(hints))))
    target = min(len(ALL_HINTS), int(rng.integers(len(hints), len(hints) + 3)) + 1)
    distractors = [h for h in ALL_HINTS if h not in hints]
    rng.shuffle(distractors)
    hints.extend(distractors[: max(0, target - len(hints))])
    rng.shuffle(hints)
    return hints


def eval_expr(expr: str, xs: list[float] | np.ndarray) -> np.ndarray:
    x = np.asarray(xs, dtype=float)
    with np.errstate(all="ignore"):
        y = eval(expr, {"x": x, **EVAL_GLOBALS})
    y = np.asarray(y, dtype=float)
    if y.shape == ():
        y = np.full_like(x, float(y))
    return y


def validate(expr: str, ref_xs: list[float], test_xs: list[float], ref_window: tuple[float, float]) -> bool:
    try:
        y_ref = eval_expr(expr, ref_xs)
        y_test = eval_expr(expr, test_xs)
        y_plot = eval_expr(expr, np.linspace(ref_window[0], ref_window[1], 500))
    except Exception:
        return False
    for y in (y_ref, y_test, y_plot):
        if not np.all(np.isfinite(y)):
            return False
        if float(np.max(np.abs(y))) > Y_ABS_MAX:
            return False
    return float(np.var(y_test)) > Y_VAR_MIN and float(np.var(y_plot)) > Y_VAR_MIN


def sample_style(rng: np.random.Generator) -> dict:
    sizes = [(590, 390), (590, 389), (589, 390), (620, 380), (640, 420), (560, 430)]
    colors = ["steelblue", "#276FBF", "#2E8B57", "#C44536", "#6D597A"]
    w, h = sizes[int(rng.integers(0, len(sizes)))]
    return {
        "width": w,
        "height": h,
        "dpi": 100,
        "line_color": str(rng.choice(colors)),
        "line_width": float(rng.choice([1.8, 2.0, 2.2])),
        "grid": str(rng.choice(["dev", "dev", "light", "sparse"])),
        "background": str(rng.choice(["white", "white", "#fbfbfb"])),
        "noise_sigma": float(rng.choice([0.0, 0.0, 0.0, 1.0, 2.0])),
        "blur_radius": float(rng.choice([0.0, 0.0, 0.2])),
    }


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


def render_png(expr: str, ref_window: tuple[float, float], out_path: Path, rng: np.random.Generator) -> dict:
    style = sample_style(rng)
    width, height, dpi = style["width"], style["height"], style["dpi"]
    x = np.linspace(ref_window[0], ref_window[1], 450)
    y = eval_expr(expr, x)

    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor(style["background"])
    ax.set_facecolor(style["background"])
    if style["grid"] == "dev":
        ax.grid(True, color="#ededed", linewidth=1.0, zorder=0)
    elif style["grid"] == "light":
        ax.grid(True, color="#f0f0f0", linewidth=0.8, zorder=0)
    else:
        ax.grid(True, color="#e6e6e6", linewidth=0.75, zorder=0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax.plot(x, y, linewidth=style["line_width"], color=style["line_color"], zorder=2)
    ax.set_xlim(ref_window[0], ref_window[1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=dpi)
    plt.close(fig)

    if style["noise_sigma"] > 0 or style["blur_radius"] > 0:
        postprocess_png(out_path, rng, style["noise_sigma"], style["blur_radius"])
    return style


def build_one(diff: str, sample_id: int, rng: np.random.Generator, out_dir: Path, max_retries: int) -> dict:
    n_lo, n_hi = ind_samp.WINDOWS[diff]["ref_n_range"]
    last_expr = ""
    for _ in range(max_retries):
        expr_np, expr_str, true_hints, tag = sample_expression(diff, rng)
        last_expr = expr_np
        ref_window = ind_samp.pick_ref_window(diff, rng)
        test_window = ind_samp.pick_test_window(diff, ref_window, rng)
        n_ref = int(rng.integers(n_lo, n_hi + 1))
        ref_xs = ind_samp.make_ref_xs(*ref_window, n=n_ref, rng=rng)
        test_xs = [float(round(v, 6)) for v in ind_samp.make_test_xs(*test_window)]
        if not validate(expr_np, ref_xs, test_xs, ref_window):
            continue
        y_ref = eval_expr(expr_np, ref_xs)
        y_test = eval_expr(expr_np, test_xs)
        ref_pts = [[float(xv), float(round(yv, 6))] for xv, yv in zip(ref_xs, y_ref.tolist())]
        test_pts = [[float(round(xv, 6)), float(round(yv, 6))] for xv, yv in zip(test_xs, y_test.tolist())]
        img_rel = f"images/ood_{diff}_{sample_id:04d}.png"
        style = render_png(expr_np, ref_window, out_dir / img_rel, rng)
        return {
            "id": sample_id,
            "split": "ood_devlike",
            "expression_str": expr_str,
            "expression_numpy": expr_np,
            "true_function_hints": true_hints,
            "function_hints": sample_hints(true_hints, rng, diff),
            "data_points_text": ref_pts,
            "image_path": img_rel,
            "test_points": test_pts,
            "ood_tags": {
                "source": tag,
                "image_size": [style["width"], style["height"]],
                "line_color": style["line_color"],
                "grid": style["grid"],
                "noise_sigma": style["noise_sigma"],
                "blur_radius": style["blur_radius"],
            },
        }
    raise RuntimeError(f"failed to build {diff} sample {sample_id}; last expr: {last_expr}")


def parse_counts(spec: str | None, total: int) -> dict[str, int]:
    if spec:
        counts = {d: 0 for d in DIFFICULTIES}
        for item in spec.split(","):
            k, v = item.split("=", 1)
            counts[k.strip()] = int(v)
        return counts
    per = total // len(DIFFICULTIES)
    rem = total - per * len(DIFFICULTIES)
    counts = {d: per for d in DIFFICULTIES}
    for d in DIFFICULTIES[:rem]:
        counts[d] += 1
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_TOTAL)
    parser.add_argument("--counts", type=str, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "out_of_domain" / "ood_devlike_100")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_RETRIES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = parse_counts(args.counts, args.n)
    total = sum(counts.values())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    samples: list[dict] = []
    sid = 0
    t0 = time.time()
    print(f"[INFO] output: {args.out}")
    print(f"[INFO] counts: {counts}")
    for diff in DIFFICULTIES:
        for _ in range(counts[diff]):
            samples.append(build_one(diff, sid, rng, args.out, args.max_retries))
            sid += 1
            if sid % 20 == 0 or sid == total:
                elapsed = time.time() - t0
                print(f"  [{sid}/{total}] {elapsed:.1f}s")

    samples_path = args.out / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
    manifest = {
        "seed": args.seed,
        "counts": counts,
        "total": total,
        "difficulty_policy": "match public/data/task/dev complexity; add sparse simple OOD families only",
        "light_ood_families": ["np.tanh", "np.arctan", "rational peak", "shifted Gaussian"],
        "style_perturbations": ["line color", "image size", "resolution", "grid strength", "light blur/noise"],
        "samples": str(samples_path),
        "images": str(args.out / "images"),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] wrote samples: {samples_path}")
    print(f"[INFO] wrote images: {args.out / 'images'}")


if __name__ == "__main__":
    main()
