"""Generate distribution-comparison figures from analyze.py JSON outputs.

Outputs to /inspire/qb-ilm2/project/26summer-camp-21/26210880/text/figures/.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/inspire/qb-ilm2/project/26summer-camp-21/26210880/text/figures")
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("ind_v1", "/tmp/distrib/cmp_ind_v1.json"),
    ("ind_v2", "/tmp/distrib/cmp_ind_v2.json"),
    ("ind_v3", "/tmp/distrib/cmp_ind_v3.json"),
    ("ind_v4", "/tmp/distrib/cmp_ind_v4.json"),
    ("ind_v5", "/tmp/distrib/cmp_ind_v5.json"),
    ("ind_v5_plus_devlike100", "/tmp/distrib/cmp_ind_v5_plus_ood_devlike_100.json"),
    ("ood_dev", "/tmp/distrib/cmp_ood_dev.json"),
    ("ood_devlike_100", "/tmp/distrib/cmp_ood_devlike_100.json"),
    ("ood_v2", "/tmp/distrib/cmp_ood_v2.json"),
]

DEV = json.load(open(DATASETS[0][1]))["reference"]
CANDS = {name: json.load(open(p))["candidate"] for name, p in DATASETS}

# Color buckets: dev (black), IND (blues), OOD (oranges/reds)
COLORS = {
    "dev": "#222222",
    "ind_v1": "#9ecae1",
    "ind_v2": "#6baed6",
    "ind_v3": "#4292c6",
    "ind_v4": "#08519c",
    "ind_v5": "#2171b5",
    "ind_v5_plus_devlike100": "#08306b",
    "ood_dev": "#fd8d3c",
    "ood_devlike_100": "#fdae6b",
    "ood_v2": "#d94801",
}


# ----------------------------- Figure 1 -----------------------------
# Bar chart: per-dataset overall scalars (len, depth, terms, pow%, hints) vs dev
def fig1_overall_scalars():
    metrics = [
        ("avg_len", "avg expression length (chars)"),
        ("avg_depth", "avg paren depth"),
        ("avg_terms", "avg top-level + / - terms"),
        ("pow_pct", "pow** ratio"),
        ("hints_n_mean", "avg #function_hints"),
        ("ref_span_mean", "avg ref-window x-span"),
    ]
    names = ["dev"] + [n for n, _ in DATASETS]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, title) in zip(axes.flat, metrics):
        vals = [DEV["__overall__"][key]] + [CANDS[n]["__overall__"][key] for n, _ in DATASETS]
        bars = ax.bar(names, vals, color=[COLORS[n] for n in names])
        # dev reference line
        ax.axhline(DEV["__overall__"][key], ls="--", lw=0.8, color="#666", alpha=0.7)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v,
                f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    fig.suptitle(
        "Overall structural metrics per dataset (dashed = dev reference)", fontsize=13
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig1_overall_scalars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- Figure 2 -----------------------------
# Difficulty progression (avg_len / depth / terms / pow%) for dev vs key candidates
def fig2_difficulty_progression():
    buckets = ["easy", "medium", "hard", "expert", "extreme"]
    pick = ["dev", "ind_v5", "ind_v4", "ood_v2", "ood_devlike_100"]
    metrics = [
        ("avg_len", "avg expression length (chars)"),
        ("avg_depth", "avg paren depth"),
        ("avg_terms", "avg top-level terms"),
        ("pow_pct", "pow** ratio"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (key, title) in zip(axes.flat, metrics):
        for ds in pick:
            data = DEV if ds == "dev" else CANDS[ds]
            ys = [data[b][key] for b in buckets if b in data]
            xs = [b for b in buckets if b in data]
            ax.plot(
                xs, ys,
                marker="o" if ds == "dev" else ("s" if ds.startswith("ind") else "^"),
                color=COLORS[ds],
                lw=2 if ds == "dev" else 1.5,
                label=ds,
            )
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Difficulty progression: dev vs. main candidates", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig2_difficulty_progression.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- Figure 3 -----------------------------
# Function-frequency heatmap (expr_freq, overall bucket)
def fig3_function_heatmap():
    funcs_order = sorted(
        DEV["__overall__"]["expr_freq"].keys(),
        key=lambda f: -DEV["__overall__"]["expr_freq"].get(f, 0.0),
    )
    extra = sorted(
        {
            f
            for c in CANDS.values()
            for f in c["__overall__"]["expr_freq"]
            if f not in funcs_order
        }
    )
    funcs_order += extra

    cols = ["dev"] + [n for n, _ in DATASETS]
    M = np.zeros((len(funcs_order), len(cols)))
    for j, c in enumerate(cols):
        src = DEV if c == "dev" else CANDS[c]
        for i, f in enumerate(funcs_order):
            M[i, j] = src["__overall__"]["expr_freq"].get(f, 0.0)

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(M, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(funcs_order)))
    ax.set_yticklabels(funcs_order, fontsize=9)
    for i in range(len(funcs_order)):
        for j in range(len(cols)):
            v = M[i, j]
            if v == 0:
                txt, c = "·", "#999"
            else:
                txt, c = f"{v:.0%}", "white" if v > 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=c)
    fig.colorbar(im, ax=ax, label="fraction of samples containing function")
    ax.set_title(
        "expr_freq heatmap (fraction of samples whose expression_numpy contains the function) — overall bucket",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig3_expr_freq_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- Figure 4 -----------------------------
# Function-frequency delta-vs-dev heatmap (signed Δ in pp)
def fig4_function_delta_heatmap():
    funcs_order = sorted(
        set(DEV["__overall__"]["expr_freq"].keys())
        | {f for c in CANDS.values() for f in c["__overall__"]["expr_freq"]},
        key=lambda f: -DEV["__overall__"]["expr_freq"].get(f, 0.0),
    )
    cols = [n for n, _ in DATASETS]
    M = np.zeros((len(funcs_order), len(cols)))
    for j, c in enumerate(cols):
        for i, f in enumerate(funcs_order):
            d = DEV["__overall__"]["expr_freq"].get(f, 0.0)
            v = CANDS[c]["__overall__"]["expr_freq"].get(f, 0.0)
            M[i, j] = (v - d) * 100  # pp

    vmax = max(abs(M.min()), abs(M.max()))
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(funcs_order)))
    ax.set_yticklabels(funcs_order, fontsize=9)
    for i in range(len(funcs_order)):
        for j in range(len(cols)):
            v = M[i, j]
            if v == 0:
                txt = "0"
            else:
                txt = f"{v:+.0f}"
            ax.text(
                j, i, txt,
                ha="center", va="center", fontsize=7,
                color="white" if abs(v) > vmax * 0.55 else "black",
            )
    fig.colorbar(im, ax=ax, label="Δ (pp) vs dev")
    ax.set_title(
        "expr_freq delta vs dev (percentage points). +red = over-represented, −blue = under-represented",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig4_expr_freq_delta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- Figure 5 -----------------------------
# Difficulty bucket histogram per dataset
def fig5_bucket_counts():
    buckets = ["easy", "medium", "hard", "expert", "extreme"]
    names = ["dev"] + [n for n, _ in DATASETS]
    counts = []
    for n in names:
        src = DEV if n == "dev" else CANDS[n]
        row = [src.get(b, {}).get("n", 0) for b in buckets]
        counts.append(row)
    counts = np.array(counts, dtype=float)
    norms = counts / counts.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bottom = np.zeros(len(names))
    cmap = plt.colormaps["viridis"]
    for j, b in enumerate(buckets):
        axes[0].bar(
            names, counts[:, j], bottom=bottom,
            color=cmap(j / 4), label=b,
        )
        bottom += counts[:, j]
    axes[0].set_title("Sample count per difficulty bucket (absolute)")
    axes[0].set_ylabel("# samples")
    axes[0].tick_params(axis="x", rotation=40, labelsize=8)
    axes[0].legend(fontsize=8)

    bottom = np.zeros(len(names))
    for j, b in enumerate(buckets):
        axes[1].bar(
            names, norms[:, j], bottom=bottom,
            color=cmap(j / 4), label=b,
        )
        bottom += norms[:, j]
    axes[1].set_title("Sample share per difficulty bucket (normalized)")
    axes[1].set_ylabel("share")
    axes[1].tick_params(axis="x", rotation=40, labelsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)

    fig.suptitle("Difficulty composition (note: ind_v5_plus has 100 unlabeled OOD = 'devlike' bucket)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig5_bucket_counts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- Figure 6 -----------------------------
# Radar-ish: signed delta of (len/depth/terms/pow%/hints/ref_span) for each dataset vs dev
# (simplified to grouped bars)
def fig6_overall_delta():
    metrics = [
        ("avg_len", "len"),
        ("avg_depth", "depth"),
        ("avg_terms", "terms"),
        ("pow_pct", "pow%"),
        ("hints_n_mean", "hints"),
        ("ref_span_mean", "ref_span"),
    ]
    names = [n for n, _ in DATASETS]
    fig, ax = plt.subplots(figsize=(13, 6))
    width = 0.13
    x = np.arange(len(names))
    for k, (key, lab) in enumerate(metrics):
        d = DEV["__overall__"][key]
        deltas = [
            (CANDS[n]["__overall__"][key] - d) / max(abs(d), 1e-6) * 100
            for n in names
        ]
        ax.bar(x + (k - len(metrics) / 2) * width + width / 2, deltas, width, label=lab)
    ax.axhline(0, lw=0.8, color="black")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Δ vs dev (% relative)")
    ax.set_title("Overall scalar metrics: relative delta vs dev (per metric, per dataset)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=6, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_relative_delta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    fig1_overall_scalars()
    print("fig1 done")
    fig2_difficulty_progression()
    print("fig2 done")
    fig3_function_heatmap()
    print("fig3 done")
    fig4_function_delta_heatmap()
    print("fig4 done")
    fig5_bucket_counts()
    print("fig5 done")
    fig6_overall_delta()
    print("fig6 done")
    print("Output dir:", OUT)
    for p in sorted(OUT.iterdir()):
        print(" -", p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
