"""Draw the README chart from the benchmark results.

Usage (needs matplotlib):
    python bench/plot.py --gpu NVIDIA_L4 --label fused-v2-block-size

Reads results/<gpu>/results.csv and writes results/<gpu>/fused.png.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

# Name in the CSV, name on the chart, color.
LINES = [
    ("mine", "Fused kernel", "#257de0"),
    ("mine unfused", "Three separate kernels", "#f47230"),
    ("torch unfused", "PyTorch eager", "#00b894"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="NVIDIA_L4", help="folder name in results/")
    p.add_argument("--label", default="fused-v2-block-size", help="benchmark label to draw")
    p.add_argument("--hidden", type=int, default=8192)
    args = p.parse_args()

    folder = REPO / "results" / args.gpu
    with open(folder / "results.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["label"] == args.label and r["kernel"] == "fused_add_rmsnorm_quant" and int(r["hidden"]) == args.hidden]
    if not rows:
        raise SystemExit(f"No rows with label {args.label} and hidden {args.hidden}")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": TEXT})
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    tokens = sorted({int(r["tokens"]) for r in rows})
    for impl, name, color in LINES:
        pct = {int(r["tokens"]): float(r["pct_peak"]) for r in rows if r["impl"] == impl}
        ax.plot(range(len(tokens)), [pct[t] for t in tokens], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=3, clip_on=False)
        ax.annotate(f"{name}\n{pct[tokens[-1]]:.1f}%", (len(tokens) - 1, pct[tokens[-1]]), xytext=(12, 0),
                    textcoords="offset points", va="center", color=TEXT, annotation_clip=False)

    # Token counts are evenly spaced, since the steps between them are uneven.
    ax.set_xticks(range(len(tokens)), [f"{t:,}" for t in tokens])
    ax.set_xlim(-0.35, len(tokens) - 1)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20), [f"{y}%" for y in range(0, 101, 20)])
    ax.set_xlabel(f"Tokens per batch ({args.hidden:,} numbers per token)", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Residual add + RMSNorm + FP8 quantize: share of peak memory bandwidth",
                 loc="left", fontsize=12.5, fontweight="bold", pad=26)
    ax.text(0, 1.035, f"{rows[0]['gpu']}. Every line is scored against the fused kernel's minimum memory traffic.",
            transform=ax.transAxes, color=MUTED, fontsize=10)
    out = folder / "fused.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"Wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
