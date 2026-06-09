"""Export training scalars from one or more run directories to CSV + plots.

All metrics we log in `train.py` go through TensorBoard's `SummaryWriter`,
which serializes them into `events.out.tfevents.*` files inside each run
dir. This script reads those files back, joins them into a wide-format
CSV (one row per env-frame step, one column per metric), and renders both
per-metric plots and a combined overview grid.

Usage examples:

    # default: most recent run under runs/cartpole_eprop
    python export_logs.py

    # specific run directory
    python export_logs.py --run-dir runs/cartpole_eprop/20260518-172519

    # merge multiple runs (e.g. a 0->20M run + a 20M->800M resumed run)
    python export_logs.py --run-dir runs/cartpole_eprop/20260518-172519 \
                          --run-dir runs/cartpole_eprop/20260519-101000 \
                          --out-dir exported_full_run
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def latest_run_dir(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"No runs root at {root}")
    candidates = sorted([p for p in root.iterdir() if p.is_dir()])
    if not candidates:
        raise FileNotFoundError(f"No subdirectories inside {root}")
    return candidates[-1]


def load_scalars(run_dirs):
    """Return {tag: list[(step, value)]} merged from all run_dirs (in order).

    `size_guidance={'scalars': 0}` tells the accumulator to load every
    scalar event rather than downsampling to its default rolling buffer.
    """
    merged = {}
    for rd in run_dirs:
        rd = Path(rd)
        ea = EventAccumulator(str(rd), size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        for tag in tags:
            events = ea.Scalars(tag)
            for ev in events:
                merged.setdefault(tag, []).append((int(ev.step), float(ev.value)))
    # sort by step, dedupe (keep last seen value for any duplicate step)
    cleaned = {}
    for tag, points in merged.items():
        points.sort(key=lambda sv: sv[0])
        dedup = {}
        for step, value in points:
            dedup[step] = value  # last write wins
        cleaned[tag] = sorted(dedup.items())
    return cleaned


def write_csv(scalars, out_path):
    """Wide-format CSV: one row per unique step, NaN for missing values."""
    all_steps = sorted({s for points in scalars.values() for s, _ in points})
    tags = sorted(scalars.keys())
    lookup = {tag: dict(points) for tag, points in scalars.items()}

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step"] + tags)
        for step in all_steps:
            row = [step]
            for tag in tags:
                v = lookup[tag].get(step)
                row.append("" if v is None else f"{v:.6g}")
            writer.writerow(row)


def write_long_csv(scalars, out_path):
    """Long-format CSV: step, tag, value. Easier for pandas/seaborn melts."""
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "tag", "value"])
        for tag in sorted(scalars):
            for step, value in scalars[tag]:
                writer.writerow([step, tag, f"{value:.6g}"])


def smooth(y, k=0):
    """Symmetric box smoothing for plotting only (raw values stay in CSV)."""
    if k <= 1 or len(y) < k:
        return y
    pad = k // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(k) / k
    return np.convolve(yp, kernel, mode="valid")[: len(y)]


def plot_single(tag, points, out_path, smooth_k=0):
    if not points:
        return
    steps = np.array([s for s, _ in points], dtype=float)
    values = np.array([v for _, v in points], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps / 1e6, values, lw=0.7, alpha=0.4, label="raw")
    if smooth_k > 1 and len(values) > smooth_k:
        ax.plot(steps / 1e6, smooth(values, smooth_k), lw=1.6,
                label=f"smooth (k={smooth_k})")
    ax.set_xlabel("env frames (M)")
    ax.set_ylabel(tag)
    ax.set_title(tag)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_overview(scalars, out_path, smooth_k=10):
    """Multi-panel grid of the most commonly inspected metrics."""
    panels = [
        ("rl/episode_return", True),
        ("rl/episode_length", True),
        ("loss/pg", False),
        ("loss/value", False),
        ("loss/entropy", False),
        ("loss/rate", False),
        ("loss/v_reg_rnn", False),
        ("loss/v_reg_input", False),
        ("rates/alif_mean", False),
        ("rates/input_mean", False),
        ("rl/fps", False),
    ]
    panels = [(t, big) for t, big in panels if t in scalars and scalars[t]]
    if not panels:
        return
    n = len(panels)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.6 * rows), squeeze=False)
    for ax, (tag, _big) in zip(axes.flat, panels):
        points = scalars[tag]
        steps = np.array([s for s, _ in points], dtype=float)
        values = np.array([v for _, v in points], dtype=float)
        ax.plot(steps / 1e6, values, lw=0.5, alpha=0.35)
        if smooth_k > 1 and len(values) > smooth_k:
            ax.plot(steps / 1e6, smooth(values, smooth_k), lw=1.4)
        ax.set_title(tag, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("env frames (M)", fontsize=8)
    fig.suptitle("Training overview", y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", action="append", default=[],
                   help="Run directory (may be passed multiple times to merge).")
    p.add_argument("--runs-root", type=str, default="./runs/cartpole_eprop",
                   help="Used only when --run-dir is not given; picks the "
                        "lexicographically-last subdir.")
    p.add_argument("--out-dir", type=str, default="",
                   help="Where to write CSV + plots. Defaults to "
                        "'<first run dir>/exported'.")
    p.add_argument("--smooth", type=int, default=10,
                   help="Box-smoothing window for plots (CSV is untouched).")
    args = p.parse_args()

    if args.run_dir:
        run_dirs = [Path(r) for r in args.run_dir]
    else:
        run_dirs = [latest_run_dir(args.runs_root)]

    for rd in run_dirs:
        if not Path(rd).exists():
            raise FileNotFoundError(f"Run dir does not exist: {rd}")

    out_dir = Path(args.out_dir) if args.out_dir else (Path(run_dirs[0]) / "exported")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    print(f"[ source run dirs ]")
    for rd in run_dirs:
        print(f"  - {rd}")
    print(f"[ output -> {out_dir} ]")

    scalars = load_scalars(run_dirs)
    if not scalars:
        print("[ no scalars found ]")
        return
    for tag, points in sorted(scalars.items()):
        first, last = points[0][0], points[-1][0]
        print(f"  {tag:<30} {len(points):>6} pts   steps {first:>10} .. {last:>10}")

    wide_path = out_dir / "metrics_wide.csv"
    long_path = out_dir / "metrics_long.csv"
    write_csv(scalars, wide_path)
    write_long_csv(scalars, long_path)
    print(f"[ wrote {wide_path} ]")
    print(f"[ wrote {long_path} ]")

    plot_overview(scalars, plot_dir / "overview.png", smooth_k=args.smooth)
    print(f"[ wrote {plot_dir / 'overview.png'} ]")

    for tag, points in scalars.items():
        safe = tag.replace("/", "__")
        plot_single(tag, points, plot_dir / f"{safe}.png", smooth_k=args.smooth)
    print(f"[ wrote {len(scalars)} per-metric plots in {plot_dir} ]")


if __name__ == "__main__":
    main()
