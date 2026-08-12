#!/usr/bin/env python3
"""Paper figures from results/cells.csv (run analyze_cells.py first).

  python3 scripts/plot_cells.py [--csv results/cells.csv] [--out results/]

  fig-curve   mean collective excess vs realised sigma (log-log), normal +
              lognormal arms, arm-A band -> sigma* where they cross
  fig-family  the T_sub family: one curve per payload — the eps* ∝ T_sub law
  fig-guard   mean excess vs guard band g at sigma=400 (the two-sided
              guard-band story; negative g = fire late on purpose)

Needs matplotlib; everything else stdlib.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent

# fixed categorical assignment (Okabe-Ito subset, CVD-validated):
C_NORMAL, C_LOGNORM, C_ARM_A, C_ACCENT = "#0072B2", "#D55E00", "#009E73", "#E69F00"
GRAY = "#999999"


def load(csv_path: Path) -> list[dict]:
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def seed_mean(rows: list[dict], key="excess_ms", x="sigma_realised_ms"):
    """Collapse seeds: mean of `key` (and of realised x) per nominal cell."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["sigma_nominal_ms"], r["subphase_mb"], r["guard_ms"], r["dist"])].append(r)
    pts = []
    for g in groups.values():
        xs = [r[x] for r in g if isinstance(r[x], float)]
        ys = [r[key] for r in g if isinstance(r[key], float)]
        if xs and ys:
            pts.append((statistics.fmean(xs), statistics.fmean(ys), len(g)))
    return sorted(pts)


def style(ax, xlab, ylab):
    ax.grid(True, which="both", color="#e6e6e6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)


def arm_a_excess(rows):
    xs = [r["excess_ms"] for r in rows
          if r["arm"] == "packet" and isinstance(r["excess_ms"], float)]
    return statistics.fmean(xs) if xs else None


def fig_curve(rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
    a_excess = arm_a_excess(rows)
    for dist, color in (("normal", C_NORMAL), ("lognormal", C_LOGNORM)):
        sel = [r for r in rows if normalize_arm(r["arm"]) == INJECTED and r["dist"] == dist
               and r["guard_ms"] == 0 and r["subphase_mb"] == 32]
        pts = seed_mean(sel)
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [max(p[1], 1) for p in pts]
        ax.plot(xs, ys, "-o", color=color, lw=2, ms=4, zorder=3, label=dist)
    if a_excess:
        ax.axhline(a_excess, color=C_ARM_A, lw=2, ls="--", zorder=2)
        ax.annotate("arm A (4:1 spine)", (0.02, a_excess),
                    xycoords=("axes fraction", "data"),
                    textcoords="offset points", xytext=(0, 4),
                    fontsize=8, color=C_ARM_A)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(x=0.18)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax, "realised σ of prediction error (ms)",
          "mean excess over floor (ms)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_curve.{ext}")
    plt.close(fig)


def fig_family(rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
    a_excess = arm_a_excess(rows)
    # sequential job: one hue, light -> dark with T_sub
    shades = {8: "#9ecae1", 16: "#4292c6", 32: "#2171b5", 64: "#08306b"}
    for mb, color in shades.items():
        sel = [r for r in rows if normalize_arm(r["arm"]) == INJECTED and r["dist"] == "normal"
               and r["guard_ms"] == 0 and r["subphase_mb"] == mb]
        pts = seed_mean(sel)
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [max(p[1], 1) for p in pts]
        t_sub = mb / 237.2 * 1e3
        ax.plot(xs, ys, "-o", color=color, lw=2, ms=4, zorder=3,
                label=f"{mb} MB · T_sub {t_sub:.0f} ms")
    if a_excess:
        ax.axhline(a_excess, color=C_ARM_A, lw=2, ls="--", zorder=2,
                   label="arm A (4:1 spine)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax, "realised σ of prediction error (ms)",
          "mean excess over floor (ms)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_family.{ext}")
    plt.close(fig)


def fig_guard(rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
    sel = [r for r in rows if normalize_arm(r["arm"]) == INJECTED and r["dist"] == "normal"
           and r["sigma_nominal_ms"] == 400 and r["subphase_mb"] == 32]
    groups = defaultdict(list)
    for r in sel:
        if isinstance(r["excess_ms"], float):
            groups[r["guard_ms"]].append(r["excess_ms"])
    if groups:
        gs = sorted(groups)
        ys = [statistics.fmean(groups[g]) for g in gs]
        ax.plot(gs, ys, "-o", color=C_NORMAL, lw=2, ms=5, zorder=3)
        ax.axvline(0, color=GRAY, lw=1, ls=":", zorder=1)
    style(ax, "guard band g (ms) — negative = fire late",
          "mean excess over floor (ms)")
    ax.set_title("σ = 400 ms, 32 MB rounds", fontsize=9, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_guard.{ext}")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=REPO / "results" / "cells.csv")
    ap.add_argument("--out", type=Path, default=REPO / "results")
    args = ap.parse_args()
    rows = load(args.csv)
    args.out.mkdir(parents=True, exist_ok=True)
    fig_curve(rows, args.out)
    fig_family(rows, args.out)
    fig_guard(rows, args.out)
    print(f"figures -> {args.out}/fig_{{curve,family,guard}}.{{pdf,png}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
