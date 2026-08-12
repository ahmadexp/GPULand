#!/usr/bin/env python3
"""Reduce sweep cells to one CSV row each — the input to the figure scripts.

  python3 scripts/analyze_cells.py [--runs var/runs] [--out results/cells.csv]

Implements the review's measurement fixes (§6 of the Option A plan):
  - the headline statistic is the MEAN step/collective time (p50 is
    structurally pinned at the floor by the free early half);
  - sigma is REALISED (std of the drawn eps in the controller log), not
    nominal;
  - excess is against the measured floor cell (all inter-pod pairs pinned),
    not against the oracle (which still pays delta_r);
  - p95 quoted only when n >= 20, never "p99 of 22 samples".
Stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def pctile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, round(q / 100 * (len(s) - 1)))]


def load_cell(run_dir: Path, keep_aborted: bool = False) -> dict | None:
    mf = run_dir / "manifest.json"
    if not mf.exists():
        return None
    m = json.loads(mf.read_text())
    # A cell the runner killed (thermal or power ceiling) has a truncated
    # iteration set that still reduces to a plausible-looking row. Dropping it
    # is the safe default: a short cell biases the mean toward whatever the
    # workload happened to be doing when it died.
    if m.get("aborted") and not keep_aborted:
        print(f"skipping {m['cell']}: aborted ({m['aborted']})", file=sys.stderr)
        return None
    steps = []
    rank0 = run_dir / "rank0.jsonl"
    if not rank0.exists():
        return None
    for line in rank0.read_text().splitlines():
        rec = json.loads(line)
        if not rec.get("warmup"):
            steps.append(rec)
    if not steps:
        return None

    row = {
        "cell": m["cell"], "arm": normalize_arm(m["arm"]), "dist": m["dist"],
        "sigma_nominal_ms": m["sigma_ms"], "bias_ms": m["bias_ms"],
        "guard_ms": m["guard_ms"], "slack_ms": m["slack_ms"],
        "delta_r_ms": m["delta_r_ms"], "subphase_mb": m["subphase_mb"],
        "t_sub_ms": m["t_sub_ms_nominal"], "seed": m["seed"],
        "n_steps": len(steps),
    }
    # The machine state the cell ran in. Duty cycle does not confound the
    # timings (GemmSpin runs to a deadline, not to a work quantum) but it
    # changes the power envelope, so both belong in the record.
    pw = m.get("power") or {}
    row["cpu_peak_c"] = m.get("cpu_peak_c") or ""
    row["est_ac_w_max"] = pw.get("est_ac_w_max", "")
    row["gpu_cap_w"] = pw.get("gpu_cap_w") or ""
    row["gemm_duty"] = pw.get("gemm_duty") if pw.get("gemm_duty") is not None else ""
    row["throttle_seen"] = ",".join(pw.get("throttle_seen") or [])
    for key in ("step_ms", "coll_ms"):
        xs = [s[key] for s in steps]
        row[f"{key}_mean"] = round(statistics.fmean(xs), 1)
        row[f"{key}_p50"] = round(pctile(xs, 50), 1)
        row[f"{key}_p95"] = round(pctile(xs, 95), 1) if len(xs) >= 20 else ""
        row[f"{key}_max"] = round(max(xs), 1)

    # realised error stats from the controller log's predict lines
    ctrl = REPO / "var" / f"controller_{m['cell']}.jsonl"
    eps, live_err = [], []
    if ctrl.exists():
        for line in ctrl.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") == "predict" and rec.get("eps_ms") is not None:
                eps.append(rec["eps_ms"])
            elif rec.get("kind") == "action" and rec.get("act") == "up" \
                    and rec.get("k") == 0 and "t_live_ns" in rec:
                pass
            elif rec.get("kind") == "summary" and rec.get("live_err_ms"):
                live_err.append(rec["live_err_ms"])
    if eps:
        row["sigma_realised_ms"] = round(statistics.pstdev(eps), 1)
        row["eps_mean_ms"] = round(statistics.fmean(eps), 1)
        row["n_eps"] = len(eps)
    else:
        row["sigma_realised_ms"] = row["eps_mean_ms"] = ""
        row["n_eps"] = 0
    row["live_err"] = json.dumps(live_err[-1]) if live_err else ""
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=REPO / "var" / "runs")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "cells.csv")
    ap.add_argument("--keep-aborted", action="store_true",
                    help="include cells the runner cut short (truncated timings)")
    args = ap.parse_args()

    rows = []
    for run_dir in sorted(args.runs.iterdir()):
        if run_dir.is_dir():
            row = load_cell(run_dir, keep_aborted=args.keep_aborted)
            if row:
                rows.append(row)
    if not rows:
        print("no cells with manifests found", file=sys.stderr)
        return 1

    # Excess vs the measured floor, PER PAYLOAD: the T_sub family sweeps
    # subphase_mb, and a 32 MB floor is meaningless for an 8 MB cell (its
    # whole collective is shorter than that floor, so excess goes negative).
    by_mb: dict[float, list[float]] = {}
    for r in rows:
        if r["arm"] == "floor":
            by_mb.setdefault(r["subphase_mb"], []).append(r["coll_ms_mean"])
    floors = {mb: statistics.fmean(xs) for mb, xs in by_mb.items()}
    missing = sorted({r["subphase_mb"] for r in rows} - set(floors))
    if missing:
        print(f"warning: no floor cell at subphase_mb={missing} -- those "
              f"cells get no excess", file=sys.stderr)
    for r in rows:
        floor = floors.get(r["subphase_mb"])
        r["floor_ms"] = round(floor, 1) if floor else ""
        r["excess_ms"] = round(r["coll_ms_mean"] - floor, 1) if floor else ""
    floor = floors.get(32.0) or (statistics.fmean(floors.values()) if floors else None)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} cells -> {args.out}" +
          (f"  (floor {floor:.0f} ms)" if floor else "  (no floor cell yet)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
