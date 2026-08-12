#!/usr/bin/env python3
"""Per-step penalty function P(eps): join injected error to measured cost.

Why per-step and not the sigma sweep: cells at scale sigma reuse one
z-vector per seed (common random numbers), and the penalty is bimodal, so a
cell's median is decided by whether more than half its draws happen to land
past the cliff -- seed 0 gave 10/18 early draws and every median collapsed,
seed 1 gave 5/18 and every median stayed benign, on identical controls.
More seeds do not fix it; CRN shifts the whole curve together.

The controller is open-loop, so eps fully determines the applied schedule
error for that step. Pooling steps therefore measures P(eps) directly and is
immune to the whole problem. Joins var/controller_<cell>.jsonl ("predict"
records carry eps_ms per iter) to var/runs/<cell>/rank0.jsonl (coll_ms per
iter, skipping warmup).

Two confound flags are emitted rather than applied, so downstream analysis
can report filtered and unfiltered (see lab-notes 2026-07-28-wedge-fix.md):

  cascade  the step collapsed but its own eps is benign, so something other
           than this step's prediction error caused it -- a round overran
           its circuit window and the open-loop schedule reconfigured anyway.
  tail     the PREVIOUS step collapsed. Recovery from a stranding event
           takes several iterations (TCP congestion windows re-ramp after
           seconds at the trickle rate), so these steps are contaminated by
           the previous event rather than by their own eps.

Stdlib only; runs on the box against var/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

VAR_DIR = REPO_ROOT / "var"

from gpuland.arms import normalize_arm  # noqa: E402

FIELDS = ["cell", "arm", "dist", "seed", "sigma_ms", "bias_ms", "guard_ms",
          "slack_ms", "delta_r_ms", "subphase_mb", "t_sub_ms", "iter",
          "eps_ms", "eps_src", "jitter_dist", "jitter_ms",
          "coll_ms", "round_first_ms", "round_last_ms",
          "round_min_ms", "collapsed", "cascade", "tail"]


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def eps_by_iter(cell: str, var_dir: Path) -> tuple[dict[int, float], str]:
    """eps per iteration, and where it came from.

    Two sources, and the distinction matters for how a row may be read:

      injected  the `predict` record's eps_ms — the error the injected-
                error oracle *chose*. The controller is open-loop, so this fully
                determines the applied schedule error: it is an independent
                variable and P(eps) is a causal response curve.
      measured  the `resid` record's resid_ms = t_hat - observed coll_start,
                for the organic predictors (ewma/quantile/period), which are
                never told the truth. Same sign convention, but this is an
                *observed* quantity: the step's own cost and its eps are both
                outputs, so a bin of these is a joint distribution, not a
                response curve. Read E1 cells as "where did this predictor's
                error land on the curve the swept cells already measured".
    """
    recs = read_jsonl(var_dir / f"controller_{cell}.jsonl")
    injected = {}
    for r in recs:
        if r.get("kind") == "predict" and "eps_ms" in r and "iter" in r:
            if r["eps_ms"] is not None:
                injected.setdefault(r["iter"], r["eps_ms"])
    if injected:
        return injected, "injected"
    measured = {}
    for r in recs:
        if r.get("kind") == "resid" and "resid_ms" in r and "iter" in r:
            measured.setdefault(r["iter"], r["resid_ms"])
    return measured, ("measured" if measured else "none")


def steps_of(cell: str, runs: Path, var_dir: Path) -> list[dict]:
    eps, src = eps_by_iter(cell, var_dir)
    rows = []
    for r in read_jsonl(runs / cell / "rank0.jsonl"):
        if r.get("warmup") or "iter" not in r or "coll_ms" not in r:
            continue
        sub = r.get("sub_ms") if isinstance(r.get("sub_ms"), list) else []
        rows.append({
            "iter": r["iter"], "coll_ms": r["coll_ms"],
            "eps_ms": eps.get(r["iter"]), "eps_src": src,
            "round_first_ms": sub[0] if sub else None,
            "round_last_ms": sub[-1] if sub else None,
            "round_min_ms": min(sub) if sub else None,
        })
    return sorted(rows, key=lambda s: s["iter"])


def annotate(steps: list[dict], slack_ms: float, collapse_factor: float) -> None:
    """Mark collapsed / cascade / tail in place."""
    if not steps:
        return
    colls = sorted(s["coll_ms"] for s in steps)
    # the cell's own healthy level: p25 is robust even when most steps
    # legitimately collapsed (in which case nothing gets flagged, which is
    # the conservative direction)
    p25 = colls[max(0, len(colls) // 4 - 1)]
    prev_collapsed = False
    for s in steps:
        s["collapsed"] = int(s["coll_ms"] > collapse_factor * p25)
        e = s["eps_ms"]
        # eps beyond -slack is the fatal-early region; a collapse at benign
        # eps cannot be attributed to this step's own prediction error
        benign_eps = e is None or e > -slack_ms
        s["cascade"] = int(bool(s["collapsed"]) and benign_eps)
        s["tail"] = int(prev_collapsed and not s["collapsed"])
        prev_collapsed = bool(s["collapsed"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, default=VAR_DIR / "runs")
    ap.add_argument("--var", type=Path, default=VAR_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subphase-mb", type=float, default=None,
                    help="restrict to one payload family (default: all)")
    ap.add_argument("--collapse-factor", type=float, default=2.0,
                    help="coll > factor * cell p25 counts as collapsed")
    args = ap.parse_args(argv)

    rows, skipped = [], 0
    for cell_dir in sorted(p for p in args.runs.iterdir() if p.is_dir()):
        mf = cell_dir / "manifest.json"
        if not mf.exists():
            continue
        try:
            m = json.loads(mf.read_text())
        except ValueError:
            continue
        if m.get("aborted"):
            skipped += 1
            continue
        mb = m.get("subphase_mb")
        if args.subphase_mb is not None and mb != args.subphase_mb:
            continue
        steps = steps_of(cell_dir.name, args.runs, args.var)
        if not steps:
            continue
        slack = m.get("slack_ms")
        if slack is None:       # not `or`: s = 0 is a real condition
            slack = 10.0
        annotate(steps, slack, args.collapse_factor)
        for s in steps:
            rows.append({
                "cell": cell_dir.name, "arm": normalize_arm(m.get("arm")),
                "dist": m.get("dist"), "seed": m.get("seed"),
                "sigma_ms": m.get("sigma_ms"), "bias_ms": m.get("bias_ms"),
                "guard_ms": m.get("guard_ms"), "slack_ms": slack,
                "delta_r_ms": m.get("delta_r_ms"), "subphase_mb": mb,
                "t_sub_ms": m.get("t_sub_ms_nominal"),
                "jitter_dist": m.get("jitter_dist"),
                "jitter_ms": m.get("jitter_ms"), **s,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    cells = len({r["cell"] for r in rows})
    withe = [r for r in rows if r["eps_ms"] is not None]
    inj = sum(1 for r in withe if r["eps_src"] == "injected")
    print(f"{len(rows)} steps from {cells} cells -> {args.out}"
          f"   ({skipped} aborted cells skipped)")
    print(f"  with eps: {len(withe)} ({inj} injected, {len(withe) - inj} measured)"
          f"   collapsed: {sum(r['collapsed'] for r in rows)}"
          f"   cascade-flagged: {sum(r['cascade'] for r in rows)}"
          f"   recovery-tail: {sum(r['tail'] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
