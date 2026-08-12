#!/usr/bin/env python3
"""E1 report: measured predictor accuracy -> required slack -> predicted cost.

Reads the organic-predictor cells' controller logs (`resid` records, which
carry eps = t_hat - observed coll_start) plus their per-step costs, and
answers the three questions the experiment exists for:

  1. What sigma_eps does each predictor actually achieve, against each
     jitter structure?  (mean / sigma / skew / observed early-tail mass)
  2. What slack does that demand -- s = 3*sigma -- and what does the
     measured cost model say the step then costs?
  3. Did the measured mean step cost match that model?  (pass 2 only)

The cost model and its constants are the ones fitted on 2026-07-30 over a
72x range of s (lab-notes/2026-07-30-slack-3sigma-ucurve.md); they are
constants here, not re-fitted, so this script is a *test* of them rather
than a curve-fit that cannot fail.

Stdlib only; runs on the box against var/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

VAR_DIR = REPO_ROOT / "var"

from gpuland.arms import ORGANIC_ARMS, normalize_arm  # noqa: E402

# --- measured constants (2026-07-30 U-curve; do not re-fit here) ---
T_STEP_A, T_STEP_B = 619.0, 2.97    # T_step(s) = a + b*s  ms  (the slack tax)
C_EFF_MS = 10_200.0                 # mean cost of a collapsed step
PACKET_MS = 2365.0                  # arm-A baseline


def phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def t_step(s_ms: float) -> float:
    return T_STEP_A + T_STEP_B * s_ms


def model_cost(s_ms: float, sigma_ms: float) -> float:
    """E[cost] = tax + P(collapse)*(C_eff - tax) + E[max(0, eps)].

    The last term is the late-side linear cost of a zero-mean Gaussian,
    sigma/sqrt(2*pi) -- lateness is priced 1:1 (C1 gate), so it is a cost,
    not a collapse."""
    t = t_step(s_ms)
    p = phi(-s_ms / sigma_ms) if sigma_ms > 0 else 0.0
    return t + p * (C_EFF_MS - t) + sigma_ms / math.sqrt(2.0 * math.pi)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def moments(xs: list[float]) -> dict:
    n = len(xs)
    if n == 0:
        return {"n": 0}
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    skew = (sum((x - mean) ** 3 for x in xs) / n / sd ** 3) if sd > 0 else 0.0
    return {"n": n, "mean": mean, "sigma": sd, "skew": skew,
            "min": min(xs), "max": max(xs)}


def cell_rows(runs: Path, var_dir: Path, warmup_default: int) -> list[dict]:
    rows = []
    if not runs.is_dir():
        return rows
    for d in sorted(p for p in runs.iterdir() if p.is_dir()):
        mf = d / "manifest.json"
        if not mf.exists():
            continue
        try:
            m = json.loads(mf.read_text())
        except ValueError:
            continue
        if m.get("aborted"):
            continue
        warmup = m.get("warmup", warmup_default)
        # eps: measured residuals, warmup steps excluded (a priming
        # predictor's error is not its steady-state accuracy)
        eps = [r["resid_ms"] for r in read_jsonl(var_dir / f"controller_{d.name}.jsonl")
               if r.get("kind") == "resid" and r.get("iter", -1) >= warmup]
        # realised cost, same exclusion, from the workload's own record
        costs = [r["coll_ms"] for r in read_jsonl(d / "rank0.jsonl")
                 if not r.get("warmup") and "coll_ms" in r]
        if not costs:
            continue
        rows.append({
            "cell": d.name, "arm": normalize_arm(m.get("arm")),
            "slack_ms": m.get("slack_ms"), "jitter_dist": m.get("jitter_dist"),
            "jitter_ms": m.get("jitter_ms"), "straggler_ms": m.get("straggler_ms"),
            "eps": eps, "costs": sorted(costs),
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, default=VAR_DIR / "runs")
    ap.add_argument("--var", type=Path, default=VAR_DIR)
    ap.add_argument("--prefix", default="", help="only cells starting with this")
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--ratio", type=float, default=3.0,
                    help="slack-sizing rule s = ratio * sigma (the 3-sigma rule)")
    ap.add_argument("--json", type=Path, default=None, help="also write JSON here")
    args = ap.parse_args(argv)

    rows = [r for r in cell_rows(args.runs, args.var, args.warmup)
            if r["cell"].startswith(args.prefix)]
    organic = [r for r in rows if r["arm"] in ORGANIC_ARMS]
    if not organic:
        print("no organic-predictor cells found — run scripts/predictor.sh pass1")
        return 1

    hdr = (f"{'cell':<16}{'jitter':<9}{'s':>5}{'n':>4}{'mean':>8}{'sigma':>8}"
           f"{'skew':>7}{'P(e<-s)':>9}{'meas':>9}{'model':>9}{'3s*sig':>8}"
           f"{'@3sig':>9}")
    print(hdr)
    print("-" * len(hdr))
    out = []
    for r in sorted(organic, key=lambda x: x["cell"]):
        m = moments(r["eps"])
        if not m["n"]:
            print(f"{r['cell']:<16}{r['jitter_dist']:<9}  (no resid records)")
            continue
        s = r["slack_ms"] or 0.0
        costs = r["costs"]
        meas = sum(costs) / len(costs)
        # observed early-tail mass, not the Gaussian assumption: the whole
        # point of measuring a real predictor is that its tail may not be
        # normal (the periodic arm's certainly is not)
        p_early = sum(1 for e in r["eps"] if e < -s) / m["n"]
        s_req = args.ratio * m["sigma"]
        rec = {**{k: r[k] for k in ("cell", "arm", "jitter_dist", "slack_ms")},
               "eps_n": m["n"], "eps_mean_ms": round(m["mean"], 3),
               "eps_sigma_ms": round(m["sigma"], 3), "eps_skew": round(m["skew"], 3),
               "eps_min_ms": round(m["min"], 2), "eps_max_ms": round(m["max"], 2),
               "p_early_observed": round(p_early, 4),
               "measured_mean_ms": round(meas, 1),
               "model_mean_ms": round(model_cost(s, m["sigma"]), 1),
               "slack_required_ms": round(s_req, 1),
               "model_at_3sigma_ms": round(model_cost(s_req, m["sigma"]), 1),
               "packet_ms": PACKET_MS}
        out.append(rec)
        print(f"{r['cell']:<16}{r['jitter_dist']:<9}{s:>5.0f}{m['n']:>4}"
              f"{m['mean']:>8.2f}{m['sigma']:>8.2f}{m['skew']:>7.2f}"
              f"{p_early:>9.3f}{meas:>9.0f}{rec['model_mean_ms']:>9.0f}"
              f"{s_req:>8.0f}{rec['model_at_3sigma_ms']:>9.0f}")

    print(f"\npacket baseline {PACKET_MS:.0f} ms · T_step(s) = {T_STEP_A:.0f} + "
          f"{T_STEP_B:.2f}·s · C_eff = {C_EFF_MS / 1000:.1f} s "
          "(2026-07-30 constants, not re-fitted)")
    print("meas vs model: agreement is the test of the cost model on a "
          "distribution it was not fitted to.")
    wins = [r for r in out if r["model_at_3sigma_ms"] < PACKET_MS]
    print(f"{len(wins)}/{len(out)} arms would beat packet at s = "
          f"{args.ratio:g}·sigma_measured")
    print("\npass 2: export the slacks these imply, then re-run —")
    for tag, key in (("S_UNIF", "unif"), ("S_AR1", "ar1"), ("S_PER", "per")):
        cand = [r for r in out if key in r["cell"] and r["arm"] == "ewma"]
        if cand:
            print(f"  export {tag}={cand[0]['slack_required_ms']:.0f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2))
        print(f"\n-> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
