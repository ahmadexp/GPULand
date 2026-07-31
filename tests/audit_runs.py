#!/usr/bin/env python3
"""T8: re-derive the lab note's headline numbers from the raw per-rank logs.

The note reports rank-0 p50s and an analytic cross-check. Three things to
verify independently:
  (a) do the numbers reproduce from the raw jsonl?
  (b) is rank 0 a fair proxy for the cluster's step time, given ranks 1/4/5
      skip the P2P phase and free-run ahead?
  (c) is n large enough for the p99s the note quotes?
"""
import json
import statistics
import sys
from pathlib import Path

RUNS = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")


def load(run: str) -> dict[int, list[dict]]:
    out = {}
    for f in sorted((RUNS / run).glob("rank*.jsonl")):
        r = int(f.stem.replace("rank", ""))
        out[r] = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return out


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(q / 100 * (len(s) - 1)))]


print("=" * 78)
print("T8  Re-derivation of the reported A/B numbers from raw rank logs")
print("=" * 78)

summary = {}
for run in ("armB-oracle", "armA-packet-4to1", "armB-sigma50"):
    d = load(run)
    if not d:
        print(f"\n{run}: NO DATA")
        continue
    meas = {r: [s for s in recs if not s["warmup"]] for r, recs in d.items()}
    n = len(meas[0])
    r0 = meas[0]
    step0 = [s["step_ms"] for s in r0]
    coll0 = [s["coll_ms"] for s in r0]

    # (b) cluster-level step time: makespan across ranks per iteration
    iters = sorted({s["iter"] for s in r0})
    makespan = []
    for it in iters:
        t0s, t1s = [], []
        for r, recs in meas.items():
            m = next((s for s in recs if s["iter"] == it), None)
            if m:
                t0s.append(m["t0"]); t1s.append(m["t_coll_end"])
        if t0s:
            makespan.append((max(t1s) - min(t0s)) / 1e6)

    summary[run] = dict(step_p50=statistics.median(step0), coll_p50=statistics.median(coll0),
                        makespan_p50=statistics.median(makespan), n=n)
    print(f"\n{run}  (n={n} measured iters/rank, {len(meas)} ranks)")
    print(f"  rank0 step_ms   p50 {statistics.median(step0):8.1f}  "
          f"p99 {pct(step0,99):8.1f}  max {max(step0):8.1f}")
    print(f"  rank0 coll_ms   p50 {statistics.median(coll0):8.1f}  "
          f"p99 {pct(coll0,99):8.1f}")
    print(f"  cluster makespan p50 {statistics.median(makespan):8.1f}   "
          f"(max t_coll_end - min t0 over all 7 ranks)")
    # per-rank step spread: exposes the P2P-skipping ranks
    spread = {r: round(statistics.median([s["step_ms"] for s in recs]), 1)
              for r, recs in sorted(meas.items())}
    print(f"  per-rank step_ms p50: {spread}")
    p2p = {r: round(statistics.median([s["p2p_ms"] for s in recs]), 1)
           for r, recs in sorted(meas.items())}
    print(f"  per-rank p2p_ms  p50: {p2p}")

print("\n" + "-" * 78)
print("Reported vs re-derived (rank-0 p50 step, and the note's 'vs floor'):")
if {"armB-oracle", "armA-packet-4to1", "armB-sigma50"} <= summary.keys():
    floor = summary["armB-oracle"]["step_p50"]
    for run in ("armB-oracle", "armA-packet-4to1", "armB-sigma50"):
        s = summary[run]
        print(f"  {run:20s} step_p50={s['step_p50']:8.1f}  "
              f"vs armB-oracle {100*(s['step_p50']/floor-1):+7.1f}%   "
              f"| makespan-based {100*(s['makespan_p50']/summary['armB-oracle']['makespan_p50']-1):+7.1f}%")
    print(f"\n  NOTE: the note calls armB-oracle 'the floor', but docs/design.md "
          f"defines\n        the floor as compute+collective at full R with NO "
          f"reconfiguration.\n        armB-oracle still pays δ_r dark periods — "
          f"it is an arm, not the floor.")
    print(f"\n  n per cell = {summary['armB-oracle']['n']} → a quoted 'p99' is "
          f"the {int(0.99*(summary['armB-oracle']['n']-1))}th of "
          f"{summary['armB-oracle']['n']} sorted samples, i.e. ~the max. "
          f"Not a p99.")
