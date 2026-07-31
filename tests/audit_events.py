#!/usr/bin/env python3
"""T9: audit the UDP event channel and the controller's per-iteration bookkeeping.

Every ε in the experiment is derived from these datagrams. They are
fire-and-forget UDP with no sequence numbers, no retransmission, and no
timeout-based cleanup: on_coll_end tears circuits down only after ALL
`--ranks` coll_end datagrams arrive. A single dropped datagram leaks the
iteration forever (circuits stay up, up_act never cancelled).

Checks:
  1. Are datagrams actually lost?
  2. Do all iterations reach the full coll_end quorum?
  3. What is the measured event-path latency vs the smallest swept ε?
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

log = Path(sys.argv[1])
recs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]

# split into controller sessions on the "start" record
sessions, cur = [], None
for r in recs:
    if r.get("kind") == "start":
        cur = {"start": r, "recs": []}
        sessions.append(cur)
    elif cur is not None:
        cur["recs"].append(r)

print("=" * 78)
print(f"T9  Event-channel audit — {len(sessions)} controller sessions in {log.name}")
print("=" * 78)

for i, s in enumerate(sessions):
    st = s["start"]
    rx = [r for r in s["recs"] if r.get("kind") == "rx"]
    if not rx:
        continue
    ranks = st.get("ranks", 7)
    mode = st.get("mode")
    print(f"\n--- session {i}: mode={mode} sigma={st.get('sigma_ms')} "
          f"dist={st.get('dist')} ranks={ranks} delta_r={st.get('delta_r_ms')} "
          f"guard={st.get('guard_ms')}")

    per_iter = defaultdict(Counter)
    for r in rx:
        if r.get("iter") is not None:
            per_iter[r["iter"]][r["ev"]] += 1
    if not per_iter:
        print("    (no per-iteration events)")
        continue

    iters = sorted(per_iter)
    # expected per iteration: iter_start/compute_end/coll_start/coll_end x ranks, sched x1
    missing = []
    for it in iters:
        c = per_iter[it]
        for ev in ("iter_start", "compute_end", "coll_start", "coll_end"):
            if c[ev] != ranks:
                missing.append((it, ev, c[ev]))
    total_expected = len(iters) * ranks * 4
    total_got = sum(sum(c[e] for e in ("iter_start", "compute_end", "coll_start", "coll_end"))
                    for c in per_iter.values())
    print(f"    iterations seen: {len(iters)} ({min(iters)}..{max(iters)})")
    print(f"    rank events: {total_got}/{total_expected} expected "
          f"({total_expected - total_got} missing)")
    if missing:
        print(f"    INCOMPLETE iterations (iter, event, got/{ranks}): "
              f"{missing[:10]}{' ...' if len(missing) > 10 else ''}")
        quorum_fail = sorted({it for it, ev, n in missing if ev == "coll_end"})
        if quorum_fail:
            print(f"    *** coll_end quorum NEVER reached for iters {quorum_fail} "
                  f"-> circuits left up, iteration state leaked ***")
    else:
        print("    no datagram loss detected; every iteration reached quorum")

    lat = [r["lat_us"] for r in rx if r.get("lat_us") is not None]
    if lat:
        sl = sorted(lat)
        p = lambda q: sl[min(len(sl) - 1, int(q / 100 * (len(sl) - 1)))]
        print(f"    event-path latency: p50 {p(50):.0f} µs  p99 {p(99):.0f} µs  "
              f"max {max(sl):.0f} µs   (n={len(sl)})")
        print(f"      -> max latency is {max(sl)/1000:.2f} ms; the design's "
              f"smallest swept ε is 0.5 ms")
        if max(sl) / 1000 > 0.5:
            print(f"      *** event-path max EXCEEDS the smallest swept ε — the "
                  f"left end of the\n          curve is at the noise floor of "
                  f"the measurement channel ***")

    # injected vs realised error
    preds = [r for r in s["recs"] if r.get("kind") == "predict" and r.get("eps_ms") is not None]
    if preds:
        eps = [r["eps_ms"] for r in preds]
        print(f"    injected ε: n={len(eps)} mean {statistics.fmean(eps):+.1f} ms "
              f"std {statistics.pstdev(eps):.1f} ms "
              f"(nominal σ={st.get('sigma_ms')})")
    late = [r for r in s["recs"] if r.get("kind") == "predict" and r.get("late_ms")]
    if late:
        print(f"    predictions that arrived too late to schedule normally: "
              f"{len(late)}/{len(preds)}")
