#!/usr/bin/env python3
"""Synthetic workload driver for controller smoke tests.

Plays the role of train_loop.py without GPUs or traffic: N iterations of
  compute (sleep, uniformly jittered) -> collective (sleep)
sending the controller's full event protocol from this host (same kernel
clock, so timestamps are directly comparable). Sends as rank 0 only — run
the controller with --ranks 1.

The controller's exit summary is the test result: with --mode oracle,
`live_vs_coll_start_ms` should be ~0 ± (wake error + apply error), and
`rx_lat_us` measures the UDP event path.

Usage (two shells, or `run` the controller in the background):
  sudo python3 -m gpuland.controller run --mode oracle --ranks 1 [--dry-run]
  python3 scripts/smoke_controller.py --iters 20
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpuland import jitter

MS = 1_000_000


def sleep_until(t_ns: int) -> None:
    while True:
        dt = t_ns - time.monotonic_ns()
        if dt <= 0:
            return
        time.sleep(dt / 1e9 if dt < 2 * MS else (dt - 2 * MS) / 1e9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9700)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--compute-ms", type=float, default=300.0)
    ap.add_argument("--jitter-ms", type=float, default=30.0, help="jitter scale on compute")
    ap.add_argument("--jitter-dist", choices=jitter.DISTS, default="uniform",
                    help="jitter structure (same models train_loop uses) — lets "
                         "the E1 organic predictors be smoke-tested off-box, "
                         "including the periodic (collapsing) arm")
    ap.add_argument("--jitter-phi", type=float, default=0.9)
    ap.add_argument("--jitter-period", type=int, default=10)
    ap.add_argument("--jitter-spike-ms", type=float, default=200.0)
    ap.add_argument("--coll-ms", type=float, default=200.0)
    ap.add_argument("--subphases", type=int, default=0,
                    help="announce an S-round schedule in sched (0 = old protocol)")
    ap.add_argument("--t-sub-ms", type=float, default=135.0,
                    help="nominal sub-phase duration announced with --subphases")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-stop", action="store_true", help="leave the controller running")
    args = ap.parse_args()

    jit = jitter.JitterSource(args.jitter_dist, args.jitter_ms, args.seed,
                              phi=args.jitter_phi, period=args.jitter_period,
                              spike_ms=args.jitter_spike_ms)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = (args.host, args.port)

    def send(**kv) -> None:
        kv["t_tx_ns"] = time.monotonic_ns()
        sock.sendto(json.dumps(kv).encode(), addr)

    for n in range(args.iters):
        t0 = time.monotonic_ns()
        compute_ns = int((args.compute_ms + jit.next()) * MS)
        t_coll = t0 + compute_ns
        send(ev="iter_start", iter=n, rank=0, t_ns=t0)
        sched = {"ev": "sched", "iter": n, "rank": 0, "t_coll_ns": t_coll}
        if args.subphases:  # announce the whole schedule, as train_loop does
            sched.update(subphases=args.subphases, t_sub_ns=int(args.t_sub_ms * MS))
        send(**sched)  # ground truth for the oracle
        sleep_until(t_coll)
        send(ev="compute_end", iter=n, rank=0, t_ns=time.monotonic_ns())
        send(ev="coll_start", iter=n, rank=0, t_ns=time.monotonic_ns())
        sleep_until(t_coll + int(args.coll_ms * MS))
        send(ev="coll_end", iter=n, rank=0, t_ns=time.monotonic_ns())
    time.sleep(0.3)  # let the last teardown land before the summary
    if not args.no_stop:
        send(ev="stop")
    print(f"smoke: sent {args.iters} iterations "
          f"(compute {args.compute_ms} ms {args.jitter_dist}±{args.jitter_ms}, "
          f"coll {args.coll_ms} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
