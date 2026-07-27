#!/usr/bin/env python3
"""GPUland training-step workload — the victim of prediction error.

Runs inside every container (one rank per node, one T4 each), NCCL over
socket transport through the shaped veths. Each iteration emulates one
training step with a *programmed* schedule, so the true collective start
time is known at iteration start — that knowledge is the oracle:

    iter_start                 (announce sched: t_coll = now + D_i)
    GEMM-spin to the deadline  (real matmuls occupy the SMs, so GPU clock
                               noise acts on compute, not a sleep timer)
    [straggler delay]          (optional per-rank asymmetric noise)
    coll_start
    ring all-reduce (--coll-mb, whole world)
    inter-pod P2P   (--p2p-mb, pod-boundary pairs both ways — the exposed
                    contended traffic that makes arm A's spine bite)
    coll_end

D_i is drawn per-iteration from a *shared* seeded RNG (same sequence on
every rank), so ranks keep a common schedule; the all-reduce re-syncs them
each step. The GEMM spin overshoots its deadline by up to one sync batch
(~1-2 ms, honest GPU jitter): the announced t_coll is therefore never
*later* than the true start, which errs the oracle's circuits to the
harmless early side.

Every rank emits the controller's UDP event protocol (iter_start /
compute_end / coll_start / coll_end, plus sched from rank 0) to the docker
bridge gateway — one kernel clock, so timestamps are directly comparable.
Per-iteration timings land in var/runs/<run-id>/rank<r>.jsonl.

Launched by scripts/run_workload.sh (sets RANK / WORLD_SIZE / MASTER_ADDR /
MASTER_PORT); needs torch + NCCL, which the container image provides.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

MS = 1_000_000  # ns per ms


# ---------------------------------------------------------------- events

class EventSender:
    """Fire-and-forget UDP JSON events to the controller (or into the void
    when no controller listens — packet-arm runs don't need one)."""

    def __init__(self, host: str, port: int, rank: int, enabled: bool):
        self.addr = (host, port)
        self.rank = rank
        self.enabled = enabled
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, ev: str, it: int, **kv) -> None:
        if not self.enabled:
            return
        kv.update(ev=ev, iter=it, rank=self.rank, t_tx_ns=time.monotonic_ns())
        self.sock.sendto(json.dumps(kv).encode(), self.addr)


# ---------------------------------------------------------------- compute

class GemmSpin:
    """Occupy the SMs until a monotonic deadline.

    Launches batches of n×n fp16 matmuls between synchronizes; the batch
    size is auto-calibrated to ~batch_target_ms so deadline overshoot stays
    at GPU-noise scale instead of growing with matrix size.
    """

    def __init__(self, dev: torch.device, n: int = 2048, batch_target_ms: float = 2.0):
        self.a = torch.randn(n, n, device=dev, dtype=torch.float16)
        self.b = torch.randn(n, n, device=dev, dtype=torch.float16)
        for _ in range(5):  # warm the kernels / clocks
            self.a @ self.b
        torch.cuda.synchronize()
        t0 = time.monotonic_ns()
        for _ in range(20):
            self.a @ self.b
        torch.cuda.synchronize()
        self.mm_ns = (time.monotonic_ns() - t0) // 20
        self.batch = max(1, int(batch_target_ms * MS / self.mm_ns))

    def spin_until(self, deadline_ns: int) -> None:
        while time.monotonic_ns() + self.batch * self.mm_ns < deadline_ns:
            for _ in range(self.batch):
                self.a @ self.b
            torch.cuda.synchronize()
        while time.monotonic_ns() < deadline_ns:  # close the tail, one mm at a time
            self.a @ self.b
            torch.cuda.synchronize()


# ---------------------------------------------------------------- helpers

def parse_pods(spec: str) -> list[list[int]]:
    return [[int(x) for x in pod.split(",")] for pod in spec.split(";")]


def boundary_pairs(pods: list[list[int]], world: int) -> list[tuple[int, int]]:
    """Where the rank ring 0..n-1..0 crosses a pod boundary, both directions
    — matches the controller's default circuit set."""
    pod_of = {r: i for i, members in enumerate(pods) for r in members}
    pairs = []
    for i in range(world):
        j = (i + 1) % world
        if pod_of[i] != pod_of[j]:
            pairs += [(i, j), (j, i)]
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description="GPUland per-rank training-step workload")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=8,
                    help="iterations flagged warmup (excluded from summary; "
                         "covers NCCL ramp + controller compensation converge)")
    ap.add_argument("--compute-ms", type=float, default=300.0)
    ap.add_argument("--jitter-ms", type=float, default=30.0,
                    help="uniform ± on compute, shared RNG (same on all ranks)")
    ap.add_argument("--straggler-ms", type=float, default=0.0,
                    help="per-rank exponential extra delay before coll_start "
                         "(organic-mode noise hook)")
    ap.add_argument("--coll-mb", type=float, default=64.0, help="all-reduce payload")
    ap.add_argument("--p2p-mb", type=float, default=32.0,
                    help="per-direction inter-pod P2P payload (0 disables)")
    ap.add_argument("--gemm-n", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pods", default="0,1,2;3,4,5,6")
    ap.add_argument("--controller", default="10.99.0.1:9700",
                    help="host:port for UDP events, or 'off'")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", default="/work/gpuland/var/runs")
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)

    events_on = args.controller != "off"
    host, port = (args.controller.split(":") + ["9700"])[:2] if events_on else ("", 0)
    sender = EventSender(host, int(port), rank, events_on)

    out_dir = Path(args.out_root) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log = (out_dir / f"rank{rank}.jsonl").open("w")

    dist.init_process_group(
        "nccl", rank=rank, world_size=world,
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}")

    # shared schedule RNG (identical sequence on every rank) + per-rank noise RNG
    sched_rng = random.Random(args.seed)
    rank_rng = random.Random(args.seed * 1000 + 7 + rank)

    gemm = GemmSpin(dev, n=args.gemm_n)
    coll_buf = torch.randn(int(args.coll_mb * 1e6 / 4), device=dev)
    pairs = boundary_pairs(parse_pods(args.pods), world)
    p2p_tx = torch.randn(int(args.p2p_mb * 1e6 / 4), device=dev) if args.p2p_mb else None
    p2p_rx = torch.empty_like(p2p_tx) if args.p2p_mb else None

    if rank == 0:
        print(f"train_loop: world={world} gemm {args.gemm_n}² fp16 "
              f"({gemm.mm_ns / 1e6:.2f} ms/mm, batch {gemm.batch}) "
              f"coll {args.coll_mb} MB + p2p {args.p2p_mb} MB on {pairs}",
              flush=True)

    dist.barrier()
    torch.cuda.synchronize()

    steps: list[dict] = []
    for it in range(args.iters):
        d_ms = args.compute_ms + sched_rng.uniform(-args.jitter_ms, args.jitter_ms)
        t0 = time.monotonic_ns()
        t_coll = t0 + int(d_ms * MS)
        sender.send("iter_start", it, t_ns=t0)
        if rank == 0:
            sender.send("sched", it, t_coll_ns=t_coll)

        gemm.spin_until(t_coll)
        t_compute_end = time.monotonic_ns()
        sender.send("compute_end", it, t_ns=t_compute_end)
        if args.straggler_ms:
            time.sleep(rank_rng.expovariate(1.0 / args.straggler_ms) / 1e3)

        t_coll_start = time.monotonic_ns()
        sender.send("coll_start", it, t_ns=t_coll_start)
        dist.all_reduce(coll_buf)
        torch.cuda.synchronize()
        t_ar_end = time.monotonic_ns()

        if p2p_tx is not None:
            ops = []
            for src, dst in pairs:
                if rank == src:
                    ops.append(dist.P2POp(dist.isend, p2p_tx, dst))
                elif rank == dst:
                    ops.append(dist.P2POp(dist.irecv, p2p_rx, src))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
                torch.cuda.synchronize()
        t_coll_end = time.monotonic_ns()
        sender.send("coll_end", it, t_ns=t_coll_end)

        rec = {"iter": it, "warmup": it < args.warmup, "d_target_ms": round(d_ms, 3),
               "t0": t0, "t_compute_end": t_compute_end, "t_coll_start": t_coll_start,
               "t_ar_end": t_ar_end, "t_coll_end": t_coll_end,
               "overshoot_ms": round((t_compute_end - t_coll) / MS, 3),
               "step_ms": round((t_coll_end - t0) / MS, 3),
               "coll_ms": round((t_coll_end - t_coll_start) / MS, 3),
               "ar_ms": round((t_ar_end - t_coll_start) / MS, 3),
               "p2p_ms": round((t_coll_end - t_ar_end) / MS, 3)}
        steps.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    dist.barrier()
    measured = [s for s in steps if not s["warmup"]]
    if measured:
        for key in ("step_ms", "coll_ms", "overshoot_ms"):
            xs = sorted(s[key] for s in measured)
            print(f"rank{rank} {key}: p50 {xs[len(xs) // 2]:.1f} "
                  f"p99 {xs[int(len(xs) * 0.99)]:.1f} max {xs[-1]:.1f}", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
