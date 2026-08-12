#!/usr/bin/env python3
"""GPUland training-step workload — the victim of prediction error.

Runs inside every container (one rank per node, one T4 each), NCCL over
socket transport through the shaped veths. Each iteration emulates one
training step with a *programmed* schedule, so the true collective start
time is known at iteration start — that knowledge is the oracle:

    iter_start                 (announce sched: t_coll = now + D_i, plus the
                               sub-phase schedule: S rounds of nominal T_sub)
    GEMM-spin to the deadline  (real matmuls occupy the SMs, so GPU clock
                               noise acts on compute, not a sleep timer)
    [straggler delay]          (optional per-rank asymmetric noise)
    coll_start
    ring all-reduce (--coll-mb, whole world; 0 skips it — the v1
                    contended-crossbar runs are pure all-to-all)
    inter-pod all-to-all as S sub-phases (--subphases, --subphase-mb):
        the all-to-all is decomposed into a bipartite round-robin of
        matchings, each a legal crossbar, so a 6-circuit crossbar serves
        all 24 inter-pod directed pairs at 4:1 multiplexing. Each round is
        batch_isend_irecv + synchronize; the controller must walk its
        circuit configurations through the same schedule.
        --subphases 1 reproduces the old static design (the ring
        pod-boundary pairs, one round) as the degenerate S=1 point.
    coll_end

D_i is drawn per-iteration from a *shared* seeded RNG (same sequence on
every rank), so ranks keep a common schedule; the all-reduce re-syncs them
each step. `--jitter-dist` (see gpuland/jitter.py) selects the *structure*
of that perturbation — iid / autocorrelated / periodic-spike. Structure is
what an organic predictor can or cannot learn, so it is the independent
variable of the E1 predictor experiment, while `--jitter-ms` (its scale)
is held fixed across those arms. The GEMM spin overshoots its deadline by
up to one sync batch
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

from . import jitter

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

    def spin_until(self, deadline_ns: int, duty: float = 1.0) -> None:
        # duty < 1 rests between batches: same deadline semantics and the same
        # GPU-clock-derived overshoot noise, at a fraction of the power draw
        # (the box hard-power-cut three times under sustained 7-GPU load,
        # 2026-07-28 — power fidelity is not an experimental goal)
        rest_ns = 0 if duty >= 1.0 else int(self.batch * self.mm_ns * (1 - duty) / duty)
        while time.monotonic_ns() + self.batch * self.mm_ns < deadline_ns:
            for _ in range(self.batch):
                self.a @ self.b
            torch.cuda.synchronize()
            if rest_ns and time.monotonic_ns() + rest_ns + self.batch * self.mm_ns < deadline_ns:
                time.sleep(rest_ns / 1e9)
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


def matchings(pods: list[list[int]]) -> list[list[tuple[int, int]]]:
    """Decompose the inter-pod all-to-all into a bipartite round-robin:
    max(|P0|,|P1|) rounds, round k pairing small[i] <-> big[(i+k) % |big|]
    both directions. Each round is a legal crossbar and the union covers
    every inter-pod directed pair exactly once (asserted at startup)."""
    assert len(pods) == 2, "matchings: exactly two pods supported"
    small, big = sorted(pods, key=len)
    rounds = []
    for k in range(len(big)):
        rnd = []
        for i, a in enumerate(small):
            b = big[(i + k) % len(big)]
            rnd += [(a, b), (b, a)]
        rounds.append(rnd)
    return rounds


def assert_legal_schedule(rounds: list[list[tuple[int, int]]],
                          pods: list[list[int]], full_cover: bool) -> None:
    """Every round must be a legal crossbar; in matchings mode the rounds
    must additionally cover all inter-pod directed pairs exactly once."""
    for k, rnd in enumerate(rounds):
        srcs = [s for s, _ in rnd]
        dsts = [d for _, d in rnd]
        assert len(set(srcs)) == len(srcs) and len(set(dsts)) == len(dsts), \
            f"round {k} is not a legal crossbar: {rnd}"
    if full_cover:
        pod_of = {r: i for i, m in enumerate(pods) for r in m}
        want = {(s, d) for s in pod_of for d in pod_of
                if s != d and pod_of[s] != pod_of[d]}
        got = [p for rnd in rounds for p in rnd]
        assert set(got) == want and len(got) == len(want), \
            f"schedule covers {len(set(got))}/{len(want)} inter-pod pairs " \
            f"in {len(got)} slots (each must appear exactly once)"


def main() -> int:
    ap = argparse.ArgumentParser(description="GPUland per-rank training-step workload")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=8,
                    help="iterations flagged warmup (excluded from summary; "
                         "covers NCCL ramp + controller compensation converge)")
    ap.add_argument("--compute-ms", type=float, default=300.0)
    ap.add_argument("--jitter-ms", type=float, default=30.0,
                    help="jitter scale on compute, shared RNG (same on all "
                         "ranks): the ± bound for uniform/periodic, and the "
                         "matched marginal std jitter_ms/√3 for ar1")
    ap.add_argument("--jitter-dist", choices=jitter.DISTS, default="uniform",
                    help="structure of the compute-phase jitter (E1). "
                         "uniform = iid (no predictor can beat the mean — the "
                         "floor); ar1 = autocorrelated drift; periodic = "
                         "checkpoint-style spike; none = deterministic control")
    ap.add_argument("--jitter-phi", type=float, default=0.9,
                    help="--jitter-dist ar1: autocorrelation coefficient")
    ap.add_argument("--jitter-period", type=int, default=10,
                    help="--jitter-dist periodic: spike every P iterations")
    ap.add_argument("--jitter-spike-ms", type=float, default=200.0,
                    help="--jitter-dist periodic: spike height (positive — the "
                         "step runs long, so it is UNDER-predicted, i.e. early)")
    ap.add_argument("--straggler-ms", type=float, default=0.0,
                    help="per-rank exponential extra delay before coll_start "
                         "(organic-mode noise hook)")
    ap.add_argument("--coll-mb", type=float, default=64.0,
                    help="all-reduce payload (0 disables — v1 contended runs)")
    ap.add_argument("--subphase-mb", type=float, default=32.0,
                    help="per-direction payload per sub-phase pair (0 disables "
                         "the all-to-all; replaces the old --p2p-mb)")
    ap.add_argument("--subphases", type=int, default=4,
                    help="all-to-all rounds: 4 = bipartite round-robin over "
                         "all 24 inter-pod pairs; 1 = old static design "
                         "(ring pod-boundary pairs only)")
    ap.add_argument("--rate-mbps", type=float, default=237.2,
                    help="achieved full-circuit rate (MB/s, from calibration) "
                         "— sets the nominal T_sub announced in sched")
    ap.add_argument("--gemm-n", type=int, default=2048)
    ap.add_argument("--stagger-s", type=float, default=1.0,
                    help="per-rank delay before first GPU load (rank × this): "
                         "keeps 7 GPUs from stepping idle→max in the same "
                         "second — the box hard-power-cut twice at workload "
                         "start on 2026-07-28")
    ap.add_argument("--gemm-duty", type=float, default=0.5,
                    help="GEMM spin duty cycle (rest between batches): power "
                         "mitigation for the same hard-power-cuts; 1.0 = "
                         "continuous spin (the original behaviour)")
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

    # Shared schedule jitter (identical sequence on every rank, seeded from
    # --seed) + per-rank noise RNG. `--jitter-dist uniform` draws exactly the
    # sequence the pre-E1 code did, so every cell run before 2026-08-10
    # reproduces bit-for-bit; the other dists are new structure, not a
    # different stream.
    rank_rng = random.Random(args.seed * 1000 + 7 + rank)
    jit = jitter.JitterSource(args.jitter_dist, args.jitter_ms, args.seed,
                              phi=args.jitter_phi, period=args.jitter_period,
                              spike_ms=args.jitter_spike_ms)

    if args.stagger_s:
        time.sleep(rank * args.stagger_s)   # soften the fleet-wide load step
    gemm = GemmSpin(dev, n=args.gemm_n)
    coll_buf = torch.randn(int(args.coll_mb * 1e6 / 4), device=dev) if args.coll_mb else None
    pods = parse_pods(args.pods)
    if args.subphase_mb:
        if args.subphases == 1:
            rounds = [boundary_pairs(pods, world)]
        else:
            rounds = matchings(pods)
            assert args.subphases == len(rounds), \
                f"--subphases {args.subphases}: only 1 or {len(rounds)} " \
                f"(the bipartite round-robin length) are meaningful"
        assert_legal_schedule(rounds, pods, full_cover=args.subphases > 1)
    else:
        rounds = []
    sub_tx = torch.randn(int(args.subphase_mb * 1e6 / 4), device=dev) if rounds else None
    sub_rx = torch.empty_like(sub_tx) if rounds else None
    # nominal per-round transmission time, announced so the controller can
    # walk its configuration schedule open-loop from one prediction
    t_sub_ns = int(args.subphase_mb / args.rate_mbps * 1e9)

    if rank == 0:
        print(f"train_loop: world={world} gemm {args.gemm_n}² fp16 "
              f"({gemm.mm_ns / 1e6:.2f} ms/mm, batch {gemm.batch}) "
              f"coll {args.coll_mb} MB + {len(rounds)}×{args.subphase_mb} MB "
              f"sub-phases (nominal T_sub {t_sub_ns / MS:.0f} ms): {rounds}",
              flush=True)

    dist.barrier()
    torch.cuda.synchronize()

    steps: list[dict] = []
    for it in range(args.iters):
        if coll_buf is None:
            # the all-reduce used to re-sync ranks every step; without it the
            # per-rank t0s drift by whole sub-phases (measured: 2.7 s in 12
            # iterations) and the open-loop circuit schedule matches nobody.
            # A barrier is bytes over trickle — cost ~ms, not a rate victim.
            dist.barrier()
        d_ms = args.compute_ms + jit.next()
        t0 = time.monotonic_ns()
        t_coll = t0 + int(d_ms * MS)
        sender.send("iter_start", it, t_ns=t0)
        if rank == 0:
            # the whole schedule in one datagram: the controller derives every
            # sub-phase boundary from t_coll (v1 assumes --coll-mb 0, so the
            # first round starts at t_coll; B5 will add the all-reduce as a
            # configuration of its own)
            sender.send("sched", it, t_coll_ns=t_coll,
                        subphases=len(rounds), t_sub_ns=t_sub_ns)

        gemm.spin_until(t_coll)
        t_compute_end = time.monotonic_ns()
        sender.send("compute_end", it, t_ns=t_compute_end)
        if args.straggler_ms:
            time.sleep(rank_rng.expovariate(1.0 / args.straggler_ms) / 1e3)

        t_coll_start = time.monotonic_ns()
        sender.send("coll_start", it, t_ns=t_coll_start)
        if coll_buf is not None:
            dist.all_reduce(coll_buf)
            torch.cuda.synchronize()
        t_ar_end = time.monotonic_ns()

        sub_ms = []
        for k, rnd in enumerate(rounds):
            t_k = time.monotonic_ns()
            sender.send("subphase_start", it, k=k, t_ns=t_k)
            ops = []
            for src, dst in rnd:
                if rank == src:
                    ops.append(dist.P2POp(dist.isend, sub_tx, dst))
                elif rank == dst:
                    ops.append(dist.P2POp(dist.irecv, sub_rx, src))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
                torch.cuda.synchronize()
            # an idle rank (one per round in the larger pod) falls straight
            # through and blocks inside its next round's recv — round edges
            # are pairwise, not global, on purpose (no barrier here)
            t_k_end = time.monotonic_ns()
            sender.send("subphase_end", it, k=k, t_ns=t_k_end)
            sub_ms.append(round((t_k_end - t_k) / MS, 3))
        t_coll_end = time.monotonic_ns()
        sender.send("coll_end", it, t_ns=t_coll_end)

        rec = {"iter": it, "warmup": it < args.warmup, "d_target_ms": round(d_ms, 3),
               "t0": t0, "t_compute_end": t_compute_end, "t_coll_start": t_coll_start,
               "t_ar_end": t_ar_end, "t_coll_end": t_coll_end,
               "overshoot_ms": round((t_compute_end - t_coll) / MS, 3),
               "step_ms": round((t_coll_end - t0) / MS, 3),
               "coll_ms": round((t_coll_end - t_coll_start) / MS, 3),
               "ar_ms": round((t_ar_end - t_coll_start) / MS, 3),
               "p2p_ms": round((t_coll_end - t_ar_end) / MS, 3),
               "sub_ms": sub_ms}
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
