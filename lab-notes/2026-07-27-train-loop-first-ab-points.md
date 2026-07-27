# Workload harness built — first A/B data: packet +197%, circuits at σ=50 ms +1.4%

**Date:** 2026-07-27
**What:** built `gpuland/train_loop.py` (GEMM-spin + 64 MB ring all-reduce +
inter-pod P2P, full event protocol) and `scripts/run_workload.sh`, fixed an
arm-B data-plane design bug it exposed, and ran the first three full-size
experiment cells on all 7 T4s. The entire pipeline — workload → events →
controller → circuits → measured step time — now works end to end.

## The design bug the workload caught

`build_circuit` originally put *all* pairs at trickle, including intra-pod
ones — so the ring's five intra-pod hops would have crawled at 50 Mbit no
matter what the circuits did. That contradicts the story (pods are
electrical packet switches in both arms; only the spine is optical) and the
fairness rules (arms must differ only in the spine). Fixed: arm B now gives
intra-pod pairs the *same static full-rate leaves as arm A* and circuit
leaves only to inter-pod pairs. `set_circuit` rejects intra-pod pairs. The
default circuit set — ring pod-boundary crossings both directions,
(2,3),(3,2),(6,0),(0,6) — is a valid crossbar (each node once as src, once
as dst).

## The three cells (30 iters each, 8 warmup discarded, rank-0 summaries)

Workload: compute 300±30 ms (shared-seed schedule), 64 MB all-reduce +
32 MB per-direction boundary P2P, 4:1 oversub where packet.

| cell | step p50 | step p99 | coll p50 | vs floor (p50) |
|---|---|---|---|---|
| **B: circuit + oracle** (the floor) | 908.1 ms | 931.3 ms | 598.8 ms | — |
| **B: circuit + corrupted σ=50 ms** | 920.9 ms | 975.0 ms | 600.8 ms | **+1.4%** (p99 +4.7%) |
| **A: packet 4:1** | 2700.5 ms | 2719.0 ms | 2389.4 ms | **+197%** |

## Both arms land on theory to ≤0.3%

Using achieved rates (94.9% of nominal → 1.898 Gbit port, 474.6 Mbit
spine), ring all-reduce moves 2(n−1)/n × 64 MB = 109.7 MB per link:

- **Arm B**: 109.7 MB / 1.898 Gbit + 32 MB / 1.898 Gbit = 462 + 135 =
  **597.3 ms predicted, 598.8 measured (+0.3%)**.
- **Arm A**: boundary hops are spine-limited: 109.7 MB / 474.6 Mbit + 32 MB
  / 474.6 Mbit = 1849 + 540 = **2389.0 ms predicted, 2389.4 measured
  (+0.02%)**.

This is the strongest fidelity evidence yet: the emulated fabric, NCCL's
ring over socket transport, and the analytic model agree almost exactly.

## What σ=50 ms already teaches

Injected error passed through undistorted (realized live-vs-start spread
−102…+94 ms). Early circuits cost ~nothing (idle pair); late circuits stall
the boundary hops at trickle for ≈ε. At σ/T_coll ≈ 0.08 the median penalty
is 1.4% against a 197% packet penalty — **the predictability requirement
looks lenient**: ε* is going to sit at seconds-scale error, i.e. multiples
of T_coll, for this duty cycle. If the full curve confirms it, the 2-pager
headline may be "the bar for prediction is surprisingly low" — with the
normalized σ/T_coll axis carrying that to 400G regimes.

## Workload/controller mechanics validated at scale (7 ranks, 871 events/run)

- GEMM-spin: 0.95 ms per 2048² fp16 matmul (~18 TFLOPS effective/T4);
  deadline overshoot p50 0.4–0.5 ms — the oracle's announced t_coll errs
  only that far, on the harmless early side.
- Controller with 7 ranks: circuits live at t̂ − 0.2 ms p50; event path
  p50 84 µs.
- Known metric artifact, fixed: ranks 1/4/5 skip the P2P phase and enter
  the next collective ~135 ms early, so first-arrival `coll_start` smeared
  `live_vs_coll_start` by a constant; the metric now tracks rank 0 (the
  schedule announcer) only.
- NCCL connection setup happens inside the first collective — over circuits
  if the oracle has them up (it does); warmup discard covers it either way.

## Next

- [ ] Sweep runner (`scripts/run_sweep.py`): one cell = build fabric +
      start controller (σ, dist, guard, δ_r) + run workload + collect
      rank logs; minimal 2-pager grid ≈ {packet, oracle, ~8 σ values ×
      2 dists, guard family} at one duty cycle. σ range must extend to
      *seconds* to find ε* (today's lesson).
- [ ] Analysis + the headline figure.
- [ ] Consider a second duty cycle (shorter compute) where the packet line
      is lower and ε* correspondingly tighter — likely the more
      interesting regime for the guard-band story.
- [ ] Box state: containers running, fabric cleared, GPUs idle.

Raw data: `var/runs/{armB-oracle,armA-packet-4to1,armB-sigma50}/rank*.jsonl`
on the box; controller logs in `var/controller_log.jsonl`.
