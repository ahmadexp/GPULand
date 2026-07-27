# Controller built: oracle hits t̂ within ±0.3 ms steady-state

**Date:** 2026-07-27
**What:** built and smoke-tested `gpuland/controller.py` — the arm-B daemon
(UDP event listener, absolute-deadline timer, δ_r dark-period sequencing,
oracle / corrupted-oracle / EWMA predictors) — against the real fabric on
GPUland, driven by a synthetic workload (`scripts/smoke_controller.py`,
oracle-visible schedule, 300±30 ms compute / 200 ms collective, rank 0
only). No GPUs or traffic involved; this validates *timing*, not
throughput.

## Verdict

The controller places circuits live at its predicted time with
**~0.3 ms std actuation noise** — below the ε sweep's 0.5 ms floor — and
the three predictor modes behave as designed. The workload harness
(`train_loop.py`) is unblocked.

## Measured numbers

| Quantity | Value | Notes |
|---|---|---|
| Timer wake precision (Linux) | p50 1.16 µs · p99 1.30 µs · max 2.16 µs | 200 wakeups @ 20 ms; `timer-cal` |
| Timer wake precision (macOS, FYI) | ~2 ms | timer coalescing; dev box only, irrelevant |
| UDP event-path latency | p50 179 µs · p99 1.37 ms | host→host loopback; ≪ ε ✓ (design-doc gate) |
| Circuit-set apply, in-daemon | ~9.4 ms for 4 pairs (~2.4 ms/flip) | see anomaly below |
| Circuit live vs t̂ (oracle, steady) | **mean 0.06 ms · std 0.31 ms · max 0.64 ms** | 34 iters, warm-action run |
| Circuit live vs observed coll_start | p50 −0.05 … −0.27 ms | slightly early = benign |
| Warmup transient | iter 0 fires ~5 ms *early*, ±0.3 ms by iter ~6 | early-side by design (pessimistic seed) |
| Corrupted mode (σ = 20 ms, seed 7) | live vs t̂ p50 0.12 ms; live vs true start ±35 ms | injected error passes through undistorted |
| EWMA mode (±10 ms compute jitter) | reactive iter 0, then predicts; spread ≈ ±9 ms | jitter is irreducible for EWMA — as expected |

The key separation the experiment needs is confirmed: **actuation error
(~0.3 ms) is two orders below the injected prediction error**, so the
corrupted-oracle x-axis measures prediction, not the emulator.

## Design points that came from measurement (not the whiteboard)

1. **Flips must never run on the listener thread.** The first smoke showed
   rx-latency outliers of 13.6 ms: teardown ran inline in the UDP handler,
   so datagrams sent right after `coll_end` queued behind ~10 ms of netlink
   calls. Teardown now dispatches to the timer thread; rx p99 fell to
   1.4 ms.
2. **Pin to two cores, not one.** With `--cpu 32` alone, the timer's spin
   and the listener serialized on one core (wake p99 590 µs, rx outliers
   4.4 ms). `--cpu 32,33` restores µs-level wakes.
3. **A warm-up action kills cold-apply excursions.** Cold netlink applies
   cost ~2.4 ms/flip vs ~1 ms warm (idle-state/frequency effects), and
   ~every 10th apply blew out to +3 ms, which would have set a ~1 ms-std
   actuation floor. Re-asserting the (unchanged) dark state 25 ms before
   the reconfiguration sequence made apply cost *uniform*; excursions
   vanished (0/34 steady-state iters).
4. **Seed the apply compensation pessimistically.** The controller
   pre-fires `up` by a learned estimate of apply duration so circuits are
   live — not merely requested — at t̂ − g. In-daemon applies are slower
   than anything measurable at prime time (GIL interleaving with the
   listener), so an optimistic seed converges from the *late* side: several
   iterations of 2–6 ms stalls. Seeding at 2.4 ms/pair flips the transient
   to the early side (iter 0 ~5 ms early — an idle circuit, harmless).
5. **Wake-error p99 in `run` summaries conflates two things**: real timer
   error (µs, per `timer-cal`) and "action scheduled in the past" lateness
   (when apply compensation ≈ δ_r pushes t_up to ~now). Read `timer-cal`
   for precision claims.

## Anomaly, documented but not blocking

In-daemon applies cost ~2.4 ms/flip; a tight loop at prime time costs
~1.0–1.4 ms/flip, and a cold re-measure after 300 ms idle at prime time
measured 3.75 ms for all 4 — none reproduce the steady 9.4 ms in-daemon
number exactly. Suspected GIL interleaving with the listener thread (event
bursts coincide with flips in the smoke's phase structure). Not chased
further because the compensation EWMA absorbs any *consistent* cost, and
consistency is what the warm-up action bought: live-vs-target std is
0.31 ms regardless.

## What this unblocks / next

- [ ] `train_loop.py`: GEMM-spin + 64 MB ring all-reduce + inter-pod P2P,
      emitting the event protocol (`iter_start` / `compute_end` /
      `coll_start` / `coll_end` + `sched` for the oracle). Discard ≥6
      warmup iterations per run (controller transient + NCCL warmup).
- [ ] Sweep runner: controller `--mode corrupted --sigma-ms σ` per cell;
      pin controller `--cpu 32,33`, keep NCCL/socket threads elsewhere.
- [ ] Box state: containers running, fabric cleared, controller stopped.

Raw data: `var/controller_log.jsonl`, `var/calibration/timer.json`,
`var/fabric_events.jsonl` on the box.
