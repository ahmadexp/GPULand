# Option A build: B1–B4 landed, first smoke, and what it measured

**Date:** 2026-07-28
**Executes:** the Option A plan (companion repo,
`lab-notes/2026-07-28-plan-option-a-multiplexed-crossbar.md`), §4 B1–B4 +
the C2 measurement. Status at end of session: code complete and committed,
C1 gate **not yet run** — the box dropped off the network mid-session (see
end).

## What landed

- **B1** `train_loop.py`: all-to-all as four bipartite round-robin
  matchings (`matchings()`, asserted legal + exact 24-pair cover at
  startup). `--subphases 4 --subphase-mb 32`; `--subphases 1` reproduces
  the old static design. `sched` announces the whole schedule
  (`t_coll_ns`, `subphases`, `t_sub_ns` with `--rate-mbps` default 237.2).
  Per-round `subphase_start/subphase_end` events and `sub_ms` in the rank
  jsonl.
- **B2** `controller.py`: ordered configuration list; boundaries at
  t̂ − g + k·(T_sub + δ_r + s), reconf δ_r earlier, per-config `up` pre-fired
  by the learned apply compensation (clamped at the reconf fire time, with
  an error log when compensation ≥ δ_r). Negative guard supported. New
  staleness guards: a reconf that pops off the timer heap after its
  iteration completed abandons its `up`; `up` re-checks liveness before
  applying. Without these, the 4× boundary count would have widened the
  teardown race the first review found.
- **B3** tests: T8 (matchings legality, exact cover, controller ==
  workload copy, consecutive-round disjointness), T9 (realised config
  sequence under the oracle: 4 ups in order, each within 8 ms of target),
  T10 (T4's stale-action scenario at 4 flips/iteration). Also fixed
  test_review.py's sys.path and config-path bugs (T5 could never have
  loaded the config from `gpuland/gpuland/configs/`). All 10 groups pass
  locally and on the box.
- **B4** `run_cells.py` rewritten (c1 / pilot / full grids, per-cell
  controller logs, §6 manifests), `analyze_cells.py` (mean not p50,
  realised σ, excess vs measured floor), `plot_cells.py` (curve / family /
  guard figures), `fabric.py pin-inter` (the floor cell).
- **Root path closed without sudoers** (§10): `scripts/hostrun.sh` runs
  fabric/controller in a host-netns container with CAP_NET_ADMIN via the
  docker group (`gpuland-host` image: ubuntu + iproute2 + pyroute2 +
  pyyaml). Verified: tc/netlink on host veths works; controller in the
  container receives the workload's UDP events (host net = host port
  space) and primes in 5.3 ms.

## First smoke (oracle, 12 iters, 32 MB × 4 rounds, δ_r=10, s=10) — two findings

**1. The controller side works.** Predict lines show allot = 154.9 ms;
the four reconf/up pairs land at their boundaries with **sub-µs to ~1 µs
wake error**; `down-skipped` fires for superseded iterations as designed.

**2. The workload side desynced catastrophically — root-caused and fixed.**
Steps took 16.3 s (vs ~620 ms expected), alternating between two stable
desync patterns, e.g. rank-0 `sub_ms` [130, 167, 14672, 1051] vs
[6304, 5318, 4565, 113]. Cause: with `--coll-mb 0` nothing re-syncs ranks
at iteration start (the docstring's own warning — "the all-reduce re-syncs
them each step"); per-rank t0 drifted **2.7 s apart within 12 iterations**,
so rank-0's announced schedule matched nobody and rounds ran at trickle
(32 MB / 5.9 MB/s ≈ 5.4 s each). Fix: `dist.barrier()` at iteration start
when the all-reduce is absent — bytes over trickle, ~ms cost. The rounds
themselves must stay barrier-free (stretching is the §11 physics).

**C2 answered en passant:** a 6-pair apply from inside the daemon costs
**~10 ms** (prime: 5.3 ms cold from a quiet process; in-daemon applies
9.9–10.5 ms across warm/reconf/up — GIL interleaving with the listener,
~1.7 ms/pair). The seeded compensation (14.4 ms) exceeded δ_r=10 and the
new clamp+error fired, as designed. Consequence, per the plan's fallback:
**sweeps run with δ_r = 25 ms** (`DELTA_R_MS` in run_cells.py), still
MEMS-faithful. Expected oracle floor becomes ≈ 4·(135+25+10) ≈ 680 ms at
32 MB. Netlink batching stays the escalation if 25 ms proves too coarse.

## Box failure investigation (2026-07-28, six hard power losses) — PSU

The box lost power six times during the day, always minutes into the
7-rank workload. The diagnostic chain, including one wrong turn, for the
record:

1. **First theory: load spike.** Mitigations: T4 power caps 60 W +
   persistence, rank-staggered spin-up (`--stagger-s`). Died anyway at
   the same ~4–5 min mark → not inrush.
2. **Second theory: CPU thermal trip.** The BMC SEL (IPMI cabled
   mid-investigation, creds in companion-repo memory) shows six
   "Processor Thermal Trip" events, board critical threshold 94 C, and
   the box has only 3 fans for a 225 W EPYC + 7 passive T4s. Mitigations:
   GEMM duty cycle 0.5 (`--gemm-duty`), CPU clamped to base clock, room
   fan on the heatsink, and a thermal gate in run_cells.py (cool-to 55 C
   between cells, abort at 85 C, peak temp in the manifest). **Falsified
   by the sixth crash: CPU was at 52 C, fan running, when power cut.**
   The SEL trip events have dead-clock timestamps spanning weeks — they
   are from the board's earlier life, not from today.
3. **Actual diagnosis: failing PSU.** Decisive evidence: (a) the BMC
   loses power in every crash (its clock resets) — a THERMTRIP# cut
   kills only the host and leaves standby alive, so the cut is AC/PSU-
   side; (b) today's crashes wrote no SEL entries at all; (c) the trip
   threshold is degrading — this box previously ran 700 W+ for hours,
   now latches off after minutes at ~300 W with cool CPU and capped
   GPUs; (d) the PSU fan was once observed not spinning. Chassis exposes
   PSU1/PSU2 temp sensors → possibly a redundant pair with one bad unit.

**Blocked on a PSU swap.** Keep the thermal gate regardless — it is a
correct guardrail for a 3-fan box — and keep `--stagger-s`/`--gemm-duty`
as defaults; they cost nothing. Everything is one command from the gate
when power holds: `python3 scripts/run_cells.py c1`, then `full`.

Validated before the hardware gave out: the staggered oracle smoke
completed — **coll p50 649 ms / p99 653 ms vs the ≈680 ms predicted
floor**, per-round `sub_ms` [134, 171, 163, 180] (round 0 at pure T_sub,
later rounds stretched to the allotment, each paying the δ_r+s head) —
the contended-crossbar mechanism works end-to-end under the oracle.

## Still open before the grid

- **C1** knee check, both signs (±T_sub/2 = ±67 ms, ±2·T_sub = ±270 ms,
  σ=0) — decides §2 vs §11 penalty model and where the σ range centers.
- **C3** warmup: run_cells defaults to `--warmup 12`; confirm sub-phase
  durations plateau from the rank logs on the first pilot.
- **C4** CPU pinning map: controller on 32,33 as before; NCCL
  socket-thread pinning for the 7 containers still unmapped (needs the
  box's core inventory).
