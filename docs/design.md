# Design: the prediction-error sensitivity experiment

**Question.** Circuit switching for ML training assumes the fabric knows
*when* traffic will arrive: a circuit must be established before the
collective starts. Clock synchronization (the "where is now" error) is
solved by commodity PTP at every tolerance a training fabric needs. The
open half of the timing budget is *workload prediction* (the "when will the
collective start" error, ε). This experiment measures step-time overhead as
a function of ε for a predictive circuit fabric vs a prediction-free packet
fabric, and reports the crossover ε\* — the predictability requirement for
circuit switching to pay at all.

Scope for the ISPCS'26 2-pager: the controlled-mode curve at one
oversubscription ratio (4:1) plus the guard-band family. Everything else
(organic-mode validation, secondary sweeps, ns-3 stochastic leg) is
follow-up.

## Testbed

7 containers (node0..6) on one host, one T4 each, NCCL forced onto socket
transport through host-side veths. HTB shaping on each veth's egress toward
its container = that node's ingress switch port. Port rate R = 2 Gbit (the
07-24-validated fidelity point). Two pods: {0,1,2} and {3,4,5,6}; inter-pod
traffic is the "crosses the spine" class.

Single-host property worth stating in the paper: all nodes share one kernel
clock, so clock-sync error is zero by construction; any measured
degradation is purely workload-timing prediction error.

## Arm A — packet fabric (prediction-free baseline)

Static HTB per destination veth: intra-pod sources get full-rate leaves
under the port class; inter-pod sources share a spine inner class at
R/oversub. It never consults a predictor, so on the headline figure it is a
flat line whose height is set by the oversubscription ratio.

**Spine semantics caveat (honest limitation).** The spine class lives per
destination veth, so it emulates a thin per-destination downlink:
contention among inter-pod flows *into the same node*. A single shared
spine trunk (all inter-pod flows contending regardless of destination)
would require redirecting inter-pod traffic through one IFB device with a
single HTB class. The workload's PP-style phase is designed so multiple
inter-pod flows do target the same destinations; the `contention`
calibration confirms the mechanism produces m_cong > 1. If reviewers or
results demand the shared trunk, the IFB upgrade is localized to
`fabric.build_packet`.

## Arm B — predictive circuit fabric

"Electrical leaf, optical spine": intra-pod pairs get the *same static
full-rate leaves as arm A* (pods are packet switches in both arms — a
fairness rule: the arms differ only in what the spine is), and each
inter-pod pair gets a circuit leaf on the destination veth. A circuit for
(s→d) = that leaf at full rate R; no circuit = trickle (50 Mbit — keeps
TCP/NCCL connections alive, the Etalon trick). The default circuit set —
the rank ring's pod-boundary crossings, both directions:
(2,3),(3,2),(6,0),(0,6) — is a valid crossbar (each node appears exactly
once as src and once as dst). The flip primitive is an
in-place HTB class change (`tc class change` semantics over rtnetlink) —
the mechanism validated on 2026-07-24. **No filters are touched at
runtime**; this was chosen over filter-rewiring designs because the
rate-flip is the only primitive with measured evidence on this box.

Reconfiguration cost δ_r (default 10 ms, swept 1–50 ms) is enforced by the
controller as a dark period at trickle rate. Crossbar constraint (one
circuit per source port, one per destination port) is validated in
`Fabric.set_circuits` — violations warn loudly.

The controller (`controller.py`, built and smoke-tested 2026-07-27:
circuits live at t̂ ± 0.3 ms std) pre-fires circuits at `t̂ − δ_r` where t̂
is the predicted collective start:

- **oracle**: t̂ = true start (reads the actual schedule) → the floor of
  the B family; its gap below the packet line is the emulated OCS win.
- **injected(b, σ_ε, dist)**: t̂ = t + error drawn from N(b, σ_ε)
  or heavy-tailed (lognormal/Pareto, straggler-shaped). Gives exact control
  of the x-axis → the controlled-mode curve. **This is the 2-pager.**
  (Spelled `corrupted` until 2026-08-12; renamed because it collided
  with this repo's data-integrity vocabulary — see gpuland/arms.py.
  Old manifests and the old `--mode`/cell spelling still read.)
- **organic predictors (E1, 2026-08-10)**: real predictors over the event
  history, told no truth at all (the `sched` datagram is dropped for them),
  so ε is *measured* against the observed collective start rather than
  chosen. Three, differing in what they anchor on and which side they err:
  - `ewma` — t̂ = iter_start + EWMA(compute duration). Anchored, so error
    never accumulates; sees only compute-phase unpredictability.
  - `quantile` — t̂ = iter_start + q-quantile of the last k durations. The
    "err late" rule as a predictor: buys the cheap side of the asymmetry
    at an adaptive 1:1 price instead of a fixed guard band.
  - `period` — t̂(n+1) = coll_start(n) + EWMA(period). Free-running,
    consumes no per-iteration event; error accumulates over the whole
    iteration. Prices how much telemetry an OCS control plane needs.

  What varies against them is the *structure* of the workload's jitter
  (`gpuland/jitter.py`, `--jitter-dist`), not its scale — every arm is
  matched on σ = jitter_ms/√3. Against iid noise no predictor can beat the
  mean, so an organic cell run against the as-built uniform jitter measures
  σ_ε ≡ σ_jitter by construction and answers nothing; `ar1` (drift) and
  `periodic` (checkpoint spike) are what make the arm informative. This is
  the honesty check that measured (σ, overhead) points land on the
  controlled curve — and the closing of the loop from *required* σ* to
  *achieved* σ_ε.

Error asymmetry is a result, not a bug: late prediction → ranks stall at
trickle for ≈ ε + δ_r on the critical path; early prediction → idle
circuits and torn-down predecessors.

**Sign convention, once, because everything downstream depends on it:**
`ε = t̂ − t_true`, so ε > 0 means the prediction (and therefore the whole
open-loop configuration schedule) lands *late* — priced 1.0×ε, benign —
and ε < 0 means it lands *early*, which tears a circuit down mid-transfer
and is priced ~188×|ε| (C1 gate). One prediction anchors every boundary in
the cycle, so an early setup cannot be bought without an early *teardown*:
that is why "err late" is the design rule, and why any predictor that
averages is dangerous at a step whose duration it has not yet seen.

### The contended crossbar (Option A, 2026-07-28)

The static circuit set above never contends: demand equals the crossbar,
so a misprediction makes circuits *late* but never *wrong*, and the
measured crossover sits at σ\* ≈ 9.2 s ≈ 15×T_coll — unreachable on the
planned axis. The fix (Option A plan in the companion repo,
2026-07-28-plan-option-a-multiplexed-crossbar.md) makes demand exceed the
crossbar 4:1: the inter-pod phase becomes an **all-to-all decomposed into
four bipartite round-robin matchings** — round k pairs small[i] with
big[(i+k) mod 4], both directions, so 6 circuits serve all 24 inter-pod
directed pairs, each exactly once. Each round is a legal crossbar
(asserted at startup on both sides; tests T8–T10).

The controller holds the same four configurations in order and walks them
**open-loop from one prediction**: config k's circuits are live at
t̂ − g + k·A with per-round allotment **A = T_sub + δ_r + s**, reconf
(full dark, crossbar in motion) δ_r earlier. T_sub = payload/rate is pure
transmission time; the slack s (default ≈ apply p99) gives each boundary
early-error absorption room — without it the schedule cuts a δ_r tail off
every round and even the oracle pays the ~R/r ≈ 40× trickle drain on the
residual. s and g are different knobs: s is per-boundary (the TDM
slot-guard analogue), g shifts the whole schedule and may be *negative*
(the §11 serialization analysis predicts fire-late is optimal, since late
errors self-heal at ~1× while early errors compound at ~40×/boundary).

The workload (`--subphases 4 --subphase-mb 32 --coll-mb 0`) runs each
round as `batch_isend_irecv` + synchronize, no barrier between rounds —
rounds *stretch* (round k starts when k−1 finishes), which is what makes
the early/late asymmetry physical. A `dist.barrier()` at iteration start
replaces the removed all-reduce as the per-step rank re-sync (without it,
per-rank t0 drifted 2.7 s in 12 iterations on the box and every schedule
missed). `--subphases 1` on both sides reproduces the pre-Option-A static
design exactly; the old σ=50/oracle/packet cells remain valid as the S=1
degenerate point.

Measured on-box (2026-07-28 smoke): the controller walks the four
boundaries with sub-µs wake error and ~10 ms 6-pair applies. Since a 6-pair
apply ≈ δ_r = 10 ms (C2), sweeps run with **δ_r = 25 ms** — still
MEMS-faithful — giving an oracle floor ≈ 4·(T_sub + δ_r + s) ≈ 680 ms at
32 MB.

## The headline figure

- x: σ_ε, log scale ~0.5–200 ms; secondary axis σ_ε / T_coll (transfers to
  400G regimes, where both shrink together).
- y: step-time overhead % above the shared floor (compute + collective at
  full R, no contention, no reconfig); companion p99.
- curves: packet flat line (per oversub ratio) · circuit-oracle floor ·
  circuit with injected-error arm (rising; crossover ε\* = headline) ·
  guard-band family (fire g early on purpose; envelope = guard-band sizing
  result — prediction-error guard bands as the ms-scale sibling of ISPCS's
  ns-scale TDM slot guards).

**Normalisation, as of the Option A grid (2026-07-28).** Two rules that the
first dry run of the analysis showed are not optional:

- **The floor is per payload.** `excess` is measured against a floor cell at
  the *same* `subphase_mb`. The T_sub family sweeps payload, and an 8 MB
  cell's whole collective (135 ms) is shorter than the 32 MB floor (540 ms),
  so a single global floor makes its excess negative. `analyze_cells.py`
  keys floors on `subphase_mb`; `run_cells.grid_full` emits a floor *and* a
  packet cell per family payload.
- **The family axis is swept in units of T_sub**, σ = ratio · T_sub for
  ratio ∈ {0.25, 0.5, 1, 2, 4}, because ε\* is predicted to scale with
  T_sub: a fixed ms grid starts a factor ~3 above the crossover at 8 MB and
  never brackets it. The paper figure then plots σ/T_sub against
  excess/packet-arm-excess, so "beats packet switching" is exactly y < 1 for
  every payload and the ε\* ≈ T_sub law is the claim that all curves cross
  y = 1 at the same x.

## Workload (phase 1)

`loop { GEMM-spin(D_i); ring all-reduce(64 MB) + inter-pod P2P phase }` —
real GEMM (occupies SMs, so clock-throttle noise acts on it), per-iteration
perturbation on D_i, duty cycle swept. Every rank emits UDP events
(`iter_start`, `compute_end`, `coll_start`, `coll_end`) to the controller;
one kernel clock makes them directly comparable.

## Calibration gates (scripts/calibrate_fabric.py — run before anything)

1. **flip**: command→data-path-effective latency distribution. GO if p99 in
   single-digit ms (ε sweep floor is ~0.5–1 ms). NO-GO → escalate to
   eBPF-EDT. **Measured 2026-07-27: p50 0.78 ms, p99 1.40 ms, max 1.57 ms
   (kernel byte-counter method, 30 trials) — GO.** Caveat: measure kernel
   state from the kernel; the in-container UDP probe variant (`flip-e2e`)
   shows 22–42 ms outliers that are Python probe scheduling stalls, not
   data-path latency.
2. **rates**: achieved vs nominal for intra / spine / circuit / trickle
   paths. **Measured 2026-07-27: uniformly 94.9% of nominal on all four
   paths** (1898/2000, 474.6/500, 47.5/50, 1897.6/2000 Mbit) — use achieved
   rates as effective R in analysis.
3. **contention**: two inter-pod flows into one node share ~R_spine/2 each.
   **Measured 2026-07-27: 237.4 + 237.2 Mbit — exact split.** Note the
   correct fairness expectation for mixed traffic: a concurrent intra-pod
   flow is bounded by remaining destination-port capacity (port
   saturation, as on a real switch), not full rate.

4. **controller timing** (`controller.py timer-cal` + smoke): scheduler
   wake precision, UDP event-path latency, circuit-live-vs-target error.
   **Measured 2026-07-27: wakes p99 1.3 µs; event path p50 179 µs / p99
   1.4 ms (≪ ε ✓); oracle places circuits live at t̂ with 0.06 ms mean /
   0.31 ms std / 0.64 ms max steady-state — discard ~6 warmup iters.**
   Controller runs pinned (`--cpu 32,33`); flips never run on the
   listener thread; a warm-up action 25 ms ahead makes apply cost uniform.

Remaining pre-sweep item: full CPU pinning map (7 NCCL socket threads /
controller / antagonists on disjoint EPYC cores).

## Sweep budget

~1 s/iter × 100 iters × ~200 cells × 3 seeds ≈ 17 h — one overnight run per
full grid; shrink message size to 16–32 MB if needed. For the 2-pager, a
minimal grid (one oversub, one δ_r, ~8 σ values, guard-band family) is a
fraction of that.

## Fairness rules (mirrors the companion paper's methodology)

Same workload and traces in both arms; same port rate and floor; packet arm
gets its buffering, circuit arm gets its full-rate bypass; report overhead
% above the shared floor, never absolute Gbit/s; trickle leakage measured
and reported (~2.5% of R).
