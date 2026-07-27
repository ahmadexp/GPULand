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
- **corrupted-oracle(b, σ_ε, dist)**: t̂ = t + error drawn from N(b, σ_ε)
  or heavy-tailed (lognormal/Pareto, straggler-shaped). Gives exact control
  of the x-axis → the controlled-mode curve. **This is the 2-pager.**
- **EWMA**: real predictor over the event history, used with physical noise
  injection (organic mode) — the later honesty check that measured
  (σ, overhead) points land on the controlled curve.

Error asymmetry is a result, not a bug: late prediction → ranks stall at
trickle for ≈ ε + δ_r on the critical path; early prediction → idle
circuits and torn-down predecessors.

## The headline figure

- x: σ_ε, log scale ~0.5–200 ms; secondary axis σ_ε / T_coll (transfers to
  400G regimes, where both shrink together).
- y: step-time overhead % above the shared floor (compute + collective at
  full R, no contention, no reconfig); companion p99.
- curves: packet flat line (per oversub ratio) · circuit-oracle floor ·
  circuit with corrupted oracle (rising; crossover ε\* = headline) ·
  guard-band family (fire g early on purpose; envelope = guard-band sizing
  result — prediction-error guard bands as the ms-scale sibling of ISPCS's
  ns-scale TDM slot guards).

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
