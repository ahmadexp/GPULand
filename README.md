# GPUland — emulated packet-vs-circuit fabric testbed for ML training

A single multi-GPU host emulates a 7-node training cluster and its network:
one container per GPU, NCCL over veths, and Linux `tc`/HTB shaping playing
the roles of switch ports, an oversubscribed spine, and optical circuits.
The testbed measures the **performance-vs-prediction-error curve**: how
accurately must a circuit controller predict collective start times before
a predictive circuit fabric loses to a plain packet fabric that never
predicts anything?

Companion analysis (traffic classes, exposed communication, precision-time
tolerances): [ocs-experiments](https://github.com/sahasam/ocs-experiments).
Target venue: ISPCS'26. This repository is intended for publication under
the OCP Time Appliances Project.

**Headline result.** At the as-built per-boundary slack s = 10 ms the
predictive fabric beats packet only while prediction error σ ≲ 8–11 ms.
Sizing the slack to the error (s ≈ 3σ) stretches the win region to
σ*_opt ≈ 253 ms: at σ = 60 ms the same fabric flips from losing 3× to
winning 2×, bought with ~0.5 s of idle margin per step
([lab note](lab-notes/2026-07-30-slack-3sigma-ucurve.md)).

## Why one host can emulate this honestly

- All 7 "nodes" share one kernel clock, so **clock-synchronization error is
  zero by construction** — measured degradation is attributable purely to
  workload-timing prediction error, cleanly separating the two halves of
  the timing budget (sync, which commodity PTP solves, vs prediction,
  which nothing solves yet).
- At the validated 2 Gbit operating point, collectives take hundreds of ms,
  so millisecond-resolution control is *fine-grained* relative to phase
  durations; results transfer via the normalized axis ε/T_collective.
- HTB fidelity at this operating point was validated 2026-07-24
  (achieved 1.88 Gbit at a 2 Gbit clamp, 64 MB ring all-reduce).

## The two arms

| | Arm A: packet | Arm B: predictive circuit |
|---|---|---|
| mechanism | static HTB: full-rate intra-pod, shared oversubscribed spine class for inter-pod flows | per-pair HTB leaves rate-flipped between trickle (50 Mbit) and full rate (a "circuit") |
| runtime control | none (prediction-free baseline) | controller walks a per-iteration schedule of crossbar configurations, each pre-fired at its predicted boundary − reconfiguration time |
| what it shows | congestion floor: a flat line vs prediction error | overhead rising with prediction error σ_ε; the crossover ε* is the headline number |

**The contended crossbar (Option A, 2026-07-28).** The workload's inter-pod
phase is an all-to-all decomposed into four bipartite round-robin matchings:
a 6-circuit crossbar serves all 24 inter-pod directed pairs at **4:1
multiplexing**, which is the actual scheduling problem a real OCS has. The
controller steps through the four configurations open-loop from a single
prediction (boundaries at t̂ − g + k·(T_sub + δ_r + s)), so one error shifts
every sub-phase: misprediction can now make circuits *wrong*, not merely
late, and the predicted crossover moves from ~9 s to sub-second.
`--subphases 1` on both sides reproduces the old static design exactly.

## Layout

```
gpuland/            python package
  fabric.py         data plane: build arms A/B, flip circuits (THE core primitive)
  controller.py     arm-B daemon: predictors (oracle/injected/EWMA), timed
                    flips with the δ_r dark period, UDP event listener
  train_loop.py     per-rank workload: GEMM-spin to a programmed deadline,
                    ring all-reduce + inter-pod P2P (NCCL), emits events
  probes/           stdlib-only UDP sender/receiver, run inside containers
configs/            fabric topology + rates (YAML)
scripts/
  launch_nodes.sh   start the 7 containers
  provision_containers.sh  one-time: iperf3 into containers
  calibrate_fabric.py      go/no-go gate: rates, flip latency, contention
  smoke_controller.py      synthetic workload driver for controller timing tests
  run_workload.sh          launch train_loop on all 7 nodes, collect logs
  hostrun.sh               fabric/controller as root-equivalent via the
                           docker group (host netns + NET_ADMIN container)
  run_cells.py             sweep runner: c1 gate / pilot / full §7 grid,
                           per-cell controller logs + reproducibility manifests,
                           thermal/power gates, --resume, --power-budget-w
  powerwatch.py            black-box recorder: fsynced power/thermal telemetry,
                           crash post-mortem, survivable-envelope report
  setup_power.sh           per-boot power mitigations (caps, boost off, RAPL)
  analyze_cells.py         cells -> results/cells.csv (mean, realised σ,
                           excess vs measured floor)
  perstep_penalty.py       per-step join: predict-record ε vs realised step
                           cost, collapse/cascade flags -> results/*_perstep.csv
  plot_cells.py            fig-curve / fig-family / fig-guard
  ucurve.sh                U-curve driver: E[cost] vs slack s at fixed σ
tests/              off-box unit suite (controller schedule walk, reconcile,
                    clock offset, power gates — no GPUs or root needed)
docs/design.md      experiment design + data-plane rationale
lab-notes/          dated notes: every session with results or decisions
var/                runtime state and calibration output (gitignored)
```

## Quickstart (on the GPUland host; root optional)

Fabric and controller need root **or** the docker group: every command
below also works as `bash scripts/hostrun.sh <command>`, which runs it in
a host-netns container with `CAP_NET_ADMIN` (build the `gpuland-host`
image per the header of `scripts/hostrun.sh`).

```bash
pip install pyyaml pyroute2                  # host-side only (not needed via hostrun)
bash scripts/launch_nodes.sh                 # 7 containers + veth map cache
bash scripts/provision_containers.sh         # iperf3 (first time only)
python3 scripts/calibrate_fabric.py all      # rates / flip latency / contention
python3 -m gpuland.fabric build-packet --oversub 4   # arm A
python3 -m gpuland.fabric build-circuit              # arm B
python3 -m gpuland.fabric pin-inter                  # floor: all 24 pairs full rate
python3 -m gpuland.fabric status

# arm-B controller (after build-circuit); smoke-test it without GPUs:
python3 -m gpuland.controller run --mode injected --sigma-ms 10 --cpu 32,33 &
python3 scripts/smoke_controller.py --iters 40 --subphases 4  # with --ranks 1 above
python3 -m gpuland.controller timer-cal              # scheduler wake precision

# the sweep (as user; wraps fabric/controller in hostrun automatically):
sudo bash scripts/setup_power.sh     # power caps, boost off — see below
python3 scripts/run_cells.py c1      # §5 knee-check gate — run this FIRST
python3 scripts/run_cells.py full --resume   # the §7 grid (129 cells)
python3 scripts/analyze_cells.py && python3 scripts/plot_cells.py

# E1 — measure a real predictor's own error instead of injecting one:
bash scripts/predictor.sh pass1              # 5 jitter conditions × 5 cells
python3 scripts/predictor_report.py --prefix p1   # sigma_hat -> required slack
export S_UNIF=... S_AR1=... S_PER=...        # the numbers it prints
bash scripts/predictor.sh pass2              # re-run at the sized slack
```

**Power.** The box hard-power-cut six times on 2026-07-28 (AC-side; PSU swap
pending — [lab note](lab-notes/2026-07-28-power-instrumentation.md)). Every
cell records fsynced telemetry to `var/power/<cell>.jsonl`, so after any cut:

```bash
python3 scripts/powerwatch.py postmortem   # what the box looked like going down
python3 scripts/powerwatch.py envelope     # what has actually survived -> a budget
python3 scripts/run_cells.py full --resume --power-budget-w 700
```

`--power-budget-w` picks the GPU cap and `--gemm-duty` that fit the budget and
aborts a cell that sits over it; `--resume` skips completed cells, so a cut
costs one cell rather than the sweep.

**Do not run experiments before `calibrate_fabric.py flip` reports p99
effective flip latency in single-digit ms** — the entire ε sweep rests on
that number.

## Status

- [x] Repo scaffold, fabric data plane (`fabric.py`), calibration suite
- [x] Calibration on GPUland: **GO** — flip p50 0.78 ms / p99 1.40 ms
      (kernel counters, 30 trials), all rates 94.9% of nominal, spine
      contention exact ([lab note](lab-notes/2026-07-27-fabric-calibration-results.md))
- [x] Circuit controller daemon (oracle / injected-error / EWMA): smoke-
      tested on the box — circuits live at t̂ with **0.3 ms std** actuation
      noise, timer wakes at µs precision, UDP event path p99 1.4 ms
      ([lab note](lab-notes/2026-07-27-controller-build-and-timing.md))
- [x] Workload harness (`train_loop.py`): first full-size A/B cells on all
      7 T4s — packet 4:1 costs **+197%** step time vs the circuit-oracle
      floor; injected-error oracle at σ=50 ms costs **+1.4%**; both arms match
      analytic predictions to ≤0.3%
      ([lab note](lab-notes/2026-07-27-train-loop-first-ab-points.md))
- [x] **Option A — contended crossbar** (2026-07-28): all-to-all as four
      matchings, controller walks the configuration schedule with per-round
      allotment T_sub + δ_r + s. Tests T8–T10 cover schedule legality, the
      realised config walk, and the 4-flip stale-action race. First on-box
      smoke: controller boundaries land at µs wake error; found and fixed
      rank-desync (barrier), measured 6-pair apply ≈ 10 ms → δ_r raised
      to 25 ms for sweeps (C2)
- [x] **Power instrumentation** (2026-07-28): `powerwatch.py` fsyncs
      per-sample GPU/CPU/thermal telemetry so a hard cut leaves evidence,
      classifies the cut afterwards (AC-side vs thermal), and reports the
      envelope that has actually survived; `run_cells.py --power-budget-w`
      turns that number into GPU caps + duty cycle and aborts a cell rather
      than letting the box latch off; `--resume` makes a cut cost one cell
      ([lab note](lab-notes/2026-07-28-power-instrumentation.md))
- [x] **C1 knee-check gate** (2026-07-28): §11 wins — late error costs
      1.0×ε (benign, both points), early error collapses the collective
      (~188×|ε| at −T_sub/2, saturating at −2·T_sub). §2's symmetric
      model refuted ([lab note](lab-notes/2026-07-28-c1-gate-results.md))
- [x] **Full §7 grid** (2026-07-28→29): 129 cells, 0 aborts, 0 power cuts
      over ~10.5 h under the powerwatch budget. Crossover at the as-built
      s = 10 ms: **σ* ≈ 8–11 ms**. The early cliff is an absolute constant,
      −12 ± 3 ms across an 8× range of T_sub — tolerance is the engineered
      slack, not a fraction of the slice
      ([lab note](lab-notes/2026-07-28-post-sweep-analysis-and-roadmap.md))
- [x] **Wedge diagnosed + instrumented** (2026-07-28): 3.2% of sweep steps
      collapsed at benign ε. The reconcile instrument (kernel readback +
      `Fabric.reconcile()` at step boundaries, off the flip hot path)
      proved the tc mirror never desyncs — the wedge is a **truncation
      cascade**: a round overruns its circuit window, the open-loop
      schedule reconfigures anyway, and the remainder drains at trickle.
      90% of collapsed sweep steps carry its signature
      ([lab note](lab-notes/2026-07-28-wedge-fix.md))
- [x] **Slack sweep** s ∈ {0, 10, 25, 50} (2026-07-29): the collapse cliff
      tracks s 1:1, spontaneous cascade rate in oracle cells falls with s
      exactly as the slack hypothesis predicts (no injected error needed),
      and sl50-n30 (s/σ = 1.67) is the first measured win under noise
      ([proposal + update](lab-notes/2026-07-28-slack-sweep-proposal.md))
- [x] **Clock-offset injection, Arm U** (2026-07-30): `--clock-offset-ms`
      (renamed 2026-08-12 from `--clock-skew-ms`, which still parses)
      offsets actuation deadlines only, separating clock-sync error ξ from
      prediction error ε on the same axis; 10 cells, 0 aborts, 0 wedge
      events ([lab note](lab-notes/2026-07-30-clock-skew-results.md))
- [x] **The 3σ U-curve** (2026-07-30): E[cost] vs s measured over a 72×
      range of s — slack tax **T_step = 619 + 2.97·s ms** (the allotment
      model's N−1 tax), win-region ridge s*/σ ∈ [1.7, 3.2], σ*_opt ≈
      253 ms, tax-alone kill at s ≈ 587 ms
      ([lab note](lab-notes/2026-07-30-slack-3sigma-ucurve.md))
- [x] **E1 harness — predictor in the loop** (2026-08-10): three *organic*
      predictors (`ewma` anchored, `quantile` = the "err late" rule as a
      predictor, `period` free-running) that are told no truth, so their ε
      is measured (`resid` records) instead of injected; four jitter
      structures matched on σ (`gpuland/jitter.py`: iid / AR(1) drift /
      checkpoint spike / none). Off-box smoke already shows the mechanism:
      against a periodic spike EWMA lands **−195 ms early on the spike
      step** (the collapsing side) while a q=1.0 window predictor removes
      those events entirely (early-tail mass 0.20 → 0.00) for a chronic
      +200 ms of benign lateness
      ([proposal](lab-notes/2026-08-10-predictor-in-the-loop-proposal.md))
- [ ] **E1 run** — `bash scripts/predictor.sh pass1`, then
      `scripts/predictor_report.py` for σ̂_ε per arm, then `pass2` at the
      slack that σ̂ implies. Closes the loop from "σ* ≈ 11 ms is required"
      to "σ_ε = X ms is achieved". ~20 cells/pass, ~20 min each
- [ ] **PSU swap** — spare RM850x on hand; every sweep since 2026-07-28
      ran capped under the demonstrated-survivable power envelope on the
      suspect unit

## License

MIT. (License may be aligned with OCP contribution requirements on
upstreaming to the Time Appliances Project.)
