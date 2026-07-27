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
Target venue: ISPCS'26 (2-page draft). This repository is intended for
publication under the OCP Time Appliances Project.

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
| runtime control | none (prediction-free baseline) | controller pre-fires circuits at predicted collective start − reconfiguration time |
| what it shows | congestion floor: a flat line vs prediction error | overhead rising with prediction error σ_ε; the crossover ε* is the headline number |

## Layout

```
gpuland/            python package
  fabric.py         data plane: build arms A/B, flip circuits (THE core primitive)
  controller.py     arm-B daemon: predictors (oracle/corrupted/EWMA), timed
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
docs/design.md      experiment design + data-plane rationale
lab-notes/          dated notes: every session with results or decisions
var/                runtime state and calibration output (gitignored)
```

## Quickstart (on the GPUland host, as root)

```bash
pip install pyyaml pyroute2                  # host-side only
bash scripts/launch_nodes.sh                 # 7 containers + veth map cache
bash scripts/provision_containers.sh         # iperf3 (first time only)
python3 scripts/calibrate_fabric.py all      # rates / flip latency / contention
python3 -m gpuland.fabric build-packet --oversub 4   # arm A
python3 -m gpuland.fabric build-circuit              # arm B
python3 -m gpuland.fabric circuit-up 0 3             # manual circuit flip
python3 -m gpuland.fabric status

# arm-B controller (after build-circuit); smoke-test it without GPUs:
python3 -m gpuland.controller run --mode corrupted --sigma-ms 10 --cpu 32,33 &
python3 scripts/smoke_controller.py --iters 40       # with --ranks 1 above
python3 -m gpuland.controller timer-cal              # scheduler wake precision
```

**Do not run experiments before `calibrate_fabric.py flip` reports p99
effective flip latency in single-digit ms** — the entire ε sweep rests on
that number.

## Status

- [x] Repo scaffold, fabric data plane (`fabric.py`), calibration suite
- [x] Calibration on GPUland: **GO** — flip p50 0.78 ms / p99 1.40 ms
      (kernel counters, 30 trials), all rates 94.9% of nominal, spine
      contention exact ([lab note](lab-notes/2026-07-27-fabric-calibration-results.md))
- [x] Circuit controller daemon (oracle / corrupted-oracle / EWMA): smoke-
      tested on the box — circuits live at t̂ with **0.3 ms std** actuation
      noise, timer wakes at µs precision, UDP event path p99 1.4 ms
      ([lab note](lab-notes/2026-07-27-controller-build-and-timing.md))
- [x] Workload harness (`train_loop.py`): first full-size A/B cells on all
      7 T4s — packet 4:1 costs **+197%** step time vs the circuit-oracle
      floor; corrupted oracle at σ=50 ms costs **+1.4%**; both arms match
      analytic predictions to ≤0.3%
      ([lab note](lab-notes/2026-07-27-train-loop-first-ab-points.md))
- [ ] Sweep runner + the curve

## License

MIT. (License may be aligned with OCP contribution requirements on
upstreaming to the Time Appliances Project.)
