# Repo scaffold + fabric.py design decisions

**Date:** 2026-07-26
**Context:** first build session. Repo scaffolded for eventual OCP TAP
publication; target paper is a 2-page ISPCS'26 draft (performance vs
prediction-error curve). Full design: [docs/design.md](../docs/design.md);
deeper background in ocs-experiments lab-notes (2026-07-24 testbed
validation, 2026-07-26 experiment design + extension-paths research).

## Decisions made today

1. **Story scoping:** the curve is the missing bottom row of the companion
   paper's precision-time requirement stack — clock sync tolerances are
   commodity (ns/µs/ms tiers all met); workload-prediction tolerance ε\* is
   the unmeasured tier. 2-pager = compressed three-gate intro + requirement
   stack + the controlled-mode curve with guard-band family. Organic-mode
   validation and ns-3 stochastic leg deferred to the full paper.
2. **Flip primitive = HTB class rate change, not filter rewiring.** The
   07-24 session validated in-place `tc class change` as the circuit-flip
   primitive; fabric.py therefore gives every (src→dst) pair its own leaf
   class and flips its rate between trickle (50 Mbit) and full (2 Gbit).
   Filters are installed once at build time and never touched in the hot
   path. Hot path is pyroute2/rtnetlink with shell-tc fallback.
3. **Spine = per-destination inner class** (thin downlink semantics), not a
   shared IFB trunk — simplest mechanism that produces m_cong > 1 for the
   planned workload (multiple inter-pod flows into the same destination).
   IFB upgrade path documented in design.md if calibration/reviewers demand
   a single shared trunk.
4. **Crossbar constraint enforced in software** (warn on >1 circuit per
   src/dst port) — a real OCS port can hold one circuit.
5. **veth map cached** (var/veth_map.json) with cheap ifindex validation;
   discovery costs ~0.5 s/node in docker exec, so it runs once per
   container generation. launch_nodes.sh refreshes it.

## Built today

- `gpuland/fabric.py`: build_packet(oversub) / build_circuit() /
  set_circuit(s) with event log (var/fabric_events.jsonl, CLOCK_MONOTONIC
  timestamps + API latency per flip) + CLI.
- `gpuland/probes/udp_{sender,receiver}.py`: stdlib-only paced blaster and
  arrival logger for data-path flip-latency measurement (~packet-spacing
  resolution; 8 kpps → ~0.125 ms).
- `scripts/calibrate_fabric.py`: rates / flip / contention gates.
  **GO/NO-GO: flip p99 must be single-digit ms.**
- `scripts/launch_nodes.sh` (ported from ocs-experiments/testbed),
  `scripts/provision_containers.sh` (iperf3).

## Open / next

- [ ] Run calibration on GPUland; record flip-latency distribution here.
      Everything downstream waits on this number.
- [ ] Controller daemon (`controller.py`): crossbar state, timed flips,
      oracle / corrupted-oracle(b, σ, dist) / EWMA modes, δ_r dark period.
- [ ] Workload harness (`train_loop.py`): GEMM-spin + collectives + UDP
      events.
- [ ] ISPCS'26 deadline unconfirmed — determines whether organic mode makes
      the submission or the camera-ready.

## Untested-code warning

fabric.py and the calibration suite were written off-box and have not yet
run on GPUland. Known risk spots: pyroute2 `replace-class` parameter
shapes, u32 filter syntax under the shell path, iperf3 JSON field names on
the image's version. First on-box session should expect a shakedown pass.
