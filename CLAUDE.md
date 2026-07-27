# gpuland — working conventions

This repository will be **published to the OCP Time Appliances Project
(TAP)**. Treat every commit as if an outside reader will reproduce from it.

## Documentation discipline (non-negotiable)

- **lab-notes/**: every working session that produces a result, a
  calibration number, or a design decision gets a dated note
  (`YYYY-MM-DD-<slug>.md`). Write down *measured numbers* (flip latency,
  achieved rates, ε*), not just "it worked". If a session changes
  direction, record why — the notes are the paper's evidence trail.
- **README.md**: keep the Status checklist and Quickstart current in the
  same commit that changes them. A stale quickstart in a published repo is
  a bug.
- **docs/design.md**: the single source of truth for the experiment design
  and data-plane rationale. Update it when the design changes; do not let
  design knowledge live only in chat history or lab notes.
- Calibration results (`var/calibration/*.json`) are gitignored; the
  *numbers* must be copied into a lab note and, once stable, into
  docs/design.md.

## Context

- Experiment: performance-vs-prediction-error curve for predictive circuit
  switching vs packet switching, on a 7×T4 single-host emulation testbed.
  Paper target: 2-page ISPCS'26 draft. Full background lives in the
  companion repo `ocs-experiments` (lab-notes of 2026-07-24/26).
- The testbed machine ("GPUland") is reached with `ssh <user>@<testbed-ip>`
  (key auth); fabric/tc operations need root there. Deploy by rsyncing this
  repo to `/home/user/ocs-testbed/gpuland` — containers mount
  `/home/user/ocs-testbed` at `/work`.

## Code conventions

- Code that runs **inside containers** (gpuland/probes/, future workload
  harness) must be Python-stdlib-only — the pytorch image has no extras
  and containers may lack network access for pip.
- Host-side code may use `pyyaml` and `pyroute2` only; degrade gracefully
  (fabric.py falls back from pyroute2 to shelling out to tc).
- The circuit-flip hot path must never call `docker exec` (~0.5 s) — host
  veths only. tc classid minors are hex on the CLI: always format with
  `:x`.
- No large artifacts in git (PDFs, traces, raw packet logs). Small result
  CSVs that back a paper figure are fine, under `results/`.
- Timestamps: CLOCK_MONOTONIC everywhere (host and containers share the
  kernel, so they are directly comparable). Never mix in wall-clock time.

## Safety rails

- Everything here mutates network state on the GPUland host only (veths of
  node0..6). Never touch the host's physical NICs or the BMC.
- Before timing-sensitive sweeps: check CPU pinning (controller, shaping,
  NCCL socket threads on disjoint cores) — see docs/design.md.
