# 2026-07-28 — power mitigations and instrumentation (post-PSU-failure)

Follow-on to the failure investigation in
[2026-07-28-option-a-build.md](2026-07-28-option-a-build.md). That note ends
"blocked on a PSU swap". This one records what we changed so that (a) the box
is less likely to cut, (b) the next cut explains itself instead of leaving us
to re-derive the diagnosis, and (c) the sweep can be held inside an envelope
that has been *demonstrated* survivable rather than assumed.

Nothing here was run on the box — it was down for the whole session. Every
piece is written to degrade gracefully on absent sensors and is covered by
off-box tests (`tests/test_power.py`, `powerwatch.py selftest`). **Treat the
numbers below as a model until the first real run replaces them.**

## Two corrections to the earlier diagnosis

The failing unit is a **Corsair RM850x**, and a spare RM850x is on hand.

1. **Evidence (d) — "the PSU fan was once observed not spinning" — is void.**
   The RM850x has a Zero RPM fan mode: it does not spin at all below roughly
   40% load. At the ~300 W we measured on the crashing runs (35% of 850 W) a
   stationary fan is designed behaviour, not a symptom. What *would* be a real
   fault is a fan still stationary above ~400 W, which is now on the
   check-by-hand list in `scripts/setup_power.sh`.
2. **"Chassis exposes PSU1/PSU2 → possibly a redundant pair" is weak.** The
   ROMED8-2T is a plain ATX board: 24-pin plus 2× 8-pin EPS, no PSU
   backplane, no PMBus redundancy. Those SDR entries are almost certainly
   ASRock Rack's generic template sensors, which read `n/a` when a single ATX
   PSU is fitted. Confirm at the rear of the chassis (hot-swap module handles
   with their own IEC inlets = a real CRPS cage) rather than from the sensor
   list. The BMC was unreachable this session, so this stays unconfirmed.

Also still open, and *not* excluded by the existing evidence: the cut is
AC-side, which indicts everything upstream of the PSU too — IEC cord, strip,
breaker, UPS. A cord with rising contact resistance heats over minutes under
load and reproduces the "dies 4–5 min in" signature exactly.

**The swap is a controlled experiment**, not a purchase gamble: same load,
same everything, one variable. Use each PSU with **its own cable set** —
Corsair modular pinouts are not compatible across generations and a
cross-plugged cable puts 12 V on a ground pin. The spare is physically
shorter, which suggests a different revision, so check the CP-9020xxx model
number on the side label first.

## Can a second PSU split the load? Essentially no, here

Worth recording because it looks like an obvious mitigation and is not.
**The T4 has no auxiliary power connector** — all 70 W comes through the PCIe
slot, i.e. through the motherboard, i.e. through PSU1. There is nothing on the
GPU side to move to a second supply. A dual-PSU sync adapter could offload
drives and case fans, perhaps 30–50 W, which does not move a unit that latches
off at ~300 W. Powered x16 risers are the only real way to split slot power and
they would put unknown signal integrity under a testbed whose whole output is
sub-millisecond NCCL timing. Two 850 W units also cannot be paralleled onto one
rail. Conclusion: one healthy RM850x, one spare on the shelf.

Headroom on a single 850 W unit, worst case: 225 W EPYC + 7 × 70 W T4
(490 W) + ~100 W board/DIMMs/NVMe/fans ≈ **815 W**, or 88% load. With the
60 W caps and duty cycle in place the measured figure was ~300 W. Fine either
way; the caps stay.

## Mitigations now in the harness

| lever | where | note |
|---|---|---|
| per-GPU power cap | `setup_power.sh`, `run_cells.py --gpu-cap-w` | **weak lever**: a T4 refuses any limit below 60 W, so the whole range is 7 × 10 W |
| GEMM duty cycle | `train_loop.py --gemm-duty`, auto-set by `--power-budget-w` | **the lever with range**: GPUs idle at ~16 W between batches, so draw interpolates from 7 × 16 W at duty 0 to 7 × cap at duty 1 |
| rank spin-up stagger | `train_loop.py --stagger-s` | unchanged, costs nothing |
| CPU held at base clock | `setup_power.sh` (boost off, powersave governor) | boost is where the EPYC's current transients live |
| persistence mode | `setup_power.sh` | avoids a driver re-init current spike on every container start |
| pre-cell power gate | `run_cells.py power_gate()` | a cell must not start on top of the previous cell's ramp-down |
| runtime abort | `run_cells.py run_watched()` | kills the cell when the estimated AC draw sits over budget for 3 consecutive samples — a single spike does not abort |
| `--resume` | `run_cells.py` | a cut costs one cell, not the sweep |

`--power-budget-w N` converts a budget into settings that fit it, and refuses
to pretend when they cannot:

```
900 W -> 69 W/GPU cap, duty 1.0     (predicted 898 W)
800 W -> 60 W/GPU cap, duty 0.91    (predicted 797 W)
700 W -> 60 W/GPU cap, duty 0.62    (predicted 698 W)
620 W -> 60 W/GPU cap, duty 0.39    (predicted 619 W)
400 W -> infeasible, and says so: below the ~486 W this box draws with 7
         GPUs idle and the CPU assumed at its 225 W TDP
```

The planner floors the duty to 2 dp rather than rounding — a duty rounded
*up* overshoots the budget it was derived from and would trip the runtime
abort on every cell. (Caught by a test, not by inspection.)

## Monitors

`scripts/powerwatch.py` — one sampler, consumed by everything else so nothing
is polled twice. Per sample (default 1 Hz, pinned to CPU 34, disjoint from
`CTRL_CPU=32,33` and the NCCL socket threads): per-GPU watts / temp / SM clock
/ utilisation / **throttle reasons**, CPU package watts from the powercap
energy counters, CPU Tctl, every hwmon fan and temp on the box, and an
estimated DC and AC draw.

Three properties that matter more than the field list:

- **Every sample is `fsync`ed.** A hard cut takes everything not on the
  platter; a 1 Hz log that loses its tail buffer says nothing about the moment
  of interest. The cost at 1 Hz is negligible and it is the single design
  decision that makes a post-mortem possible at all.
- **The estimate keeps its components.** `est_ac_w` is
  `(gpu + cpu + 100 W baseline) / 0.90`, not a wall measurement. Each record
  carries the parts and the constants, so a later calibration against a real
  meter can be applied retroactively without re-running anything. `cpu_w_src`
  says `rapl` or `assumed` so a run where RAPL was unreadable is never
  mistaken for a measured one.
- **The log says how it ended.** A clean stop appends an `{"end": "clean"}`
  record; `state.json` separately holds a liveness marker. A session with
  neither an end marker nor a manifest is a cell the box died during.

`powerwatch.py postmortem` automates the diagnostic chain we ran by hand:
last 60 samples before the cut, the largest one-sample power step, peak CPU
temp, GPU throttle reasons at the end, whether the last line is torn,
`journalctl -b -1`, boot-id comparison, and a verdict. The classifier is
deliberately conservative and names its evidence — "NOT thermal: CPU was
52 °C at the cut" is the sentence we had to reconstruct manually last time.
An optional read-only Redfish probe (`--bmc`) supplies the discriminator that
actually settled it: a board-level THERMTRIP# leaves BMC standby alive and its
clock running, a PSU/wall cut resets it, so a BMC clock far behind the host's
means the cut was AC-side. Read-only by design — per CLAUDE.md we never write
to the BMC.

`powerwatch.py envelope` is the feedback loop into the experiment: it splits
cells into survived and died-mid-cell, prints p50/p99/max/largest-step for
each, and recommends a budget at 85% of the lowest peak that ever preceded a
death. That number goes straight back in as `--power-budget-w`.

Each cell's manifest now carries a `power` block (p50/max/max-step, peak GPU
watts, throttle reasons seen, the budget and knobs in force, and the model
constants) and an `aborted` field. Non-null `aborted` means truncated timings:
`analyze_cells.py` should skip those cells, and `--resume` re-runs them rather
than counting them done.

## First thing to do when the box is back

```bash
sudo bash scripts/setup_power.sh                 # or --check first
python3 scripts/powerwatch.py postmortem         # picks up the last dead session
python3 scripts/run_cells.py cell probe:oracle:- # one cell, watch var/power/probe.jsonl
python3 scripts/powerwatch.py envelope           # first real numbers for the model
```

Then calibrate the model before trusting the budget: the baseline (100 W) and
PSU efficiency (0.90) are estimates, and if the powercap domains are
unreadable the CPU term is the 225 W TDP rather than the real draw —
`setup_power.sh` reports which. A wall meter for one run would replace all
three guesses with measurements.

## Still open

- **C1** knee check (unchanged, still the gate).
- Whether the swap fixes it. If cuts continue on the spare PSU, the cause is
  upstream of the supply and the next step is a wall meter and a different
  circuit, not another PSU.
- The `power` block adds ~15 fields to every manifest. If the ISPCS draft
  needs a machine-state appendix, that is where it comes from.
