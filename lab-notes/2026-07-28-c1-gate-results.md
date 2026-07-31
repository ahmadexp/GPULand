# 2026-07-28 — C1 knee-check gate: §11 wins, early/late asymmetry confirmed

First run after the box came back from the PSU failure ([power
instrumentation note](2026-07-28-power-instrumentation.md)). Machine state:
60 W GPU caps + persistence (setup_power.sh), CPU boost off, GEMM duty 0.5,
every cell under powerwatch at 1 Hz. PSU swap status **unknown** (box came
back before the RM850x spare was confirmed installed) — all mitigations
stayed on, and the box survived the whole gate: no cuts, CPU pinned at
50 °C throughout.

## Result: the penalty model is §11's, decisively

coll_ms p50, rank0, 30 iters, T_sub = 135 ms (32 MB @ 237.2 Mbps):

| cell        | ε (ms)  | coll p50 | excess vs floor | reading            |
|-------------|---------|----------|-----------------|--------------------|
| c1-oracle   | 0       | 652.3    | —               | the §4 floor, again|
| c1-late67   | +67.5   | 718.9    | +67  ≈ 1.0×ε    | benign, linear     |
| c1-late270  | +269.8  | 923.2    | +271 ≈ 1.0×ε    | benign, linear     |
| c1-early67  | −67.5   | 13324.2  | +12672 ≈ 188×|ε|| collapse           |
| c1-early270 | −269.8  | 16281.9  | +15630          | collapse, saturating|

- **Late (flip after data was ready): excess = 1.0×ε on the nose**, both
  points. Even 2·T_sub of lateness costs exactly the lateness, nothing more.
- **Early (flip before data was ready): catastrophic.** ~188×|ε| at
  ε = −T_sub/2. Against §11's ~40×/boundary figure: 40 × 67.5 × 4
  boundaries ≈ 10.8 s predicted, ~12.7 s observed — same regime.
- **The collapse saturates**: −2·T_sub costs 16.3 s, not 4× the −T_sub/2
  cost. Once every boundary flips maximally wrong, more earliness cannot
  make it worse.
- §2's symmetric 3.9|ε| predicts late270 ≈ early270. Observed ratio: 17.6×.
  Dead.

Compute is a clean control: step − coll ≈ 313 ms in every cell.

**Consequences for the grid** (per plan §3 amendment): σ* will sit lower
than the symmetric model guessed — the corrupted arms are collapse-dominated
because half of N(0,σ) is early. The negative-guard cells are the money
result: guard converts early errors into late ones at a known price.
A low miss of the 0.2–1.5 s σ window is evidence of asymmetry, not failure.

## Oracle take-1 anomaly (resolved)

The first c1-oracle run measured coll p50 1339 with p99 2428 — 2× the probe
floor with a spread no other cell showed. Re-run after the gate: 652.3 /
655.4, i.e. the probe number exactly. Take 1 archived in
`var/runs_bak/c1-oracle-take1` (box), classed as a first-cell-after-
fabric-build transient. Worth watching whether cell #1 of the full sweep
shows the same signature; if so, the runner should burn a throwaway cell
after every fabric build.

## Power telemetry: first real data, two bugs found live

- **RAPL was silently absent in the probe**: `setup_power.sh` tested
  readability as root ([[ -r ]] is always true for root), never chmod'ed,
  sampler fell back to the 225 W assumption. Fixed (c103cb3): test the
  world-read bit.
- **RAPL counter-reset glitch**: one sample per early cell showed ~34 kW —
  the wrap correction (`+= max_energy_range_uj`) fires on a counter *reset*
  and fabricates kilowatts. The magnitude was consistent (~34 kW) across
  cells, pointing at a wrap with a wrong/oversized range constant rather
  than a random reset. Guard added at both the sampler (drop per-domain
  deltas > 500 W) and the envelope reader (ignore est > 2000 W); affected
  manifests (c1-late67/late270) recomputed from their logs' sane samples,
  raw logs untouched.
- **GPU transients punch through the cap**: individual T4s read 100–123 W
  instantaneous (cap 60 W, board limit 70 W) in 7/264 probe samples —
  cap enforcement is time-averaged and simultaneous GEMM-launch spikes are
  exactly the load shape that kills a marginal PSU. The sampler sees them;
  a wall meter would confirm how much is sensor noise vs real draw.

**Measured envelope** (glitch-filtered, RAPL live from c1 onward): p50
516–523 W est AC across all cells, p99 666–759, max 699–844 (max on
c1-early67). No deaths. `est_ac_w` remains a model — see the NB in
`powerwatch.py envelope`.

## Full sweep launched

129 cells, `--resume --power-budget-w 900 --gpu-cap-w 60 --gemm-duty 0.5`.
The budget is a deliberate tripwire, not the envelope's no-deaths
suggestion (1070 W) — that number would have *raised* caps to 70 W/duty
1.0, growing the load past anything demonstrated. 900 W sits above the
844 W observed peak and aborts a cell that sustains over it for 3 samples.

## Open

- ~2 h estimate for the sweep is optimistic: collapse-regime corrupted
  cells run 5–8 min each, not 55 s.
- PSU swap status needs confirming by hand (which unit is in the box?).
- Wall-meter calibration of BASELINE_DC_W / PSU_EFF / the GPU spike
  readings still pending.
