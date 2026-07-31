# 2026-07-29 — proposed experiment: clock-skew injection (one timing budget)

**Status:** proposal, not yet run. Self-contained runbook: a fresh session
should be able to implement and run this from this note alone.
**Prereqs:** none beyond the current tree (wedge reconcile is in, slack
sweep sl0/sl10/sl25 has run). Box: GPUland, `ssh <user>@<testbed-ip>`.
**Budget:** ~40 lines in `controller.py` + off-box tests, ~10 cells
(~40 min box time) for Arm U; Arm D is an optional stretch (~1 h more).

## Why this experiment

The paper's testbed has *zero clock-synchronization error by construction*
(all ranks share one kernel clock). Today that is a threat to external
validity — a reviewer at a precision-time conference will ask "where does
clock error enter?" This experiment converts the limitation into the
instrument: inject known clock offsets, show they are absorbed by the same
slack budget `s` that absorbs prediction error.

**The claim it buys:** *the synchronization budget and the prediction
budget are one budget.* A fabric-clock offset ξ and a prediction bias ε
are indistinguishable to an open-loop circuit schedule: the measured
penalty applies to ε_total = ε_pred + ε_clock (+ workload jitter, per the
cascade result in `2026-07-28-wedge-fix.md`). PTP makes ξ sub-µs; nothing
makes ε_pred better than ms — so prediction is 10³–10⁴× the sync term.
That sentence is the paper's bridge between the sim half ("sync
requirements are met") and the testbed half ("prediction is unsolved").

## Hypothesis (falsifiable)

H1 (uniform skew): P(ε_pred + ξ) — the measured per-step penalty curve at
skew ξ superposes on the ε-axis-shifted no-skew curve. Corollaries:
  - additivity: two individually-benign errors that sum past the cliff
    collapse (bias −5 and ξ −5 at s = 10 behaves like ε = −10);
  - cancellation: a late bias cancels an early skew (bias +15, ξ −15
    behaves like ε = 0).

H2 (per-port skew, Arm D): with per-port offsets ξ_i ~ N(0, σ_c), the
binding term is the worst early port in each round:
P(round truncated) ≈ 1 − (1 − Φ(−s_eff/σ_c))^{n_flips}, s_eff = s minus
the round's overrun draw (measured margin ≈ 8 ms best case — see
"allotment is undersized", wedge-fix note).

If instead skew cells degrade *differently* than equal-ε bias cells
(H1 fails), the fabric has a second, skew-specific failure mode — which
would itself be a finding, but the "one budget" framing dies.

## Arm U — uniform fabric-clock offset (the headline)

**Semantics.** The fabric actuator's clock runs ξ ms off the job's clock.
Every *scheduled* fabric action (warm / reconf / up) fires at t + ξ.
*Reactive* actions (teardown on `coll_end`) stay event-driven — a real
skewed fabric still receives datagrams when they arrive.

**Implementation — do it at the action layer, not in t̂.** Adding ξ to
the prediction would make the result true by construction (it would
literally be the bias arm). Offsetting the *timer deadlines* keeps the
logged `eps_ms` pure prediction error, exercises a different code path
(the `max(now, ...)` clamps, warm prefetch, apply compensation), and lets
the analysis reconstruct ε_total = eps_ms + ξ and test superposition as a
measurement:

1. `Controller.__init__`: new `clock_skew_ns: int = 0` param.
2. `_schedule_cycle()` (controller.py:440): apply the offset where the
   two deadlines are computed —
   ```python
   t_reconf = max(now, t_live_target - self.delta_r_ns + self.clock_skew_ns)
   t_warm   = max(now, t_reconf - 25 * MS)
   ```
   `t_up` in `_fire_reconf` derives from the actual reconf fire time, so
   it inherits the skew; do NOT add ξ again there. Leave `t_live_target`
   itself (and `live_err_ms`) unskewed so the logs measure the *induced*
   lateness/earliness against the unskewed target.
3. CLI: `--clock-skew-ms` (float, default 0) on the `run` subparser;
   thread into the `start` log record and add `skew_ms` to the
   `kind:"predict"` record so the per-step join needs no side channel.
4. `run_cells.py`: the ad-hoc `cell NAME:ARM:PARAM` spec cannot carry a
   second parameter — follow the `SLACK_MS` precedent and read a
   `CLOCK_SKEW_MS` env var, passed through to the controller invocation.
5. Off-box test (extend `tests/`): with `DryFabric` and a fake timer (or
   by inspecting `Controller.pending` deadlines), assert every
   warm/reconf deadline for a scheduled cycle shifts by exactly ξ, and
   that `eps_ms` in the predict record is unchanged. Mirror the
   `test_reconcile.py` style.

**Cells** (all 32 MB, s = 10, g = 0, seed 0; `csk-` prefix so powerwatch
logs never collide with earlier takes — logs APPEND):

| cell | arm | bias ε (ms) | skew ξ (ms) | prediction (pre-registered) |
|---|---|---|---|---|
| csk-warm    | oracle | 0 | 0   | throwaway (fabric-build transient) |
| csk-oracle  | oracle | 0 | 0   | baseline cascade rate (compare wfx-oracle's 5/18) |
| csk-x-5     | bias 0 | 0 | −5  | free (within s) |
| csk-x-8     | bias 0 | 0 | −8  | marginal — brackets the cliff |
| csk-x-12    | bias 0 | 0 | −12 | collapses (≈ per-step curve at ε = −12) |
| csk-x-20    | bias 0 | 0 | −20 | collapses |
| csk-x+50    | bias 0 | 0 | +50 | +50 ms, 1:1 (late side linear) |
| csk-add     | bias −5 | −5 | −5 | **collapses like ε = −10** (the additivity cell) |
| csk-b-5     | bias −5 | −5 | 0  | free (control for csk-add) |
| csk-cancel  | bias +15 | +15 | −15 | **benign like ε = 0** (the cancellation cell) |

The money comparison: csk-x-12 vs the existing bias −12 data, csk-add vs
csk-b-5/csk-x-5, csk-cancel vs csk-oracle. Every skew cell must land on
the existing P(ε) curve at abscissa ε + ξ.

Run pattern:

```bash
CLOCK_SKEW_MS=-12 python3 scripts/run_cells.py cell csk-x-12:bias:0
CLOCK_SKEW_MS=-5  python3 scripts/run_cells.py cell csk-add:bias:-5
# ... etc; oracle/bias arms as in the table
```

## Arm D — per-port skew (optional stretch, run only if Arm U is clean)

**Semantics.** Distributed actuation: each node port's flips execute on
its own clock, ξ_i ~ N(0, σ_c), drawn per iteration (seeded, logged).
Models multi-switch fabrics / endpoint-actuated TDM rather than a
monolithic OCS.

**Implementation sketch.** `set_circuits(cfg_pairs)` batch-applies; Arm D
needs per-pair deadlines. In `_fire_reconf`/`_fire_up`, when
`port_skew_sigma > 0`, split the batch: schedule each pair's
`set_circuit(src, dst, ...)` at t + ξ_src (group pairs sharing an offset
to keep apply cost sane). Stay on host tc — never `docker exec` on the
flip path. Log per-pair fire times. This perturbs the apply-compensation
EWMA; seed `apply_comp_ns` per-pair (~1 ms warm, ~2.4 ms cold) and accept
coarser compensation for this arm.

**Cells:** σ_c ∈ {1, 3, 5, 10, 20} ms + shared csk-oracle baseline.
Rough expected step-collapse rates from H2 with s_eff ≈ 8 ms, 24 flips
per step: σ_c = 3 → ~1%, σ_c = 5 → tens of %, σ_c = 10 → near-certain.
Good dynamic range across three cells; 1 and 20 anchor the ends.

## Analysis

Per-step join, the standard instrument (`scripts/perstep_penalty.py`):
join controller `kind:"predict"` (`eps_ms`, now also `skew_ms`) to rank0
`coll_ms` by `iter`, skipping warmup. For Arm U plot every step at
x = eps_ms + skew_ms overlaid on the 2026-07-28 sweep's P(ε); the test is
visual superposition plus per-cell collapse fractions against the
pre-registered table. Score early and late sides separately (late-side
linear cost crosses any fixed threshold eventually). Score cascades by
the final-round-fast signature, not the 3×p25 statistical rule, and
compare csk-oracle's spontaneous cascade rate before attributing anything
to ξ — at s = 10 the allotment margin is ~8 ms and ε≡0 cells can cascade
on their own (wfx-oracle: 5/18).

## Caveats

- **The cascade baseline is load-bearing.** Skew cells inherit the same
  spontaneous truncation risk as every cell; without the same-day
  csk-oracle control, a cascade would be misread as a skew effect.
- Uniform-skew equivalence is *near*-analytic for the scheduled path; the
  measurement content is the superposition + additivity + cancellation
  cells and the unchanged reactive path. Say so honestly in the paper.
- Seed 0 only, one payload, one s. Fine: the claim is about *which axis*
  the error enters on, not about re-mapping P(ε).
- First cell after a fabric build reads ~2× slow — csk-warm is not
  optional.
- If the box needs the PSU swap first, everything here is
  `--resume`-friendly by cell granularity (unique names).

## What lands in the paper

§"One budget" (currently stubbed in `paper/ispcs2026-full.tex`): the
pre-registered table above, one overlay figure (skew cells as open
markers on the P(ε) curve), and the sentence the whole experiment exists
for: *a millisecond of clock error and a millisecond of prediction error
are the same millisecond; PTP has made the first term sub-µs, and this
paper prices the second.*
