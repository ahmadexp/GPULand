# 2026-07-28 — proposed experiment: does the early-error cliff move with the slack?

**Status:** proposal, not yet run. Blocked on the §7 grid finishing (box is
busy). ~1.5 h of box time.

**Why it matters:** this is the experiment that turns the paper's design rule
from an inference into a measurement. Everything else we have says *what* the
tolerance is; this says *what sets it*, and therefore what a fabric designer
can do about it.

## The hypothesis

**Tolerable earliness equals the per-boundary slack `s`, an engineered
constant — not a fraction of the slice duration.**

The controller commits the whole round schedule open-loop from one predicted
start: round *k* fires at `t̂ − g + k·(T_sub + δ_r + s)`. Each round is
allotted `T_sub + δ_r + s` = 135 + 25 + 10 = 170 ms (confirmed in the
controller log as `allot_ns: 169907251`). Of that 35 ms of margin, δ_r = 25 ms
is consumed by the crossbar physically moving; only `s` is true absorption.
So an early error should be free up to |ε| ≈ s, and strand data beyond it.

## Evidence for it so far (2026-07-28 sweep, seed 0)

From the per-step penalty function — joining controller `eps_ms` to rank0
`coll_ms` by `iter`, 252 steps pooled across the 32 MB Gaussian cells, with
the fabric-wedge detector applied (9 steps flagged and excluded; see the
wedge note and "Analysis" below):

| ε (ms) | n | median coll (ms) | % collapsed |
|---|---|---|---|
| −20 … −15 | 5 | 11177 | 100% |
| −15 … −12 | 5 | 8996 | 100% |
| **−12 … −9** | 4 | 7984 | **50%** |
| **−9 … −6** | 1 | 645 | **0%** |
| −6 … −3 | 7 | 643 | 0% |
| 0 … +5 | 13 | 650 | 0% |
| +15 … +35 | 18 | 672 | 0% |

**The cliff brackets between −9 and −12 ms**, with the transition bin at
exactly 50% — against `s` = 10 ms. Before wedge filtering the benign bins
showed 8–13% spurious collapse and the bracket was a much looser −5 to −15;
filtering removed every benign-side anomaly and left a clean step function.

Consistent, but this is still one value of `s` — the match could be
coincidence. Two other constants sit in the same range (δ_r = 25 ms, and
NCCL's own buffering), and nothing so far distinguishes them. That is what
this experiment is for.

Independent corroboration from the wedge note's fleet scan: `n10-s0`'s
isolated collapses (ε = −15.3/−20.0/−12.6/−13.6, each recovering the next
step) are described there as "textbook C1 physics with an early-fatal
threshold ≈ −10 ms ≈ slack" — arrived at by a different route.

Supporting circumstantial evidence: the family panel's absolute knees cluster
in the tens of ms across an 8× range of slice durations (T_sub = 34 → 270 ms),
which is what a *constant* tolerance looks like when expressed as a fraction
of a growing slice. See `2026-07-28-c1-gate-results.md` for the C1 numbers
this builds on.

## Design

Sweep `s` and measure where the cliff lands. `SLACK_MS` is already an env var
in `run_cells.py`, so no code change is needed to run it.

Conditions: `s ∈ {0, 10, 25, 50}` ms. Per condition:

- **1 oracle cell** — its own baseline. Changing `s` changes the allotment and
  therefore the no-error step time (4·(T_sub+δ_r+s) = 640/680/760/880 ms), so
  excess computed against a *global* floor would be wrong across conditions.
  This is the same class of bug as the per-payload floor issue fixed earlier
  in `analyze_cells.py`.
- **2 corrupted cells, σ ∈ {30, 60}** — 36 ε draws per condition spanning
  roughly ±120 ms, which is the density the cliff estimate needs.
- **2 deterministic bias cells** straddling the predicted cliff — a crisp
  binary check where the σ cells only give a statistical one.

Note the ad-hoc `cell` spec cannot set guard or payload; both default
correctly here (g = 0, 32 MB). Ad-hoc cells are always seed 0, which for this
experiment is a *feature*: identical z-draws across all four conditions means
any difference in outcome is attributable to `s` alone. This is common random
numbers used correctly — as opposed to across the σ axis, where it produced
the seed-flip artifact documented below.

## Update 2026-07-29 — unblocked, and now measuring two things

The "run only after the wedge fix lands" caveat is **resolved, but not as
expected**: the reconcile fix shipped and proved there was never a tc
mirror desync (see `2026-07-28-wedge-fix.md`). The wedge is a *truncation
cascade* — a round overruns its circuit window, the open-loop schedule
reconfigures anyway, and the remainder drains at trickle. 90% of the
sweep's 1029 collapsed steps carry its signature (fast final round).

That makes this experiment **more** decisive than originally designed,
because the cascade is a second, independent readout of the same `s`:

1. **Cascade rate in the oracle cells is now a primary measurement.** With
   ε ≡ 0, the only thing standing between a round and truncation is `s`.
   Prediction: spontaneous cascades common at s = 0, rare at s = 10
   (observed: 5/18 in `wfx-oracle`), absent at s = 25 and 50. This is a
   causal test of the slack hypothesis **requiring no injected error at
   all** — the cleanest form of the argument.
2. **The allotment model gets a falsifiable test.** The validated model
   `T_step = N·(T_sub + δ_r + s) − δ_r` predicts oracle step times of
   **614.6 / 654.6 / 714.6 / 814.6 ms** for s = 0/10/25/50. Note this
   differs from the figure in the "Caveats" section below (4·(T_sub+δ_r+s)
   = 640/680/760/880), which omits the −δ_r term for the pre-warmed first
   round; the sweep adjudicates between them.
3. **The wedge detector is superseded.** Score cascades by their signature
   (final round fast relative to the cell's own minimum) rather than the
   statistical 3×p25 rule, which had a false-negative mode in
   high-collapse cells.

## Predictions (falsifiable, stated before running)

| `s` | predicted cliff | benign bias cell | collapsing bias cell |
|---|---|---|---|
| 0 | ε ≈ 0 | — | −10 collapses |
| 10 | ε ≈ −10 | −5 benign | −20 collapses |
| 25 | ε ≈ −25 | −15 benign | −35 collapses |
| 50 | ε ≈ −50 | −35 benign | −70 collapses |

**If the cliff tracks `s` 1:1** → the design rule is proven: prediction
tolerance is bought with slack, at a known price.

**If the cliff stays near −10 regardless of `s`** → the hypothesis is wrong
and something else sets the absorption (NCCL buffering, or δ_r). The next
test would then be a `DELTA_R_MS` sweep with `s` fixed.

**If the cliff moves but not 1:1** → partial absorption; the coefficient is
itself the interesting number.

## Commands

```bash
for s in 0 10 25 50; do
  SLACK_MS=$s python3 scripts/run_cells.py cell \
    sl${s}-oracle:oracle:- \
    sl${s}-n30:corrupted:30 \
    sl${s}-n60:corrupted:60
done
# bias cells: one benign, one collapsing per condition (see table)
SLACK_MS=0  python3 scripts/run_cells.py cell sl0-b10:bias:-10
SLACK_MS=10 python3 scripts/run_cells.py cell sl10-b5:bias:-5 sl10-b20:bias:-20
SLACK_MS=25 python3 scripts/run_cells.py cell sl25-b15:bias:-15 sl25-b35:bias:-35
SLACK_MS=50 python3 scripts/run_cells.py cell sl50-b35:bias:-35 sl50-b70:bias:-70
```

Cell names encode `s` so nothing collides — important because powerwatch logs
**append**, so a re-used name silently mixes two takes.

## Analysis

Per-step join, not cell aggregates. For each condition, bin steps by ε and
find where median `coll_ms` crosses 2× that condition's own oracle.

**The wedge detector must run first.** Per the wedge note: flag any measured
step with `coll` > 3× the cell's own p25 whose same-step ε is outside the
fatal-early region (ε > −s), and any wedge-run ≥ 2; report filtered and
unfiltered. Without it, wedged steps at benign ε read as collapse and
smear the cliff — that is exactly what made the pre-filter bracket (−5 to
−15) three times wider than the filtered one (−9 to −12). Note the detector
threshold is itself `s`-dependent, so it must be parameterised per
condition rather than hard-coded at 10 ms.

Caution on the collapse indicator: a "% above 2× oracle" column measures
collapse only on the **early** side. On the late side the linear 1.0×ε cost
crosses any fixed threshold eventually (at ε ≳ 650 ms here), which reads as
false collapse. Score the two sides separately.

The join script currently lives only in a scratch dir and `/tmp` on the box —
**it should be promoted to `scripts/perstep_penalty.py` and committed** before
this runs, since it is now the primary analysis instrument rather than a
one-off. It reads `var/controller_<cell>.jsonl` (`kind: predict` lines carry
`eps_ms` per iter) and `var/runs/<cell>/rank0.jsonl` (`coll_ms` per iter,
skipping `warmup`), and joins on `iter`. 18 measured steps per cell
(ITERS 30 − WARMUP 12).

## Why the per-step instrument, and not the σ-curve

The σ-sweep's cell-level statistics are close to useless for this, and it is
worth recording why. Common random numbers means cell at scale σ uses
εᵢ = σ·zᵢ from one z-vector per seed — verified directly, the normalised
draws are identical across σ:

```
n100-s0:  [0.942, -1.397, -0.68, 0.370, -1.016, ...]
n1600-s0: [0.942, -1.397, -0.68, 0.371, -1.016, ...]
```

So the *sign pattern* is shared across the whole σ axis. The penalty is
bimodal (≈650 ms or ≈16000 ms, little between), so a cell's median is decided
by whether more than half its draws are early enough to collapse: seed 0 had
10/18 (56%) → every cell's median collapsed; seed 1 had 5/18 (28%) → every
cell's median stayed benign. Same fabric, same controls (oracle 650/654,
floor 543/543, packet 2346/2360), 8× different curve.

**The apparent "knee at σ = 10–30 ms" was this artifact**, not a property of
the fabric: it is where seed 0's count of early-enough draws crossed 50%.
The real cliff is at ε ≈ −5 to −10 ms at every σ. Three seeds cannot fix
this — CRN shifts the whole curve together rather than averaging out
point-by-point. Since the controller is open-loop, ε fully determines the
applied schedule error, so pooled per-step data measures P(ε) directly and is
immune to the whole problem.

## What it buys the paper

With P(ε) measured, expected cost for any error distribution is analytic:

```
E[cost] ≈ 650 + 15350·Φ(−cliff/σ) + (late term)
```

which yields **σ\* ≈ 8 ms** at s = 10 (solving E[cost] = packet's 2346 ms),
and predicts that a guard of ≈2σ restores the circuit win at large σ.
Because only Φ(−cliff/σ) matters, the model also says the tolerance depends
on an error distribution's **left** tail alone — so the arm that would test
it is a mirrored (heavy-early) lognormal, which the current lognormal is
not: as coded it is early-bounded at −0.61σ with its heavy tail on the
benign side (see the wedge note §A). An earlier interim claim that the
lognormal arm was "far worse" was a wedge artifact and is withdrawn.

This experiment measures the **exchange rate** on both knobs:

| knob | buys | costs | per step |
|---|---|---|---|
| slack `s` | absorption of |ε| up to `s` at every boundary | `s` per round | **4·s** |
| guard `g` | shifts the whole error distribution late by `g` | `g` once per step | **1·g** |

If both hold, guard is ~4× cheaper per ms of tolerance than slack — but they
are not interchangeable: slack *absorbs* error, guard *relocates* it onto the
benign side. That distinction, priced, is the design-rule section of the
paper. The paired guard experiment (g ∈ {−200, −400, −800} at σ = 400) tests
the other column.

## Caveats

- Verify oracle `coll_ms` scales as 4·(T_sub+δ_r+s) across conditions. If it
  does not, `s` is doing something other than what we think and the whole
  reading changes.
- 36 draws per condition is thin in the tails; the bias cells are the
  insurance.
- One payload (32 MB), one testbed. The collapse *magnitude* depends on the
  emulated trickle ratio R/r ≈ 40 — the shape transfers, the constant does not.
- Everything here is seed 0 only.
- **Run this only after the wedge fix lands.** The wedge puts a pair at
  trickle rate indefinitely with benign ε, which is precisely the signature
  this experiment reads as "cliff crossed." Running before the fix would
  measure the artifact, not the slack. If schedule forces it earlier, the
  detector must be applied per condition and both filtered and unfiltered
  results reported.
