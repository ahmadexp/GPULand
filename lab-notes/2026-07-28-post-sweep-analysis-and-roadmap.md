# 2026-07-28 — post-sweep analysis: what we learned, what to fix, where to go

Full 129-cell §7 sweep completed (0 aborts, 0 power deaths, peak 982 W est
AC over ~10.5 h on the suspect PSU). This note is the retrospective: results,
a critique of the experiment itself, the follow-up queue, and how this sits
against related work. Numbers below are from the wedge-filtered per-step
join (see the wedge note and `2026-07-28-slack-sweep-proposal.md` for the
instrument's rationale).

## A. Two new results from today's re-analysis

### A1. The early cliff is an absolute constant across slice durations

Per-family wedge-filtered P(ε), grouping every non-aborted cell by its
manifest's `t_sub_ms_nominal`, corrupted-arm g=0 steps pooled:

| family | T_sub (ms) | payload | clean steps | last bin >50% collapse | first clean early bin |
|---|---|---|---|---|---|
| t8  | 33.7  | 8 MB  | 268 | [−15,−12) | [−9,−6) ([−12,−9) at 43%) |
| t16 | 67.5  | 16 MB | 254 | [−15,−12) | [−12,−9) |
| base| 134.9 | 32 MB | 722 | [−15,−12) | [−12,−9) at 44% |
| t64 | 269.8 | 64 MB | 265 | [−15,−12) | [−12,−9) (n=1 — thin) |

**The cliff sits at −12 ± 3 ms in every family, across an 8× range of
T_sub.** Slack s = 10 ms was constant across all families. This is the
strongest evidence yet for the slack hypothesis (tolerance = engineered
per-boundary slack, an absolute constant) and it *refutes the abstract's
current closing claim* ("the finer a fabric slices time, the better they
must predict") as a statement about absolute tolerance: an 8× finer slice
did not require 8× (or any×) better prediction. What finer slicing does
change is the *penalty* (A2). The correlational gap remains — s was never
varied — which is exactly what the slack sweep closes.

### A2. The collapse ceiling scales exactly linearly with payload

Median coll of the deep-early bin (ε < −200 ms): **4.15 s (8 MB), 8.21 s
(16 MB), 16.29 s (32 MB), 32.48 s (64 MB)** — 2.00× per payload doubling,
0.51 s/MB. This is quantitative confirmation of the stranding mechanism:
a torn-down transfer drains at trickle rate, so worst-case cost ≈
payload / r. The *shape* of P(ε) is the transferable result; the ceiling
is set by the emulated R/r ≈ 40 and should be restated in any deployment's
own ratio.

Caveat: in this grid T_sub and payload co-vary by construction (rate is
fixed, subphase_mb scales), so slice-duration and payload effects are
confounded in A2 (not in A1 — the cliff scaled with *neither*). Decoupling
needs a crossed design (vary trickle/full rate at fixed payload).

## B. Consolidated findings (the day's full stack)

1. **P(ε) is a step + ramp, ~170× asymmetric.** Free zone ε ∈ (−9, +large);
   graded transition −15…−9 ms (60% → 83% → 100% collapse); late side
   linear 1.0×ε measured to ~2 s; crosses packet (2346 ms) at ε ≈ +1700 ms.
   Early tolerance ~10 ms vs late tolerance ~1700 ms.
2. **Cliff position = f(slack), not f(T_sub)** (A1; causal proof pending).
3. **Ceiling = payload/r** (A2).
4. **Guard mechanism real but must be sized to the distribution** (σ=400:
   monotone ordering, ±50 ms invisible).
5. **Methodological: CRN across a sweep axis + bimodal response = seed-flip
   artifact.** Cell-level σ-curves were determined by each seed's fraction
   of early-enough z-draws (seed 0: 56% → all medians collapsed; seed 1:
   28% → all benign). The per-step join is the primary instrument; the
   controller being open-loop is what licenses it (ε fully determines the
   applied error).
6. **Methodological: control cells embedded in the sweep caught an infra
   bug** — oracle-s1 (ε≡0) collapsing 9/18 steps is what exposed the fabric
   wedge as artifact, not physics. 87/2720 steps (3.2%) flagged fleet-wide,
   35 cells touched.
7. **The power instrumentation did its job**: survivable envelope
   demonstrated (982 W peak, 0 cuts), fsync-per-sample would have explained
   any death post-mortem.

## C. Critique — what to improve in the experiment itself

1. **The wedge is still unfixed** and the detector has a known
   false-negative mode: in cells where many steps legitimately collapse,
   p25 is inflated and benign-ε wedge steps escape the 3×p25 test. Visible
   today: the pooled 72-cell base family shows 8–27% spurious "collapse" in
   benign bins ([−9,−6): 27%, [−3,0): 22%) where the n-cells-only subset
   shows 0%. The escapes concentrate in lognormal cells. Fix the fabric
   (reconcile the tc mirror from `tc class show` at the iteration boundary,
   inside the barrier window), re-run the 35 flagged cells, and the
   detector becomes a regression check instead of a filter.
2. **No per-family oracle cells** (t8/t16/t64 collapse thresholds fell back
   to a default). Three cheap cells fix this.
3. **Cliff bins are thin**: the headline bracket rests on ~20 steps in
   [−15,−6); t64's bracket is n=1–2 per bin. Dense deterministic bias cells
   (−16…−6 in 2 ms steps) are the cure — deterministic beats sampling here.
4. **CRN was a design error on the σ axis** (deliberate, but wrong for a
   bimodal response). Future sweeps: independent draws per cell on the swept
   axis; reserve CRN for cross-condition comparisons at fixed draws — which
   is exactly how the slack sweep uses it, correctly.
5. **Collapse metric must score sides separately** — "> 2× oracle" reads
   linear-late cost as collapse beyond ε ≈ +650 (the 43.5% in base-family
   [200,∞) is mislabeled linear cost, not collapse).
6. **Warmup duty**: 12 warmup / 18 measured per cell is a 40% tax; and the
   first cell after a fabric build needs an automatic throwaway cell.
7. **est_ac_w is a model** — a metered PDU or smart plug would turn the
   power envelope into a measurement.
8. **The lognormal arm tests the mirror of its motivating story** —
   early-bounded at −0.61σ, heavy tail on the benign side. A heavy-*early*
   mirrored arm is the one that stresses the left tail, which per the
   analytic model is all that matters.
9. **Zero clock-sync error by construction** is currently a threat to
   external validity — but it is convertible into the testbed's best
   feature (see E3).

## D. Follow-up queue (priority order)

1. **Wedge fix** → re-run the 35 flagged cells (oracle-s1, l30-s0,
   t16-n34-s1 first). Prerequisite to everything below.
2. **Slack sweep** (`2026-07-28-slack-sweep-proposal.md`) — the causal
   experiment; predictions pre-registered (cliff at −0/−10/−25/−50 for
   s = 0/10/25/50). ~1.5 h.
3. **Cliff microscopy**: bias cells −16…−6 in 2 ms steps at s = 10, plus
   per-family oracles. Turns "−12 ± 3" into "−11 ± 1" and firms t64.
4. **δ_r sweep at fixed s** — the discriminating control if the slack sweep
   comes back ambiguous (something else absorbing early error).
5. **Guards that bite** (g ∈ {−200, −400, −800} at σ = 400) → completes the
   exchange-rate table (slack costs 4·s/step, guard costs 1·g/step).
6. **Mirrored heavy-early lognormal** — tests the left-tail-only prediction
   of the analytic model E[cost] ≈ oracle + ceiling·Φ((−s − μ)/σ) + late.
7. **Late-side extension** (+800 ms bias) — closes the extrapolated gap to
   the +1700 crossing.
8. **Crossed payload × T_sub design** (vary trickle rate) — de-confounds A2.

## E. Extensions beyond the current setup

1. **Real predictor in the loop.** Replace synthetic ε with an actual
   predictor (EMA / linear fit on observed iteration times) under induced
   compute jitter, measure its empirical ε distribution, and push it through
   measured P(ε). Closes the loop from "requirement σ* ≈ 8 ms" to "is that
   achievable" — CASSINI demonstrates ML traffic is predictable enough to
   phase-offset jobs from a few profiled iterations, but nobody has scored a
   predictor against a *fabric tolerance* spec.
2. **Analytic cost model, validated.** E[cost] = oracle +
   ceiling·Φ((−s−μ)/σ) + E[max(0,ε)] reproduces σ* ≈ 8 ms at s = 10; validate
   against held-out cells, then the paper can give σ*(s, σ, payload) in
   closed form instead of a lookup.
3. **Clock-skew injection — the ISPCS move.** Today zero sync error is a
   limitation; inject known per-container clock offsets and it becomes the
   instrument. Prediction: P() applies to ε_total = ε_pred + ε_clock, so a
   −10 ms clock skew and a −10 ms prediction bias produce identical curves.
   That statement — *the sync budget and the prediction budget are one
   budget, and here is its price curve* — is precision-time-community
   material, and connects directly to how TSN sizes 802.1Qbv guard bands
   against clock error.
4. **Scale past 7 ranks / contended crossbar** (design.md §contended) —
   whether the cliff sharpens or smears when flips contend.

## F. Related work — placement and what to borrow

- **Sirius** (SIGCOMM'20, nanosecond OCS): engineers a 3.84 ns guard band
  against sync error — the same design object as our slack s, three
  decimal orders down. They treat guard time purely as overhead to
  minimize; we price its *benefit* (error absorption). Complementary:
  report slack overhead fraction 4s/(4(T_sub+δ_r+s)) like they do, add the
  tolerance-per-ms column they don't have.
- **RotorNet / Opera / Shale**: the oblivious alternative — fixed rotation,
  no prediction, pay a bandwidth/latency tax instead. Our σ* is exactly the
  bar a demand-aware fabric must clear to justify itself over these. The
  paper should frame σ* against the oblivious option, not only against
  packet switching.
- **Lightwave Fabrics / TPUv4 OCS** (SIGCOMM'23): production systems
  reconfigure at *job* granularity precisely because mid-collective
  reconfiguration is dangerous. We quantify that danger — and what buying
  into it costs (10 ms-grade prediction, or slack priced at 4·s per step).
- **CASSINI** (NSDI'24): the supply side — ML traffic is periodic and
  predictable from a few profiled iterations. Pairing their achievable
  accuracy with our required accuracy is the obvious joint result (E1).
- **TSN / 802.1Qbv literature**: guard bands sized to clock error, with
  published analyses of what timing error does to scheduled windows — the
  same math one layer down the stack, and the ISPCS-native vocabulary. Our
  "err late" rule and their dynamic guard-band sizing are the same design
  space; cite it and speak it.

## G. Paper impact (when we redo Results)

- Lead Results with measured P(ε): free zone, −12±3 cliff constant across
  8× slicing, 1.0×ε late ramp, 170× asymmetry, payload-proportional ceiling.
- **Replace the closing design rule.** "Finer slicing → better prediction"
  is refuted in absolute terms. The defensible rule: *tolerance to early
  error is an engineered constant — the per-boundary slack — bought at 4·s
  per step; err late, because lateness costs 1:1 while earliness beyond s
  costs payload/r.* (Upgrade from "consistent with" to "caused by" only
  after the slack sweep.)
- σ* ≈ 8 ms (analytic, from measured P(ε)) replaces the placeholder; state
  it as testbed-relative via R/r.
- The 40/81/306 family numbers and "1.1–1.2 rounds" are dead; A1/A2 tables
  replace them.
