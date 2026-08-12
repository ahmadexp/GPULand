# 2026-08-10 — E1: predictor in the loop (the next experiment), and what the literature says σ_ε actually is

**Status: harness built and unit-tested off-box (44 tests green); predictions
pre-registered in B3 and one of them already corrected by an off-box smoke
run. Nothing run on the GPUland box yet.**

Run it with:

```bash
bash scripts/predictor.sh pass1 && python3 scripts/predictor_report.py --prefix p1
```

Everything through the 3σ U-curve measures the fabric's *tolerance*: given a
prediction error ε, what does a step cost. The x-axis has always been
synthetic — `injected` mode draws ε from a distribution we choose. The
open question the paper cannot currently answer is the other half:

> **What is σ_ε for a real predictor watching a real training loop — and
> does it land inside the win region we measured?**

This is item **E1** in the 2026-07-28 roadmap ("real predictor in the
loop"), and it is now the highest-value remaining experiment because every
other queue item refines a curve we already have, whereas this one closes
the loop from *requirement* (σ* ≈ 11 ms at s = 10, σ*_opt ≈ 253 ms) to
*achievability*. Without it the paper's design rule is conditional; with
it, it is a spec.

## A. What the literature already gives us (and it plugs straight in)

Short answer to "is the variance of training rounds known out there":
**yes, and recently, at scale — but nobody has published it as a
*predictor residual*, only as a step-time distribution.** Which means it
plugs into our model as an *upper bound* on σ_ε (a predictor can only do
better than predicting the mean), not as the answer.

### A1. The numbers

| source | scale | quantity | value |
|---|---|---|---|
| PRISM (arXiv 2510.15596) | 64K+ GPU LLM job | step time p5/p50/p95 | **18.6 / 18.8 / 19.3 s** → σ ≈ 0.21 s, **CV ≈ 1.1%** |
| PRISM | same | GEMM kernel, *temporal* variation on one GPU | **0.98 – 6.46%** |
| PRISM | same | GEMM kernel, *spatial* variation across fleet | 1.64 – 14.04% |
| PRISM | same | AllReduce p5/p50/p95 | 2.6 / 3.0 / 5.7 s (inter-node tail spans ~1 order of magnitude) |
| PRISM | — | modelling choice | each kernel = **Gaussian with (μ, σ) measured empirically** |
| ARGUS (arXiv 2606.20374) | 4096-GPU production job | iteration-time spikes > 2× expected | wasted ~23.8k GPU-h = **7% of training compute** |
| ARGUS | same | worst regressions | step time 4 s → **> 200 s** for consecutive steps |
| CASSINI (NSDI'24, arXiv 2308.00852) | 24-server testbed, 13 models | iteration time | **periodic and profilable from a few iterations** — the *learnable* component |

Two structural facts matter more than the raw magnitudes:

1. **The distribution is right-skewed.** PRISM's step-time percentiles are
   asymmetric around the median: p50 − p5 = 0.2 s, p95 − p50 = 0.5 s. Real
   jitter arrives **late**. Our measured P(ε) says lateness costs 1.0×ε and
   earliness beyond s costs payload/r (~170× asymmetry). *The real
   distribution puts its mass on the cheap side of our cost function.*
   That is a genuinely favorable — and, as far as I can find, unreported —
   alignment, and it is the empirical justification for the "err late"
   rule the paper already states on analytic grounds.
2. **The tail is late too.** ARGUS's pathologies (2×–50× step-time blowups
   from JIT stalls, fail-slow links, compute stragglers) are all
   *overruns*. In our cost model an overrun is priced 1:1 up to the +1700 ms
   crossing; it is not a collapse. What we have no published measurement
   of is a heavy **early** tail — and per the analytic model
   E[cost] ≈ oracle + ceiling·Φ((−s−μ)/σ) + late, the left tail is the only
   thing that can kill us. (This is the same gap flagged in the
   2026-07-28 critique item C8: our lognormal arm tests the mirror of its
   motivating story.)

### A2. Plugging it into our measured model

Model as fitted 2026-07-30: `E = T(s) + Φ(−s/σ)·(C_eff − T(s)) + σ/√(2π)`,
with **T(s) = 619 + 2.97·s ms**, **C_eff = 10.2 s**, **packet = 2365 ms**.

Transfer by CV (our step is ~620 ms, so CV × 620 ms = σ_ε on our axis):

| literature CV | σ_ε on our step | E at as-built **s = 10** | verdict | s = 3σ | E at 3σ | verdict |
|---|---|---|---|---|---|---|
| 1.1% (PRISM step time) | 6.8 ms | 1.33 s | **WIN 1.8×** | 20 ms | 0.70 s | WIN 3.4× |
| 3% (GEMM temporal, mid) | 18.6 ms | 3.47 s | **LOSE 1.5×** | 56 ms | 0.81 s | WIN 2.9× |
| 6.5% (GEMM temporal, max) | 40 ms | 4.50 s | **LOSE 1.9×** | 120 ms | 1.00 s | WIN 2.4× |
| 40% (hypothetical) | 253 ms | — | LOSE | 760 ms | ≈ packet | breakeven (σ*_opt) |

Three conclusions, and they are the paper's argument in three lines:

- **Production-scale jitter sits 6–40× inside the win region** — but only
  in the (σ, s) plane, not at a fixed slack. σ*_opt = 253 ms corresponds
  to a step-time CV of ~40%; nothing in the literature is remotely that
  bad in steady state.
- **At the as-built s = 10 ms the margin is approximately zero.** Only the
  most favorable published CV (whole-step, 64K GPUs, 1.1%) wins; the
  kernel-level temporal variation figures (3–6%) lose by 1.5–1.9×. This is
  exactly the U-curve's point, now stated against real numbers instead of
  swept ones.
- Therefore **the slack-sizing rule is the deliverable**, not the raw σ*.
  "Size s ≈ 3σ_ε, measure σ_ε from a few profiled iterations (CASSINI shows
  that's enough), and the fabric wins by 2.4–3.4×" is a spec an OCS
  designer can execute.

**Caveat on the transfer, stated up front:** step-time CV is an upper bound
on predictor residual σ_ε, and the two differ by whatever structure a
predictor can exploit (CASSINI's periodicity, thermal drift, LR-schedule
drift). It is also the *wrong anchor* if the controller re-anchors at each
iteration start — then only the compute-phase jitter matters, not the whole
step. That ambiguity is precisely why this must be measured, not cited.

## B. The experiment

### B0. Why the naive version is a trap

`--mode ewma` already existed and was smoke-tested. Pointing it at the
workload *as it stood* would have measured nothing: `train_loop.py` drew
`d_ms = compute_ms + sched_rng.uniform(-jitter_ms, +jitter_ms)` — **iid,
symmetric, bounded, memoryless**. Against iid noise no predictor beats the
mean, so σ̂_ε ≡ σ_jitter = 30/√3 = 17.3 ms by construction and the result
is a tautology.

**The independent variable of E1 is therefore the *structure* of the
jitter, not its magnitude.** The experiment asks: given jitter with a
realistic mix of learnable and irreducible components, how much can a
cheap online predictor remove, and what is left over.

### B1. Arms

**Jitter structure** (new `--jitter-dist` on `train_loop.py`):

| arm | model | analogue | what it tests |
|---|---|---|---|
| `iid` | uniform ±30 ms (as-built) | irreducible kernel jitter | control; σ̂_ε must equal σ_jitter — validates the ε-recovery path |
| `ar1` | AR(1), φ = 0.9, same marginal σ | thermal/DVFS drift, gradual fail-slow | predictor should recover most of σ |
| `periodic` | +200 ms every 10th step | checkpoint / eval step | **the dangerous one**: the spike step is *under*-predicted → early error → collapse (see the correction in B3) |
| `late-tail` | `--straggler-ms` expovariate on top of `iid` | production right-skew (PRISM/ARGUS) | tests that the real skew lands on the cheap side |

`--straggler-ms` already fires *after* `compute_end` and after rank 0's
announcement, so it is genuinely unpredictable-late — the right shape.

**Predictor family** (`--mode`):

| predictor | status | rationale |
|---|---|---|
| `ewma` (anchored at `iter_start`, α ∈ {0.1, 0.25, 0.5}) | exists | the baseline; only sees compute-phase jitter |
| `period` (free-running: t̂ = last t_coll + EWMA(period)) | **new** | a controller that gets no per-iteration event — errors accumulate; the pessimistic realistic case |
| `quantile` (median-of-last-k shifted to the k-th order statistic) | **new** | the "err late" rule made into a predictor; should beat EWMA on `periodic` and `late-tail` at equal slack |

**Slack.** Two passes, which is the closed loop the whole note is about:

1. **Pass 1 — diagnostic**, s = 10 (as-built) for every arm. Measures
   σ̂_ε, bias, skew, empirical P(ε < −s), and step cost.
2. **Pass 2 — the loop closes**, s = 3·σ̂_ε taken from pass 1, per arm.
   Pre-registered claim: pass-2 mean step cost matches
   `E = T(s) + Φ(−s/σ̂)(C_eff − T(s)) + σ̂/√(2π)` to within the U-curve's
   demonstrated accuracy (measured/predicted agreed to ≤3% on 5 of 9 cells).

Per-arm oracle cell for the tax line; warm throwaway per condition; seed 0;
32 MB; g = 0; same power flags as the U-curve run
(`--power-budget-w 900 --gpu-cap-w 60 --gemm-duty 0.5`).

Also pre-registered, from the same off-box run: **`period` (free-running)
is worse than anchored `ewma` on identical jitter** — σ̂ 16.3 vs 14.3 ms,
`frac_early_10ms` 0.33 vs 0.30 (n = 9/10, indicative only). The direction
is what matters: it prices how much telemetry an OCS control plane needs.

### B2. Harness — built 2026-08-10, off-box tests green (44 passed)

1. **`gpuland/jitter.py`** (new, stdlib-only so it imports in the
   containers *and* in the off-box test suite without torch): the four
   jitter models, matched on σ = jitter_ms/√3 rather than on range, so the
   arms differ in structure and nothing else. `--jitter-dist uniform`
   reproduces the pre-E1 draw bit-for-bit (pinned by a test), so every cell
   run before today still reproduces.
2. **`controller.py`** — three predictors (`ewma`, `quantile`, `period`)
   behind an `organic` flag that replaces the old `name == "ewma"` string
   checks, and a `resid` log record emitted at every `coll_start` carrying
   ε = t̂ − observed coll_start in the *same sign convention* the
   injected-error oracle injects. Log-only, on the listener thread — the flip hot path is
   untouched. `summary()` now reports mean/σ/skew/early-tail mass of ε.
3. **`perstep_penalty.py`** — the ε join prefers the injected `predict.eps_ms`
   and falls back to the measured `resid.resid_ms`, tagging which in a new
   `eps_src` column. Every downstream analysis works unmodified on organic
   cells; the column is there because the two are not interchangeable
   (injected ε is an independent variable and P(ε) is causal; measured ε is
   an output, so those rows are a joint distribution — see the docstring).
4. **`run_cells.py`** — organic arms, predictor/jitter params in the
   manifest, env-driven knobs (`JITTER_DIST`, `ALPHA`, `QUANTILE`, …) in the
   same style `SLACK_MS` already used, so one invocation = one condition.
5. **`scripts/predictor.sh`** (pass1/pass2 driver) and
   **`scripts/predictor_report.py`** (σ̂ per arm → required slack → predicted
   cost, using the 2026-07-30 constants *as constants*, so the report is a
   test of the cost model rather than a fit that cannot fail).
6. **`smoke_controller.py`** takes `--jitter-dist` too, which is what made
   the B3 correction findable without box time.

`sched_rng` is gone from `train_loop.py` — the jitter source now owns that
draw — but the shared-across-ranks property it existed for is preserved:
rank 0's announcement must be the schedule every rank executes. Per-rank
divergence stays in `rank_rng`/`--straggler-ms`, which fires *after* the
announcement and is therefore genuinely unpredictable-late.

### B3. Pre-registered predictions

- **`iid` + `ewma`:** σ̂_ε ≈ 17–19 ms against uniform ±30 (σ_jitter = 17.3;
  EWMA adds its own smoothing noise, √(1 + α/(2−α)) = 1.07× at α = 0.25, so
  the predictor is very slightly *worse* than predicting the mean — nothing
  can be better, which is the point of the arm). Bias ≈ +1 ms (GEMM spin
  overshoots its deadline by up to one sync batch). At s = 10, s/σ ≈ 0.55 →
  P(collapse) ≈ 0.29 → mean ≈ 3.5 s → **LOSES to packet**. Pass 2 at
  s = 3σ̂ ≈ 55 ms → ≈ 0.80 s → **WINS ~3×**. *Falsifier for the whole
  ε-recovery path: if σ̂_ε departs far from σ_jitter here, the join is
  wrong, not the predictor.* (Off-box smoke, n = 10: σ̂ = 14.3 ms, mean
  +0.96 — right magnitude, too few steps to hold to ±1.)
- **`ar1` + `ewma`:** residual σ̂ well below the marginal σ (EWMA tracks a
  φ = 0.9 process); predict σ̂_ε ≈ 6–9 ms → **wins at the as-built
  s = 10**. This is the arm that, if it holds, says a real controller on a
  drifting cluster needs no extra slack at all.
- **`periodic` + `ewma`:** collapses concentrate at steps **i ≡ 0 (mod P)
  — the spike steps themselves**, at ε ≈ −(spike height). Expect exactly
  1 collapse per P steps at s = 10, for any α.

  > **Correction (2026-08-10, same session).** This note first predicted
  > collapses at i ≡ 1 (mod P), reasoning that EWMA "over-predicts the step
  > after the spike → early". That is backwards: over-predicting a duration
  > puts t̂ *later* than truth, which is ε > 0 — the benign side. The
  > collapse is on the spike step itself, which no averaging predictor has
  > seen yet, so it *under*-predicts by the full spike height. Measured
  > off-box before any box time was spent (`smoke_controller.py
  > --jitter-dist periodic --jitter-period 5 --jitter-spike-ms 200`, EWMA
  > α = 0.25):
  >
  > | step | 5 | 6 | 7 | 8 | 9 | 10 |
  > |---|---|---|---|---|---|---|
  > | ε (ms) | **−195** | +45 | +45 | +29 | +20 | **−194** |
  >
  > The spike steps are ~195 ms early; the recovery steps are 20–65 ms
  > late and benign. Same arm, same danger, opposite step and opposite
  > mechanism. The `--jitter-spike-ms` help text now carries the sign
  > reasoning so this cannot silently invert again, and
  > `test_periodic_spikes_are_positive_and_on_schedule` fails if the spike
  > is ever flipped negative (which would test the benign side and prove
  > nothing).

- **`periodic` + `quantile` (q = 1.0, window ≥ P):** should remove those
  collapses entirely once one spike is in the window, at the price of
  chronic lateness of about the spike height. **Measured off-box, same
  run:** spike-step ε goes −191 (first spike, none yet seen) → −6 → +10 →
  +5 → +6, and `frac_early_10ms` falls 0.20 → **0.00**, while normal steps
  sit at +195…+208 ms. Priced against the measured curve that is a trade of
  ~1 collapse per 5 steps (≈ +2.0 s/step amortised at C_eff = 10.2 s) for a
  chronic +200 ms/step at 1:1 — **a 10× win**, and a second, independent
  demonstration of "err late": this time as a *predictor design rule*
  rather than a slack-sizing rule. That is a stronger paper claim than
  either alone, and it is the one result here that is already half-proven
  before the box is touched.
- **`late-tail`:** skew(ε) > 0, and the collapse count should be
  *unchanged* from `iid` at equal σ — because the added mass is all on the
  benign side. This is the direct test of the A1 alignment claim.
- **Global falsifier:** if σ̂_ε for any realistic arm exceeds
  σ*_opt = 253 ms, no slack saves the fabric and the paper's conclusion
  inverts. Nothing in the literature suggests this, which is why it is
  worth stating and checking rather than assuming.

### B3a. A caveat the tooling surfaced: σ̂ is the wrong statistic for a bimodal ε

Building `predictor_report.py` exposed a limit on the 3σ rule that the
swept cells could never show, because they only ever drew from unimodal
distributions. Driving the report with the measured periodic shape (1 step
in 5 at ε ≈ −195 ms, the rest benign around +30):

| | σ̂ | model P(collapse) = Φ(−s/σ̂) | **observed** P(ε < −s) | model E[cost] | actual mean |
|---|---|---|---|---|---|
| periodic + ewma, s = 10 | 87 ms | 0.455 | **0.167** | 5.0 s | 2.3 s |

The Gaussian term over-predicts collapse by 2.7× and cost by 2.2×, because
ε here is **bimodal** — a rare deep-early spike plus a tight benign cluster
— and a single σ describes neither mode. `s = 3σ̂` would buy 262 ms of slack
where ~200 ms (the spike height) is the actual requirement.

Two consequences, both now baked into the tooling rather than left to be
rediscovered:

- The report prints the **observed** `P(ε < −s)` next to the model's, so the
  discrepancy is visible on every run instead of being absorbed silently.
- The paper's slack-sizing rule must be stated as *`s ≈ 3σ` where ε is
  unimodal; otherwise size `s` to the early **quantile** you intend to
  cover*. That is the more general statement and the U-curve data still
  supports it — the ridge was always about covering the left tail, and
  Φ(−s/σ) was only ever a convenient parameterisation of that tail.

This also sharpens the `quantile` predictor's case: it does not merely
shift ε late, it **removes the bimodality at the source** (measured:
early-tail mass 0.20 → 0.00), which is what makes a σ-based slack rule
valid again downstream.

### B4. Cost

~1 s/iter × 30 iters × (4 jitter arms × 3 predictors + 4 oracles) ≈ 16
cells ≈ 10–15 min of measured time, plus warmups and fabric builds.
Comfortably one session, well inside the demonstrated power envelope.
Pass 2 is a second run of the same size.

## C. What this buys the paper

1. The x-axis stops being synthetic. "σ* ≈ 11 ms at s = 10" becomes
   "a cheap online predictor achieves σ_ε = X ms on this workload; here is
   the slack that makes it win."
2. **The joint result with CASSINI** the roadmap flagged (E1/F): they
   publish the *supply* of prediction accuracy, we publish the *demand*.
   Nobody has scored a predictor against a fabric-tolerance spec.
3. A published-numbers transfer table (A2) that lets a reader plug their
   own cluster's step-time CV into our curve — which is the form in which
   this result is actually useful to an OCS designer, and the form PRISM's
   per-kernel Gaussian (μ, σ) characterisation feeds directly.

## Sources

- PRISM: Probabilistic Runtime Insights and Scalable Performance Modeling
  for Large-Scale Distributed Training — https://arxiv.org/abs/2510.15596
- ARGUS: Production-Scale Tracing and Performance Diagnosis for over
  10,000-GPU Clusters — https://arxiv.org/abs/2606.20374
- CASSINI: Network-Aware Job Scheduling in ML Clusters (NSDI'24) —
  https://arxiv.org/abs/2308.00852
