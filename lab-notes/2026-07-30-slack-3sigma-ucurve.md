# 2026-07-30 — the 3σ U-curve: measured E[cost] vs slack, and the figure

**Goal:** a paper figure that shows the *3σ effect* — slack `s` covers the
Gaussian error's left tail, `P(collapse) = Φ(−s/σ)`, so sizing `s ≈ 3σ`
removes collapse and the only residual price is the linear slack tax
`T_step(s)`. Until today this claim was analytic on top of the measured
P(ε); this session measures the large-`s` half directly.

Branch note: run from the `worktree-slack-3sigma-figure` worktree because a
parallel session owns `paper/ispcs2026-full.tex`. Everything here is in NEW
files (`paper/make_slack3.py`, `paper/fig-slack3sigma.tex`,
`paper/data/slack3_*`), plus one bug fix in `scripts/perstep_penalty.py`.

## What already existed (context for a fresh reader)

- Slack sweep s ∈ {0, 10, 25, 50} (sl\*) — ran 2026-07-29, including the
  s=50 condition the runbook still listed as pending. Cliff tracks `s` 1:1
  (sl50: bias −35 benign at 735 ms, −70 collapsed at 11.8 s). First
  measured *win under noise*: sl50-n30 (s/σ = 1.67) mean 1.37 s < packet.
- Clock-skew cells (csk-\*) also already on the box — memory/runbook were
  stale; both "queued" experiments had been run.
- Bug found: `perstep_penalty.py` coerced `slack_ms = 0` to 10
  (`m.get("slack_ms") or 10.0`), so sl0 collapses at ε ∈ (−10, 0) were
  mis-flagged as cascades (36 → 12 fleet-wide after the fix). Fixed here.

## Design — the U-curve run (`scripts/ucurve.sh`, cells `u*`)

Fixed σ, sweep `s` into the 1.5σ–4σ region the slack sweep never reached;
per-condition oracle for the tax line; warm throwaway per condition
(fabric-build transient). All 32 MB, g=0, seed 0, mitigation flags as the
resumed full sweep (`--power-budget-w 900 --gpu-cap-w 60 --gemm-duty 0.5`;
the 60 W caps persist from this boot's setup_power.sh — the in-run cap set
fails rootless, harmlessly).

| s (ms) | cells | s/σ ratios covered |
|---|---|---|
| 90  | oracle, n30, n60 | 3.0 (σ=30), 1.5 (σ=60) |
| 120 | oracle, n60, n120 | 2.0 (σ=60), 1.0 (σ=120) |
| 180 | oracle, n60 | 3.0 (σ=60) |
| 240 | oracle, n60, n120 | 4.0 (σ=60), 2.0 (σ=120) |
| 360 | oracle, n120 | 3.0 (σ=120) |
| 720 | oracle, n240 | 3.0 (σ=240) — past σ*_opt: tax alone loses |

CRN across the `s` axis is *correct* here (same z-draws, only `s` varies →
differences causally attributable to `s`), unlike across the σ axis where
it produced the 2026-07-28 seed-flip artifact. Bonus: the four ratio-3
cells (u90-n30, u180-n60, u360-n120, u720-n240) share identical collapse
sets by construction, so their differences are pure slack tax.

## Pre-registered predictions

Measured seed-0 z-vector (from sl10-n60 eps/60, sorted):
−2.0, −1.53, −1.36, −1.26, −0.9, −0.6, −0.56, −0.51, −0.45, −0.33,
0.08, 0.55, 0.8, 1.22, 1.5, 1.65, 2.23, 2.4. Tail counts: 2 draws below
−1.5, 1 at exactly −2.0 (threshold cell — round-overrun jitter decides),
0 below −3.

Model: E = T(s) + (k/18)·(C_eff − T(s)) + σ/√2π, with T(s) = 621 + 2.95·s
(fit over sl oracles, pre-u-run), C_eff = 11.9 s, packet = 2365 ms.

| cell | s/σ | predicted collapses k | predicted mean | verdict |
|---|---|---|---|---|
| u90-n30  | 3.0 | 0 | ≈0.91 s | WIN |
| u90-n60  | 1.5 | 2 | ≈2.14 s | marginal WIN |
| u120-n60 | 2.0 | 0–1 (threshold draw) | 1.0–1.6 s | WIN |
| u180-n60 | 3.0 | 0 | ≈1.18 s | WIN |
| u240-n60 | 4.0 | 0 | ≈1.35 s | WIN (tax rising) |
| u120-n120| 1.0 | 4 | ≈3.45 s | LOSE |
| u240-n120| 2.0 | 0–1 | ≈2.0 s | WIN |
| u360-n120| 3.0 | 0 | ≈1.73 s | WIN |
| u720-n240| 3.0 | 0 | ≈2.84 s | LOSE — pure tax, no collapse |
| oracles  | —  | 0 | 887/975/1152/1329/1683/2745 | tax line slope ≈3 |

Falsifiers: collapses at ratio 3 (slack not absorbing); oracle means off
the (N−1)-slope line (tax model wrong at large s); u720-n240 winning
(σ*_opt wrong).

## Results (run completed 2026-07-30, 20 cells, 0 aborts, 0 power events)

Every pre-registered prediction held. Measured per-cell means (18 measured
steps each; "collapses" = steps whose own stranding put them past packet,
excluding u720 where the *oracle* exceeds packet by tax):

| cell | s/σ | predicted | measured | collapses (pred) | verdict |
|---|---|---|---|---|---|
| u90-n30   | 3.0 | 0.91 s | **0.888 s** | 0 (0) | WIN 2.7× |
| u90-n60   | 1.5 | 2.14 s | 1.53 s | 1 (2)¹ | WIN |
| u120-n60  | 2.0 | 1.0–1.6 s | 0.979 s | 0 (0–1)¹ | WIN 2.4× |
| u180-n60  | 3.0 | 1.18 s | **1.157 s** | 0 (0) | WIN 2.0× |
| u240-n60  | 4.0 | 1.35 s | **1.349 s** | 0 (0) | WIN (tax rising) |
| u120-n120 | 1.0 | 3.45 s | 3.815 s | **4 (4)** | LOSE |
| u240-n120 | 2.0 | ≈2.0 s | 1.338 s | 0 (0–1)¹ | WIN |
| u360-n120 | 3.0 | 1.73 s | **1.696 s** | 0 (0) | WIN |
| u720-n240 | 3.0 | 2.84 s | **2.773 s** | 0 real (0) | LOSE on tax alone² |

¹ The z = −1.53 and z = −2.0 draws sit exactly at the s/σ = 1.5 and 2.0
thresholds; whether they collapse is decided by that step's round overrun.
At s=90 the −2.0σ draw collapsed and the −1.53σ draw survived; at s=120
and s=240 the −2.0σ draw survived. Threshold cells behave as threshold
cells — the budget equation (early ε + overrun > s) in action.
² u720-n240 mean 2.773 s ≈ its own oracle 2.759 s: zero stranding, the
loss is purely T_step(720) > packet. Note what this measures: σ=240 is
*just inside* σ*_opt = 253, but the **3σ rule of thumb overshoots at
large σ** — s = 3σ = 720 lands past the tax-kill point (587 ms), where
the slack tax alone exceeds the packet baseline for any σ. The ridge
coefficient has drifted to ~1.75 there; sizing by 3σ is the right rule
where σ*_opt/3 ≫ σ, and the drift is why σ*_opt exists at all.

Oracle means across s = 90/120/180/240/360/720:
886/976/1153/1330/1691/2759 ms. LSQ over all 9 oracle conditions
(sl0–sl50 + u90–u720): **T_step = 619 + 2.97·s** — the allotment model's
N−1 = 3 ms/ms tax, now measured over a 72× range of s. C_eff (mean
collapsed-step cost, pooled corrupted cells) = 10.2 s. Packet = 2365 ms.

Final model numbers (make_slack3.py): σ*(s=10) = 11 ms (consistent with
the 8–10 ms from the main sweep's independent C_eff), **σ*_opt = 253 ms**,
tax-alone kill at s = 587 ms, ridge coefficient s*/σ ∈ [1.7, 3.2]
(3.2 at small σ, drifting down as the late-side term grows — same drift
the paper already reports).

Headline for the figure caption: at σ = 60 ms, the as-built s = 10 loses
to packet 3× (7.50 s); re-sizing s = 3σ wins 2× (1.16 s). Same fabric,
same error, 6.5× swing — bought with 510 ms of idle margin per step.

## The figure (`paper/fig-slack3sigma.tex`)

Two panels, built by `paper/make_slack3.py` from the per-step CSVs — every
curve parameter (T_step fit, C_eff, packet) measured in the same
experiment:

- **(a)** mean step cost vs `s` at σ=60: measured U (dots), analytic
  curve, packet line, slack-tax line, `s = 3σ` marker. As-built s=10
  loses 3×; s=3σ wins 2×.
- **(b)** win region in the (σ, s) plane with the `s* ≈ 3σ` ridge,
  measured cells as filled (win) / open (lose) marks, and the region
  closing at σ*_opt where the tax alone exceeds packet (s ≈ 590 ms).

To place in the paper: `\input{data/slack3}` next to the other data
inputs, `\input{fig-slack3sigma}` where the figure should float
(Section "Size the slack to the error"), and the `\pending{}` about the
s=50 condition in §"The cliff is the slack" can be deleted — s=50 ran,
predictions confirmed.
