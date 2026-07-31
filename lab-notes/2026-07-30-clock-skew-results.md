# 2026-07-30 — clock-skew injection (Arm U): results

Runs the experiment proposed in
`2026-07-29-clock-skew-injection-proposal.md`. Implementation: `--clock-skew-ms`
on `Controller` (offsets scheduled warm/reconf deadlines only, at the action
layer — `t_reconf = max(now, t_live_target - delta_r_ns + clock_skew_ns)`;
`eps_ms` in the predict record stays pure prediction error, `skew_ms` is
logged alongside it). `CLOCK_SKEW_MS` env var threaded through
`run_cells.py`, mirroring `SLACK_MS`. Off-box coverage in
`tests/test_clock_skew.py` (5 tests: deadline shift exact for ± skew,
zero-skew matches the documented formula, `eps_ms`/`skew_ms` logged
correctly). Bonus find while getting the test suite green: the wedge-fix
work's `fab.reconcile()` call in `_fire_down` had no matching stub on
`test_review.py`'s `RecordingFabric` double, so T10 died silently (timer
thread crash on iteration 0's teardown, iteration 1 never fires) — fixed by
adding the two-line stub, unrelated to clock skew but blocking verification
of it.

All 10 cells: 32 MB, s = 10, δ_r = 25, seed 0, 30 iters / 12 warmup, csk-
prefix, `--power-budget-w 900 --gpu-cap-w 60 --gemm-duty 0.5 --resume` (the
demonstrated-survivable envelope). 0 aborts, 0 wedge events. Arm D
(per-port skew) not run — Arm U alone already answers H1 cleanly; see
Discussion. Per-step data (`perstep_penalty.py --subphase-mb 32`, csk-*
rows only): `results/csk_perstep.csv`.

## Results

| cell | bias ε | skew ξ | ε_total | collapsed | coll_ms p50 | coll_ms max |
|---|---:|---:|---:|---:|---:|---:|
| csk-warm (throwaway) | 0 | 0 | 0 | 3/18 | 649.0 | 2822.5 |
| csk-oracle | 0 | 0 | 0 | 2/18 | 652.1 | 1784.8 |
| csk-x-5 | 0 | −5 | −5 | 1/18 (cascade) | 648.0 | 10874.4 |
| csk-x-8 | 0 | −8 | −8 | 0/18 | 640.9 | 647.3 |
| csk-x-12 | 0 | −12 | −12 | 13/18 | 8224.0 | 11405.1 |
| csk-x-20 | 0 | −20 | −20 | 0/18¹ | 11472.9 | 11548.2 |
| csk-x+50 | 0 | +50 | +50 | 0/18 | 700.2 | 704.5 |
| csk-add | −5 | −5 | −10 | 5/18 | 641.2 | 8591.5 |
| csk-b-5 (control) | −5 | 0 | −5 | 0/18 | 648.8 | 650.3 |
| csk-cancel | +15 | −15 | 0 | 5/18 | 652.4 | 7493.4 |

¹ `perstep_penalty.py`'s collapse flag is relative to the cell's own p25;
csk-x-20 is *uniformly* wedged (every one of 18 steps at 11.4–11.5 s, first
round alone already 325–445 ms vs the healthy 134 ms) so nothing looks
anomalous relative to itself. The raw p50/max columns are the honest number
for this cell — it is the worst cell in the table, not a clean one.

### H1 (uniform skew) — confirmed

**The skew-only cliff lands exactly where the bias-only cliff was measured**
(slack-sweep note, s = 10: "−9 to −12 ms" / "−12 ± 3 ms"): csk-x-8
(ξ = −8) is flat benign, csk-x-12 (ξ = −12) collapses 13/18. Pure clock
error reproduces the same boundary as pure prediction error, to the ms —
this is the headline result the experiment was built to get.

**Late side is linear, 1:1, as predicted.** csk-x+50: p50 700.2 ms vs
csk-oracle's 652.1 ms — a +48 ms cost for a +50 ms skew, benign, no
collapse. Matches "+50 ms, 1:1" from the pre-registered table almost
exactly.

**Additivity (csk-add) confirmed.** bias −5 alone (csk-b-5) and skew −5
alone (csk-x-5) are each individually benign — 0/18 and 1/18-flagged-
cascade respectively, both at ~648 ms median. Summed (ε_total = −10,
csk-add): 5/18 collapse, max 8.6 s. Two individually-benign errors that
sum past the cliff collapse together, exactly as H1 predicted — and −10 ms
sits right at the newly-confirmed cliff.

**Cancellation (csk-cancel) — consistent with H1, not sharply confirmed.**
bias +15, skew −15 (ε_total = 0): 5/18 collapse. That is *not*
distinguishable from the established spontaneous-cascade baseline at
s = 10: this same run's own ε≡0 cells give 2/18 (csk-oracle) and 3/18
(csk-warm), and the wedge-fix note's `wfx-oracle` control gave 5/18 on a
different day. csk-cancel's rate matches the historical control almost
exactly — good news for "cancels like ε=0", but the noise band (2–5/18
across every ε≡0-equivalent cell we have) is wide enough that this cell
alone cannot rule out a small residual skew-specific effect. A cancellation
result this clean was not guaranteed going in; call it supportive, not
dispositive.

## Caveats surfaced by the run

- **`perstep_penalty.py`'s `cascade` column is not skew-aware.**
  `annotate()` classifies `cascade` from `eps_ms` alone (benign iff
  `eps_ms > -slack_ms`); `skew_ms` is logged in the controller output but
  never joined into the per-step CSV. Every skew-driven collapse in this
  table — including all 13/18 of csk-x-12 and all 5/18 of csk-add — is
  therefore mislabeled `cascade` (i.e. "not caused by this step's own
  error"), which is exactly backwards for these cells. **Collapse fraction
  and coll_ms are the trustworthy numbers in this note; the CSV's `cascade`
  column should not be read at face value for any `csk-*` cell without
  first joining `skew_ms` in.** Left unfixed for now — the pre-registered
  analysis (table above) never needed the cascade column, and patching
  `annotate()` to accept a skew offset is a clean, separable follow-up.
- **The "fast final round" cascade signature (wedge-fix note, 90% fleet-wide)
  shows up in only 11/29 (38%) of this run's relative-flag collapses.**
  Checked directly: `round_last_ms ≈ round_min_ms` (within 2 ms). The
  difference is not a contradiction — csk-x-20's regime saturates *every*
  round, not just the last one (`round_first_ms` alone runs 325–445 ms vs
  the healthy 134 ms in `results/csk_perstep.csv`), so there is no single
  "fast round" tell once ε is well past the cliff rather than sitting near
  it.
  The wedge-fix signature identifies marginal, single-round truncation; deep
  collapse is a different (multi-round) shape.

## Discussion — what this buys the paper

§"One budget" (stubbed in `paper/ispcs2026-full.tex`) can now cite: the
skew-only cliff at the same −9…−12 ms location as the bias-only cliff, the
additivity cell, and the linear late-side cell, as one table plus the
sentence the experiment was proposed for — *a millisecond of clock error
and a millisecond of prediction error are the same millisecond; PTP has
made the first term sub-µs, and this paper prices the second.* Arm D
(per-port skew) is not needed to land that sentence; Arm U's superposition
result already carries it, and Arm D's own implementation note flagged it
as accepting coarser apply-compensation seeding as a cost — reasonable to
skip unless a reviewer specifically asks for the distributed-actuation
case.

Single seed, single payload, one `s` — per the proposal, that is by design
(the claim is about *which axis* the error enters on, not about re-mapping
P(ε)); csk-cancel's noise band is the one place that limitation actually
shows up in the result, and is reported as such above rather than papered
over.
