# Sweep grid + analysis fixes, found by dry-running the analysis on synthetic cells

**Date:** 2026-07-28
**Status:** applied to `scripts/run_cells.py` and `scripts/analyze_cells.py`; not yet exercised on real cells (box was down).
**Why this session happened:** building the ISPCS abstract's figure required
running the *whole* reduction path end to end. Rather than hand-draw a
placeholder curve, the companion repo's `paper/make_figdata.py` emits a
synthetic CSV in the exact schema `analyze_cells.py` produces, which turned
the figure work into a dry run of the sweep. Two bugs fell out — both would
have survived a clean overnight grid and produced a meaningless family panel.

## 1. `excess` was computed against one global floor

`analyze_cells.py` averaged every `arm == "floor"` cell into a single number.
The T_sub family sweeps `subphase_mb`, so an 8 MB cell (collective ≈ 135 ms)
was being differenced against the 32 MB floor (≈ 540 ms) and came out
**negative**. Fixed: floors keyed on `subphase_mb`, with a stderr warning
naming any payload that has no floor cell — silence here is what let it hide.

## 2. The family axis was swept in fixed ms

`grid_full` used σ ∈ {100, 200, 400, 800} ms for every payload. But the whole
point of the family is that ε\* scales *with* T_sub, so at 8 MB
(T_sub = 34 ms) that grid starts a factor ~3 above the crossover and never
brackets it — the curve would have been four points, all past the knee.
Fixed: σ = ratio · T_sub for ratio ∈ {0.25, 0.5, 1, 2, 4}, and each family
payload now gets its **own floor and packet cell** (the other half of §1 —
the packet line each payload is compared against is also payload-dependent).

## 3. Cost

129 cells for 3 seeds, ≈ 2 h, up from ~105 cells / ~1 h. The extra hour is
what turns a single crossover number into the ε\* ∝ T_sub law, which is the
transferable result.

## Not changed

The knee-vs-serialization question (plan §2 vs §11) is untouched here — C1
still decides it, and it still has not run. Nothing in this session is
evidence about the physics; it is plumbing that had to be right before the
physics could be read off.

Companion write-up, with the draft itself and the placeholder model:
`ocs-experiments/lab-notes/2026-07-28-ispcs-abstract-draft.md`.
