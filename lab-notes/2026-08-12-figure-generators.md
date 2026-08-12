# 2026-08-12 — figure generators committed; reproducibility audit of paper/data

Committed `paper/make_figdata.py` (numbers.tex, penalty.tex, penalty_*.dat)
and `paper/make_slack3.py` (slack3.tex, slack3_*.dat) as the generators of
record, closing gap A1 from paper/REVIEW.md (every data file header claimed
a generator that was never in the repo). Ran both against the CSVs at HEAD
(`results/perstep_32mb.csv`, 1404 data rows; `results/perstep_slack.csv`,
846 data rows) and diffed against the checked-in `paper/data/` files, which
were imported from `ispcs2026-full-source.zip` (commit 84eba0f) and were
built *outside* this repo. `results/csk_perstep.csv` is not consumed by
either script.

Nothing under `paper/data/` was touched — refreshing the paper's numbers to
the current CSVs is the author's call.

## What regenerates byte-identical

- `numbers.tex` — all 35 macros (constants of record, tabled in the script).
- `slack3_meas_60.dat` — measured sigma=60 dots.
- `slack3_cells_win.dat`, `slack3_cells_lose.dat` — measured cell splits.
- `slack3.tex` — 10/14 macros, including every directly-measured one:
  `\sthreePacket`=2365, `\sthreeTaxA`=619 (fit: 619.7),
  `\sthreeTaxB`=2.97 (fit: 2.971), `\sthreeNOracle`=9, `\sthreeSigBuilt`=11,
  `\sthreeSTaxKill`=587, `\sthreeSixtyBuilt`=7.5, `\sthreeSixtyWin`=1.16,
  `\sthreeNCells`=17, `\sthreeNSteps`=306.
- `penalty.tex` — 21/23 macros, including all median-based measured ones:
  `\pfloor`=540, `\poracle`=680, `\ppacket`=2365, `\pceil`=16.3,
  `\ptstep`=680.

## Mismatches (checked-in -> regenerated from HEAD CSVs)

| file | macro | checked-in | regenerated |
|---|---|---|---|
| penalty.tex | `\pnsteps` | 437 | 766 |
| penalty.tex | `\pncells` | 38 | 63 |
| slack3.tex | `\sthreeCeff` | 10.2 | 16.4 |
| slack3.tex | `\sthreeSigOpt` | 253 | 239 |
| slack3.tex | `\sthreeCoefLo` | 1.7 | 2.0 |
| slack3.tex | `\sthreeCoefHi` | 3.2 | 3.3 |

- `penalty_early.dat`: 13 bins (member sum 194) -> 19 bins (sum 532).
- `penalty_late.dat`: 11 bins (sum 107) -> 17 bins (sum 234).
- `slack3_model_60.dat`, `slack3_region.dat`, `slack3_ridge.dat`: model
  curves differ throughout (downstream of the constants below).

## Root causes

**Penalty panels: older, smaller CSV snapshot not in git.** The HEAD
`perstep_32mb.csv` is identical (modulo the corrupted->injected arm rename,
f705104) to the 2026-07-31 sync (9e8ea99); it yields 806 confound-free
steps, 766 inside the bin range, over 63 cells. The zip's 437/38 can only
come from an earlier snapshot that was never committed. The medians survive
the growth (pfloor/poracle/ppacket/pceil unchanged) but bin means and
counts do not. Internal inconsistency in the zip itself: the committed
.dat member counts sum to 301, not 437, so the old `\pnsteps` was likely
"all confound-free steps" rather than "steps binned into the panels"
(a definition drift on top of the data drift).

**slack3 model curves: stale tax intercept A~643.** Backed the constants
out of the committed `slack3_model_60.dat`: the collapse-free tail
(s >= 260, P(collapse) < 3e-5) fits T_step = 643.1 + 2.972*s ms; the HEAD
CSV's oracle cells fit 619.7 + 2.971*s (n=9). Slope unchanged; intercept
drifted ~23 ms. Note the committed `slack3.tex` publishes `\sthreeTaxA`=619
— i.e. the zip's own .tex and .dat disagree; the .tex matches HEAD, the
.dat curves do not.

**slack3 model curves: C_eff=10.2 is not a fit to the committed dots.**
The committed model's s=0 row (5.429 s) implies C_eff = 10.215 with A=643.1
(published rounded: 10.2). But the committed (and byte-identical) measured
dots give s=0 mean 8.002 s, and under the mixture model every branch
selection tried (P>=0.5/0.2/0.1/0.05/0.01/all; weighted and unweighted)
yields C_eff in 15.4–16.7 for either tax line — 10.2 is unreachable. So
10.2 was hand-set or fit to an older meas60; the committed model curve
underpredicts the committed s=0 dot (5.43 vs 8.00 s). Current fit: 16.399 s
(P>=0.1 branch, 4 dots), which moves the model's s=0 value to 8.51 s.

**Confirmed downstream:** patching the generator with (A=643.11, B=2.9719,
C_eff=10.2) reproduces `\sthreeCoefLo`=1.7 / `\sthreeCoefHi`=3.2 and the
committed model/ridge/region curves up to 0.5 ms grid-quantisation flips.
`\sthreeSigOpt`=253 matched no tested combination (old constants give 268,
A=619.7 with C=10.2 gives 273, current fit gives 239) — provenance unknown.

## Script fixes (values unaffected; outputs re-verified byte-identical)

- make_figdata.py: removed unused `import math`.
- make_slack3.py: module docstring claimed C_eff is fit "over the
  recovered+transition branch"; the code (correctly) fits the
  collapse-dominated branch (P >= 0.1) — docstring corrected.
- make_slack3.py: accept the pre-rename `corrupted` arm spelling so
  historical CSV snapshots regenerate (previously died in a bare
  ZeroDivisionError), and raise a clear error when no sigma=60 dot has
  P(collapse) >= 0.1. Regenerating from the 9e8ea99 CSV snapshot now
  succeeds and is byte-identical to HEAD output (the rename is the only
  CSV change since 2026-07-31).

Both scripts are stdlib-only (argparse/csv/math/statistics/collections/
pathlib) per CLAUDE.md.

## Addendum (same day): author adopted regenerated slack3 values

Decision: use the generator's output as the values of record. Ran
`make_slack3.py --out paper/data`, refreshing `slack3.tex` +
`slack3_model_60.dat` / `region` / `ridge`. Changes:

- `\sthreeCeff` 10.2 → **16.4 s** (now the actual collapse-branch fit;
  consistent with `\pceil` = 16.3 s)
- `\sthreeSigOpt` 253 → **239 ms** (the old 253 matched no tested
  provenance)
- `\sthreeCoefLo/Hi` 1.7/3.2 → **2.0/3.3**

Measured dots (`meas_60`, `cells_win`, `cells_lose`) unchanged
(byte-identical before and after). Prose impact: the "~30×" extension
claim now recomputes as 239/8 = 29.9 (tighter than 253/8 = 31.6); the
fig caption's "from measured pieces (C_eff)" statement is now true
(16.4 is fitted, 10.2 was hand-set). Paper recompiles clean.
