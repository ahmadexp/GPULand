# 2026-08-12 — rename: `--clock-skew-ms` is now `--clock-offset-ms`

A naming decision, no new measurements. Follows the same policy as the
same-day `corrupted` → `injected` rename.

## Why

ξ is a **constant phase** added to the scheduled warm/reconf deadlines
(`t_reconf = ... + clock_offset_ns`, fixed per run). PTP vocabulary —
this venue's native tongue — reserves **skew** for frequency/rate error
and uses **offset** for phase error. The code's own help text already
said "fabric-actuator clock offset"; the flag name contradicted it. The
paper's vocabulary pass (also today) made the same skew→offset
correction in prose, so code and paper now agree.

## What changed

- `controller.py`: flag `--clock-offset-ms` (primary), constructor
  kwarg/attr `clock_offset_ns`, predict-log key `offset_ms`, start-log
  key `clock_offset_ms`, docstring.
- `run_cells.py`: `CLOCK_OFFSET_MS` env knob, manifest key
  `clock_offset_ms`, passes `--clock-offset-ms`.
- `tests/test_clock_skew.py` → `tests/test_clock_offset.py`.
- README test-suite line + Arm U status entry.

## What deliberately did NOT change

- `--clock-skew-ms` still parses (argparse alias), so dated lab notes'
  commands still run. `CLOCK_SKEW_MS` env is read as a fallback.
  `test_cli_accepts_the_retired_flag_spelling` pins both open.
- Dated lab notes before today keep the old name (evidence trail).
- Old manifests/logs on the box carry `clock_skew_ms`/`skew_ms` keys;
  nothing in-repo reads those keys back, so no normalize-on-read shim
  is needed (unlike the arm rename). Committed results CSVs have no
  skew column (`csk_perstep.csv` encodes ξ in the cell name).

45 tests green (44 prior + the new alias pin).
