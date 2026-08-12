# 2026-08-12 — rename: the `corrupted` arm is now `injected`

A naming decision, no new measurements. Recorded because the arm name
appears in every results CSV, every manifest and most of the earlier lab
notes, so a reader of this repo will meet both spellings.

## Why

`corrupted` described the mechanism correctly — `CorruptedOracle` takes the
workload's true collective start and deliberately corrupts it,
`t̂ = t_true + b + σ·Z`, which is how the swept x-axis is drawn. But this
repo is going to OCP TAP, and it already uses a precise vocabulary for data
that genuinely cannot be trusted:

- `aborted` — a cell cut short by the power gate; its timings are truncated
  and `is_complete()` refuses to count it.
- the **wedge** / truncation cascade — steps whose collapse is an artifact
  of a stale tc mirror rather than physics (2026-07-28).
- the `cascade` flag — a collapse that cannot be attributed to that step's
  own ε.

Three concepts about untrustworthy rows, and then a fourth column reading
`arm=corrupted` on 76% of the §7 grid — which is the experiment's *primary
signal*, the cleanest data in the file. An outside reader has every reason
to read it the other way.

`injected` also unifies the vocabulary with the E1 work two days ago:
`perstep_penalty.py` already tags each row's ε as **injected** (chosen by
us, so P(ε) is a causal response curve) or **measured** (a real predictor's
residual, so those rows are a joint distribution). Same word, same meaning,
now in both places.

## What changed

- `gpuland/arms.py` (new) — canonical arm names, `ARM_ALIASES`,
  `normalize_arm()`. The single place the rename lives.
- `controller.py` — `CorruptedOracle` → `InjectedOracle`, `name =
  "injected"`, `--mode injected`.
- `run_cells.py` — arm strings and every grid; manifests now write
  `"arm": "injected"`.
- `analyze_cells.py`, `perstep_penalty.py`, `plot_cells.py`,
  `predictor_report.py` — all normalize on read.
- `ucurve.sh`, README, docs/design.md.
- `results/perstep_32mb.csv` (1062/1404 rows) and
  `results/perstep_slack.csv` (306/846 rows) relabelled.
  **Verified as a pure string substitution**: 1368 changed lines, 0
  differing in any field but `arm`. `csk_perstep.csv` had none (the
  clock-skew cells are all `oracle`/`bias`).

## What deliberately did NOT change

- **The dated lab notes before today.** They record what the tool was
  called when the session happened; rewriting them would falsify the
  evidence trail the notes exist to be. They still contain `--mode
  corrupted` and `:corrupted:` commands.
  (The 2026-08-10 E1 proposal is the exception: it is the active spec
  for an unrun experiment and was already amended today, so its prose
  tracks the current code.)
- **Both spellings still work, which is what makes that safe.** `--mode corrupted` parses
  (argparse normalizes it), `NAME:corrupted:σ` cell specs parse, manifests
  written before today read back as `injected`, and
  `from gpuland.controller import CorruptedOracle` still resolves — the
  paper worktree's `make_slack3.py` is out of this tree and was not
  touched. Three tests pin each of those paths open
  (`test_predictors.py::test_old_manifests_still_read_as_injected`,
  `::test_cli_accepts_the_retired_mode_spelling`,
  `::test_injected_oracle_reports_the_new_name`).
- **`bias`** — also injected error (σ = 0, fixed b), but the name is
  descriptive and collides with nothing, so it stays.

No re-run is needed: `var/runs/` on the box keeps its old manifests and
reads correctly through `normalize_arm`.

44 tests green.
