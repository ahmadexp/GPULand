"""Arm vocabulary, and the one place the `corrupted` -> `injected` rename lives.

Renamed 2026-08-12. The old name described the *mechanism* correctly — the
oracle's true value is deliberately corrupted before the controller sees it
— but it collides badly with this repo's real data-integrity vocabulary
(`aborted` cells, the wedge / truncation cascade, the `cascade` flag), all
of which mark genuinely untrustworthy rows. A reader meeting `arm=corrupted`
in a published CSV has every reason to think those steps are suspect when
they are in fact the experiment's primary signal.

`injected` also pairs with the term already used for the other half of the
distinction: `perstep_penalty.py` tags each row's ε as **injected** (chosen
by us, so P(ε) is a causal response curve) or **measured** (a real
predictor's residual, so those rows are a joint distribution). Same word,
same meaning, both places.

Back-compatibility is not optional here: `var/runs/*/manifest.json` written
before the rename carry `"arm": "corrupted"`, and the dated lab notes record
commands using the old spelling. Both keep working — every reader goes
through `normalize_arm`, and the CLI accepts either spelling.

Stdlib only; imported by the analysis scripts, which run on the box.
"""

from __future__ import annotations

# canonical arm names
PACKET = "packet"          # arm A: no controller at all
FLOOR = "floor"            # all inter-pod pairs pinned full rate
ORACLE = "oracle"          # t̂ = the true start
INJECTED = "injected"      # t̂ = true + b + σ·Z  (the swept x-axis)
BIAS = "bias"              # injected with σ = 0: a deterministic offset
EWMA = "ewma"
QUANTILE = "quantile"
PERIOD = "period"

#: arms whose predictor is told no truth and whose ε is measured, not chosen
ORGANIC_ARMS = (EWMA, QUANTILE, PERIOD)

#: arms whose ε is chosen by us and therefore fully determines the schedule
INJECTED_ARMS = (INJECTED, BIAS)

#: retired spellings -> canonical. Read on the way in, never written out.
ARM_ALIASES = {"corrupted": INJECTED}


def normalize_arm(arm: str | None) -> str | None:
    """Canonical arm name for anything read off disk or off the CLI.

    Manifests written before 2026-08-12 say "corrupted"; this maps them to
    "injected" so old and new cells pool in one analysis without a
    migration pass over var/.
    """
    if arm is None:
        return None
    return ARM_ALIASES.get(arm, arm)
