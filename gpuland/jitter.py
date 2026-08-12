"""Compute-phase jitter models — the *structure* of the noise a predictor
must live with (E1, lab-notes/2026-08-10-predictor-in-the-loop-proposal.md).

The as-built workload drew D_i from `uniform(-J, +J)`: iid, symmetric,
bounded, memoryless. Against iid noise no predictor beats the mean, so an
organic-predictor cell run against it measures σ_ε ≡ σ_jitter *by
construction* and answers nothing. E1's independent variable is therefore
the jitter's structure, not its magnitude:

  none      D_i = compute_ms exactly. Control: any residual is the harness
            (GEMM spin overshoot, event-path latency), not the predictor.
  uniform   as-built. The iid floor — every predictor ties here.
  ar1       x_i = φ·x_{i-1} + √(1-φ²)·σ·N(0,1). Thermal / DVFS / gradual
            fail-slow drift: autocorrelated, so a tracking predictor wins.
  periodic  uniform base + a fixed spike every P steps. Checkpoint or eval
            step. The dangerous arm: the spike step itself is *under*-
            predicted by any averaging predictor, and under-prediction is
            early error, which is the side that collapses the collective.

**Every arm is matched on σ, not on range.** A uniform ±J has std J/√3, so
the ar1 and periodic arms take σ = J/√3 as their marginal/base std. Without
this the arms differ in two variables at once and no comparison is clean.

The sequence is drawn from the *shared* per-run RNG (identical on every
rank — train_loop's `sched_rng`), because rank 0's announcement has to be
the schedule every rank actually executes. Per-rank divergence belongs in
`--straggler-ms`, which fires after the announcement and is genuinely
unpredictable-late.

Stdlib only (runs inside the containers, and importable off-box without
torch so the unit suite can check the moments).
"""

from __future__ import annotations

import math
import random

DISTS = ("none", "uniform", "ar1", "periodic")


def marginal_std_ms(jitter_ms: float) -> float:
    """The std a uniform ±jitter_ms has — the common σ every arm matches."""
    return jitter_ms / math.sqrt(3.0)


class JitterSource:
    """Per-iteration deviation (ms) added to the nominal compute duration.

    Deterministic given (dist, jitter_ms, seed, ...): the same seed
    reproduces the same sequence on every rank and across the two passes of
    the experiment, which is what makes pass 2's re-sized slack a
    controlled comparison rather than a fresh draw.
    """

    def __init__(self, dist: str, jitter_ms: float, seed: int, *,
                 phi: float = 0.9, period: int = 10, spike_ms: float = 200.0):
        if dist not in DISTS:
            raise ValueError(f"unknown jitter dist {dist!r} (want one of {DISTS})")
        if not 0.0 <= phi < 1.0:
            raise ValueError(f"--jitter-phi must be in [0, 1), got {phi}")
        self.dist = dist
        self.jitter_ms = jitter_ms
        self.sigma_ms = marginal_std_ms(jitter_ms)
        self.phi = phi
        self.period = max(1, period)
        self.spike_ms = spike_ms
        self.rng = random.Random(seed)
        self._x = 0.0          # ar1 state
        self._i = 0            # iteration counter (periodic phase)

    def next(self) -> float:
        i, self._i = self._i, self._i + 1
        if self.dist == "none":
            return 0.0
        if self.dist == "uniform":
            return self.rng.uniform(-self.jitter_ms, self.jitter_ms)
        if self.dist == "ar1":
            # innovation scaled so the *marginal* std stays sigma_ms — the
            # arm differs from `uniform` in autocorrelation only
            self._x = (self.phi * self._x
                       + math.sqrt(1.0 - self.phi ** 2) * self.rng.gauss(0.0, self.sigma_ms))
            return self._x
        # periodic: iid base + a deterministic spike on every P-th step.
        # The spike is POSITIVE (the step runs long, as a checkpoint or eval
        # step does). An averaging predictor has not seen it when it fires,
        # so it under-predicts that step's duration -> t_hat lands EARLY ->
        # the schedule tears the circuit down mid-transfer. The step *after*
        # the spike is over-predicted -> late -> benign, 1:1. That asymmetry
        # is the whole point of the arm.
        base = self.rng.uniform(-self.jitter_ms, self.jitter_ms)
        spike = self.spike_ms if (i > 0 and i % self.period == 0) else 0.0
        return base + spike

    def sequence(self, n: int) -> list[float]:
        """The next n deviations (for tests, manifests and dry-run plots)."""
        return [self.next() for _ in range(n)]


def describe(dist: str, jitter_ms: float, *, phi: float = 0.9,
             period: int = 10, spike_ms: float = 200.0) -> dict:
    """Manifest record: what a reader needs to regenerate the sequence."""
    d = {"jitter_dist": dist, "jitter_ms": jitter_ms,
         "jitter_sigma_ms": round(marginal_std_ms(jitter_ms), 3)}
    if dist == "ar1":
        d["jitter_phi"] = phi
    elif dist == "periodic":
        d["jitter_period"] = period
        d["jitter_spike_ms"] = spike_ms
    elif dist == "none":
        d["jitter_sigma_ms"] = 0.0
    return d
