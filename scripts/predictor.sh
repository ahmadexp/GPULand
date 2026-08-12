#!/bin/bash
# E1 — predictor in the loop (lab-notes/2026-08-10-predictor-in-the-loop-proposal.md).
#
# Measures the ACHIEVED prediction error of real online predictors against
# jitter of known structure, then re-sizes the slack to what was measured and
# checks the win. Two passes:
#
#   bash scripts/predictor.sh pass1     # diagnostic at the as-built s = 10 ms
#   python3 scripts/predictor_report.py # -> sigma_hat per arm, and s = 3*sigma
#   bash scripts/predictor.sh pass2     # re-run at the sized slack
#
# Pass 2 is NOT a fresh draw: the jitter sequence is seeded, so the same
# workload is replayed against a different slack. Differences are causally
# attributable to s (the CRN argument that was correct for the U-curve's s
# axis and wrong for the sigma axis -- see 2026-07-28 finding B5).
#
# Env knobs (read by run_cells.py): SLACK_MS JITTER_DIST JITTER_MS
# STRAGGLER_MS ALPHA QUANTILE WINDOW ITERS WARMUP.
set -u
cd ~/ocs-testbed/gpuland

# Mitigation flags identical to the resumed full sweep and the U-curve run,
# so the tax line and C_eff carry over without re-fitting.
POWER_FLAGS="--power-budget-w 900 --gpu-cap-w 60 --gemm-duty 0.5"

run() {   # run <slack_ms> <jitter_dist> <cell specs...>
  local s=$1 jd=$2; shift 2
  SLACK_MS="$s" JITTER_DIST="$jd" JITTER_MS="${JITTER_MS:-30}" \
  STRAGGLER_MS="${STRAGGLER_MS:-0}" ALPHA="${ALPHA:-0.25}" \
  QUANTILE="${QUANTILE:-0.9}" WINDOW="${WINDOW:-10}" \
    python3 scripts/run_cells.py cell "$@" $POWER_FLAGS --resume \
    || echo "PREDICTOR-FAIL s=$s jitter=$jd"
}

# One warm throwaway per (slack, jitter) condition: the first cell after a
# fabric build carries a build transient (2026-07-28 critique C6), and an
# organic predictor additionally needs its history primed.
arms() {  # arms <tag> <slack> <jitter_dist>
  local tag=$1 s=$2 jd=$3
  run "$s" "$jd" \
      "${tag}-warm:oracle:-" \
      "${tag}-oracle:oracle:-" \
      "${tag}-ewma:ewma:${jd}" \
      "${tag}-quant:quantile:${jd}" \
      "${tag}-period:period:${jd}"
}

case "${1:-pass1}" in

pass1)
  # Diagnostic: every jitter structure x every predictor, at the as-built
  # slack. 4 conditions x 5 cells = 20 cells, ~20 min.
  #
  # `none` is the harness control: with deterministic compute the residual
  # is GEMM spin overshoot + event-path latency only, so any sigma_hat above
  # ~2 ms here is instrumentation, not prediction error, and must be
  # subtracted from the other arms before they are believed.
  arms p1none 10 none
  arms p1unif 10 uniform      # iid floor: no predictor can beat the mean
  arms p1ar1  10 ar1          # autocorrelated: tracking should win
  arms p1per  10 periodic     # checkpoint spike: the collapsing arm
  # Right-skewed late tail on top of the iid floor (PRISM/ARGUS shape).
  # Same sigma as p1unif, mass moved to the benign side -- collapse count
  # should NOT rise, which is the direct test of the asymmetry alignment.
  STRAGGLER_MS=40 arms p1late 10 uniform
  echo PREDICTOR-PASS1-DONE
  ;;

pass2)
  # Slack sized to the MEASURED sigma. Fill these from predictor_report.py
  # (they are deliberately not computed here -- pass 2 is a pre-registered
  # test of a number pass 1 produced, so that number gets written down).
  : "${S_UNIF:?set S_UNIF to 3*sigma_hat(p1unif-ewma) from predictor_report.py}"
  : "${S_AR1:?set S_AR1 to 3*sigma_hat(p1ar1-ewma)}"
  : "${S_PER:?set S_PER to 3*sigma_hat(p1per-ewma)}"
  arms p2unif "$S_UNIF" uniform
  arms p2ar1  "$S_AR1"  ar1
  arms p2per  "$S_PER"  periodic
  echo PREDICTOR-PASS2-DONE
  ;;

*)
  echo "usage: predictor.sh [pass1|pass2]" >&2; exit 2 ;;
esac
