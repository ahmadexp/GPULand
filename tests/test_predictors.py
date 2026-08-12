"""Off-box tests for the E1 organic predictors and the jitter models.

2026-08-10-predictor-in-the-loop-proposal.md: with no injected error, eps
exists only as a *measured* residual, so the two things that must be pinned
down are (a) the residual is recorded with the same sign convention the
injected-error oracle injects -- positive = predicted late = benign -- and (b) an
organic predictor never sees the oracle's `sched` truth, or the whole arm is
circular.

The jitter arms are checked on their moments: they differ in structure only,
matched on sigma, which is the property that makes the arms comparable.
"""

import json
import math
import statistics
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpuland import controller as ctrlmod
from gpuland import jitter
from gpuland.controller import (Controller, DryFabric, Ewma, FreeRunning,
                                Oracle, QuantileWindow, resid_stats)

MS = 1_000_000


@pytest.fixture
def var_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ctrlmod, "VAR_DIR", tmp_path)
    return tmp_path


def make_ctrl(var_dir, name, predictor, slack_ms=0.0):
    schedule = [{(0, 1)}, {(1, 0)}]
    return Controller(DryFabric(), schedule, delta_r_ns=10 * MS, guard_ns=0,
                      predictor=predictor, ranks=1,
                      log_path=var_dir / f"{name}.jsonl",
                      slack_ns=int(slack_ms * MS), t_sub_ns=100 * MS)


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def records(ctrl, kind):
    ctrl._log.flush()
    return [r for r in read_jsonl(Path(ctrl._log.name)) if r.get("kind") == kind]


# ---------------------------------------------------------------- predictors

def test_ewma_learns_compute_duration():
    p = Ewma(alpha=0.5)
    assert p.predict(1000) is None            # no history -> must react
    p.observe(100)
    assert p.predict(1000) == 1100
    p.observe(200)                            # 0.5*200 + 0.5*100 = 150
    assert p.predict(1000) == 1150


def test_quantile_predicts_an_order_statistic_not_a_mean():
    p = QuantileWindow(q=1.0, window=4)       # window max
    for d in (100, 100, 100, 500):
        p.observe(d)
    assert p.predict(0) == 500, "q=1.0 must predict the worst recent step"
    # a mean-based predictor would sit at 200 -- the point of the arm is that
    # it deliberately does not
    assert Ewma(0.5).__class__ is not p.__class__


def test_quantile_window_forgets():
    p = QuantileWindow(q=1.0, window=2)
    p.observe(500)
    p.observe(100)
    p.observe(100)                            # 500 has aged out
    assert p.predict(0) == 100


def test_quantile_errs_late_against_a_spread():
    """The design claim: at equal history, the quantile predictor's residual
    is shifted to the benign (positive) side relative to EWMA."""
    hist = [100, 110, 90, 300, 105, 95]       # one spike, like a checkpoint
    ew, qt = Ewma(alpha=0.25), QuantileWindow(q=1.0, window=len(hist))
    for d in hist:
        ew.observe(d)
        qt.observe(d)
    truth = 100                               # the next step is a normal one
    eps_ewma = ew.predict(0) - truth
    eps_quant = qt.predict(0) - truth
    assert eps_quant > eps_ewma, "quantile must predict later than EWMA"
    assert eps_quant > 0, "quantile must land on the benign (late) side"


def test_free_running_learns_the_period_and_predicts_the_next_iteration():
    p = FreeRunning(alpha=1.0)                # alpha=1: pure last-period
    assert p.observe_coll(1000) is None       # first obs: no period yet
    assert p.observe_coll(2000) == 3000       # period 1000 -> next at 3000
    assert p.observe_coll(3000) == 4000


def test_organic_flags_are_set_consistently():
    assert not Oracle().organic
    for p in (Ewma(0.25), QuantileWindow(0.9, 10)):
        assert p.organic and p.anchored
    fr = FreeRunning(0.25)
    assert fr.organic and not fr.anchored


# ------------------------------------------------------- residual recording

def test_resid_sign_matches_the_injected_convention(var_dir):
    """eps = t_hat - t_true, so predicting LATE is positive -- the same sign
    InjectedOracle uses. A flipped sign here would silently invert the
    paper's central asymmetry claim."""
    ctrl = make_ctrl(var_dir, "sign", Ewma(alpha=1.0))
    t_iter = time.monotonic_ns() + 5_000 * MS
    ctrl.pred.observe(120 * MS)                    # believes compute = 120 ms
    ctrl.on_iter_start(0, t_iter)
    ctrl.on_coll_start(0, t_iter + 100 * MS)       # truth: 100 ms -> 20 ms LATE
    (r,) = records(ctrl, "resid")
    assert r["iter"] == 0
    assert r["resid_ms"] == pytest.approx(20.0, abs=0.01)
    assert ctrl.resid_ms[0] == pytest.approx(20.0, abs=0.01)


def test_resid_is_negative_when_the_predictor_fires_early(var_dir):
    ctrl = make_ctrl(var_dir, "early", Ewma(alpha=1.0))
    t_iter = time.monotonic_ns() + 5_000 * MS
    ctrl.pred.observe(80 * MS)
    ctrl.on_iter_start(0, t_iter)
    ctrl.on_coll_start(0, t_iter + 100 * MS)       # truth 100 -> 20 ms EARLY
    (r,) = records(ctrl, "resid")
    assert r["resid_ms"] == pytest.approx(-20.0, abs=0.01)


def test_organic_predictor_never_sees_the_sched_truth(var_dir):
    """If `sched` reached an organic predictor the arm would be circular."""
    for pred in (Ewma(0.25), QuantileWindow(0.9, 10), FreeRunning(0.25)):
        ctrl = make_ctrl(var_dir, f"sched-{pred.name}", pred)
        t_true = time.monotonic_ns() + 5_000 * MS
        ctrl.on_sched(0, t_true, t_sub_ns=100 * MS, subphases=2)
        assert "t_hat" not in ctrl._iter(0), f"{pred.name} consumed sched"
        assert ctrl.pending.get(0) in (None, [])


def test_injected_arm_still_sees_sched(var_dir):
    """Guard against the organic gate over-reaching into the swept arms."""
    ctrl = make_ctrl(var_dir, "sweep", ctrlmod.InjectedOracle(0.0, 0.0, "normal", 0))
    t_true = time.monotonic_ns() + 5_000 * MS
    ctrl.on_sched(0, t_true, t_sub_ns=100 * MS, subphases=2)
    assert ctrl._iter(0)["t_hat"] == t_true


def test_free_running_schedules_the_next_iteration_at_this_coll_start(var_dir):
    ctrl = make_ctrl(var_dir, "freerun", FreeRunning(alpha=1.0))
    base = time.monotonic_ns() + 5_000 * MS
    ctrl.on_coll_start(0, base)                    # no period yet -> reactive
    ctrl.on_coll_start(1, base + 800 * MS)         # period 800 ms known now
    nxt = ctrl.iters.get(2, {})
    assert nxt.get("t_hat") == base + 1600 * MS, "iter 2 must be pre-scheduled"
    assert ctrl.active_iter >= 2


def test_anchored_predictor_does_not_prescheduled_the_next_iteration(var_dir):
    ctrl = make_ctrl(var_dir, "anchored", Ewma(alpha=1.0))
    base = time.monotonic_ns() + 5_000 * MS
    ctrl.on_iter_start(0, base)
    ctrl.on_coll_start(0, base + 100 * MS)
    assert 1 not in ctrl.iters or "t_hat" not in ctrl.iters[1]


def test_reactive_fire_when_no_history_exists(var_dir):
    ctrl = make_ctrl(var_dir, "react", Ewma(alpha=0.5))
    ctrl.on_iter_start(0, time.monotonic_ns())
    ctrl.on_coll_start(0, time.monotonic_ns())
    modes = [r.get("mode") for r in records(ctrl, "predict")]
    assert "ewma-reactive" in modes
    assert ctrl.pred.d_ns is not None, "the reactive step must still be learned from"


# ------------------------------------------------------------ resid_stats

def test_resid_stats_drops_warmup_and_reports_sigma():
    xs = [999.0] * 5 + [-1.0, 1.0, -1.0, 1.0]
    s = resid_stats(xs, warmup=5)
    assert s["n"] == 4
    assert s["mean_ms"] == pytest.approx(0.0, abs=1e-9)
    # resid_stats rounds to 3 dp for the log record
    assert s["sigma_ms"] == pytest.approx(statistics.stdev([-1, 1, -1, 1]), abs=1e-3)


def test_resid_stats_counts_the_early_tail():
    s = resid_stats([-50.0, -11.0, 0.0, 5.0], warmup=0)
    assert s["frac_early_10ms"] == pytest.approx(0.5)


def test_resid_stats_empty_is_safe():
    assert resid_stats([], warmup=12) == {"n": 0}


# ---------------------------------------------------------------- jitter

def test_uniform_reproduces_the_pre_e1_sequence():
    """`--jitter-dist uniform` must draw exactly what the old inline
    `sched_rng.uniform(-J, J)` did, or every pre-2026-08-10 cell stops
    reproducing."""
    import random
    old = random.Random(7)
    expect = [old.uniform(-30.0, 30.0) for _ in range(20)]
    got = jitter.JitterSource("uniform", 30.0, 7).sequence(20)
    assert got == expect


def test_arms_are_matched_on_sigma_not_range():
    n = 40000
    uni = jitter.JitterSource("uniform", 30.0, 1).sequence(n)
    ar1 = jitter.JitterSource("ar1", 30.0, 2, phi=0.9).sequence(n)
    target = jitter.marginal_std_ms(30.0)          # 30/sqrt(3) = 17.32
    assert statistics.pstdev(uni) == pytest.approx(target, rel=0.05)
    assert statistics.pstdev(ar1) == pytest.approx(target, rel=0.10)


def test_ar1_is_autocorrelated_and_uniform_is_not():
    n = 20000
    for dist, lo, hi in (("ar1", 0.8, 0.98), ("uniform", -0.05, 0.05)):
        xs = jitter.JitterSource(dist, 30.0, 3, phi=0.9).sequence(n)
        mean = sum(xs) / n
        num = sum((xs[i] - mean) * (xs[i + 1] - mean) for i in range(n - 1))
        den = sum((x - mean) ** 2 for x in xs)
        assert lo < num / den < hi, f"{dist} lag-1 autocorrelation out of range"


def test_periodic_spikes_are_positive_and_on_schedule():
    """The spike must be positive: a step that runs LONG is under-predicted
    by any averaging predictor, and under-prediction is early error -- the
    side that collapses the collective. A negative spike would test the
    benign side and quietly prove nothing."""
    xs = jitter.JitterSource("periodic", 0.0, 4, period=5, spike_ms=200.0).sequence(16)
    assert [i for i, x in enumerate(xs) if x > 0] == [5, 10, 15]
    assert all(x == pytest.approx(200.0) for i, x in enumerate(xs) if i % 5 == 0 and i)
    assert xs[0] == 0.0, "step 0 must not spike (no history to mispredict yet)"


def test_none_is_deterministic():
    assert jitter.JitterSource("none", 30.0, 5).sequence(10) == [0.0] * 10


def test_seed_reproduces_every_arm():
    for dist in jitter.DISTS:
        a = jitter.JitterSource(dist, 30.0, 11).sequence(50)
        b = jitter.JitterSource(dist, 30.0, 11).sequence(50)
        assert a == b, f"{dist} is not reproducible from its seed"


def test_bad_config_is_rejected_loudly():
    with pytest.raises(ValueError):
        jitter.JitterSource("gaussian", 30.0, 0)
    with pytest.raises(ValueError):
        jitter.JitterSource("ar1", 30.0, 0, phi=1.0)
    with pytest.raises(ValueError):
        QuantileWindow(q=0.0, window=10)


def test_describe_records_what_regenerates_the_sequence():
    d = jitter.describe("periodic", 30.0, period=7, spike_ms=150.0)
    assert d["jitter_dist"] == "periodic"
    assert d["jitter_period"] == 7 and d["jitter_spike_ms"] == 150.0
    assert d["jitter_sigma_ms"] == pytest.approx(30 / math.sqrt(3), abs=0.01)


# ------------------------------------------------- the corrupted->injected rename

def test_old_manifests_still_read_as_injected():
    """Cells in var/runs written before 2026-08-12 say "corrupted". They must
    pool with new cells in one analysis rather than silently vanishing from
    every `arm == "injected"` filter."""
    from gpuland.arms import INJECTED, normalize_arm
    assert normalize_arm("corrupted") == INJECTED
    assert normalize_arm("injected") == INJECTED
    assert normalize_arm(None) is None
    for untouched in ("oracle", "packet", "floor", "bias", "ewma"):
        assert normalize_arm(untouched) == untouched


def test_cli_accepts_the_retired_mode_spelling():
    """Dated lab notes record `--mode corrupted` commands; they must still run,
    because rewriting the notes would falsify the evidence trail."""
    from gpuland.controller import main
    for spelling in ("corrupted", "injected"):
        with pytest.raises(SystemExit):      # --help exits 0 after parsing
            main(["run", "--mode", spelling, "--help"])


def test_injected_oracle_reports_the_new_name():
    from gpuland.controller import CorruptedOracle, InjectedOracle
    assert CorruptedOracle is InjectedOracle, "retired import must still resolve"
    assert InjectedOracle(0.0, 10.0, "normal", 0).name == "injected"
    assert not InjectedOracle(0.0, 10.0, "normal", 0).organic
