"""Off-box tests for clock-offset injection (Arm U).

2026-07-29-clock-skew-injection-proposal.md (written under the retired
"clock skew" name; the flag is --clock-offset-ms since 2026-08-12 -- xi is a
phase constant, and PTP vocabulary reserves "skew" for rate error): xi offsets the
*scheduled* warm/reconf deadlines only -- a fabric actuator whose clock runs
xi off the job's. Adding xi to the prediction would make "one budget" true by
construction, so these tests pin down that eps_ms stays pure prediction error
in the logged predict record while every timer deadline the controller
actually schedules for a cycle moves by exactly xi.
"""

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpuland import controller as ctrlmod
from gpuland.controller import Controller, InjectedOracle, DryFabric, Oracle

MS = 1_000_000


@pytest.fixture
def var_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ctrlmod, "VAR_DIR", tmp_path)
    return tmp_path


def make_ctrl(var_dir, name, clock_offset_ms=0.0, predictor=None):
    schedule = [{(0, 1)}, {(1, 0)}]
    return Controller(DryFabric(), schedule, delta_r_ns=10 * MS, guard_ns=0,
                      predictor=predictor or Oracle(), ranks=1,
                      log_path=var_dir / f"{name}.jsonl",
                      slack_ns=0, t_sub_ns=100 * MS,
                      clock_offset_ns=int(clock_offset_ms * MS))


def deadlines(ctrl, n):
    """tag -> scheduled t_ns for every warm/reconf action of iteration n."""
    return {a.tag: a.t_ns for a in ctrl.pending[n]}


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def test_reconf_and_warm_deadlines_shift_by_offset(var_dir):
    t_true = time.monotonic_ns() + 5_000 * MS  # far out: never hits the now-clamp
    base = make_ctrl(var_dir, "base")
    shifted = make_ctrl(var_dir, "shifted", clock_offset_ms=-12.0)
    with base.lock:
        base._schedule_cycle(0, base._iter(0), t_true, t_true_ns=t_true, eps_ms=0.0)
    with shifted.lock:
        shifted._schedule_cycle(0, shifted._iter(0), t_true, t_true_ns=t_true, eps_ms=0.0)
    base_d, offset_d = deadlines(base, 0), deadlines(shifted, 0)
    assert base_d.keys() == offset_d.keys() == {"warm/0.0", "reconf/0.0",
                                                "warm/0.1", "reconf/0.1"}
    for tag in base_d:
        assert offset_d[tag] - base_d[tag] == -12 * MS, tag


def test_positive_offset_also_shifts_deadlines(var_dir):
    t_true = time.monotonic_ns() + 5_000 * MS
    base = make_ctrl(var_dir, "base2")
    shifted = make_ctrl(var_dir, "shifted2", clock_offset_ms=50.0)
    with base.lock:
        base._schedule_cycle(0, base._iter(0), t_true, t_true_ns=t_true, eps_ms=0.0)
    with shifted.lock:
        shifted._schedule_cycle(0, shifted._iter(0), t_true, t_true_ns=t_true, eps_ms=0.0)
    base_d, offset_d = deadlines(base, 0), deadlines(shifted, 0)
    for tag in base_d:
        assert offset_d[tag] - base_d[tag] == 50 * MS, tag


def test_zero_offset_matches_the_documented_formula(var_dir):
    t_true = time.monotonic_ns() + 5_000 * MS
    ctrl = make_ctrl(var_dir, "zero")
    with ctrl.lock:
        ctrl._schedule_cycle(0, ctrl._iter(0), t_true, t_true_ns=t_true, eps_ms=0.0)
    d = deadlines(ctrl, 0)
    # k=0: t_live_target == t_hat (guard=0); t_reconf = t_live_target - delta_r
    assert d["reconf/0.0"] == t_true - 10 * MS
    assert d["warm/0.0"] == d["reconf/0.0"] - 25 * MS
    # k=1: allot = t_sub + delta_r + slack = 100 + 10 + 0 ms
    assert d["reconf/0.1"] == t_true + 110 * MS - 10 * MS


def test_eps_ms_unchanged_and_offset_ms_logged(var_dir):
    t_true = time.monotonic_ns() + 5_000 * MS
    pred = InjectedOracle(bias_ms=3.0, sigma_ms=0.0, dist="normal", seed=0)
    ctrl = make_ctrl(var_dir, "predict", clock_offset_ms=-12.0, predictor=pred)
    ctrl.on_sched(0, t_true)
    ctrl._log.flush()
    pr = next(r for r in read_jsonl(var_dir / "predict.jsonl") if r["kind"] == "predict")
    assert pr["eps_ms"] == 3.0        # pure prediction error, unaffected by the offset
    assert pr["offset_ms"] == -12.0     # threaded through for the analysis join


def test_offset_ms_logged_even_at_zero(var_dir):
    t_true = time.monotonic_ns() + 5_000 * MS
    ctrl = make_ctrl(var_dir, "predict0")
    ctrl.on_sched(0, t_true)
    ctrl._log.flush()
    pr = next(r for r in read_jsonl(var_dir / "predict0.jsonl") if r["kind"] == "predict")
    assert pr["offset_ms"] == 0.0


def test_cli_accepts_the_retired_flag_spelling():
    """Dated lab notes and pre-2026-08-12 commands say --clock-skew-ms; they
    must still parse, mirroring the corrupted->injected alias policy."""
    from gpuland.controller import main
    for flag in ("--clock-offset-ms", "--clock-skew-ms"):
        with pytest.raises(SystemExit):      # --help exits 0 after parsing
            main(["run", flag, "-12", "--help"])
