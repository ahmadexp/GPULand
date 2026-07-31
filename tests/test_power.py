#!/usr/bin/env python3
"""Tests for the power guardrails in run_cells.py + powerwatch.py.

Stdlib only, runs off-box (no /sys, no nvidia-smi, no GPUs) — which is the
point: this logic can abort a real sweep cell, and the box it protects is the
one place it cannot be safely debugged. Run:  python3 tests/test_power.py

powerwatch's own parsers are covered by `powerwatch.py selftest`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import run_cells as rc   # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


def write_log(path: Path, watts: list[float], cpu_c: float = 50.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(
        json.dumps({"t": float(i), "wall": "x", "est_ac_w": w, "gpu_w": w * 0.6,
                    "cpu_c": cpu_c, "cpu_w_src": "rapl", "gpus": []}) + "\n"
        for i, w in enumerate(watts)))


def test_budget_plan() -> None:
    print("plan_for_budget:")
    hi = rc.plan_for_budget(900)
    check("generous budget -> full duty", hi["gemm_duty"] == 1.0 and hi["feasible"])
    check("cap never exceeds the T4 maximum", hi["gpu_cap_w"] <= rc.T4_MAX_CAP_W)

    mid = rc.plan_for_budget(700)
    check("tighter budget -> lower duty", 0.05 < mid["gemm_duty"] < 1.0)
    check("cap never below the T4 floor", mid["gpu_cap_w"] >= rc.T4_MIN_CAP_W,
          f"got {mid['gpu_cap_w']}")

    check("duty is monotone in the budget",
          rc.plan_for_budget(620)["gemm_duty"] <= mid["gemm_duty"] <= hi["gemm_duty"])

    lo = rc.plan_for_budget(400)
    check("impossible budget is flagged, not silently clamped",
          lo["feasible"] is False and "note" in lo)

    # The plan must actually fit the budget it was derived from: an optimistic
    # planner would hand back settings that trip the runtime abort every cell.
    for b in (650, 700, 800, 900):
        p = rc.plan_for_budget(b)
        gpu = 7 * (rc.T4_IDLE_W + p["gemm_duty"] * (p["gpu_cap_w"] - rc.T4_IDLE_W))
        ac = (gpu + rc.CPU_ASSUMED_W + rc.BASELINE_DC_W) / rc.PSU_EFF
        check(f"plan for {b} W predicts {ac:.0f} W <= budget", ac <= b + 1,
              f"predicted {ac:.0f}")


def test_tail_power() -> None:
    print("tail_power:")
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "c.jsonl"
        check("missing file -> empty", rc.tail_power(log) == [])
        write_log(log, [300 + i for i in range(50)])
        t = rc.tail_power(log, 3)
        check("returns the last n", [r["est_ac_w"] for r in t] == [347, 348, 349])
        # A hard cut leaves a half-written line; it must not poison the tail.
        with log.open("a") as f:
            f.write('{"t": 50, "est_ac_w": 3')
        t = rc.tail_power(log, 3)
        check("torn last line skipped", len(t) == 2 and t[-1]["est_ac_w"] == 349)
        # Larger than the 8 KiB tail read: must still parse, not crash.
        write_log(log, [500.0] * 5000)
        check("big log tails cleanly", len(rc.tail_power(log, 4)) == 4)


def test_power_summary() -> None:
    print("power_summary:")
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "c.jsonl"
        write_log(log, [300, 700, 320, 310])
        s = rc.power_summary(log)
        check("max", s["est_ac_w_max"] == 700)
        check("largest step captured", s["est_ac_w_max_step"] == 400)
        check("sample count", s["samples"] == 4)
        check("model constants recorded", s["model"]["psu_eff"] == rc.PSU_EFF)
        check("empty log -> None", rc.power_summary(Path(td) / "nope.jsonl") is None)


def test_abort_on_budget() -> None:
    """The rule that can kill a cell: sustained over-budget, not one spike."""
    print("run_watched power abort:")
    saved = rc.POWER_BUDGET_W
    try:
        rc.POWER_BUDGET_W = 600.0
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "c.jsonl"

            write_log(log, [400, 900, 400, 400, 400])   # one spike, then fine
            t0 = time.monotonic()
            rc_, _, _, reason = rc.run_watched(["sleep", "5"], cwd=td, pw_log=log)
            check("single spike does not abort", reason is None and rc_ == 0)
            check("workload ran to completion", time.monotonic() - t0 >= 4.5)

            write_log(log, [700, 700, 700])             # sustained
            rc_, _, _, reason = rc.run_watched(["sleep", "60"], cwd=td, pw_log=log)
            check("sustained over-budget aborts", reason is not None and rc_ == -9)
            check("reason names power, not thermal",
                  "POWER" in (reason or ""), reason or "")

            write_log(log, [700, 700, 700])
            rc.POWER_BUDGET_W = None
            rc_, _, _, reason = rc.run_watched(["sleep", "3"], cwd=td, pw_log=log)
            check("no budget set -> no abort", reason is None and rc_ == 0)
    finally:
        rc.POWER_BUDGET_W = saved


def test_resume() -> None:
    print("is_complete / resume:")
    saved = rc.REPO
    with tempfile.TemporaryDirectory() as td:
        rc.REPO = Path(td)
        try:
            d = Path(td) / "var" / "runs" / "cellA"
            d.mkdir(parents=True)
            check("no manifest -> not complete", rc.is_complete("cellA") is False)
            (d / "manifest.json").write_text(json.dumps({"cell": "cellA", "aborted": None}))
            check("clean manifest -> complete", rc.is_complete("cellA") is True)
            (d / "manifest.json").write_text(json.dumps(
                {"cell": "cellA", "aborted": "POWER: est 700 W AC > budget 600 W"}))
            check("aborted cell must be re-run", rc.is_complete("cellA") is False)
            (d / "manifest.json").write_text("{truncated")
            check("corrupt manifest -> re-run", rc.is_complete("cellA") is False)
        finally:
            rc.REPO = saved


def test_powerwatch_selftest() -> None:
    print("powerwatch selftest:")
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "powerwatch.py"),
                        "selftest"], capture_output=True, text=True)
    check("powerwatch parsers pass", p.returncode == 0, p.stdout[-300:])


def main() -> int:
    for fn in (test_budget_plan, test_tail_power, test_power_summary,
               test_abort_on_budget, test_resume, test_powerwatch_selftest):
        fn()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: " + ", ".join(FAILURES))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
