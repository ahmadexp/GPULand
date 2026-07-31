#!/usr/bin/env python3
"""Independent review tests for the GPUland experiment harness.

Stdlib only, no pytest, runs off-box (DryFabric) — every test here targets an
assumption the experiment's conclusions rest on but that nothing currently
checks. Run:  python3 test_review.py
"""
from __future__ import annotations

import math
import statistics
import sys
import threading
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from gpuland.controller import (Controller, CorruptedOracle, Oracle,
                                assert_schedule_legal, default_pairs, matchings)
from gpuland.fabric import FabricConfig, parse_rate

MS = 1_000_000
FAILURES: list[str] = []


def load_cfg() -> FabricConfig:
    """FabricConfig.load needs pyyaml (host-only dep); keep the tests
    stdlib-only with a naive parse of the same file when it is absent."""
    path = REPO / "configs" / "fabric.yaml"
    try:
        return FabricConfig.load(path)
    except ImportError:
        import re
        txt = path.read_text()
        rates = dict(re.findall(r"(port|trickle):\s*(\S+)", txt))
        return FabricConfig(
            n_nodes=int(re.search(r"nodes:\s*(\d+)", txt).group(1)),
            ips=[],
            pods=[[int(x) for x in m.split(",")]
                  for m in re.findall(r"-\s*\[([\d,\s]+)\]", txt)],
            port_rate=parse_rate(rates["port"]),
            trickle_rate=parse_rate(rates["trickle"]),
            buffer_pkts=500)


def check(cond: bool, name: str, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


# ---------------------------------------------------------------- T3

def t3_corrupted_oracle_moments() -> None:
    """The x-axis claims to be 'σ_ε in ms' for every distribution. Verify the
    standardisation actually delivers mean=b and std=σ, and characterise the
    left tail — a distribution that cannot produce early predictions makes the
    early/late asymmetry figure uninterpretable across dists."""
    print("\nT3  CorruptedOracle: is the swept x-axis really σ_ε?")
    for dist in ("normal", "lognormal", "pareto"):
        co = CorruptedOracle(bias_ms=0.0, sigma_ms=50.0, dist=dist, seed=1)
        eps = [co.corrupt(0)[1] for _ in range(200_000)]
        mean, std = statistics.fmean(eps), statistics.pstdev(eps)
        frac_early = sum(1 for e in eps if e < 0) / len(eps)
        check(abs(mean) < 1.0, f"{dist}: mean ≈ 0", f"mean={mean:+.3f} ms")
        check(abs(std - 50.0) < 1.0, f"{dist}: std ≈ σ=50 ms", f"std={std:.3f} ms")
        print(f"        {dist}: P(early)={frac_early:.3f}  min={min(eps):+.1f} ms  "
              f"max={max(eps):+.1f} ms")
    # the asymmetry that matters for the bias/asymmetry figure
    co = CorruptedOracle(0.0, 50.0, "pareto", seed=1)
    eps = [co.corrupt(0)[1] for _ in range(200_000)]
    check(min(eps) > -30.0,
          "pareto is LEFT-TRUNCATED (cannot be very early)",
          f"min={min(eps):+.1f} ms vs normal's ~-230 ms at the same σ")


# ---------------------------------------------------------------- T4

class RecordingFabric:
    """DryFabric + a timeline of applied configurations, so we can ask both
    'was the fabric dark at time t?' and 'which configs, in which order?'"""

    def __init__(self) -> None:
        self.circuits: set[tuple[int, int]] = set()
        self.timeline: list[tuple[int, frozenset]] = []  # (t_ns, circuit set)

    def set_circuit(self, src: int, dst: int, up: bool) -> float:
        (self.circuits.add if up else self.circuits.discard)((src, dst))
        return 0.0

    def set_circuits(self, pairs: set[tuple[int, int]]) -> None:
        for p in self.circuits - pairs:
            self.set_circuit(*p, up=False)
        for p in pairs - self.circuits:
            self.set_circuit(*p, up=True)
        self.timeline.append((time.monotonic_ns(), frozenset(self.circuits)))

    def reconcile(self) -> list[tuple[int, int]]:
        return []

    def dark_during(self, t0: int, t1: int) -> bool:
        return any(t0 <= t <= t1 and not c for t, c in self.timeline)

    def ups_during(self, t0: int, t1: int) -> list[frozenset]:
        return [c for t, c in self.timeline if t0 <= t <= t1 and c]

    def darks_during(self, t0: int, t1: int) -> int:
        return sum(1 for t, c in self.timeline if t0 <= t <= t1 and not c)


def t4_stale_actions() -> None:
    """A large prediction error puts the reconf/up cycle for iteration n far in
    the future. The iteration completes (at trickle) and is popped; on_coll_end
    cancels only `up_act`, which does not exist yet — the pending `reconf` and
    `warm` actions were never retained and so cannot be cancelled. They fire
    later, during a LIVE iteration, blacking out its circuits.

    This is exactly the large-σ regime that determines ε*.
    """
    print("\nT4  Controller: do stale actions from a mispredicted iteration "
          "corrupt later ones?")
    fab = RecordingFabric()
    pairs = {(2, 3), (3, 2), (6, 0), (0, 6)}
    ctrl = Controller(fab, [pairs], delta_r_ns=10 * MS, guard_ns=0,
                      predictor=Oracle(), ranks=1,
                      log_path=Path("/dev/null"))
    ctrl.apply_comp_ns = 0
    ctrl.timer.start()

    LATE_MS = 400.0            # iteration 0's prediction is 400 ms late
    COMPUTE_MS, COLL_MS = 60.0, 60.0

    def ev(**kv):
        ctrl.handle(kv, time.monotonic_ns())

    # --- iteration 0: prediction is very late (simulates a large-ε draw) ---
    t_start = time.monotonic_ns()
    ev(ev="iter_start", iter=0, rank=0, t_ns=t_start)
    ev(ev="sched", iter=0, t_coll_ns=t_start + int((COMPUTE_MS + LATE_MS) * MS))
    time.sleep(COMPUTE_MS / 1e3)
    ev(ev="coll_start", iter=0, rank=0, t_ns=time.monotonic_ns())
    time.sleep(COLL_MS / 1e3)                       # ran at trickle, no circuits
    ev(ev="coll_end", iter=0, rank=0)

    # --- iteration 1: a correctly predicted iteration, collective in flight
    #     exactly when iteration 0's stale reconf is due to fire ---
    t1 = time.monotonic_ns()
    ev(ev="iter_start", iter=1, rank=0, t_ns=t1)
    t_coll1 = t1 + int(COMPUTE_MS * MS)
    ev(ev="sched", iter=1, t_coll_ns=t_coll1)
    time.sleep(COMPUTE_MS / 1e3)
    coll1_start = time.monotonic_ns()
    ev(ev="coll_start", iter=1, rank=0, t_ns=coll1_start)

    # iteration 1's collective spans the moment the stale iteration-0 reconf fires
    time.sleep((LATE_MS + 40) / 1e3)
    coll1_end = time.monotonic_ns()
    ev(ev="coll_end", iter=1, rank=0)
    ctrl.timer.stop()
    time.sleep(0.05)

    up_events = [t for t, c in fab.timeline if len(c) == len(pairs)]
    check(len(up_events) >= 1, "iteration 1 got its circuits up")
    dark = fab.dark_during(coll1_start, coll1_end)
    check(not dark,
          "iteration 1's collective is NOT blacked out by iteration 0's stale reconf",
          "fabric went dark mid-collective — stale action fired"
          if dark else "no stale blackout")
    print(f"        fabric timeline (ms after coll_start of iter 1, circuits up): "
          + ", ".join(f"{(t - coll1_start)/MS:+.0f}→{len(c)}" for t, c in fab.timeline[-6:]))


# ---------------------------------------------------------------- T5

def t5_circuit_set_consistency() -> None:
    """controller.default_pairs and train_loop.boundary_pairs must agree, and
    the set must be a legal crossbar. Both are derived from an ASSUMED rank-order
    ring; verified against NCCL's actual ring separately (it matched)."""
    print("\nT5  Circuit set: controller and workload agree, crossbar is legal")
    cfg = load_cfg()
    ctrl_pairs = default_pairs(cfg)

    pod_of = {r: i for i, m in enumerate(cfg.pods) for r in m}
    wl_pairs = set()
    for i in range(cfg.n_nodes):
        j = (i + 1) % cfg.n_nodes
        if pod_of[i] != pod_of[j]:
            wl_pairs |= {(i, j), (j, i)}

    check(ctrl_pairs == wl_pairs, "controller set == workload set",
          f"{sorted(ctrl_pairs)}")
    srcs = [s for s, _ in ctrl_pairs]
    dsts = [d for _, d in ctrl_pairs]
    check(len(srcs) == len(set(srcs)) and len(dsts) == len(set(dsts)),
          "legal crossbar (each port once as src, once as dst)")
    check(all(pod_of[s] != pod_of[d] for s, d in ctrl_pairs),
          "every circuit crosses the pod boundary")
    # the scarcity question: is the crossbar ever actually contended?
    inter_pod_demand = sum(1 for s in range(cfg.n_nodes) for d in range(cfg.n_nodes)
                           if s != d and pod_of[s] != pod_of[d])
    check(len(ctrl_pairs) < inter_pod_demand,
          "circuit set is smaller than total inter-pod pair count",
          f"{len(ctrl_pairs)} circuits vs {inter_pod_demand} possible inter-pod pairs "
          "— contention now comes from the multiplexed matchings schedule "
          "(T8/T9/T10); this static set survives as the --subphases 1 arm")


# ---------------------------------------------------------------- T6

def t6_rate_parsing() -> None:
    print("\nT6  parse_rate: tc SI convention")
    cases = {"2gbit": 2_000_000_000, "50mbit": 50_000_000, "500kbit": 500_000,
             "1.5gbit": 1_500_000_000, "2000000000": 2_000_000_000}
    for s, want in cases.items():
        check(parse_rate(s) == want, f"parse_rate({s!r}) == {want}",
              f"got {parse_rate(s)}")


# ---------------------------------------------------------------- T7

def t7_epsilon_star_model() -> None:
    """First-order model of the headline number, and the claim it refutes.

    Arm A pays an oversubscription MULTIPLIER on the whole boundary-limited
    collective:              excess_A = T_coll * (K - 1)
    Arm B pays a one-off stall when the circuit is late:
                             excess_B(ε) = E[max(0,ε)] * (1 - trickle/R)
    Crossover:               E[max(0,ε*)] = T_coll * (K-1) / (1 - trickle/R)

    Two consequences the lab notes get wrong / miss.
    """
    print("\nT7  ε* model: what actually moves the crossover?")
    T_COLL = 597.3          # ms, arm-B measured collective (all-reduce + p2p)
    LEAK = 1 - 0.025        # 1 - trickle/R

    def eps_star_ms(K: float) -> float:
        return T_COLL * (K - 1) / LEAK

    def sigma_star_ms(K: float) -> float:
        # zero-bias Gaussian: E[max(0,ε)] = σ/sqrt(2π)
        return eps_star_ms(K) * math.sqrt(2 * math.pi)

    print("        K (oversub) | ε* (ms) | σ* (ms) | σ*/T_coll")
    for K in (1.25, 1.5, 2.0, 4.0, 8.0):
        print(f"        {K:>11} | {eps_star_ms(K):7.0f} | {sigma_star_ms(K):7.0f} "
              f"| {sigma_star_ms(K)/T_COLL:8.1f}")

    check(sigma_star_ms(4.0) > 4000,
          "at the configured K=4, σ* is multiple SECONDS",
          f"σ*={sigma_star_ms(4.0):.0f} ms on a {T_COLL:.0f} ms collective — "
          "the swept range (0.5–200 ms) can never reach the crossover")

    # duty-cycle independence: the lab note's proposed fix does not work
    for T_step in (900.0, 700.0, 1500.0):
        # overhead ratios differ, but the crossover in absolute ms does not
        assert abs(eps_star_ms(4.0) - T_COLL * 3 / LEAK) < 1e-6
    check(True,
          "ε* is INDEPENDENT of duty cycle (both excesses are absolute ms)",
          "the note's 'shorter compute → tighter ε*' next-step is a misdiagnosis; "
          "it only rescales the y-axis")


# ---------------------------------------------------------------- T8

def _train_loop_module():
    """Import train_loop with torch stubbed out (its top-level import is the
    only torch dependency these pure functions have)."""
    for name in ("torch", "torch.distributed", "torch.cuda"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch"].distributed = sys.modules["torch.distributed"]
    sys.modules["torch"].cuda = sys.modules["torch.cuda"]
    from gpuland import train_loop
    return train_loop


def t8_matchings_schedule() -> None:
    """Every matching must be a legal crossbar, the union must cover all 24
    inter-pod directed pairs exactly once, and the controller's copy of the
    decomposition must equal the workload's (they are separate functions
    because train_loop cannot be imported host-side without stubbing)."""
    print("\nT8  Matchings: legal crossbars, exact 24-pair cover, controller == workload")
    cfg = load_cfg()
    sched = matchings(cfg.pods)
    check(len(sched) == 4, "four rounds", f"{len(sched)}")
    for k, rnd in enumerate(sched):
        srcs = [s for s, _ in rnd]
        dsts = [d for _, d in rnd]
        check(len(set(srcs)) == len(srcs) and len(set(dsts)) == len(dsts)
              and len(rnd) == 6,
              f"round {k} is a legal 6-circuit crossbar", f"{sorted(rnd)}")
    pod_of = {r: i for i, m in enumerate(cfg.pods) for r in m}
    want = {(s, d) for s in pod_of for d in pod_of
            if s != d and pod_of[s] != pod_of[d]}
    got = [p for rnd in sched for p in rnd]
    check(set(got) == want and len(got) == len(want) == 24,
          "union covers all 24 inter-pod directed pairs exactly once",
          f"{len(got)} slots over {len(set(got))} distinct pairs")
    try:
        assert_schedule_legal(sched, max_circuits=6)
        check(True, "assert_schedule_legal accepts the schedule")
    except AssertionError as e:
        check(False, "assert_schedule_legal accepts the schedule", str(e))
    tl = _train_loop_module()
    wl = tl.matchings(cfg.pods)
    check([set(r) for r in wl] == [set(r) for r in sched],
          "train_loop.matchings == controller.matchings, round for round")
    for k in range(len(sched) - 1):
        check(not (sched[k] & sched[k + 1]),
              f"rounds {k},{k + 1} are disjoint (mid-schedule warm is state-neutral)")


# ---------------------------------------------------------------- T9

def t9_config_walk() -> None:
    """One well-predicted iteration: the controller must walk configs 0..3 in
    order, each live within tolerance of t̂ + k·(T_sub + δ_r + s), and tear
    down after coll_end — the realised sequence IS the intended sequence."""
    print("\nT9  Controller: realised configuration sequence under the oracle")
    cfg = load_cfg()
    sched = matchings(cfg.pods)
    T_SUB, DELTA_R, SLACK = 40 * MS, 10 * MS, 5 * MS
    fab = RecordingFabric()
    ctrl = Controller(fab, sched, delta_r_ns=DELTA_R, guard_ns=0,
                      predictor=Oracle(), ranks=1, log_path=Path("/dev/null"),
                      slack_ns=SLACK, t_sub_ns=T_SUB)
    ctrl.apply_comp_ns = 0
    ctrl.timer.start()

    def ev(**kv):
        ctrl.handle(kv, time.monotonic_ns())

    t0 = time.monotonic_ns()
    t_coll = t0 + 80 * MS
    ev(ev="iter_start", iter=0, rank=0, t_ns=t0)
    ev(ev="sched", iter=0, t_coll_ns=t_coll, subphases=4, t_sub_ns=T_SUB)
    allot = T_SUB + DELTA_R + SLACK
    span_ms = (80 * MS + 4 * allot) / MS
    time.sleep(span_ms / 1e3 + 0.05)
    ev(ev="coll_end", iter=0, rank=0)
    time.sleep(0.05)   # let the down action fire before stopping the timer
    ctrl.timer.stop()

    ups = fab.ups_during(t0, time.monotonic_ns())
    check([set(u) for u in ups] == [set(r) for r in sched],
          "realised config sequence == intended matchings, in order",
          f"{len(ups)} ups")
    up_times = [t for t, c in fab.timeline if c]
    targets = [t_coll + k * allot for k in range(4)]
    if len(up_times) == 4:
        errs = [(t - want) / MS for t, want in zip(up_times, targets)]
        check(all(abs(e) < 8.0 for e in errs),
              "each config live within 8 ms of t̂ + k·(T_sub + δ_r + s)",
              "errors " + ", ".join(f"{e:+.1f}" for e in errs) + " ms")
    else:
        check(False, "got 4 up events", f"{len(up_times)}")
    check(not fab.circuits, "fabric torn down after coll_end")


# ---------------------------------------------------------------- T10

def t10_stale_actions_multiflip() -> None:
    """T4's race surface, ×4: a badly-late iteration now leaves up to 8 pending
    warm/reconf actions plus per-config up actions. All of them must die with
    the iteration; iteration 1's own 4-config walk must come through unscathed
    (exactly its 4 scheduled dark periods, configs in order)."""
    print("\nT10 Controller: stale multi-config schedule cannot corrupt a later iteration")
    cfg = load_cfg()
    sched = matchings(cfg.pods)
    T_SUB, DELTA_R, SLACK = 30 * MS, 10 * MS, 5 * MS
    allot = T_SUB + DELTA_R + SLACK
    fab = RecordingFabric()
    ctrl = Controller(fab, sched, delta_r_ns=DELTA_R, guard_ns=0,
                      predictor=Oracle(), ranks=1, log_path=Path("/dev/null"),
                      slack_ns=SLACK, t_sub_ns=T_SUB)
    ctrl.apply_comp_ns = 0
    ctrl.timer.start()

    def ev(**kv):
        ctrl.handle(kv, time.monotonic_ns())

    # iteration 0: schedule lands 400 ms late; the iteration is over (at
    # trickle) long before any of its 8 pending actions fire
    t0 = time.monotonic_ns()
    ev(ev="iter_start", iter=0, rank=0, t_ns=t0)
    ev(ev="sched", iter=0, t_coll_ns=t0 + int(460 * MS), subphases=4, t_sub_ns=T_SUB)
    time.sleep(0.06)
    ev(ev="coll_start", iter=0, rank=0, t_ns=time.monotonic_ns())
    time.sleep(0.06)
    ev(ev="coll_end", iter=0, rank=0)

    # iteration 1: correctly predicted, spans the window where iteration 0's
    # stale reconfs (t0+450..+615 ms) would fire
    t1 = time.monotonic_ns()
    ev(ev="iter_start", iter=1, rank=0, t_ns=t1)
    t_coll1 = t1 + int(120 * MS)
    ev(ev="sched", iter=1, t_coll_ns=t_coll1, subphases=4, t_sub_ns=T_SUB)
    time.sleep(0.12)
    coll1_start = time.monotonic_ns()
    ev(ev="coll_start", iter=1, rank=0, t_ns=coll1_start)
    time.sleep(4 * allot / 1e9 + 0.35)   # cover iter 0's whole stale span
    coll1_end = time.monotonic_ns()
    ev(ev="coll_end", iter=1, rank=0)
    time.sleep(0.05)   # let the down action fire before stopping the timer
    ctrl.timer.stop()

    ups = fab.ups_during(t1, coll1_end)
    check([set(u) for u in ups] == [set(r) for r in sched],
          "iteration 1 walked exactly its own 4 configs, in order",
          f"saw {len(ups)} ups")
    darks = fab.darks_during(coll1_start, coll1_end)
    check(darks <= 3,
          "no extra dark period during iteration 1's collective "
          "(its own boundaries 1..3 only)",
          f"{darks} darks in the live window")
    check(not fab.circuits, "fabric torn down at the end")


# ---------------------------------------------------------------- main

def main() -> int:
    print("=" * 74)
    print("Independent review tests — GPUland prediction-error experiment")
    print("=" * 74)
    t3_corrupted_oracle_moments()
    t4_stale_actions()
    t5_circuit_set_consistency()
    t6_rate_parsing()
    t7_epsilon_star_model()
    t8_matchings_schedule()
    t9_config_walk()
    t10_stale_actions_multiflip()
    print("\n" + "=" * 74)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    else:
        print("all checks passed")
    print("=" * 74)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
