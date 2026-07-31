#!/usr/bin/env python3
"""GPUland circuit controller — the predictive brain of arm B.

The fabric (`fabric.py`) provides one primitive: flip a per-pair HTB leaf
between trickle and full rate (~1 ms effective, calibrated 2026-07-27).
This daemon decides *when* to flip. It listens for UDP timing events from
the workload, forms a prediction t̂ of the next collective's start, and
walks an ordered list of circuit *configurations* (the bipartite
round-robin matchings of the workload's all-to-all) open-loop from that
single prediction. With per-round allotment A = T_sub + δ_r + s (s = slack,
an early-error absorption buffer at every boundary — without it the
schedule cuts a δ_r tail off every round and even the oracle pays the
trickle drain, see the Option A plan §11.3):

    t̂ - g + k·A - δ_r   reconf k: all circuits -> trickle (dark; a real
                         OCS is dark while its crossbar moves)
    t̂ - g + k·A         configuration k live at full rate
    ...                  for k = 0..S-1 (S = 1 reproduces the old cycle)
    coll_end             circuits -> trickle (torn down when every rank
                         reports; g = guard band, may be NEGATIVE — §11
                         predicts deliberately-late firing is optimal)

T_sub comes from the workload's `sched` datagram (nominal per-round
transmission time), falling back to --t-sub-ms.

δ_r is always paid in full: if the prediction (or its delivery) is so late
that t̂ - g - δ_r is already past, reconf fires immediately and the
circuits go live δ_r later — the stall this causes is the phenomenon being
measured, not an error to hide.

--clock-skew-ms (ξ) models a fabric actuator whose clock runs ξ off the
job's: it offsets the *scheduled* warm/reconf deadlines only (t_up and
reactive teardown are unaffected — see _schedule_cycle). ε_pred (the
predictor's own error, logged as eps_ms) and ξ (skew_ms) are logically
separate error sources injected at different layers; ε_total = eps_ms +
skew_ms is the quantity the per-step penalty analysis actually cares about.

Predictor modes (the x-axis of the experiment):

  oracle      t̂ = the true start announced by the workload (`sched` event).
              The floor of the arm-B family.
  corrupted   t̂ = true start + b + σ·Z, where Z is a *standardized* draw
              (mean 0, std 1) from normal / lognormal / pareto. Standardizing
              keeps the x-axis meaning "σ_ε in ms" regardless of tail shape.
              Seeded for reproducibility. This mode draws the 2-pager curve.
  ewma        no oracle: predicts t̂ = iter_start + EWMA(compute duration)
              from observed history; purely reactive (fire on coll_start)
              until it has one observation. The organic-mode honesty check.

Event protocol — JSON datagrams, one clock (CLOCK_MONOTONIC ns) because all
senders share this host's kernel:

  {"ev": "sched",      "iter": n, "rank": r, "t_coll_ns": ..., "t_tx_ns": ...}
  {"ev": "iter_start", "iter": n, "rank": r, "t_ns": ...,      "t_tx_ns": ...}
  {"ev": "compute_end" | "coll_start" | "coll_end", ... same shape ... }
  {"ev": "stop"}

Every datagram's one-way latency (t_rx - t_tx, directly comparable on one
clock) is logged — this is the UDP event-path calibration the design doc
requires (~100 µs expected, must be ≪ ε).

Timing: actions are scheduled on an absolute-deadline heap; the timer
thread condition-waits until ~2 ms before a deadline, then spins on
monotonic_ns. `timer-cal` measures the achieved wake precision on any host.
The controller also learns how long a full circuit-set apply takes
(EWMA over measured flips, primed at startup) and pre-fires the `up` action
by that much, so circuits are *live* — not merely requested — at t̂ - g.

Everything lands in var/controller_log.jsonl: every event (with rx
latency), every prediction (with the drawn ε), every action (target vs
actual fire time, apply duration). The analysis pipeline reads this log
plus var/fabric_events.jsonl.

Run on the host as root (unless --dry-run):
  sudo python3 -m gpuland.controller run --mode corrupted --sigma-ms 10
  python3 -m gpuland.controller timer-cal
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import socket
import sys
import threading
import time
from pathlib import Path

from .fabric import Fabric, FabricConfig, VethMap, DEFAULT_CONFIG

REPO_ROOT = Path(__file__).resolve().parent.parent
VAR_DIR = REPO_ROOT / "var"

MS = 1_000_000  # ns per ms
SPIN_NS = 2 * MS  # condition-wait until this close to a deadline, then spin


def pctile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, round(q / 100 * (len(s) - 1)))]


def stats_ms(xs: list[float]) -> dict:
    return {"n": len(xs), "p50": round(pctile(xs, 50), 3), "p99": round(pctile(xs, 99), 3),
            "max": round(max(xs), 3), "min": round(min(xs), 3)}


# ---------------------------------------------------------------- timer

class Action:
    __slots__ = ("t_ns", "fn", "tag", "cancelled")

    def __init__(self, t_ns: int, fn, tag: str):
        self.t_ns, self.fn, self.tag, self.cancelled = t_ns, fn, tag, False


class Timer(threading.Thread):
    """Absolute-deadline scheduler on CLOCK_MONOTONIC.

    Hybrid wait: condition-wait (interruptible by newly scheduled earlier
    deadlines) until SPIN_NS before the head deadline, then busy-spin to
    the exact nanosecond. Fired callbacks receive (t_target_ns, t_fire_ns)
    so callers can log wake error. Spin cost is bounded: 2 ms per action at
    ~1 action/hundreds-of-ms duty cycle.
    """

    def __init__(self) -> None:
        super().__init__(daemon=True, name="timer")
        self._heap: list[tuple[int, int, Action]] = []
        self._cv = threading.Condition()
        self._seq = 0
        self._stop = False

    def schedule(self, t_ns: int, fn, tag: str = "") -> Action:
        act = Action(t_ns, fn, tag)
        with self._cv:
            self._seq += 1
            heapq.heappush(self._heap, (t_ns, self._seq, act))
            self._cv.notify()
        return act

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()

    def run(self) -> None:
        # a spinning thread would otherwise hold the GIL for the default
        # 5 ms switch interval, starving the UDP listener (and vice versa)
        sys.setswitchinterval(0.0005)
        while True:
            with self._cv:
                if self._stop:
                    return
                if not self._heap:
                    self._cv.wait()
                    continue
                t_next = self._heap[0][0]
                now = time.monotonic_ns()
                if t_next - now > SPIN_NS:
                    self._cv.wait(timeout=(t_next - now - SPIN_NS) / 1e9)
                    continue
                t_ns, _, act = heapq.heappop(self._heap)
            while time.monotonic_ns() < t_ns:  # spin outside the lock
                pass
            if not act.cancelled:
                act.fn(t_ns, time.monotonic_ns())


# ---------------------------------------------------------------- predictors

class Oracle:
    name = "oracle"

    def corrupt(self, t_true_ns: int) -> tuple[int, float]:
        return t_true_ns, 0.0


class CorruptedOracle:
    """t̂ = t_true + b + σ·Z with Z standardized so σ_ε is the actual std
    of the injected error for every distribution (lognormal / pareto keep
    their straggler-shaped right tail, just rescaled)."""

    name = "corrupted"
    _LN_MEAN = math.exp(0.5)                       # lognormvariate(0, 1)
    _LN_STD = math.sqrt((math.e - 1) * math.e)
    _PAR_MEAN = 1.5                                # paretovariate(3)
    _PAR_STD = math.sqrt(3 / 4)

    def __init__(self, bias_ms: float, sigma_ms: float, dist: str, seed: int):
        self.bias_ms, self.sigma_ms, self.dist = bias_ms, sigma_ms, dist
        self.rng = random.Random(seed)

    def _z(self) -> float:
        if self.dist == "normal":
            return self.rng.gauss(0.0, 1.0)
        if self.dist == "lognormal":
            return (self.rng.lognormvariate(0.0, 1.0) - self._LN_MEAN) / self._LN_STD
        if self.dist == "pareto":
            return (self.rng.paretovariate(3.0) - self._PAR_MEAN) / self._PAR_STD
        raise ValueError(f"unknown dist {self.dist}")

    def corrupt(self, t_true_ns: int) -> tuple[int, float]:
        eps_ms = self.bias_ms + self.sigma_ms * self._z()
        return t_true_ns + int(eps_ms * MS), eps_ms


class Ewma:
    """Learns compute duration (iter_start -> coll_start) online."""

    name = "ewma"

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.d_ns: int | None = None

    def observe(self, d_ns: int) -> None:
        self.d_ns = d_ns if self.d_ns is None else int(
            self.alpha * d_ns + (1 - self.alpha) * self.d_ns)

    def predict(self, t_iter_start_ns: int) -> int | None:
        return None if self.d_ns is None else t_iter_start_ns + self.d_ns


# ---------------------------------------------------------------- fabric stub

class DryFabric:
    """Same interface as Fabric, mutates nothing — for off-box testing and
    protocol/timing smoke runs."""

    def __init__(self) -> None:
        self.circuits: set[tuple[int, int]] = set()

    def set_circuit(self, src: int, dst: int, up: bool) -> float:
        (self.circuits.add if up else self.circuits.discard)((src, dst))
        return 0.0

    def set_circuits(self, pairs: set[tuple[int, int]]) -> None:
        for src, dst in self.circuits - pairs:
            self.set_circuit(src, dst, up=False)
        for src, dst in pairs - self.circuits:
            self.set_circuit(src, dst, up=True)

    def reconcile(self) -> list[tuple[int, int]]:
        return []


# ---------------------------------------------------------------- controller

class Controller:
    def __init__(self, fab, schedule: list[set[tuple[int, int]]], delta_r_ns: int,
                 guard_ns: int, predictor, ranks: int, log_path: Path,
                 slack_ns: int = 0, t_sub_ns: int = 0, clock_skew_ns: int = 0):
        self.fab = fab
        self.schedule = schedule            # ordered circuit configurations
        self.pairs = max(schedule, key=len)  # largest config: prime / seeding
        self.delta_r_ns = delta_r_ns
        self.guard_ns = guard_ns
        self.slack_ns = slack_ns
        self.t_sub_ns = t_sub_ns            # fallback when sched omits it
        self.clock_skew_ns = clock_skew_ns  # fabric-actuator clock offset (Arm U)
        self.pred = predictor
        self.ranks = ranks
        self.timer = Timer()
        self.shutdown = threading.Event()
        # iter -> {"up_acts", "t_hat", "coll_end_ranks", "iter_start", "coll_start"}
        self.iters: dict[int, dict] = {}
        # Highest iteration whose reconfiguration cycle has been scheduled.
        # coll_end for an iteration older than this must NOT tear circuits
        # down: a newer iteration already owns the fabric. Without this, a
        # coll_end datagram that arrives after the next iteration's `sched`
        # (routine — the P2P-phase ranks report up to ~26 ms late) wipes the
        # circuits that were just brought up, and the whole next collective
        # runs at trickle (measured: 24 s instead of 0.6 s).
        self.active_iter = -1
        # iter -> scheduled-but-not-yet-fired actions, so a completed
        # iteration can cancel its own pending warm/reconf
        self.pending: dict[int, list] = {}
        self.clobbers_avoided = 0
        self.lock = threading.Lock()
        self.apply_comp_ns = int(1.5 * MS) * max(len(self.pairs), 1)  # refined by prime + EWMA
        # accumulated for the exit summary
        self.rx_lat_us: list[float] = []
        self.wake_err_us: list[float] = []
        self.apply_ms: list[float] = []
        self.live_err_ms: list[float] = []      # t_live - (t̂ - g)
        self.live_vs_true_ms: list[float] = []  # t_live - observed coll_start
        VAR_DIR.mkdir(exist_ok=True)
        self._log = log_path.open("a")

    def log(self, **kv) -> None:
        kv["t"] = time.monotonic_ns()
        self._log.write(json.dumps(kv) + "\n")
        self._log.flush()

    # -- startup --

    def prime(self) -> None:
        """Two up/down cycles: the first warms netlink caches (ifindex
        lookups), the second — after an idle gap like the one every real
        cycle sees — seeds the apply-duration compensation with a *cold*
        number (cold applies cost ~2× warm; seeding warm leaves a
        multi-iteration convergence transient)."""
        self.fab.set_circuits(self.pairs)
        self.fab.set_circuits(set())
        time.sleep(0.3)
        t0 = time.perf_counter()
        self.fab.set_circuits(self.pairs)
        up_ms = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        self.fab.set_circuits(set())
        down_ms = (time.perf_counter() - t0) * 1e3
        # seed pessimistically: in-daemon applies measure ~2.4 ms/pair (GIL
        # interleaving with the listener), more than any prime can see —
        # a high seed converges from the early side (transient ≈ 0.2 ms)
        # instead of firing several iterations ~5 ms late
        self.apply_comp_ns = max(int(up_ms * MS),
                                 int(2.4 * MS) * max(len(self.pairs), 1))
        self.log(kind="prime", up_ms=round(up_ms, 3), down_ms=round(down_ms, 3))
        print(f"controller: primed — cold apply {up_ms:.2f} ms up / {down_ms:.2f} ms down "
              f"for {len(self.pairs)} pairs")

    # -- event dispatch (listener thread) --

    def handle(self, msg: dict, t_rx_ns: int) -> None:
        ev = msg.get("ev")
        if "t_tx_ns" in msg:
            lat_us = (t_rx_ns - msg["t_tx_ns"]) / 1e3
            self.rx_lat_us.append(lat_us)
        else:
            lat_us = None
        self.log(kind="rx", ev=ev, iter=msg.get("iter"), rank=msg.get("rank"),
                 lat_us=None if lat_us is None else round(lat_us, 1))
        if ev == "stop":
            self.shutdown.set()
        elif ev == "sched":
            self.on_sched(msg["iter"], msg["t_coll_ns"],
                          msg.get("t_sub_ns"), msg.get("subphases"))
        elif ev == "iter_start":
            self.on_iter_start(msg["iter"], msg["t_ns"])
        elif ev == "coll_start":
            self.on_coll_start(msg["iter"], msg["t_ns"], msg.get("rank", 0))
        elif ev == "coll_end":
            self.on_coll_end(msg["iter"], msg["rank"])

    def _iter(self, n: int) -> dict:
        return self.iters.setdefault(n, {"coll_end_ranks": set()})

    def on_sched(self, n: int, t_coll_ns: int, t_sub_ns: int | None = None,
                 subphases: int | None = None) -> None:
        if self.pred.name == "ewma":
            return  # ewma must not see the oracle's schedule
        if subphases is not None and subphases != len(self.schedule):
            self.log(kind="error", err=f"sched announces {subphases} sub-phases "
                     f"but controller has {len(self.schedule)} configurations")
        with self.lock:
            it = self._iter(n)
            if "t_hat" in it:
                return  # first announcement wins
            t_hat, eps_ms = self.pred.corrupt(t_coll_ns)
            self._schedule_cycle(n, it, t_hat, t_true_ns=t_coll_ns, eps_ms=eps_ms,
                                 t_sub_ns=t_sub_ns)

    def on_iter_start(self, n: int, t_ns: int) -> None:
        with self.lock:
            it = self._iter(n)
            it.setdefault("iter_start", t_ns)  # first rank wins
            if self.pred.name == "ewma" and "t_hat" not in it:
                t_hat = self.pred.predict(t_ns)
                if t_hat is not None:
                    self._schedule_cycle(n, it, t_hat, t_true_ns=None, eps_ms=None)

    def on_coll_start(self, n: int, t_ns: int, rank: int = 0) -> None:
        # rank 0 announces the schedule, so only its coll_start is the
        # apples-to-apples truth for the accuracy metric (ranks that skip
        # the P2P phase run a constant phase-length early — first-arrival
        # would smear that offset into live_vs_coll_start)
        if rank != 0:
            return
        with self.lock:
            it = self._iter(n)
            if "coll_start" in it:
                return
            it["coll_start"] = t_ns
            if "t_live" in it:
                self.live_vs_true_ms.append((it["t_live"] - t_ns) / MS)
            if self.pred.name == "ewma":
                if "iter_start" in it:
                    self.pred.observe(t_ns - it["iter_start"])
                if "t_hat" not in it:  # warmup: no prediction existed — react
                    self.log(kind="predict", iter=n, mode="ewma-reactive")
                    # fire the whole configuration schedule from now: t̂ such
                    # that config 0's reconf is due immediately
                    self._schedule_cycle(
                        n, it, time.monotonic_ns() + self.guard_ns + self.delta_r_ns,
                        t_true_ns=None, eps_ms=None)

    def on_coll_end(self, n: int, rank: int) -> None:
        with self.lock:
            it = self._iter(n)
            it["coll_end_ranks"].add(rank)
            if len(it["coll_end_ranks"]) < self.ranks:
                return
            # collective done at trickle before some circuits even fired?
            # cancel every not-yet-fired up (one per configuration)...
            for act in it.get("up_acts", {}).values():
                if act is not None:
                    act.cancelled = True
            # ...and cancel this iteration's still-pending warm/reconf, which
            # would otherwise fire mid-way through a later iteration
            for act in self.pending.pop(n, []):
                act.cancelled = True
            self.iters.pop(n, None)
            stale = n < self.active_iter
            if stale:
                self.clobbers_avoided += 1
        if stale:
            # a newer iteration already owns the fabric; its own reconf will
            # dark the circuits at the right moment
            self.log(kind="action", act="down-skipped", iter=n,
                     active_iter=self.active_iter)
            return
        # flips take ~ms; run them on the timer thread so the listener never
        # blocks (a blocked listener smears rx latency onto queued datagrams)
        self.timer.schedule(time.monotonic_ns(),
                            lambda tt, tf, n=n: self._fire_down(n, tt, tf),
                            tag=f"down/{n}")

    def _fire_down(self, n: int, t_target: int, t_fire: int) -> None:
        t0 = time.perf_counter()
        self.fab.set_circuits(set())
        self.log(kind="action", act="down", iter=n,
                 apply_ms=round((time.perf_counter() - t0) * 1e3, 3))
        # Boundary reconcile, in the compute window's dead time: a silently
        # ineffective apply desyncs the fabric's tc mirror and every later
        # delta-apply skips the stuck pair (the 2026-07-28 wedge artifact).
        # Repairing here bounds one bad flip to one step — and the logged
        # drift lets analysis exclude exactly the poisoned iteration.
        drift = self.fab.reconcile()
        if drift:
            self.log(kind="wedge", iter=n, drift=[list(p) for p in drift])

    # -- the reconfiguration cycle (lock held by callers) --

    def _schedule_cycle(self, n: int, it: dict, t_hat_ns: int,
                        t_true_ns: int | None, eps_ms: float | None,
                        t_sub_ns: int | None = None) -> None:
        it["t_hat"] = t_hat_ns
        it["up_acts"] = {}
        self.active_iter = max(self.active_iter, n)
        now = time.monotonic_ns()
        t_sub = t_sub_ns or self.t_sub_ns
        # per-round allotment: T_sub is pure transmission time, so the dark
        # period and the slack s (early-error absorption at every boundary)
        # get their own room — k·T_sub alone would cut a δ_r tail off every
        # round even under the oracle (plan §11.3)
        allot = t_sub + self.delta_r_ns + self.slack_ns
        t_first = t_hat_ns - self.guard_ns - self.delta_r_ns
        self.log(kind="predict", iter=n, mode=self.pred.name, t_hat_ns=t_hat_ns,
                 t_true_ns=t_true_ns,
                 eps_ms=None if eps_ms is None else round(eps_ms, 3),
                 skew_ms=round(self.clock_skew_ns / MS, 3),
                 t_sub_ns=t_sub, allot_ns=allot, subphases=len(self.schedule),
                 late_ms=round((now - t_first) / MS, 3) if now > t_first else 0.0)
        acts = []
        for k, cfg_pairs in enumerate(self.schedule):
            t_live_target = t_hat_ns - self.guard_ns + k * allot
            # ξ (clock_skew_ns) offsets only the *scheduled* deadline — the
            # fabric actuator's clock runs ξ off the job's. t_up (in
            # _fire_reconf) derives from the actual reconf fire time, so it
            # inherits the skew automatically; do not add ξ there too.
            # t_live_target stays unskewed so live_err_ms measures the
            # *induced* lateness/earliness against the unskewed target.
            t_reconf = max(now, t_live_target - self.delta_r_ns + self.clock_skew_ns)
            # cold netlink applies cost ~2.4 ms/flip vs ~1 ms warm (CPU
            # idle-state / frequency ramp): touch the incoming config's pairs
            # (state-neutral — they are at trickle; consecutive matchings are
            # disjoint) shortly before, so the up-apply runs on a warm path
            t_warm = max(now, t_reconf - 25 * MS)
            acts.append(self.timer.schedule(
                t_warm, lambda tt, tf, n=n, p=cfg_pairs: self._fire_warm(n, p, tt, tf),
                tag=f"warm/{n}.{k}"))
            acts.append(self.timer.schedule(
                t_reconf,
                lambda tt, tf, n=n, it=it, k=k, p=cfg_pairs, tl=t_live_target:
                    self._fire_reconf(n, it, k, p, tl, tt, tf),
                tag=f"reconf/{n}.{k}"))
        self.pending[n] = acts

    def _fire_warm(self, n: int, cfg_pairs: set, t_target: int, t_fire: int) -> None:
        t0 = time.perf_counter()
        for src, dst in cfg_pairs:  # real netlink ops, but to the current state
            if (src, dst) not in self.fab.circuits:
                self.fab.set_circuit(src, dst, up=False)
        self.log(kind="action", act="warm", iter=n,
                 apply_ms=round((time.perf_counter() - t0) * 1e3, 3))

    def _fire_reconf(self, n: int, it: dict, k: int, cfg_pairs: set,
                     t_live_target: int, t_target: int, t_fire: int) -> None:
        self.wake_err_us.append((t_fire - t_target) / 1e3)
        t0 = time.perf_counter()
        self.fab.set_circuits(set())  # dark: crossbar in motion
        apply_ms = (time.perf_counter() - t0) * 1e3
        self.log(kind="action", act="reconf", iter=n, k=k, t_target_ns=t_target,
                 wake_err_us=round((t_fire - t_target) / 1e3, 1),
                 apply_ms=round(apply_ms, 3))
        # the dark period is paid in full from the moment reconf actually ran;
        # pre-fire `up` by the learned apply duration so circuits are LIVE,
        # not merely requested, when it ends. Clamped: if apply cost has grown
        # past δ_r the dark period is unenforceable (C2 territory) — log it.
        t_up = t_fire + self.delta_r_ns - self.apply_comp_ns
        if t_up < t_fire:
            self.log(kind="error", err=f"apply_comp {self.apply_comp_ns / MS:.1f} ms "
                     f"exceeds delta_r {self.delta_r_ns / MS:.1f} ms — dark period "
                     "is not what we think it is (raise --delta-r-ms or batch flips)")
            t_up = t_fire
        with self.lock:
            if n not in self.iters:
                # the iteration completed (at trickle) between this reconf
                # popping off the timer heap and now — scheduling its up would
                # black out whichever iteration owns the fabric by then
                self.log(kind="action", act="up-abandoned", iter=n, k=k)
                return
            it["up_acts"][k] = self.timer.schedule(
                t_up,
                lambda tt, tf, n=n, it=it, k=k, p=cfg_pairs, tl=t_live_target:
                    self._fire_up(n, it, k, p, tl, tt, tf),
                tag=f"up/{n}.{k}")

    def _fire_up(self, n: int, it: dict, k: int, cfg_pairs: set,
                 t_live_target: int, t_target: int, t_fire: int) -> None:
        with self.lock:
            if n not in self.iters:  # completed while we were on the heap
                self.log(kind="action", act="up-skipped", iter=n, k=k)
                return
        self.wake_err_us.append((t_fire - t_target) / 1e3)
        t0 = time.perf_counter()
        self.fab.set_circuits(cfg_pairs)
        apply_ms = (time.perf_counter() - t0) * 1e3
        t_live = time.monotonic_ns()
        self.apply_ms.append(apply_ms)
        # EWMA the compensation toward measured reality
        self.apply_comp_ns = int(0.7 * self.apply_comp_ns + 0.3 * apply_ms * MS)
        with self.lock:
            if k == 0:
                it["t_live"] = t_live
            it["up_acts"][k] = None
            self.live_err_ms.append((t_live - t_live_target) / MS)
            if k == 0 and "coll_start" in it:
                self.live_vs_true_ms.append((t_live - it["coll_start"]) / MS)
        self.log(kind="action", act="up", iter=n, k=k, t_target_ns=t_target,
                 wake_err_us=round((t_fire - t_target) / 1e3, 1),
                 apply_ms=round(apply_ms, 3), t_live_ns=t_live)

    # -- summary --

    def summary(self) -> dict:
        s = {
            "rx_lat_us": stats_ms(self.rx_lat_us) if self.rx_lat_us else None,
            "wake_err_us": stats_ms(self.wake_err_us) if self.wake_err_us else None,
            "apply_ms": stats_ms(self.apply_ms) if self.apply_ms else None,
            "live_err_ms": stats_ms(self.live_err_ms) if self.live_err_ms else None,
            "live_vs_coll_start_ms": stats_ms(self.live_vs_true_ms) if self.live_vs_true_ms else None,
            "teardown_clobbers_avoided": self.clobbers_avoided,
        }
        self.log(kind="summary", **s)
        return s


# ---------------------------------------------------------------- listener

def listen(ctrl: Controller, port: int) -> threading.Thread:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.5)

    def loop() -> None:
        while not ctrl.shutdown.is_set():
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            t_rx = time.monotonic_ns()
            try:
                ctrl.handle(json.loads(data), t_rx)
            except Exception as e:  # a bad datagram must not kill the daemon
                ctrl.log(kind="error", err=repr(e), raw=data[:200].decode("utf-8", "replace"))

    th = threading.Thread(target=loop, daemon=True, name="listener")
    th.start()
    return th


# ---------------------------------------------------------------- CLI

def parse_pairs(spec: str) -> set[tuple[int, int]]:
    pairs = set()
    for part in spec.split(","):
        s, d = part.split(":")
        pairs.add((int(s), int(d)))
    return pairs


def default_pairs(cfg: FabricConfig) -> set[tuple[int, int]]:
    """Ring-crossing pairs: where the ring 0..n-1..0 crosses a pod boundary,
    both directions. For pods {0,1,2}/{3,4,5,6}: (2,3),(3,2),(6,0),(0,6) —
    a valid crossbar (each port used once as src, once as dst)."""
    n = cfg.n_nodes
    pairs = set()
    for i in range(n):
        j = (i + 1) % n
        if not cfg.same_pod(i, j):
            pairs.add((i, j))
            pairs.add((j, i))
    return pairs


def matchings(pods: list[list[int]]) -> list[set[tuple[int, int]]]:
    """The workload's bipartite round-robin, duplicated here because
    train_loop imports torch and cannot be imported host-side; B3 asserts
    the two stay identical. Round k pairs small[i] <-> big[(i+k) % |big|],
    both directions."""
    assert len(pods) == 2, "matchings: exactly two pods supported"
    small, big = sorted(pods, key=len)
    return [{p for i, a in enumerate(small)
             for b in [big[(i + k) % len(big)]] for p in ((a, b), (b, a))}
            for k in range(len(big))]


def assert_schedule_legal(schedule: list[set[tuple[int, int]]],
                          max_circuits: int) -> None:
    """The matchings are pre-computed; a violation here is a bug, not a
    scheduling decision (--max-circuits is an assertion, not a scheduler)."""
    for k, cfg_pairs in enumerate(schedule):
        srcs = [s for s, _ in cfg_pairs]
        dsts = [d for _, d in cfg_pairs]
        assert len(set(srcs)) == len(srcs) and len(set(dsts)) == len(dsts), \
            f"config {k} is not a legal crossbar: {sorted(cfg_pairs)}"
        assert len(cfg_pairs) <= max_circuits, \
            f"config {k} needs {len(cfg_pairs)} circuits > --max-circuits {max_circuits}"


def cmd_run(args: argparse.Namespace) -> int:
    if args.cpu:
        import os
        # pin to (at least) two cores — timer spin and listener each need
        # one, or they serialize and rx/wake latency inherits flip cost
        os.sched_setaffinity(0, {int(c) for c in args.cpu.split(",")})
    if args.mode == "oracle":
        pred = Oracle()
    elif args.mode == "corrupted":
        pred = CorruptedOracle(args.bias_ms, args.sigma_ms, args.dist, args.seed)
    else:
        pred = Ewma(args.alpha)

    cfg = FabricConfig.load(args.config)
    if args.pairs:
        schedule = [parse_pairs(args.pairs)]
    elif args.subphases == 1:
        schedule = [default_pairs(cfg)]
    else:
        schedule = matchings(cfg.pods)
        assert args.subphases == len(schedule), \
            f"--subphases {args.subphases}: only 1 or {len(schedule)} " \
            f"(the bipartite round-robin length) are meaningful"
    assert_schedule_legal(schedule, args.max_circuits)
    if args.dry_run:
        fab = DryFabric()
    else:
        fab = Fabric(cfg, VethMap.load(cfg.n_nodes))

    ctrl = Controller(fab, schedule, delta_r_ns=int(args.delta_r_ms * MS),
                      guard_ns=int(args.guard_ms * MS), predictor=pred,
                      ranks=args.ranks, log_path=Path(args.log),
                      slack_ns=int(args.slack_ms * MS),
                      t_sub_ns=int(args.t_sub_ms * MS),
                      clock_skew_ns=int(args.clock_skew_ms * MS))
    ctrl.log(kind="start", mode=args.mode,
             schedule=[sorted(p) for p in schedule],
             delta_r_ms=args.delta_r_ms, guard_ms=args.guard_ms,
             slack_ms=args.slack_ms, t_sub_ms=args.t_sub_ms,
             clock_skew_ms=args.clock_skew_ms,
             sigma_ms=args.sigma_ms, bias_ms=args.bias_ms, dist=args.dist,
             seed=args.seed, alpha=args.alpha, ranks=args.ranks,
             dry_run=args.dry_run)
    ctrl.prime()
    ctrl.timer.start()
    listen(ctrl, args.port)
    skew_note = f" ξ={args.clock_skew_ms:+.1f}ms" if args.clock_skew_ms else ""
    print(f"controller: mode={args.mode} {len(schedule)} configs "
          f"× {len(ctrl.pairs)} circuits, δ_r={args.delta_r_ms}ms "
          f"g={args.guard_ms}ms s={args.slack_ms}ms{skew_note} — "
          f"listening on :{args.port}")
    try:
        ctrl.shutdown.wait()
    except KeyboardInterrupt:
        pass
    ctrl.timer.stop()
    fab.set_circuits(set())
    s = ctrl.summary()
    print(json.dumps(s, indent=2))
    return 0


def cmd_timer_cal(args: argparse.Namespace) -> int:
    """Wake-precision calibration: N wakeups at fixed spacing, no fabric."""
    timer = Timer()
    timer.start()
    errs_us: list[float] = []
    done = threading.Event()

    def fire(t_target: int, t_fire: int) -> None:
        errs_us.append((t_fire - t_target) / 1e3)
        if len(errs_us) >= args.n:
            done.set()
        else:
            timer.schedule(t_target + int(args.spacing_ms * MS), fire)

    timer.schedule(time.monotonic_ns() + 50 * MS, fire)
    done.wait()
    timer.stop()
    s = stats_ms(errs_us)
    out = VAR_DIR / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    (out / "timer.json").write_text(json.dumps({"spacing_ms": args.spacing_ms,
                                                "wake_err_us": s, "raw_us": errs_us}, indent=2))
    print(f"timer-cal: {args.n} wakeups @ {args.spacing_ms} ms spacing — "
          f"wake error p50 {s['p50']} µs · p99 {s['p99']} µs · max {s['max']} µs")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPUland circuit controller")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run the controller daemon")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--mode", choices=["oracle", "corrupted", "ewma"], default="oracle")
    p.add_argument("--sigma-ms", type=float, default=0.0)
    p.add_argument("--bias-ms", type=float, default=0.0)
    p.add_argument("--dist", choices=["normal", "lognormal", "pareto"], default="normal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.25, help="EWMA smoothing")
    p.add_argument("--pairs", help="s:d,s:d,... — forces a single static config "
                                   "(default: the --subphases schedule)")
    p.add_argument("--subphases", type=int, default=4,
                   help="circuit configurations per iteration: 4 = the "
                        "bipartite round-robin matchings; 1 = old static set")
    p.add_argument("--delta-r-ms", type=float, default=10.0)
    p.add_argument("--guard-ms", type=float, default=0.0,
                   help="whole-schedule guard g; negative = fire late on purpose")
    p.add_argument("--slack-ms", type=float, default=10.0,
                   help="per-boundary slack s (≈ apply p99): early-error "
                        "absorption room in each round's allotment")
    p.add_argument("--t-sub-ms", type=float, default=135.0,
                   help="nominal sub-phase duration fallback when the sched "
                        "datagram omits t_sub_ns")
    p.add_argument("--clock-skew-ms", type=float, default=0.0,
                   help="fabric-actuator clock offset ξ: scheduled warm/reconf "
                        "deadlines fire ξ early (negative) or late (positive); "
                        "reactive teardown is unaffected")
    p.add_argument("--max-circuits", type=int, default=6,
                   help="assertion (not a scheduler): no config may need more")
    p.add_argument("--ranks", type=int, default=7,
                   help="coll_end reports required before teardown")
    p.add_argument("--port", type=int, default=9700)
    p.add_argument("--cpu", help="pin the controller to these cores, e.g. 32,33")
    p.add_argument("--dry-run", action="store_true", help="no fabric mutation")
    p.add_argument("--log", default=str(VAR_DIR / "controller_log.jsonl"))
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("timer-cal", help="measure scheduler wake precision")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--spacing-ms", type=float, default=20.0)
    p.set_defaults(fn=cmd_timer_cal)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
