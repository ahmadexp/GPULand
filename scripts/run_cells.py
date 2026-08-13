#!/usr/bin/env python3
"""Sweep runner for the Option A grid — run on the GPUland host.

One cell = build fabric -> start controller -> run workload -> stop ->
manifest. Root is NOT required: fabric/controller commands run through
scripts/hostrun.sh (docker-group container with host netns + NET_ADMIN)
unless invoked as root.

  python3 scripts/run_cells.py c1            # §5 C1 knee-check gate (4 cells)
  python3 scripts/run_cells.py pilot         # oracle + floor + 2 sigma points
  python3 scripts/run_cells.py full          # the §7 grid (~105 cells, ~2 h)
  python3 scripts/run_cells.py cell NAME:ARM:PARAM [...]   # ad-hoc cells

The box hard-power-cuts under load (2026-07-28), so every cell also runs
under scripts/powerwatch.py and can be held inside a demonstrated-survivable
envelope:

  python3 scripts/run_cells.py full --power-budget-w 620 --resume

--power-budget-w sets the per-GPU cap to fit and aborts a cell that sits over
budget; --resume skips cells that already completed, so a cut costs one cell
rather than the sweep.

Every cell gets its own controller log (var/controller_<cell>.jsonl), a power
log (var/power/<cell>.jsonl) and a manifest (var/runs/<cell>/manifest.json)
recording fabric config, achieved rates, delta_r/guard/slack,
sigma/bias/dist/seed, matchings, NCCL env, image, kernel, boot id and the
power envelope the cell actually ran in — the §6 reproducibility record.

Analysis is separate: scripts/analyze_cells.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from gpuland.arms import INJECTED, ORGANIC_ARMS, normalize_arm  # noqa: E402

ITERS = int(os.environ.get("ITERS", "30"))
WARMUP = int(os.environ.get("WARMUP", "12"))   # C3: 24 NCCL pairs must ramp
DELTA_R_MS = float(os.environ.get("DELTA_R_MS", "25"))  # C2: 6-pair apply ~10 ms eats delta_r=10
SLACK_MS = float(os.environ.get("SLACK_MS", "10"))
CLOCK_OFFSET_MS = float(os.environ.get(
    "CLOCK_OFFSET_MS", os.environ.get("CLOCK_SKEW_MS", "0")))  # retired env spelling accepted
# E1 (organic predictor) knobs — env-driven like SLACK_MS so a driver script
# can sweep one condition per invocation (see scripts/predictor.sh)
JITTER_DIST = os.environ.get("JITTER_DIST", "uniform")
JITTER_MS = float(os.environ.get("JITTER_MS", "30"))
STRAGGLER_MS = float(os.environ.get("STRAGGLER_MS", "0"))
ALPHA = float(os.environ.get("ALPHA", "0.25"))
QUANTILE = float(os.environ.get("QUANTILE", "0.9"))
WINDOW = int(os.environ.get("WINDOW", "10"))
RATE_MBPS = 237.2          # calibrated full-circuit rate (contention.json)
CTRL_CPU = os.environ.get("CTRL_CPU", "32,33")

HOSTRUN = [] if os.geteuid() == 0 else ["bash", str(REPO / "scripts" / "hostrun.sh")]


def sh(*cmd, check=True, **kw):
    return subprocess.run(list(cmd), cwd=str(REPO), check=check,
                          capture_output=True, text=True, **kw)


def hostcmd(*cmd):
    return sh(*HOSTRUN, *cmd)


# ---------------------------------------------------------------- cells

class Cell:
    """arm: packet | floor | oracle | injected | bias | ewma | quantile | period

    The last three are the E1 organic-predictor arms: the controller is
    given no `sched` truth, so sigma/bias are meaningless for them and the
    error is a *measured* residual instead. What varies across those cells
    is the jitter structure the predictor is up against (jitter_dist)."""

    def __init__(self, name: str, arm: str, *, sigma=0.0, bias=0.0, dist="normal",
                 guard=0.0, mb=32.0, oversub=4.0, seed=0, subphases=4,
                 alpha=0.25, quantile=0.9, window=10,
                 jitter_dist="uniform", jitter_ms=30.0, straggler_ms=0.0):
        self.name, self.arm = name, arm
        self.sigma, self.bias, self.dist, self.guard = sigma, bias, dist, guard
        self.mb, self.oversub, self.seed, self.subphases = mb, oversub, seed, subphases
        self.alpha, self.quantile, self.window = alpha, quantile, window
        self.jitter_dist, self.jitter_ms = jitter_dist, jitter_ms
        self.straggler_ms = straggler_ms

    @property
    def t_sub_ms(self) -> float:
        return self.mb / RATE_MBPS * 1e3


def grid_c1() -> list[Cell]:
    """§5 C1 — the knee, both signs: sigma=0 deterministic-bias cells at
    ±T_sub/2 and ±2·T_sub. §2 predicts symmetric ~3.9|eps| with a knee at
    T_sub; §11 predicts late ~1x benign, early collapsing. Whichever pair
    matches decides the model (and where the grid's sigma range centers)."""
    t_sub = 32.0 / RATE_MBPS * 1e3   # 134.9 ms
    cells = [Cell("c1-oracle", "oracle")]
    for eps in (t_sub / 2, 2 * t_sub, -t_sub / 2, -2 * t_sub):
        sign = "late" if eps > 0 else "early"
        cells.append(Cell(f"c1-{sign}{abs(eps):.0f}", "bias", bias=round(eps, 1)))
    return cells


def grid_pilot() -> list[Cell]:
    return [Cell("p-floor", "floor"), Cell("p-oracle", "oracle"),
            Cell("p-n100", "injected", sigma=100),
            Cell("p-n400", "injected", sigma=400),
            Cell("p-pkt4", "packet")]


def grid_full(seeds=(0, 1, 2)) -> list[Cell]:
    sigmas = (10, 30, 100, 200, 400, 800, 1600)
    guards = (-50, -25, 25, 50, 100)          # g=0 σ=400 lives in the σ sweep
    t_sub_mbs = (8, 16, 64)                   # 32 MB is the σ sweeps
    # The family axis is swept in units of that payload's own T_sub, not in
    # fixed ms: eps* is predicted to scale WITH T_sub, so a fixed
    # {100..800} ms grid starts a factor ~3 above the crossover at 8 MB
    # (T_sub = 34 ms) and never brackets it.  Each family payload also needs
    # its own floor and packet cell — excess against a 32 MB floor is
    # meaningless at 8 MB (analyze_cells.py keys the floor on subphase_mb).
    t_sub_ratios = (0.25, 0.5, 1.0, 2.0, 4.0)
    cells: list[Cell] = []
    for s in seeds:
        cells += [Cell(f"pkt4-s{s}", "packet", seed=s),
                  Cell(f"floor-s{s}", "floor", seed=s),
                  Cell(f"oracle-s{s}", "oracle", seed=s)]
        cells += [Cell(f"n{sig}-s{s}", "injected", sigma=sig, seed=s)
                  for sig in sigmas]
        cells += [Cell(f"l{sig}-s{s}", "injected", sigma=sig, dist="lognormal", seed=s)
                  for sig in sigmas]
        cells += [Cell(f"g{g:+d}-s{s}", "injected", sigma=400, guard=g, seed=s)
                  for g in guards]
        for mb in t_sub_mbs:
            cells += [Cell(f"floor-t{mb}-s{s}", "floor", mb=mb, seed=s),
                      Cell(f"pkt4-t{mb}-s{s}", "packet", mb=mb, seed=s)]
            for ratio in t_sub_ratios:
                sig = round(ratio * mb / RATE_MBPS * 1e3)
                cells.append(Cell(f"t{mb}-n{sig}-s{s}", "injected",
                                  sigma=sig, mb=mb, seed=s))
    return cells


# ---------------------------------------------------------------- thermal
# The board's critical CPU threshold is 94 C and the chassis has 3 fans for a
# 225 W EPYC plus 7 passive T4s, so the emulated network (CPU-side work) can
# plausibly cook it. This gate is a standing guardrail for that — NOT the
# explanation of the 2026-07-28 power cuts, which were AC-side: the CPU was
# 52 C at the sixth one and the SEL's thermal-trip entries have dead-clock
# timestamps from the board's earlier life. See the power section below.

COOL_TO_C = float(os.environ.get("COOL_TO_C", "55"))
ABORT_C = float(os.environ.get("ABORT_C", "85"))


def cpu_temp() -> float | None:
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hw / "name").read_text().strip() != "k10temp":
                continue
            for f in sorted(hw.glob("temp*_input")):
                lbl = hw / f.name.replace("_input", "_label")
                if not lbl.exists() or lbl.read_text().strip() in ("Tctl", "Tdie"):
                    return int(f.read_text()) / 1000.0
        except OSError:
            continue
    return None


def thermal_gate() -> None:
    t = cpu_temp()
    if t is None:
        print("thermal gate: no k10temp sensor — proceeding blind", flush=True)
        return
    waited = 0
    while t > COOL_TO_C and waited < 900:
        print(f"thermal gate: CPU {t:.0f} C > {COOL_TO_C:.0f} C — cooling "
              f"({waited}s)", flush=True)
        time.sleep(15)
        waited += 15
        t = cpu_temp()
    print(f"thermal gate: CPU {t:.0f} C — go", flush=True)


# ---------------------------------------------------------------- power
# The 2026-07-28 cuts were AC-side, not thermal (CPU 52 C at the sixth one).
# We cannot see the PSU's own protection thresholds, so the strategy is: keep
# an estimate of AC draw under a budget that has been *demonstrated*
# survivable, and abort the cell ourselves rather than let the box latch off
# mid-run and take the data with it.  scripts/powerwatch.py is the sampler;
# this module only consumes its log, so nothing is polled twice.

POWER_BUDGET_W = None            # set by --power-budget-w
GPU_CAP_W = None                 # set by --gpu-cap-w, or derived from the budget
GEMM_DUTY = None                 # set by --gemm-duty, or derived from the budget
POWERWATCH = True
PW_HZ = float(os.environ.get("PW_HZ", "1"))
PW_CPU = os.environ.get("PW_CPU", "34")   # disjoint from CTRL_CPU (32,33)
OVER_BUDGET_SAMPLES = 3          # sustained, not a single spike
IDLE_SETTLE_W = float(os.environ.get("IDLE_SETTLE_W", "400"))  # pre-cell gate

# Same model as powerwatch.estimate(); duplicated as constants only so the
# derived cap can be computed before any sampling has happened.
PSU_EFF = 0.90
BASELINE_DC_W = 100.0
CPU_ASSUMED_W = 225.0


def power_log(cell_name: str) -> Path:
    return REPO / "var" / "power" / f"{cell_name}.jsonl"


def tail_power(path: Path, n: int = 5) -> list[dict]:
    """Last n samples. Reads only the tail — these logs run to thousands of
    lines and this is called every couple of seconds."""
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 8192))
            chunk = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    recs = []
    for line in chunk.splitlines()[-n:]:
        try:
            recs.append(json.loads(line))
        except ValueError:
            continue     # partial first/last line
    return recs


T4_IDLE_W = 16.0
T4_MIN_CAP_W = 60     # nvidia-smi will not accept a lower limit on a T4
T4_MAX_CAP_W = 70


def plan_for_budget(budget_w: float, n_gpus: int = 7) -> dict:
    """Turn an AC budget into settings that actually fit it.

    The power cap is a weak lever here: a T4 refuses any limit below 60 W, so
    capping buys at most 7 × 10 W. The lever with range is the GEMM duty cycle
    — the GPUs idle at ~16 W between batches, so draw interpolates roughly
    linearly from 7 × 16 W at duty 0 to 7 × cap at duty 1. Duty is already a
    workload knob (train_loop --gemm-duty) and, per that flag's docstring,
    power fidelity is not an experimental goal.
    """
    dc_avail = budget_w * PSU_EFF - CPU_ASSUMED_W - BASELINE_DC_W
    cap = max(T4_MIN_CAP_W, min(T4_MAX_CAP_W, int(dc_avail / n_gpus)))
    idle_total = n_gpus * T4_IDLE_W
    span = n_gpus * cap - idle_total
    duty = 1.0 if span <= 0 else (dc_avail - idle_total) / span
    # Floor, never round: a duty rounded *up* to 2 dp overshoots the budget it
    # was derived from and would trip the runtime abort on every cell.
    duty_q = int(min(1.0, max(0.05, duty)) * 100) / 100
    plan = {"gpu_cap_w": cap, "gemm_duty": duty_q,
            "feasible": duty >= 0.05, "gpu_dc_available_w": round(dc_avail, 1)}
    if not plan["feasible"]:
        # Even idle GPUs blow the budget: the remaining levers are outside
        # this script (fewer ranks, or a CPU that draws less than its TDP).
        floor_ac = (idle_total + CPU_ASSUMED_W + BASELINE_DC_W) / PSU_EFF
        plan["note"] = (f"budget {budget_w:.0f} W is below the ~{floor_ac:.0f} W "
                        f"this box draws with {n_gpus} GPUs idle (CPU assumed at "
                        f"its {CPU_ASSUMED_W:.0f} W TDP). Reduce ranks or "
                        "measure the real CPU draw with powerwatch first.")
    return plan


def apply_gpu_cap(w: int) -> str | None:
    """Persistence mode + power limit. Needs root; report rather than fail."""
    r1 = sh("nvidia-smi", "-pm", "1", check=False)
    r2 = sh("nvidia-smi", "-pl", str(w), check=False)
    if r2.returncode != 0:
        return (r2.stderr or r2.stdout or "").strip()[:200]
    print(f"GPU power cap: {w} W/GPU ({7 * w} W total), persistence on"
          + ("" if r1.returncode == 0 else " [persistence failed]"), flush=True)
    return None


def start_powerwatch(cell_name: str) -> subprocess.Popen | None:
    if not POWERWATCH:
        return None
    cmd = [sys.executable, str(REPO / "scripts" / "powerwatch.py"), "sample",
           "--tag", cell_name, "--hz", str(PW_HZ), "--cpu", PW_CPU]
    if POWER_BUDGET_W:
        cmd += ["--budget-w", str(POWER_BUDGET_W)]
    try:
        return subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
    except Exception as e:
        print(f"powerwatch failed to start: {e}", flush=True)
        return None


def stop_powerwatch(proc: subprocess.Popen | None) -> None:
    """SIGTERM, not kill: the clean-exit marker is what tells the next start
    that the box did *not* die under us."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def power_gate(path: Path, pw: subprocess.Popen | None = None) -> None:
    """Wait for the box to fall back to idle draw before loading it again.
    Pairs with thermal_gate(): a cell must not start on top of the previous
    cell's ramp-down."""
    if not POWERWATCH:
        return
    if pw is None or pw.poll() is not None:
        # No live sampler means no samples will ever arrive — do not spend
        # the full 120 s timeout waiting for them, once per cell.
        print("power gate: no live sampler — skipping", flush=True)
        return
    waited = 0
    while waited < 120:
        recs = tail_power(path, 2)
        if not recs:
            time.sleep(3)
            waited += 3
            continue
        w = recs[-1].get("est_ac_w")
        if w is None or w <= IDLE_SETTLE_W:
            print(f"power gate: {w if w is None else f'{w:.0f} W'} est AC — go",
                  flush=True)
            return
        print(f"power gate: {w:.0f} W est AC > {IDLE_SETTLE_W:.0f} — settling "
              f"({waited}s)", flush=True)
        time.sleep(5)
        waited += 5
    print("power gate: still above idle after 120 s — proceeding", flush=True)


def power_summary(path: Path) -> dict | None:
    """Whole-cell power record for the manifest — this is what makes a cell's
    result interpretable against the envelope it ran in."""
    try:
        recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        recs = [r for r in tail_power(path, 10 ** 6)]
    ac = [r["est_ac_w"] for r in recs if r.get("est_ac_w") is not None]
    if not ac:
        return None
    thr = sorted({t for r in recs for g in r.get("gpus", []) for t in g.get("thr", [])})
    return {
        "samples": len(ac),
        "est_ac_w_p50": round(sorted(ac)[len(ac) // 2], 1),
        "est_ac_w_max": round(max(ac), 1),
        "est_ac_w_max_step": round(max((b - a for a, b in zip(ac, ac[1:])), default=0.0), 1),
        "gpu_w_max": max((r["gpu_w"] for r in recs if r.get("gpu_w")), default=None),
        "cpu_w_src": recs[-1].get("cpu_w_src") if recs else None,
        "throttle_seen": thr,
        "budget_w": POWER_BUDGET_W,
        "gpu_cap_w": GPU_CAP_W,
        "gemm_duty": GEMM_DUTY,
        "model": {"psu_eff": PSU_EFF, "baseline_dc_w": BASELINE_DC_W},
    }


def run_watched(cmd: list[str], cwd: str,
                pw_log: Path | None = None) -> tuple[int, str, float, str | None]:
    """Run the workload; kill it if the CPU nears the trip point or the
    estimated AC draw sits over budget. Returns
    (returncode, output, max_temp, abort_reason)."""
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    peak = cpu_temp() or 0.0
    while proc.poll() is None:
        time.sleep(2)
        t = cpu_temp()
        if t is not None:
            peak = max(peak, t)
            if t >= ABORT_C:
                reason = (f"THERMAL: CPU {t:.0f} C >= {ABORT_C:.0f} C "
                          "(board trips at 94)")
                print(f"ABORT — {reason}", flush=True)
                proc.kill()
                out, _ = proc.communicate()
                return -9, out or "", peak, reason
        if POWER_BUDGET_W and pw_log is not None:
            recs = tail_power(pw_log, OVER_BUDGET_SAMPLES)
            ac = [r.get("est_ac_w") for r in recs]
            if (len(ac) == OVER_BUDGET_SAMPLES
                    and all(w is not None and w > POWER_BUDGET_W for w in ac)):
                reason = (f"POWER: est {ac[-1]:.0f} W AC > budget "
                          f"{POWER_BUDGET_W:.0f} W for {OVER_BUDGET_SAMPLES} "
                          "samples")
                print(f"ABORT — {reason}", flush=True)
                proc.kill()
                out, _ = proc.communicate()
                return -9, out or "", peak, reason
    out, _ = proc.communicate()
    return proc.returncode, out or "", peak, None


# ---------------------------------------------------------------- manifest

def manifest(cell: Cell, run_dir: Path, ctrl_start: dict | None,
             peak_c: float | None = None, power: dict | None = None,
             aborted: str | None = None) -> None:
    def slurp(p, jsonl=False):
        try:
            return json.loads(Path(p).read_text()) if not jsonl else Path(p).read_text()
        except Exception:
            return None

    def out(*cmd):
        try:
            return sh(*cmd, check=False).stdout.strip()
        except Exception:
            return None

    src_hash = hashlib.sha256()
    for f in ("gpuland/train_loop.py", "gpuland/controller.py", "gpuland/fabric.py"):
        src_hash.update((REPO / f).read_bytes())
    m = {
        "cell": cell.name, "arm": cell.arm,
        "sigma_ms": cell.sigma, "bias_ms": cell.bias, "dist": cell.dist,
        "guard_ms": cell.guard, "slack_ms": SLACK_MS, "delta_r_ms": DELTA_R_MS,
        "clock_offset_ms": CLOCK_OFFSET_MS,
        # E1 predictor + jitter record: an organic cell's result is
        # meaningless without both (the predictor and what it faced)
        "predictor": {"alpha": cell.alpha, "quantile": cell.quantile,
                      "window": cell.window} if cell.arm in ORGANIC_ARMS else None,
        "jitter_dist": cell.jitter_dist, "jitter_ms": cell.jitter_ms,
        "straggler_ms": cell.straggler_ms,
        "subphase_mb": cell.mb, "subphases": cell.subphases,
        "t_sub_ms_nominal": round(cell.t_sub_ms, 2),
        "oversub": cell.oversub if cell.arm == "packet" else None,
        "seed": cell.seed, "iters": ITERS, "warmup": WARMUP,
        "rate_mbps_assumed": RATE_MBPS,
        "fabric_yaml": (REPO / "configs" / "fabric.yaml").read_text(),
        "calibration": {n: slurp(REPO / "var" / "calibration" / f"{n}.json")
                        for n in ("rates", "flip", "contention")},
        "controller_start": ctrl_start,   # includes the matchings schedule
        "nccl_env": out("docker", "exec", "node0", "sh", "-c", "env | grep -i nccl || true"),
        "image": out("docker", "inspect", "node0", "--format", "{{.Image}}"),
        "kernel": out("uname", "-r"),
        "boot_id": slurp("/proc/sys/kernel/random/boot_id") or
                   Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "src_sha256": src_hash.hexdigest(),
        "wall_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cpu_peak_c": peak_c,
        "thermal": {"cool_to_c": COOL_TO_C, "abort_c": ABORT_C},
        "power": power,
        "aborted": aborted,     # non-null => this cell's timings are truncated
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(m, indent=2))


# ---------------------------------------------------------------- run

def is_complete(cell_name: str) -> bool:
    """A cell counts as done only if its manifest exists and it was not cut
    short — an aborted cell has truncated timings and must be re-run."""
    try:
        m = json.loads((REPO / "var" / "runs" / cell_name / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    return not m.get("aborted")


def stop_controller(proc) -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(json.dumps({"ev": "stop"}).encode(), ("127.0.0.1", 9700))
    try:
        out, _ = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=15)
    return out or ""


def run_cell(cell: Cell) -> bool:
    print(f"\n{'=' * 70}\ncell {cell.name}: arm={cell.arm} σ={cell.sigma} "
          f"b={cell.bias} g={cell.guard} mb={cell.mb} seed={cell.seed}\n{'=' * 70}",
          flush=True)
    ctrl_log = REPO / "var" / f"controller_{cell.name}.jsonl"
    run_dir = REPO / "var" / "runs" / cell.name
    pw_log = power_log(cell.name)
    proc, ctrl_start = None, None

    # Telemetry first: the sampler must be recording *before* the load ramps,
    # so a cut during fabric build or spin-up is still on disk. It also emits
    # the post-mortem for the previous session if that one never came back.
    pw = start_powerwatch(cell.name)
    thermal_gate()
    power_gate(pw_log, pw)

    if cell.arm == "packet":
        hostcmd("python3", "-m", "gpuland.fabric", "build-packet",
                "--oversub", str(cell.oversub))
    elif cell.arm == "floor":
        hostcmd("python3", "-m", "gpuland.fabric", "build-circuit")
        hostcmd("python3", "-m", "gpuland.fabric", "pin-inter")
    else:
        hostcmd("python3", "-m", "gpuland.fabric", "build-circuit")
        if ctrl_log.exists():
            ctrl_log.unlink()   # one cell, one log — never append across cells
        cmd = HOSTRUN + ["python3", "-m", "gpuland.controller", "run",
                         "--ranks", "7", "--cpu", CTRL_CPU,
                         "--log", str(ctrl_log).replace(str(REPO), "/work/gpuland")
                         if HOSTRUN else str(ctrl_log),
                         "--subphases", str(cell.subphases),
                         "--delta-r-ms", str(DELTA_R_MS),
                         "--slack-ms", str(SLACK_MS),
                         "--clock-offset-ms", str(CLOCK_OFFSET_MS),
                         "--guard-ms", str(cell.guard),
                         "--t-sub-ms", str(round(cell.t_sub_ms, 2)),
                         "--seed", str(cell.seed)]
        if cell.arm == "oracle":
            cmd += ["--mode", "oracle"]
        elif cell.arm == "bias":
            cmd += ["--mode", "injected", "--sigma-ms", "0",
                    "--bias-ms", str(cell.bias)]
        elif cell.arm in ORGANIC_ARMS:
            cmd += ["--mode", cell.arm, "--alpha", str(cell.alpha),
                    "--resid-warmup", str(WARMUP)]
            if cell.arm == "quantile":
                cmd += ["--quantile", str(cell.quantile),
                        "--window", str(cell.window)]
        else:
            cmd += ["--mode", "injected", "--sigma-ms", str(cell.sigma),
                    "--dist", cell.dist]
        proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 30
        while time.time() < deadline and not ctrl_log.exists():
            time.sleep(0.5)   # image start + prime
        time.sleep(2)
        if proc.poll() is not None:
            print("controller died:\n" + (proc.stdout.read() or "")[-800:])
            return False
        try:
            with ctrl_log.open() as f:
                ctrl_start = json.loads(f.readline())
        except Exception:
            pass

    wl = ["bash", "scripts/run_workload.sh", cell.name,
          "--iters", str(ITERS), "--warmup", str(WARMUP),
          "--seed", str(cell.seed),
          "--coll-mb", "0",
          "--subphase-mb", str(cell.mb),
          "--subphases", str(cell.subphases),
          "--controller", "10.99.0.1:9700" if proc is not None else "off",
          "--jitter-dist", cell.jitter_dist,
          "--jitter-ms", str(cell.jitter_ms)]
    if cell.straggler_ms:
        wl += ["--straggler-ms", str(cell.straggler_ms)]
    if GEMM_DUTY is not None:
        wl += ["--gemm-duty", str(GEMM_DUTY)]
    t0 = time.time()
    rc, out, peak_c, aborted = run_watched(wl, cwd=str(REPO), pw_log=pw_log)
    if proc is not None:
        ctrl_out = stop_controller(proc)
        print("controller tail:", ctrl_out[-400:])
    stop_powerwatch(pw)          # marks the clean exit: we ended, not the box
    power = power_summary(pw_log)
    print(f"workload exit={rc} in {time.time() - t0:.0f}s "
          f"(peak CPU {peak_c:.0f} C"
          + (f", peak {power['est_ac_w_max']:.0f} W est AC" if power else "")
          + ")")
    print(out[-900:])
    manifest(cell, run_dir, ctrl_start, peak_c=peak_c, power=power,
             aborted=aborted)
    return rc == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", help="c1 | pilot | full | cell")
    ap.add_argument("specs", nargs="*", help="for 'cell': NAME:ARM:PARAM "
                    "(packet:K, injected:sigma, bias:eps, oracle:-, floor:-, "
                    "ewma|quantile|period:JITTER_DIST)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--power-budget-w", type=float, default=None,
                    help="estimated AC ceiling: sets the GPU caps to fit and "
                         "aborts a cell that sits above it. Get the number "
                         "from `powerwatch.py envelope`")
    ap.add_argument("--gpu-cap-w", type=int, default=None,
                    help="per-GPU power cap in W (default: derived from "
                         "--power-budget-w; T4 stock is 70, minimum 60)")
    ap.add_argument("--gemm-duty", type=float, default=None,
                    help="override the duty cycle the budget would pick "
                         "(train_loop default 0.5)")
    ap.add_argument("--no-powerwatch", action="store_true",
                    help="disable telemetry (only for measuring its overhead)")
    ap.add_argument("--resume", action="store_true",
                    help="skip cells that already have a complete manifest — "
                         "a hard cut then costs one cell, not the sweep")
    args = ap.parse_args()

    global POWER_BUDGET_W, GPU_CAP_W, GEMM_DUTY, POWERWATCH
    POWER_BUDGET_W = args.power_budget_w
    POWERWATCH = not args.no_powerwatch
    if POWER_BUDGET_W:
        plan = plan_for_budget(POWER_BUDGET_W)
        print(f"power budget {POWER_BUDGET_W:.0f} W est AC -> "
              f"{plan['gpu_cap_w']} W/GPU cap, --gemm-duty {plan['gemm_duty']}",
              flush=True)
        if not plan["feasible"]:
            print("WARNING: " + plan["note"], flush=True)
        GPU_CAP_W = args.gpu_cap_w or plan["gpu_cap_w"]
        GEMM_DUTY = args.gemm_duty if args.gemm_duty is not None else plan["gemm_duty"]
    else:
        GPU_CAP_W, GEMM_DUTY = args.gpu_cap_w, args.gemm_duty
    if GPU_CAP_W:
        err = apply_gpu_cap(GPU_CAP_W)
        if err:
            print(f"WARNING: could not set the GPU cap ({err}). Run "
                  f"`sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl {GPU_CAP_W}` "
                  "first — without it the budget is advisory only.", flush=True)

    if args.what == "c1":
        cells = grid_c1()
    elif args.what == "pilot":
        cells = grid_pilot()
    elif args.what == "full":
        cells = grid_full(tuple(int(s) for s in args.seeds.split(",")))
    else:
        cells = []
        for spec in args.specs:
            name, arm, param = spec.split(":")
            arm = normalize_arm(arm)   # `corrupted:` still parses
            # For the organic arms PARAM is the jitter *structure* (a name),
            # not a sigma — those cells have no injected error to size.
            if arm in ORGANIC_ARMS:
                cells.append(Cell(name, arm,
                                  jitter_dist=JITTER_DIST if param == "-" else param,
                                  jitter_ms=JITTER_MS, straggler_ms=STRAGGLER_MS,
                                  alpha=ALPHA, quantile=QUANTILE, window=WINDOW))
                continue
            p = 0.0 if param == "-" else float(param)
            cells.append(Cell(name, arm,
                              sigma=p if arm == INJECTED else 0.0,
                              bias=p if arm == "bias" else 0.0,
                              oversub=p if arm == "packet" else 4.0,
                              jitter_dist=JITTER_DIST, jitter_ms=JITTER_MS,
                              straggler_ms=STRAGGLER_MS))

    if args.resume:
        done = {c.name for c in cells if is_complete(c.name)}
        if done:
            print(f"resume: skipping {len(done)} completed cells")
        cells = [c for c in cells if c.name not in done]

    print(f"{len(cells)} cells, ~{len(cells) * 55 / 60:.0f} min")
    failed = [c.name for c in cells if not run_cell(c)]
    hostcmd("python3", "-m", "gpuland.fabric", "clear")
    print(f"\nfabric cleared; {len(failed)} failed" +
          (": " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
