#!/usr/bin/env python3
"""Power/thermal telemetry for the GPUland host — the box's black-box recorder.

The box hard-power-cuts under load (2026-07-28: six cuts in a day, PSU
suspected). Nothing survives such a cut except bytes already on the platter,
so this sampler **fsyncs every sample**: after a crash the last line of the
log is within one sample period of the instant power went away. That is the
whole point — a 1 Hz log that loses its tail buffer tells you nothing about
the moment you care about.

  # per-cell sampling (run_cells.py starts/stops this for you)
  python3 scripts/powerwatch.py sample --tag c1-oracle --hz 1

  # after a crash: what did the box look like on the way down, and was the
  # cut AC-side (PSU/wall) or board-side (thermal trip)?
  python3 scripts/powerwatch.py postmortem

  # what envelope has actually proven survivable?  -> --power-budget-w
  python3 scripts/powerwatch.py envelope

  # off-box parser check (no /sys, no nvidia-smi needed)
  python3 scripts/powerwatch.py selftest

Logs: var/power/<tag>.jsonl, one JSON object per sample. var/power/state.json
is the liveness marker that lets the next start distinguish "we exited" from
"the power went away underneath us".

Stdlib only. Host-side. Never writes to the BMC; the optional --bmc probe is
a read-only Redfish GET used purely as the AC-vs-board discriminator.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
POWER_DIR = REPO / "var" / "power"
STATE = POWER_DIR / "state.json"

# --- power-model constants -------------------------------------------------
# Everything the sampler cannot measure. The per-component numbers are logged
# alongside the estimate so a later, better-calibrated constant can be applied
# retroactively without re-running anything.
BASELINE_DC_W = float(os.environ.get("BASELINE_DC_W", "100"))  # board, 8×DIMM, NVMe, 3 fans
PSU_EFF = float(os.environ.get("PSU_EFF", "0.90"))             # RM850x, 80+ Gold, ~50% load
CPU_FALLBACK_W = float(os.environ.get("CPU_FALLBACK_W", "225"))  # EPYC TDP, used iff RAPL absent
CPU_SANE_W = float(os.environ.get("CPU_SANE_W", "500"))    # discard RAPL deltas above this
AC_SANE_W = float(os.environ.get("AC_SANE_W", "2000"))     # 15 A circuit tops out ~1800 W

# NVML clocks-throttle-reason bits. 0x80 is the one that matters here: the PSU
# asserting the power-brake pin is a PSU distress signal, not a GPU one.
THROTTLE_BITS = {
    0x0001: "gpu_idle", 0x0002: "app_clocks", 0x0004: "sw_power_cap",
    0x0008: "hw_slowdown", 0x0010: "sync_boost", 0x0020: "sw_thermal",
    0x0040: "hw_thermal", 0x0080: "hw_power_brake", 0x0100: "display_clocks",
}


def decode_throttle(mask: int | None) -> list[str]:
    if not mask:
        return []
    return [n for bit, n in THROTTLE_BITS.items() if mask & bit]


# ---------------------------------------------------------------- sensors

GPU_FIELDS = ["index", "power.draw", "power.limit", "temperature.gpu",
              "clocks.sm", "utilization.gpu", "clocks_throttle_reasons.active"]


def _num(s: str) -> float | None:
    s = s.strip()
    if not s or s.startswith("[") or s in ("N/A", "Not Supported"):
        return None
    try:
        return int(s, 16) if s.startswith("0x") else float(s)
    except ValueError:
        return None


def parse_gpu_csv(text: str, nfields: int) -> list[dict]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`.

    Split out from the subprocess call so it is testable off-box (selftest).
    """
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < nfields:
            continue
        v = [_num(p) for p in parts]
        row = {"i": int(v[0]) if v[0] is not None else len(rows),
               "w": v[1], "w_cap": v[2], "c": v[3], "sm_mhz": v[4], "util": v[5]}
        if nfields > 6:
            row["throttle"] = decode_throttle(int(v[6]) if v[6] is not None else 0)
        rows.append(row)
    return rows


class GpuReader:
    """nvidia-smi one-shot per sample. One call covers all 7 GPUs (~50 ms);
    the throttle-reason field is dropped if this driver rejects it."""

    def __init__(self) -> None:
        self.fields = GPU_FIELDS
        if not self._try(self.fields):
            self.fields = GPU_FIELDS[:-1]
            if not self._try(self.fields):
                self.fields = []

    def _try(self, fields: list[str]) -> bool:
        try:
            return self._run(fields) is not None
        except Exception:
            return False

    def _run(self, fields: list[str]) -> str | None:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return p.stdout if p.returncode == 0 else None

    def read(self) -> list[dict]:
        if not self.fields:
            return []
        try:
            out = self._run(self.fields)
        except Exception:
            return []
        return parse_gpu_csv(out, len(self.fields)) if out else []


class RaplReader:
    """CPU package power from the powercap energy counters (AMD Zen2+ exposes
    package energy through intel_rapl_msr since ~5.11). Energy is cumulative,
    so power needs two samples; the counter wraps at max_energy_range_uj."""

    def __init__(self) -> None:
        self.domains: list[tuple[Path, int]] = []
        root = Path("/sys/class/powercap")
        for d in sorted(root.glob("*:*")) if root.exists() else []:
            if ":" in d.name.split(":", 1)[1]:
                continue          # subdomain (core/uncore) — package only
            try:
                if not (d / "name").read_text().strip().startswith("package"):
                    continue
                rng = int((d / "max_energy_range_uj").read_text())
                (d / "energy_uj").read_text()   # permission check (often root-only)
                self.domains.append((d, rng))
            except OSError:
                continue
        self.prev: dict[Path, tuple[float, int]] = {}

    def read(self, now: float) -> float | None:
        """Watts across all packages since the previous call, or None."""
        if not self.domains:
            return None
        total = 0.0
        got = False
        for d, rng in self.domains:
            try:
                uj = int((d / "energy_uj").read_text())
            except OSError:
                continue
            prev = self.prev.get(d)
            self.prev[d] = (now, uj)
            if prev is None:
                continue
            dt = now - prev[0]
            duj = uj - prev[1]
            if duj < 0:
                duj += rng            # counter wrapped
            if dt > 0:
                w = duj / 1e6 / dt
                if w > CPU_SANE_W:
                    # A counter RESET (not a wrap) makes the += rng correction
                    # fabricate kilowatts — seen live: one 35.9 kW sample.
                    # Physically impossible for this socket; drop it.
                    continue
                total += w
                got = True
        return round(total, 1) if got else None


def hwmon_scan() -> dict:
    """CPU temp (k10temp Tctl/Tdie), fan RPMs, NVMe temps — whatever the box
    exposes. Generic on purpose: a chassis sensor we did not anticipate is
    exactly the kind of thing a post-mortem wants."""
    out: dict = {"cpu_c": None, "fans": {}, "temps": {}}
    root = Path("/sys/class/hwmon")
    for hw in sorted(root.glob("hwmon*")) if root.exists() else []:
        try:
            name = (hw / "name").read_text().strip()
        except OSError:
            continue
        for f in sorted(hw.glob("temp*_input")):
            try:
                val = int(f.read_text()) / 1000.0
            except OSError:
                continue
            lbl_f = hw / f.name.replace("_input", "_label")
            lbl = lbl_f.read_text().strip() if lbl_f.exists() else f.name[:-6]
            if name == "k10temp" and lbl in ("Tctl", "Tdie") and out["cpu_c"] is None:
                out["cpu_c"] = val
            out["temps"][f"{name}/{lbl}"] = round(val, 1)
        for f in sorted(hw.glob("fan*_input")):
            try:
                rpm = int(f.read_text())
            except OSError:
                continue
            out["fans"][f"{name}/{f.name[:-6]}"] = rpm
    return out


def bmc_alive(url: str, user: str, pw: str, timeout: float = 5.0) -> dict | None:
    """Read-only Redfish probe used as the AC-vs-board discriminator.

    A board-level thermal trip (THERMTRIP#) kills the host and leaves BMC
    standby alive, so the BMC's clock keeps running. A PSU/wall cut takes
    standby down too and the clock resets (this board has no BMC NTP). So:
    BMC clock far behind host clock after a crash => the cut was AC-side.
    """
    import base64
    import urllib.error
    import urllib.request
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url.rstrip("/") + "/redfish/v1/Managers/Self")
    tok = base64.b64encode(f"{user}:{pw}".encode()).decode()
    req.add_header("Authorization", "Basic " + tok)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            body = json.loads(r.read().decode())
    except Exception as e:
        return {"reachable": False, "err": str(e)[:120]}
    return {"reachable": True, "datetime": body.get("DateTime"),
            "status": (body.get("Status") or {}).get("Health")}


# ---------------------------------------------------------------- sampling

def estimate(gpus: list[dict], cpu_w: float | None) -> dict:
    """DC draw and the AC number that actually matters to the PSU's OCP.

    Components are kept in the record: the constants are estimates and this
    lets a later calibration (a wall meter, say) be applied retroactively.
    """
    gw = [g["w"] for g in gpus if g.get("w") is not None]
    gpu_total = round(sum(gw), 1) if gw else None
    cw = cpu_w if cpu_w is not None else CPU_FALLBACK_W
    dc = (gpu_total or 0.0) + cw + BASELINE_DC_W
    return {
        "gpu_w": gpu_total,
        "cpu_w": cpu_w,
        "cpu_w_src": "rapl" if cpu_w is not None else "assumed",
        "baseline_w": BASELINE_DC_W,
        "est_dc_w": round(dc, 1),
        "est_ac_w": round(dc / PSU_EFF, 1),
    }


def sample_once(gpu: GpuReader, rapl: RaplReader, t0: float) -> dict:
    now = time.monotonic()
    gpus = gpu.read()
    cpu_w = rapl.read(now)
    hw = hwmon_scan()
    rec = {
        "t": round(now - t0, 3),
        "wall": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpus": [{"i": g["i"], "w": g["w"], "c": g["c"], "sm": g["sm_mhz"],
                  "u": g["util"], **({"thr": g["throttle"]} if g.get("throttle") else {})}
                 for g in gpus],
        "cpu_c": hw["cpu_c"],
        "fans": hw["fans"],
    }
    rec.update(estimate(gpus, cpu_w))
    return rec


def cmd_sample(args: argparse.Namespace) -> int:
    POWER_DIR.mkdir(parents=True, exist_ok=True)
    log = POWER_DIR / f"{args.tag}.jsonl"

    # Pin off the timing-critical cores. The controller sits on CTRL_CPU
    # (32,33) and NCCL socket threads are spread elsewhere; a 1 Hz sampler
    # that lands on either would show up in the latency tails we publish.
    if args.cpu is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {int(c) for c in str(args.cpu).split(",")})
        except OSError as e:
            print(f"powerwatch: could not pin to cpu {args.cpu}: {e}", flush=True)

    gpu, rapl = GpuReader(), RaplReader()
    t0 = time.monotonic()
    rapl.read(t0)             # prime the energy counter (first delta needs two)

    prev_state = read_state()
    if prev_state:
        # Keep one generation only: embedding the previous state whole would
        # nest its own "prev" and grow the chain by one level per session.
        prev_state.pop("prev", None)
    write_state({"tag": args.tag, "log": str(log), "clean_exit": False,
                 "boot_id": boot_id(), "started_wall": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "hz": args.hz, "budget_w": args.budget_w, "prev": prev_state})

    # A previous session that never marked clean_exit, under a different boot
    # id, means the box went down underneath it. Record that immediately —
    # while the evidence is still fresh and before this run can overwrite it.
    if prev_state and not prev_state.get("clean_exit"):
        pm = postmortem(prev_state, bmc=args.bmc)
        (POWER_DIR / "postmortem.jsonl").open("a").write(json.dumps(pm) + "\n")
        print(f"powerwatch: previous session '{prev_state.get('tag')}' ended "
              f"without a clean exit — post-mortem appended "
              f"(verdict: {pm.get('verdict')})", flush=True)

    stop = {"now": False}

    def _stop(_sig, _frm):
        stop["now"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    period = 1.0 / max(args.hz, 0.05)
    peak = 0.0
    n = 0
    with log.open("a", buffering=1) as fh:
        fd = fh.fileno()
        nxt = time.monotonic()
        while not stop["now"]:
            rec = sample_once(gpu, rapl, t0)
            peak = max(peak, rec.get("est_ac_w") or 0.0)
            rec["peak_ac_w"] = round(peak, 1)
            if args.budget_w:
                rec["over_budget"] = (rec.get("est_ac_w") or 0.0) > args.budget_w
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fd)      # THE line that makes a crash post-mortem possible
            n += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
        # End marker, in the log itself rather than only in state.json: it is
        # what lets `envelope` tell a session that finished from one the box
        # ended, per log, long after state.json has moved on.
        fh.write(json.dumps({"t": round(time.monotonic() - t0, 3), "end": "clean",
                             "samples": n, "peak_ac_w": round(peak, 1)}) + "\n")
        fh.flush()
        os.fsync(fd)

    mark_clean_exit(n, peak)
    print(f"powerwatch: {n} samples, peak est {peak:.0f} W AC -> {log}", flush=True)
    return 0


# ---------------------------------------------------------------- state

def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def read_state() -> dict | None:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return None


def write_state(d: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    os.replace(tmp, STATE)


def mark_clean_exit(n: int, peak: float) -> None:
    s = read_state() or {}
    s.update({"clean_exit": True, "samples": n, "peak_ac_w": round(peak, 1),
              "ended_wall": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    write_state(s)


# ---------------------------------------------------------------- post-mortem

def tail_records(path: Path, n: int) -> list[dict]:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-n:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue          # a torn last line is itself evidence of a hard cut
    return out


def _cmd(*argv) -> str | None:
    try:
        p = subprocess.run(list(argv), capture_output=True, text=True, timeout=20)
        return (p.stdout or p.stderr).strip()[-4000:]
    except Exception:
        return None


def postmortem(state: dict, bmc: str | None = None,
               cur_boot: str | None = None) -> dict:
    """Reconstruct the last seconds before a hard cut and classify it.

    This automates the 2026-07-28 diagnostic chain: the discriminator between
    an AC-side cut (PSU, cord, breaker) and a board-level trip (THERMTRIP#) is
    whether BMC standby survived, and the CPU temperature at the cut tells you
    whether a thermal story was ever plausible.
    """
    log = Path(state.get("log", ""))
    recs = tail_records(log, 60)
    last = recs[-1] if recs else None
    prev_boot = state.get("boot_id", "")
    cur_boot = boot_id() if cur_boot is None else cur_boot

    torn = False
    try:
        raw = log.read_text(errors="replace").splitlines()
        torn = bool(raw) and not raw[-1].strip().endswith("}")
    except OSError:
        pass

    ac = [r.get("est_ac_w") for r in recs if r.get("est_ac_w") is not None]
    temps = [r.get("cpu_c") for r in recs if r.get("cpu_c") is not None]
    dpdt = None
    if len(ac) > 1:
        dpdt = round(max(b - a for a, b in zip(ac, ac[1:])), 1)

    pm = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tag": state.get("tag"),
        "log": str(log),
        "rebooted": bool(prev_boot and cur_boot and prev_boot != cur_boot),
        "prev_boot_id": prev_boot, "cur_boot_id": cur_boot,
        "torn_last_line": torn,
        "last_sample": last,
        "last_wall": (last or {}).get("wall"),
        "seconds_covered": round((last or {}).get("t", 0) - (recs[0].get("t", 0) if recs else 0), 1),
        "ac_w_last": ac[-1] if ac else None,
        "ac_w_max_60s": max(ac) if ac else None,
        "ac_w_max_step": dpdt,
        "cpu_c_last": temps[-1] if temps else None,
        "cpu_c_max_60s": max(temps) if temps else None,
        "throttle_last": sorted({t for g in (last or {}).get("gpus", [])
                                 for t in g.get("thr", [])}),
        "journal_prev_boot": _cmd("journalctl", "-b", "-1", "-n", "60", "--no-pager"),
        "boots": _cmd("journalctl", "--list-boots", "--no-pager"),
    }
    if bmc:
        user = os.environ.get("BMC_USER", "admin")
        pw = os.environ.get("BMC_PASS", "")
        pm["bmc"] = bmc_alive(bmc, user, pw) if pw else {"skipped": "set BMC_PASS"}

    # Classification. Deliberately conservative: it names the evidence rather
    # than pretending to more certainty than one crash supports.
    cpu_c = pm["cpu_c_max_60s"]
    if not pm["rebooted"]:
        pm["verdict"] = "no reboot detected — sampler died, box did not"
    elif cpu_c is not None and cpu_c >= 85:
        pm["verdict"] = f"thermal plausible: CPU reached {cpu_c:.0f} C before the cut"
    elif "hw_power_brake" in pm["throttle_last"]:
        pm["verdict"] = "PSU power-brake asserted before the cut — supply-side"
    elif cpu_c is not None:
        pm["verdict"] = (f"NOT thermal: CPU was {cpu_c:.0f} C at the cut. "
                         "Supply-side (PSU/cord/breaker) unless the BMC clock survived")
    else:
        pm["verdict"] = "insufficient telemetry"
    return pm


def cmd_postmortem(args: argparse.Namespace) -> int:
    state = read_state()
    if not state:
        print("no var/power/state.json — nothing has run under powerwatch yet")
        return 1
    if state.get("clean_exit") and not args.force:
        print(f"last session '{state.get('tag')}' exited cleanly "
              f"({state.get('samples')} samples, peak {state.get('peak_ac_w')} W AC). "
              "Use --force to dump it anyway.")
        return 0
    pm = postmortem(state, bmc=args.bmc)
    print(json.dumps({k: v for k, v in pm.items()
                      if k not in ("journal_prev_boot", "boots")}, indent=2))
    if pm.get("journal_prev_boot"):
        print("\n--- journalctl -b -1 (tail) ---\n" + pm["journal_prev_boot"][-1500:])
    print("\nverdict:", pm["verdict"])
    return 0


# ---------------------------------------------------------------- envelope

def cmd_envelope(args: argparse.Namespace) -> int:
    """Which power levels have actually survived, and which killed the box.

    A cell whose telemetry exists but whose manifest does not is a cell that
    died mid-run — that is the crash set. The recommended budget sits below
    the lowest peak that ever preceded a death.
    """
    runs = REPO / "var" / "runs"
    survived, died = [], []
    for log in sorted(POWER_DIR.glob("*.jsonl")):
        if log.name == "postmortem.jsonl":
            continue
        tag = log.stem
        all_recs = tail_records(log, 10 ** 7)
        ended_clean = bool(all_recs) and all_recs[-1].get("end") == "clean"
        recs = [r for r in all_recs if r.get("est_ac_w") is not None]
        glitched = [r for r in recs if r["est_ac_w"] > AC_SANE_W]
        if glitched:
            # Pre-guard logs can carry counter-reset samples (est in the kW
            # range); a budget derived from one would be meaningless.
            print(f"  ({tag}: ignoring {len(glitched)} glitched samples "
                  f"> {AC_SANE_W:.0f} W est AC)")
            recs = [r for r in recs if r["est_ac_w"] <= AC_SANE_W]
        if not recs:
            continue
        ac = [r["est_ac_w"] for r in recs]
        row = {
            "tag": tag, "samples": len(ac),
            "p50": round(statistics.median(ac), 1),
            "p99": round(sorted(ac)[max(0, int(len(ac) * 0.99) - 1)], 1),
            "max": round(max(ac), 1),
            "max_step": round(max((b - a for a, b in zip(ac, ac[1:])), default=0.0), 1),
            "cpu_c_max": max((r["cpu_c"] for r in recs if r.get("cpu_c")), default=None),
            "minutes": round((recs[-1]["t"] - recs[0]["t"]) / 60, 1),
        }
        # Died = the sampler never got to write its end marker AND no manifest
        # was produced. Either one alone is enough to prove the box outlived
        # the cell (a SIGKILLed sampler leaves no marker but harms nothing).
        alive = ended_clean or (runs / tag / "manifest.json").exists()
        row["ended_clean"] = ended_clean
        (survived if alive else died).append(row)

    def show(title, rows):
        print(f"\n{title} ({len(rows)})")
        if not rows:
            print("  (none)")
            return
        print(f"  {'cell':<22}{'min':>6}{'p50':>8}{'p99':>8}{'max':>8}{'step':>7}"
              f"{'cpuC':>7}")
        for r in sorted(rows, key=lambda r: -r["max"]):
            print(f"  {r['tag']:<22}{r['minutes']:>6.1f}{r['p50']:>8.0f}"
                  f"{r['p99']:>8.0f}{r['max']:>8.0f}{r['max_step']:>7.0f}"
                  f"{(r['cpu_c_max'] or 0):>7.0f}")

    show("survived (clean end marker or a manifest)", survived)
    show("DIED mid-cell (no end marker, no manifest)", died)

    if died:
        floor = min(r["max"] for r in died)
        rec = int(floor * 0.85 // 10 * 10)
        print(f"\nlowest peak preceding a death: {floor:.0f} W AC (est)")
        print(f"recommended: --power-budget-w {rec}   (85% of it)")
    elif survived:
        hi = max(r["max"] for r in survived)
        print(f"\nno deaths recorded. Highest survived peak: {hi:.0f} W AC (est). "
              f"A budget of {int(hi * 1.1 // 10 * 10)} W keeps that headroom explicit.")
    else:
        print("\nno telemetry yet — run a cell under powerwatch first.")
    print("\nNB: est_ac_w is a model (GPU + CPU + "
          f"{BASELINE_DC_W:.0f} W baseline) / {PSU_EFF:.2f}, not a wall "
          "measurement. Components are in each record; re-derive if you meter it.")
    return 0


# ---------------------------------------------------------------- selftest

def cmd_selftest(_args: argparse.Namespace) -> int:
    """Exercise the parsers off-box (no /sys, no nvidia-smi)."""
    fails = []

    def check(name, cond):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")
        if not cond:
            fails.append(name)

    csv = ("0, 58.12, 60.00, 71, 1590, 100, 0x0000000000000004\n"
           "1, [N/A], 60.00, 68, 1590, 99, 0x0000000000000080\n"
           "2, 12.30, 60.00, 41, 300, 0, 0x0000000000000001\n")
    rows = parse_gpu_csv(csv, 7)
    print("parse_gpu_csv:")
    check("three rows", len(rows) == 3)
    check("power parsed", rows[0]["w"] == 58.12)
    check("N/A -> None", rows[1]["w"] is None)
    check("sw_power_cap decoded", rows[0]["throttle"] == ["sw_power_cap"])
    check("hw_power_brake decoded", rows[1]["throttle"] == ["hw_power_brake"])
    check("short query tolerated", len(parse_gpu_csv("0, 58.1, 60, 71, 1590, 100", 6)) == 1)

    print("estimate:")
    est = estimate([{"w": 60.0} for _ in range(7)], 200.0)
    check("gpu total", est["gpu_w"] == 420.0)
    check("dc = 420+200+baseline", est["est_dc_w"] == round(420 + 200 + BASELINE_DC_W, 1))
    check("ac = dc/eff", est["est_ac_w"] == round((420 + 200 + BASELINE_DC_W) / PSU_EFF, 1))
    check("rapl-absent falls back to TDP",
          estimate([], None)["est_dc_w"] == round(CPU_FALLBACK_W + BASELINE_DC_W, 1))
    check("source recorded", estimate([], None)["cpu_w_src"] == "assumed")

    print("postmortem classification:")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "t.jsonl"
        log.write_text("".join(json.dumps(
            {"t": float(i), "wall": "x", "est_ac_w": 300 + i, "cpu_c": 52.0,
             "gpus": []}) + "\n" for i in range(20)))
        pm = postmortem({"log": str(log), "tag": "t", "boot_id": "OLD"}, cur_boot="NEW")
        check("reboot detected", pm["rebooted"] is True)
        check("max over window", pm["ac_w_max_60s"] == 319)
        check("cool CPU -> not thermal", pm["verdict"].startswith("NOT thermal"))
        log.write_text('{"t":1,"est_ac_w":300,"cpu_c":91.0,"gpus":[]}\n')
        check("hot CPU -> thermal plausible",
              postmortem({"log": str(log), "boot_id": "OLD"}, cur_boot="NEW")["verdict"]
              .startswith("thermal plausible"))
        log.write_text('{"t":1,"est_ac_w":300,"cpu_c":50.0,"gpus":[{"i":0,"thr":["hw_power_brake"]}]}\n')
        check("power brake wins over generic",
              "power-brake" in postmortem({"log": str(log), "boot_id": "OLD"},
                                          cur_boot="NEW")["verdict"])
        log.write_text('{"t":1,"est_ac_w":300,"cpu_c":50.0,"gpus":[]}\n{"t":2,"est_ac')
        check("torn tail detected",
              postmortem({"log": str(log), "boot_id": "OLD"},
                         cur_boot="NEW")["torn_last_line"] is True)

    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
    return 1 if fails else 0


# ---------------------------------------------------------------- cli

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="log power/thermal telemetry until killed")
    s.add_argument("--tag", required=True, help="log name: var/power/<tag>.jsonl")
    s.add_argument("--hz", type=float, default=1.0)
    s.add_argument("--cpu", default="34", help="pin the sampler here (disjoint "
                   "from CTRL_CPU and the NCCL threads); '' to leave unpinned")
    s.add_argument("--budget-w", type=float, default=None,
                   help="flag samples above this estimated AC draw")
    s.add_argument("--bmc", default=None, help="Redfish base URL for the "
                   "AC-vs-board discriminator on the previous crash (read-only)")
    s.set_defaults(fn=cmd_sample)

    p = sub.add_parser("postmortem", help="explain the last hard cut")
    p.add_argument("--force", action="store_true")
    p.add_argument("--bmc", default=None)
    p.set_defaults(fn=cmd_postmortem)

    e = sub.add_parser("envelope", help="survivable power envelope from the logs")
    e.set_defaults(fn=cmd_envelope)

    t = sub.add_parser("selftest", help="parser checks, runs off-box")
    t.set_defaults(fn=cmd_selftest)

    args = ap.parse_args()
    if getattr(args, "cpu", None) == "":
        args.cpu = None
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
