#!/usr/bin/env python3
"""Fabric calibration suite — the go/no-go gate before any experiment runs.

Run as root on the GPUland host with the 7 containers up and the repo synced
to the container-mounted path (containers see it at /work/gpuland).

Three questions, three subcommands (or `all`):

  rates       Do HTB classes deliver their nominal rates? (iperf3, TCP)
              Records achieved-vs-nominal for intra-pod, inter-pod (spine),
              circuit-up, and trickle paths.
  flip        How long from set_circuit() call to the new rate being
              *effective on the data path*? Trickle-rate UDP probe saturates
              the pair leaf; a paced sender + arrival logger give
              ~packet-spacing resolution; the changepoint minus the flip
              timestamp is the number the whole ε sweep depends on.
              GO if p99 is single-digit ms.
  contention  Does the packet arm actually congest? Two inter-pod iperf3
              flows into one destination must share the spine class
              (~R_spine/2 each) while an intra-pod flow is unaffected.

Results land in var/calibration/<test>.json and are summarized to stdout.
Record the numbers in a lab note.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpuland.fabric import PAIR_BASE, Fabric, FabricConfig, VethMap  # noqa: E402

CAL_DIR = Path(__file__).resolve().parent.parent / "var" / "calibration"
WORK = "/work/gpuland"  # repo path as seen from inside the containers


def dexec(node: int, *cmd: str, detach: bool = False, check: bool = True):
    args = ["docker", "exec"] + (["-d"] if detach else []) + [f"node{node}", *cmd]
    return subprocess.run(args, check=check, capture_output=True, text=True)


def iperf3(src: int, dst: int, cfg: FabricConfig, secs: int = 5) -> float:
    """One TCP flow src->dst; returns achieved bits/s (receiver side)."""
    dexec(dst, "pkill", "-f", "iperf3", check=False)
    dexec(dst, "iperf3", "-s", "-1", "-D", "-p", "5201")
    time.sleep(0.5)
    out = dexec(src, "iperf3", "-c", cfg.ips[dst], "-p", "5201",
                "-t", str(secs), "-J").stdout
    return float(json.loads(out)["end"]["sum_received"]["bits_per_second"])


def iperf3_pair(flows: list[tuple[int, int]], cfg: FabricConfig, secs: int = 5) -> list[float]:
    """Concurrent TCP flows (one per (src,dst)); returns achieved bits/s each."""
    for dst in {d for _, d in flows}:  # kill once per dst BEFORE starting any
        dexec(dst, "pkill", "-f", "iperf3", check=False)
    time.sleep(0.2)
    for i, (_, dst) in enumerate(flows):
        dexec(dst, "iperf3", "-s", "-1", "-D", "-p", str(5201 + i))
    time.sleep(0.5)
    procs = []
    for i, (src, dst) in enumerate(flows):
        procs.append(subprocess.Popen(
            ["docker", "exec", f"node{src}", "iperf3", "-c", cfg.ips[dst],
             "-p", str(5201 + i), "-t", str(secs), "-J"],
            stdout=subprocess.PIPE, text=True))
    results = []
    for p in procs:
        out, _ = p.communicate()
        results.append(float(json.loads(out)["end"]["sum_received"]["bits_per_second"]))
    return results


def pct(x: float, nominal: float) -> str:
    return f"{x / 1e6:8.1f} Mbit/s ({100 * x / nominal:5.1f}% of nominal)"


# ------------------------------------------------------------------ tests

def test_rates(fab: Fabric, cfg: FabricConfig, oversub: float) -> dict:
    res: dict = {"oversub": oversub}
    R, spine, tr = cfg.port_rate, int(cfg.port_rate / oversub), cfg.trickle_rate

    fab.build_packet(oversub)
    res["intra"] = iperf3(1, 0, cfg)          # same pod {0,1,2}
    res["inter_spine"] = iperf3(3, 0, cfg)    # crosses pods -> spine class
    print(f"  intra-pod  1->0 : {pct(res['intra'], R)}")
    print(f"  inter-pod  3->0 : {pct(res['inter_spine'], spine)}  [nominal = spine {spine/1e6:.0f} Mbit]")

    fab.build_circuit()
    res["trickle"] = iperf3(0, 3, cfg)
    print(f"  trickle    0->3 : {pct(res['trickle'], tr)}")
    fab.set_circuit(0, 3, up=True)
    time.sleep(0.2)
    res["circuit"] = iperf3(0, 3, cfg)
    fab.set_circuit(0, 3, up=False)
    print(f"  circuit    0->3 : {pct(res['circuit'], R)}")
    return res


def test_flip(fab: Fabric, cfg: FabricConfig, trials: int, src: int = 0, dst: int = 3) -> dict:
    fab.build_circuit()
    latencies_ms, api_ms = [], []
    for t in range(trials):
        rx_path = f"{WORK}/var/calibration/flip_rx_{t}.jsonl"
        # taskset: probe stalls masquerade as data-path latency, so pin the
        # probes to dedicated (arbitrary high) cores away from general load
        rx = subprocess.Popen(
            ["docker", "exec", f"node{dst}", "taskset", "-c", "96", "python3",
             f"{WORK}/gpuland/probes/udp_receiver.py",
             "--port", "9000", "--out", rx_path, "--duration", "6"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(0.8)  # container exec + interpreter start + bind
        tx = subprocess.Popen(
            ["docker", "exec", f"node{src}", "taskset", "-c", "32", "python3",
             f"{WORK}/gpuland/probes/udp_sender.py",
             "--dst", cfg.ips[dst], "--port", "9000",
             "--pps", "8000", "--size", "1200", "--duration", "5"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(2.0)  # settle at saturated trickle
        t_flip = time.monotonic_ns()
        api_ms.append(fab.set_circuit(src, dst, up=True))
        _, rx_err = rx.communicate(timeout=20)  # receiver exits after its duration
        tx.communicate(timeout=20)
        fab.set_circuit(src, dst, up=False)
        rx_file = CAL_DIR / f"flip_rx_{t}.jsonl"
        if not rx_file.exists():
            print(f"  trial {t:2d}: receiver wrote nothing; stderr: {rx_err.strip()[:300]}")
            continue
        lat = _flip_changepoint(rx_file, t_flip)
        if lat is not None:
            latencies_ms.append(lat)
            print(f"  trial {t:2d}: effective {lat:7.2f} ms   (api {api_ms[-1]:.2f} ms)")
        else:
            print(f"  trial {t:2d}: NO CHANGEPOINT FOUND — inspect flip_rx_{t}.jsonl")
        time.sleep(0.5)
    res = {"trials": trials, "effective_ms": latencies_ms, "api_ms": api_ms}
    if latencies_ms:
        res["summary"] = {
            "p50_ms": statistics.median(latencies_ms),
            "p99_ms": sorted(latencies_ms)[max(0, int(0.99 * len(latencies_ms)) - 1)],
            "max_ms": max(latencies_ms),
        }
        s = res["summary"]
        verdict = "GO" if s["p99_ms"] < 10 else "NO-GO (escalate: eBPF-EDT or coarser ε floor)"
        print(f"  => p50 {s['p50_ms']:.2f} ms  p99 {s['p99_ms']:.2f} ms  max {s['max_ms']:.2f} ms  [{verdict}]")
    return res


def _flip_changepoint(rx_file: Path, t_flip_ns: int, bucket_ms: float = 1.0) -> float | None:
    """First sustained arrival-rate step after t_flip, in ms after t_flip."""
    rows = [json.loads(line) for line in rx_file.read_text().splitlines()]
    if len(rows) < 100:
        return None
    b_ns = int(bucket_ms * 1e6)
    buckets: dict[int, int] = {}
    for r in rows:
        buckets[r["t_rx_ns"] // b_ns] = buckets.get(r["t_rx_ns"] // b_ns, 0) + 1
    flip_b = t_flip_ns // b_ns
    pre = [buckets.get(b, 0) for b in range(flip_b - 1000, flip_b)]
    pre_rate = statistics.mean(pre) if pre else 0
    post_max = max((buckets.get(b, 0) for b in range(flip_b, flip_b + 3000)), default=0)
    if post_max <= pre_rate * 1.3:
        return None
    thresh = (pre_rate + post_max) / 2
    for b in range(flip_b, flip_b + 3000):
        if all(buckets.get(bb, 0) >= thresh for bb in range(b, b + 5)):
            return (b * b_ns - t_flip_ns) / 1e6
    return None


def test_flip_kernel(fab: Fabric, cfg: FabricConfig, trials: int,
                     src: int = 0, dst: int = 3) -> dict:
    """Authoritative flip latency: poll the pair leaf's dequeue byte counter
    over netlink (~0.8 ms/sample) while a saturating UDP stream keeps the
    trickle queue full. The counter-rate step (the queued packets draining
    at the new rate) marks when the flip is effective on the data path.
    No in-container probe processes — their scheduling stalls polluted the
    e2e variant's tail."""
    from pyroute2 import IPRoute

    fab.build_circuit()
    ipr = IPRoute()
    idx = ipr.link_lookup(ifname=fab.vmap.veth(dst))[0]
    handle = 0x1_0000 | (PAIR_BASE + src)

    def read_bytes() -> int:
        for c in ipr.get_classes(index=idx):
            if c["handle"] == handle:
                return c.get_attr("TCA_STATS")["bytes"]
        raise RuntimeError("pair class vanished")

    trickle_Bps = cfg.trickle_rate / 8
    latencies = []
    for t in range(trials):
        tx = subprocess.Popen(
            ["docker", "exec", f"node{src}", "taskset", "-c", "32", "python3",
             f"{WORK}/gpuland/probes/udp_sender.py",
             "--dst", cfg.ips[dst], "--port", "9000",
             "--pps", "8000", "--size", "1200", "--duration", "4"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.5)  # trickle queue certainly full (fills in ~250 ms)
        samples: list[tuple[int, int]] = []
        t_flip_ns = None
        flip_at = time.monotonic() + 0.1
        t_end = time.monotonic() + 0.6
        while time.monotonic() < t_end:
            samples.append((time.monotonic_ns(), read_bytes()))
            if t_flip_ns is None and time.monotonic() >= flip_at:
                t_flip_ns = time.monotonic_ns()
                fab.set_circuit(src, dst, up=True)
        tx.communicate(timeout=15)
        fab.set_circuit(src, dst, up=False)
        # first inter-sample dequeue rate > 3x trickle after the flip = the
        # queued backlog draining at the new rate
        lat = None
        for (t0, b0), (t1, b1) in zip(samples, samples[1:]):
            if t1 <= t_flip_ns:
                continue
            rate_Bps = (b1 - b0) / ((t1 - t0) / 1e9)
            if rate_Bps > 3 * trickle_Bps:
                lat = (t1 - t_flip_ns) / 1e6
                break
        if lat is None:
            print(f"  trial {t:2d}: no rate step seen in window")
        else:
            latencies.append(lat)
            print(f"  trial {t:2d}: kernel-effective {lat:6.2f} ms")
        time.sleep(0.3)
    res = {"trials": trials, "kernel_ms": latencies}
    if latencies:
        res["summary"] = {
            "p50_ms": statistics.median(latencies),
            "p99_ms": sorted(latencies)[max(0, int(0.99 * len(latencies)) - 1)],
            "max_ms": max(latencies),
        }
        s = res["summary"]
        verdict = "GO" if s["p99_ms"] < 10 else "NO-GO (escalate: eBPF-EDT or coarser ε floor)"
        print(f"  => p50 {s['p50_ms']:.2f} ms  p99 {s['p99_ms']:.2f} ms  "
              f"max {s['max_ms']:.2f} ms  (~0.8 ms poll resolution)  [{verdict}]")
    return res


def test_contention(fab: Fabric, cfg: FabricConfig, oversub: float) -> dict:
    fab.build_packet(oversub)
    spine = int(cfg.port_rate / oversub)
    two = iperf3_pair([(3, 0), (4, 0)], cfg)          # both cross pods into node0
    mixed = iperf3_pair([(3, 0), (1, 0)], cfg)        # spine flow + intra flow
    print(f"  2 inter-pod -> node0 : {pct(two[0], spine)} + {pct(two[1], spine)}"
          f"   [expect ~{spine / 2e6:.0f} Mbit each]")
    print(f"  inter+intra -> node0 : spine {pct(mixed[0], spine)}, intra {pct(mixed[1], cfg.port_rate)}"
          f"   [intra must be unaffected]")
    return {"two_inter": two, "inter_plus_intra": mixed, "spine_nominal": spine}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("test", choices=["rates", "flip", "flip-e2e", "contention", "all"])
    ap.add_argument("--oversub", type=float, default=4.0)
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()

    CAL_DIR.mkdir(parents=True, exist_ok=True)
    cfg = FabricConfig.load()
    fab = Fabric(cfg, VethMap.load(cfg.n_nodes))
    todo = ["rates", "flip", "contention"] if args.test == "all" else [args.test]
    for name in todo:
        print(f"== {name}")
        if name == "rates":
            out = test_rates(fab, cfg, args.oversub)
        elif name == "flip":
            out = test_flip_kernel(fab, cfg, args.trials)
        elif name == "flip-e2e":
            out = test_flip(fab, cfg, args.trials)
        else:
            out = test_contention(fab, cfg, args.oversub)
        (CAL_DIR / f"{name}.json").write_text(json.dumps(out, indent=2))
    fab.clear()
    print(f"results in {CAL_DIR}/ — record them in a lab note")
    return 0


if __name__ == "__main__":
    sys.exit(main())
