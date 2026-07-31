#!/usr/bin/env python3
"""GPUland emulated-fabric data plane.

One physical host emulates a 7-node network: each container (node0..node6,
one GPU each) reaches the others through a host-side veth, and HTB rate
limiters on those veths play the role of switch ports, an oversubscribed
spine, and optical circuits. Shaping is applied on the host-side veth's
egress toward the container, i.e. on traffic *into* node d — the node's
ingress port.

Two fabric modes, matching the paper's A/B arms:

Arm A — packet (build_packet): static, no runtime changes.
    veth_d root 1: htb (default 0x99)
    └── 1:1    port class            rate R      ceil R
        ├── 1:99  default leaf      (control/unclassified traffic)
        ├── 1:3s  intra-pod leaf    rate R/(n-1) ceil R      (per source s)
        ├── 1:10  spine inner class rate R/K     ceil R/K    (K = oversub)
        │   └── 1:4s  spine leaf    rate share   ceil R/K    (per inter-pod source s)
        └── (pfifo, buffer_pkts, under every leaf)
    u32 filters on src IP steer each source's traffic to its leaf.
    Inter-pod flows into node d share the spine inner class — the
    oversubscription mechanism that produces m_cong > 1 on exposed traffic.

Arm B — circuit (build_circuit): the story's "electrical leaf, optical
spine" — intra-pod pairs are static full-rate leaves *identical to arm A's*
(pods are packet switches in both arms; the arms differ only in the spine),
and only inter-pod pairs are circuit leaves, rate-flipped at runtime.
    veth_d root 1: htb (default 0x99)
    └── 1:1    port class           rate R       ceil R
        ├── 1:99  default leaf
        ├── 1:3s  intra-pod leaf    rate R/(n-1) ceil R      (per source s)
        └── 1:5s  pair leaf (s→d, inter-pod only)
                                    rate trickle ceil trickle   [no circuit]
                                    rate R       ceil R          [circuit up]
    A "circuit" for (s, d) = that pair leaf at full rate; tearing it down
    returns it to the trickle rate (kept > 0 so TCP/NCCL connections
    survive — the Etalon trick). The flip primitive is an in-place HTB
    class change (validated on this testbed 2026-07-24); no filters are
    touched in the hot path. Hot path goes over netlink (pyroute2) when
    available, shelling out to tc(8) otherwise.

Spine semantics caveat: the spine class lives per destination veth, so it
emulates a thin per-destination downlink (contention among inter-pod flows
into the same node), not one shared spine trunk. Calibration must confirm
the workload's inter-pod flows actually contend; the upgrade path to a
single shared trunk is an IFB device (see docs/design.md).

Must run as root on the GPUland host. tc classid minors are hex on the CLI;
all minors here are formatted with ':x'.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VAR_DIR = REPO_ROOT / "var"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "fabric.yaml"

# classid minors
PORT = 0x1
SPINE = 0x10
INTRA_BASE = 0x30      # + src index
SPINE_LEAF_BASE = 0x40  # + src index
PAIR_BASE = 0x50       # + src index
DEFAULT_LEAF = 0x99

FILTER_PRIO_BASE = 100  # + src index

LEAF_QUANTUM = 60000  # bytes; keeps HTB from deriving huge quanta at gbit rates


def parse_rate(s: str | int) -> int:
    """'2gbit' / '50mbit' / '2000000000' -> bits per second (tc convention: SI)."""
    if isinstance(s, int):
        return s
    m = re.fullmatch(r"\s*([\d.]+)\s*([kmg]?)bit\s*", s.lower())
    if not m:
        return int(s)
    mult = {"": 1, "k": 10**3, "m": 10**6, "g": 10**9}[m.group(2)]
    return int(float(m.group(1)) * mult)


def fmt_rate(bps: int) -> str:
    return f"{bps}bit"


@dataclass
class FabricConfig:
    n_nodes: int
    ips: list[str]
    pods: list[list[int]]
    port_rate: int      # bits/s
    trickle_rate: int   # bits/s
    buffer_pkts: int

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> "FabricConfig":
        import yaml  # host-only dependency; pip install pyyaml

        raw = yaml.safe_load(Path(path).read_text())
        n = int(raw["nodes"])
        ips = [raw["ip_template"].format(i=i) for i in range(n)]
        return cls(
            n_nodes=n,
            ips=ips,
            pods=[list(p) for p in raw["pods"]],
            port_rate=parse_rate(raw["rates"]["port"]),
            trickle_rate=parse_rate(raw["rates"]["trickle"]),
            buffer_pkts=int(raw.get("buffer_packets", 500)),
        )

    def pod_of(self, i: int) -> int:
        for p, members in enumerate(self.pods):
            if i in members:
                return p
        raise ValueError(f"node {i} in no pod")

    def same_pod(self, a: int, b: int) -> bool:
        return self.pod_of(a) == self.pod_of(b)


# ---------------------------------------------------------------- veth map

class VethMap:
    """node index -> host-side veth name, discovered once and cached.

    Discovery pairs each container's eth0 iflink with host veth ifindexes
    (one docker exec per node — slow, ~0.5 s each). The cache is validated
    cheaply on load: if any cached veth vanished or changed ifindex (i.e.
    a container was restarted), the whole map is rediscovered.
    """

    CACHE = VAR_DIR / "veth_map.json"

    def __init__(self, mapping: dict[int, dict]):
        self.mapping = mapping  # idx -> {"veth": str, "ifindex": int}

    def veth(self, idx: int) -> str:
        return self.mapping[idx]["veth"]

    @classmethod
    def load(cls, n_nodes: int) -> "VethMap":
        if cls.CACHE.exists():
            cached = {int(k): v for k, v in json.loads(cls.CACHE.read_text()).items()}
            if set(cached) == set(range(n_nodes)) and all(cls._valid(v) for v in cached.values()):
                return cls(cached)
        return cls.discover(n_nodes)

    @staticmethod
    def _valid(entry: dict) -> bool:
        p = Path(f"/sys/class/net/{entry['veth']}/ifindex")
        try:
            return int(p.read_text()) == entry["ifindex"]
        except OSError:
            return False

    @classmethod
    def discover(cls, n_nodes: int) -> "VethMap":
        host_veths = {}
        for p in Path("/sys/class/net").glob("veth*/ifindex"):
            host_veths[int(p.read_text())] = p.parent.name
        mapping: dict[int, dict] = {}
        for i in range(n_nodes):
            iflink = int(
                subprocess.run(
                    ["docker", "exec", f"node{i}", "cat", "/sys/class/net/eth0/iflink"],
                    check=True, capture_output=True, text=True,
                ).stdout
            )
            if iflink not in host_veths:
                raise RuntimeError(f"no host veth for node{i} (iflink {iflink})")
            veth = host_veths[iflink]
            ifindex = int(Path(f"/sys/class/net/{veth}/ifindex").read_text())
            mapping[i] = {"veth": veth, "ifindex": ifindex}
        VAR_DIR.mkdir(exist_ok=True)
        cls.CACHE.write_text(json.dumps(mapping, indent=2))
        return cls(mapping)


# ---------------------------------------------------------------- backends

class ShellTc:
    """tc(8) via subprocess. Correctness-first path for build/teardown;
    also the hot-path fallback when pyroute2 is unavailable."""

    def _run(self, *args: str) -> None:
        p = subprocess.run(["tc", *args], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"tc {' '.join(args)} -> {p.stderr.strip()}")

    def root_htb(self, dev: str) -> None:
        # HTB rejects qdisc "change", which is what replace-over-existing
        # becomes — so tear down any old tree first (builds are idempotent).
        self.del_root(dev)
        self._run("qdisc", "add", "dev", dev, "root", "handle", "1:",
                  "htb", "default", f"{DEFAULT_LEAF:x}")

    def add_class(self, dev: str, parent: int, minor: int, rate: int, ceil: int,
                  quantum: int | None = LEAF_QUANTUM) -> None:
        args = ["class", "replace", "dev", dev, "parent", f"1:{parent:x}",
                "classid", f"1:{minor:x}", "htb",
                "rate", fmt_rate(rate), "ceil", fmt_rate(ceil)]
        if quantum:
            args += ["quantum", str(quantum)]
        self._run(*args)

    def change_class(self, dev: str, parent: int, minor: int, rate: int, ceil: int) -> None:
        self._run("class", "change", "dev", dev, "parent", f"1:{parent:x}",
                  "classid", f"1:{minor:x}", "htb",
                  "rate", fmt_rate(rate), "ceil", fmt_rate(ceil),
                  "quantum", str(LEAF_QUANTUM))

    def leaf_fifo(self, dev: str, minor: int, limit: int) -> None:
        self._run("qdisc", "replace", "dev", dev, "parent", f"1:{minor:x}",
                  "handle", f"{minor:x}:", "pfifo", "limit", str(limit))

    def filter_src(self, dev: str, prio: int, src_ip: str, minor: int) -> None:
        self._run("filter", "replace", "dev", dev, "protocol", "ip",
                  "parent", "1:", "prio", str(prio), "u32",
                  "match", "ip", "src", f"{src_ip}/32", "flowid", f"1:{minor:x}")

    def del_root(self, dev: str) -> None:
        subprocess.run(["tc", "qdisc", "del", "dev", dev, "root"],
                       capture_output=True, text=True)

    def show(self, dev: str) -> str:
        return subprocess.run(["tc", "-s", "class", "show", "dev", dev],
                              check=True, capture_output=True, text=True).stdout


class NetlinkTc:
    """Hot-path class changes over rtnetlink (pyroute2): sub-ms per op,
    vs several ms per tc(8) fork+exec."""

    def __init__(self) -> None:
        from pyroute2 import IPRoute  # raises ImportError if absent

        self.ipr = IPRoute()
        self._ifindex: dict[str, int] = {}

    def _idx(self, dev: str) -> int:
        if dev not in self._ifindex:
            self._ifindex[dev] = self.ipr.link_lookup(ifname=dev)[0]
        return self._ifindex[dev]

    def change_class(self, dev: str, parent: int, minor: int, rate: int, ceil: int) -> None:
        self.ipr.tc(
            "replace-class", "htb", self._idx(dev), 0x1_0000 | minor,
            parent=0x1_0000 | parent,
            rate=rate // 8, ceil=ceil // 8,  # pyroute2 takes bytes/s
            quantum=LEAF_QUANTUM,
        )


# ---------------------------------------------------------------- fabric

class Fabric:
    """Builds the HTB hierarchy on all veths and flips circuits at runtime.

    Every circuit flip is appended to var/fabric_events.jsonl with a
    CLOCK_MONOTONIC timestamp and the API latency — the controller and the
    analysis pipeline both consume this log.
    """

    def __init__(self, cfg: FabricConfig, vmap: VethMap, prefer_netlink: bool = True):
        self.cfg = cfg
        self.vmap = vmap
        self.shell = ShellTc()
        self.nl: NetlinkTc | None = None
        if prefer_netlink:
            try:
                self.nl = NetlinkTc()
            except ImportError:
                print("fabric: pyroute2 not available, hot path will shell out to tc",
                      file=sys.stderr)
        self.circuits: set[tuple[int, int]] = set()
        VAR_DIR.mkdir(exist_ok=True)
        self._events = (VAR_DIR / "fabric_events.jsonl").open("a")

    def _event(self, **kv) -> None:
        kv["t_mono"] = time.monotonic()
        self._events.write(json.dumps(kv) + "\n")
        self._events.flush()

    # -- build (cold path, shell tc) --

    def build_packet(self, oversub: float) -> None:
        cfg = self.cfg
        R = cfg.port_rate
        spine = int(R / oversub)
        for d in range(cfg.n_nodes):
            dev = self.vmap.veth(d)
            intra = [s for s in range(cfg.n_nodes) if s != d and cfg.same_pod(s, d)]
            inter = [s for s in range(cfg.n_nodes) if s != d and not cfg.same_pod(s, d)]
            self.shell.root_htb(dev)
            self.shell.add_class(dev, 0, PORT, R, R, quantum=None)
            self.shell.add_class(dev, PORT, DEFAULT_LEAF, R // 10, R)
            self.shell.leaf_fifo(dev, DEFAULT_LEAF, cfg.buffer_pkts)
            for s in intra:
                minor = INTRA_BASE + s
                self.shell.add_class(dev, PORT, minor, R // (cfg.n_nodes - 1), R)
                self.shell.leaf_fifo(dev, minor, cfg.buffer_pkts)
                self.shell.filter_src(dev, FILTER_PRIO_BASE + s, cfg.ips[s], minor)
            self.shell.add_class(dev, PORT, SPINE, spine, spine)
            for s in inter:
                minor = SPINE_LEAF_BASE + s
                self.shell.add_class(dev, SPINE, minor, max(spine // len(inter), 1000), spine)
                self.shell.leaf_fifo(dev, minor, cfg.buffer_pkts)
                self.shell.filter_src(dev, FILTER_PRIO_BASE + s, cfg.ips[s], minor)
        self._event(op="build", mode="packet", oversub=oversub,
                    port_rate=R, spine_rate=spine)

    def build_circuit(self) -> None:
        cfg = self.cfg
        R, tr = cfg.port_rate, cfg.trickle_rate
        for d in range(cfg.n_nodes):
            dev = self.vmap.veth(d)
            self.shell.root_htb(dev)
            self.shell.add_class(dev, 0, PORT, R, R, quantum=None)
            self.shell.add_class(dev, PORT, DEFAULT_LEAF, R // 10, R)
            self.shell.leaf_fifo(dev, DEFAULT_LEAF, cfg.buffer_pkts)
            for s in range(cfg.n_nodes):
                if s == d:
                    continue
                if cfg.same_pod(s, d):  # electrical leaf: same static class as arm A
                    minor = INTRA_BASE + s
                    self.shell.add_class(dev, PORT, minor, R // (cfg.n_nodes - 1), R)
                else:                   # optical spine: circuit leaf, starts dark
                    minor = PAIR_BASE + s
                    self.shell.add_class(dev, PORT, minor, tr, tr)
                self.shell.leaf_fifo(dev, minor, cfg.buffer_pkts)
                self.shell.filter_src(dev, FILTER_PRIO_BASE + s, cfg.ips[s], minor)
        self.circuits = set()
        self._event(op="build", mode="circuit", port_rate=R, trickle_rate=tr)

    # -- flips (hot path) --

    def set_circuit(self, src: int, dst: int, up: bool) -> float:
        """Flip one directed pair; returns API latency in ms."""
        cfg = self.cfg
        if cfg.same_pod(src, dst):
            raise ValueError(f"({src},{dst}) is intra-pod: circuits only cross the spine")
        rate = cfg.port_rate if up else cfg.trickle_rate
        dev = self.vmap.veth(dst)
        minor = PAIR_BASE + src
        t0 = time.perf_counter()
        backend = self.nl or self.shell
        try:
            backend.change_class(dev, PORT, minor, rate, rate)
        except Exception:
            if backend is self.nl:  # netlink hiccup: fall back, keep going
                self.shell.change_class(dev, PORT, minor, rate, rate)
            else:
                raise
        api_ms = (time.perf_counter() - t0) * 1e3
        if up:
            self.circuits.add((src, dst))
        else:
            self.circuits.discard((src, dst))
        self._event(op="flip", src=src, dst=dst, up=up, api_ms=round(api_ms, 4))
        return api_ms

    def set_circuits(self, pairs: set[tuple[int, int]]) -> None:
        """Delta-apply a full crossbar state (a real OCS allows at most one
        circuit per input port and per output port; violations are the
        controller's bug, so warn loudly rather than refuse)."""
        for coord in (0, 1):
            seen: dict[int, int] = {}
            for pair in pairs:
                if pair[coord] in seen:
                    print(f"fabric: WARNING crossbar violation on {'src' if coord == 0 else 'dst'} "
                          f"port {pair[coord]}: {pairs}", file=sys.stderr)
                seen[pair[coord]] = 1
        for src, dst in self.circuits - pairs:
            self.set_circuit(src, dst, up=False)
        for src, dst in pairs - self.circuits:
            self.set_circuit(src, dst, up=True)

    # -- reconciliation (boundary path, shell tc) --

    # tc(8) prints "class htb 1:53 parent 1:1 leaf 53: prio 0 rate 40Mbit
    # ceil 40Mbit ..." — units are SI and case varies across tc versions.
    _CLASS_RE = re.compile(
        r"class htb 1:([0-9a-f]+) .*?\brate ([\d.]+)([KMGkmg]?)bit", re.I)

    def kernel_pair_state(self, dsts: set[int] | None = None
                          ) -> dict[tuple[int, int], int]:
        """(src, dst) -> pair-leaf rate in bit/s, read back from the kernel
        rather than the mirror. Shell path only: this never runs hot."""
        out: dict[tuple[int, int], int] = {}
        units = {"": 1, "k": 10**3, "m": 10**6, "g": 10**9}
        for d in sorted(dsts) if dsts is not None else range(self.cfg.n_nodes):
            txt = self.shell.show(self.vmap.veth(d))
            for m in self._CLASS_RE.finditer(txt):
                src = int(m.group(1), 16) - PAIR_BASE
                if 0 <= src < self.cfg.n_nodes:
                    out[(src, d)] = int(
                        float(m.group(2)) * units[m.group(3).lower()])
        return out

    def reconcile(self) -> list[tuple[int, int]]:
        """Repair kernel/mirror drift on the pair leaves; returns the drifted
        pairs. A delta-apply against `self.circuits` is only sound while the
        mirror is true — one silently ineffective change (observed live
        2026-07-28: the fabric-wedge artifact, a pair stuck at trickle for a
        whole cell with benign ε) desyncs it permanently, because the delta
        forever says "nothing to do." Reading the kernel back and re-applying
        through shell tc (the netlink path is the suspect) bounds the blast
        radius of any silent failure to a single step. Costs a handful of
        tc forks — boundary-only, never the flip hot path."""
        cfg = self.cfg
        t0 = time.perf_counter()
        # classify up/down against the geometric mean: robust to tc's SI
        # rounding of both endpoint rates
        mid = (cfg.port_rate * cfg.trickle_rate) ** 0.5
        actual = {p for p, r in self.kernel_pair_state().items() if r > mid}
        want = set(self.circuits)
        drift = sorted(actual ^ want)
        for src, dst in drift:
            up = (src, dst) in want
            rate = cfg.port_rate if up else cfg.trickle_rate
            self.shell.change_class(self.vmap.veth(dst), PORT,
                                    PAIR_BASE + src, rate, rate)
        verified = True
        if drift:
            post = self.kernel_pair_state(dsts={d for _, d in drift})
            verified = all(((s, d) in want) == (post.get((s, d), 0) > mid)
                           for s, d in drift)
            print(f"fabric: WEDGE repaired — kernel/mirror drift on {drift}"
                  f"{'' if verified else ' (REPAIR UNVERIFIED)'}",
                  file=sys.stderr)
        self._event(op="reconcile", drift=[list(p) for p in drift],
                    verified=verified,
                    ms=round((time.perf_counter() - t0) * 1e3, 2))
        return drift

    def pin_inter(self) -> int:
        """Every inter-pod pair leaf to full rate — physically impossible for
        a real 6-port crossbar (24 circuits at once), which is exactly why it
        is the measurement floor: the workload with no scheduling problem at
        all. Build the circuit fabric first."""
        n = 0
        for d in range(self.cfg.n_nodes):
            for s in range(self.cfg.n_nodes):
                if s != d and not self.cfg.same_pod(s, d):
                    self.set_circuit(s, d, up=True)
                    n += 1
        self._event(op="pin_inter", n_pairs=n)
        return n

    # -- misc --

    def clear(self) -> None:
        for d in range(self.cfg.n_nodes):
            self.shell.del_root(self.vmap.veth(d))
        self._event(op="clear")

    def status(self) -> str:
        out = []
        for d in range(self.cfg.n_nodes):
            dev = self.vmap.veth(d)
            out.append(f"== node{d} ({dev})\n{self.shell.show(dev)}")
        return "\n".join(out)


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPUland emulated-fabric control (run as root)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover", help="(re)build the node->veth map")
    p = sub.add_parser("build-packet", help="arm A: oversubscribed packet fabric")
    p.add_argument("--oversub", type=float, default=4.0)
    sub.add_parser("build-circuit", help="arm B: all pairs at trickle, no circuits")
    sub.add_parser("pin-inter", help="floor: every inter-pod pair at full rate")
    for name in ("circuit-up", "circuit-down"):
        p = sub.add_parser(name)
        p.add_argument("src", type=int)
        p.add_argument("dst", type=int)
    sub.add_parser("clear")
    sub.add_parser("status")
    args = ap.parse_args(argv)

    cfg = FabricConfig.load(args.config)
    if args.cmd == "discover":
        vmap = VethMap.discover(cfg.n_nodes)
        print(json.dumps(vmap.mapping, indent=2))
        return 0
    fab = Fabric(cfg, VethMap.load(cfg.n_nodes))
    if args.cmd == "build-packet":
        fab.build_packet(args.oversub)
        print(f"packet fabric up: port {cfg.port_rate} bit/s, oversub {args.oversub}:1")
    elif args.cmd == "build-circuit":
        fab.build_circuit()
        print(f"circuit fabric up: intra-pod static full rate, "
              f"inter-pod pairs dark at trickle {cfg.trickle_rate} bit/s")
    elif args.cmd == "pin-inter":
        n = fab.pin_inter()
        print(f"floor fabric: {n} inter-pod pairs pinned at full rate")
    elif args.cmd in ("circuit-up", "circuit-down"):
        ms = fab.set_circuit(args.src, args.dst, up=args.cmd == "circuit-up")
        print(f"{args.cmd} {args.src}->{args.dst}: api {ms:.2f} ms")
    elif args.cmd == "clear":
        fab.clear()
        print("cleared all veths")
    elif args.cmd == "status":
        print(fab.status())
    return 0


if __name__ == "__main__":
    sys.exit(main())
