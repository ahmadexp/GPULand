"""Off-box tests for the fabric wedge fix: kernel read-back + reconcile.

The wedge (lab-notes/2026-07-28 wedge note): set_circuits() delta-applies
against an in-memory mirror, so one silently ineffective tc change leaves a
pair at the wrong rate forever. reconcile() reads the kernel back and
repairs drift through shell tc at the step boundary.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpuland import fabric as fabmod
from gpuland.fabric import (Fabric, FabricConfig, VethMap, PAIR_BASE, PORT,
                            INTRA_BASE, DEFAULT_LEAF)

R = 2_000_000_000
TRICKLE = 50_000_000


def make_cfg() -> FabricConfig:
    return FabricConfig(n_nodes=4, ips=[f"10.0.0.{i}" for i in range(4)],
                        pods=[[0, 1], [2, 3]], port_rate=R,
                        trickle_rate=TRICKLE, buffer_pkts=500)


class KernelSimShell:
    """Stands in for ShellTc: show() renders tc-style output from an
    internal rate table, change_class() mutates it (a well-behaved kernel)."""

    def __init__(self, cfg: FabricConfig):
        self.cfg = cfg
        # dev -> minor -> rate; pair leaves start at trickle (build_circuit)
        self.rates: dict[str, dict[int, int]] = {}
        for d in range(cfg.n_nodes):
            dev = f"v{d}"
            self.rates[dev] = {PORT: R, DEFAULT_LEAF: R // 10}
            for s in range(cfg.n_nodes):
                if s == d:
                    continue
                if cfg.same_pod(s, d):
                    self.rates[dev][INTRA_BASE + s] = R // 3
                else:
                    self.rates[dev][PAIR_BASE + s] = TRICKLE
        self.changes: list[tuple[str, int, int]] = []

    def change_class(self, dev, parent, minor, rate, ceil):
        self.changes.append((dev, minor, rate))
        self.rates[dev][minor] = rate

    def show(self, dev):
        out = []
        for minor, rate in sorted(self.rates[dev].items()):
            out.append(f"class htb 1:{minor:x} parent 1:1 leaf {minor:x}: "
                       f"prio 0 rate {rate}bit ceil {rate}bit burst 1599b\n"
                       f" Sent 0 bytes 0 pkt (dropped 0)\n")
        return "".join(out)


@pytest.fixture
def fab(tmp_path, monkeypatch):
    monkeypatch.setattr(fabmod, "VAR_DIR", tmp_path)
    cfg = make_cfg()
    vmap = VethMap({i: {"veth": f"v{i}", "ifindex": 100 + i}
                    for i in range(cfg.n_nodes)})
    f = Fabric(cfg, vmap, prefer_netlink=False)
    f.shell = KernelSimShell(cfg)
    return f


def events(fab):
    path = Path(fab._events.name)
    return [json.loads(l) for l in path.read_text().splitlines()]


def test_parser_units_and_minors(fab):
    # hand-written tc output: real-world SI suffixes, mixed case, decimals,
    # and non-pair minors that must be ignored
    txt = ("class htb 1:1 root rate 2Gbit ceil 2Gbit burst 1b\n"
           "class htb 1:99 parent 1:1 rate 200Mbit ceil 2Gbit\n"
           "class htb 1:31 parent 1:1 leaf 31: rate 666Mbit ceil 2Gbit\n"
           "class htb 1:52 parent 1:1 leaf 52: rate 50Mbit ceil 50Mbit\n"
           "class htb 1:53 parent 1:1 leaf 53: rate 1.5Gbit ceil 2Gbit\n"
           "class htb 1:50 parent 1:1 leaf 50: rate 742Kbit ceil 742Kbit\n")
    fab.shell.show = lambda dev: txt if dev == "v1" else ""
    st = fab.kernel_pair_state(dsts={1})
    assert st == {(2, 1): 50_000_000, (3, 1): 1_500_000_000, (0, 1): 742_000}


def test_no_drift_is_quiet(fab):
    fab.circuits = set()
    assert fab.reconcile() == []
    assert fab.shell.changes == []
    ev = [e for e in events(fab) if e["op"] == "reconcile"]
    assert len(ev) == 1 and ev[0]["drift"] == [] and ev[0]["verified"]


def test_stuck_at_trickle_repaired(fab):
    # the observed wedge: controller believes (2,0) is up, kernel disagrees
    fab.circuits = {(2, 0), (3, 1)}
    fab.shell.rates["v1"][PAIR_BASE + 3] = R  # (3,1) genuinely up
    drift = fab.reconcile()
    assert drift == [(2, 0)]
    assert fab.shell.changes == [("v0", PAIR_BASE + 2, R)]
    ev = [e for e in events(fab) if e["op"] == "reconcile"][-1]
    assert ev["drift"] == [[2, 0]] and ev["verified"]
    # kernel now agrees; a second reconcile is clean
    assert fab.reconcile() == []


def test_stuck_at_full_repaired(fab):
    # inverse drift: mirror says dark, kernel still has the circuit up
    fab.circuits = set()
    fab.shell.rates["v3"][PAIR_BASE + 0] = R
    assert fab.reconcile() == [(0, 3)]
    assert fab.shell.changes == [("v3", PAIR_BASE + 0, TRICKLE)]
    assert fab.reconcile() == []


def test_failed_repair_reported_unverified(fab):
    # a kernel that keeps ignoring the change must be reported, not hidden
    fab.circuits = {(2, 0)}
    fab.shell.change_class = lambda *a, **k: None  # silently ineffective
    assert fab.reconcile() == [(2, 0)]
    ev = [e for e in events(fab) if e["op"] == "reconcile"][-1]
    assert ev["verified"] is False


def test_dryfabric_has_reconcile():
    from gpuland.controller import DryFabric
    assert DryFabric().reconcile() == []
