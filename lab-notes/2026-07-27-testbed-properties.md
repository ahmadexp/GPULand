# Testbed properties — measured reference sheet

**Date:** 2026-07-27
**Purpose:** one-page reference of the emulated fabric's measured physical
properties, from the calibration runs of
[2026-07-27](2026-07-27-fabric-calibration-results.md). These are the
numbers the paper's methods section and every experiment config inherit.

## Summary

| Property | Value | Source |
|---|---|---|
| Nodes | 7 containers, 1× Tesla T4 each, single host | design |
| Pods | A = {0,1,2}, B = {3,4,5,6}; inter-pod = "crosses the spine" | design |
| Port rate R (nominal) | 2 Gbit/s per node | design (validated fidelity point) |
| HTB efficiency | **94.9% of nominal, uniform across all classes** | measured (iperf3) |
| Spine rate (4:1 oversub) | 500 Mbit nominal → 474.6 achieved | measured |
| Trickle (no-circuit) rate | 50 Mbit nominal → 47.5 achieved | measured |
| Circuit-flip latency | **p50 0.78 ms · p99 1.40 ms · max 1.57 ms** (30 trials) | measured (kernel counters) |
| Flip API latency | ~1.26 ms netlink · ~3.4 ms shell-tc fallback | measured |
| Unshaped NCCL baseline | 9.40 Gbit/s bus bw (64 MB ring all-reduce) | 2026-07-24 |
| Shaped NCCL @ 2 Gbit | 1.88 Gbit/s (= 94% of clamp) | 2026-07-24 |
| Clock sync error between "nodes" | **0 by construction** (one kernel, one clock) | design |
| Collective timescale @ 2 Gbit | hundreds of ms (64 MB ring ≈ 490 ms) | 2026-07-24 |

The last three rows are the argument that the testbed can measure the
prediction-error curve: actuation (~1 ms) and control resolution are fine-
grained relative to the phases being scheduled (~500 ms), and with sync
error at zero, any measured degradation is attributable purely to workload-
timing prediction error.

## Emulated topology

One physical host; every link below is an HTB class on the destination
node's host-side veth. The spine is an inner class at R/oversub that all
inter-pod flows into a node must share; circuits are per-pair classes
rate-flipped between trickle and full R.

```mermaid
flowchart TB
    subgraph podA["Pod A — intra-pod at full R"]
        n0["node0"]; n1["node1"]; n2["node2"]
    end
    subgraph podB["Pod B — intra-pod at full R"]
        n3["node3"]; n4["node4"]; n5["node5"]; n6["node6"]
    end
    S(["spine — R/K shared (K:1 oversubscription)"])
    podA <--> S
    S <--> podB
    C(["arm B: spine replaced by per-pair circuits — trickle 50 Mbit ⇄ full R, ~1 ms flip"])
    S -.-> C
```

## Achieved vs nominal rate — one uniform efficiency factor

Every class delivers 94.9% of its configured rate, independent of the rate
itself (40× range from trickle to port). Analysis should treat achieved
rate as effective R rather than correcting per-class.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2a78d6"}}}}%%
xychart-beta
    title "Achieved rate (% of nominal) per HTB class"
    x-axis ["port 2G", "spine 500M", "trickle 50M", "circuit 2G"]
    y-axis "% of nominal" 0 --> 100
    bar [94.9, 94.9, 94.9, 94.9]
```

## Circuit-flip latency — 30 trials, kernel byte-counter method

Command issued → dequeue rate steps on the data path. Measured by polling
the pair class's kernel byte counter over netlink (~0.8 ms/sample), i.e.
at-resolution: p50 is indistinguishable from the poll interval.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2a78d6"}}}}%%
xychart-beta
    title "Flip latency per trial (ms) — p50 0.78, p99 1.40"
    x-axis "trial" 1 --> 30
    y-axis "ms" 0 --> 2
    bar [1.40, 0.78, 0.77, 0.76, 0.77, 1.57, 0.77, 0.78, 0.76, 0.77, 0.77, 0.77, 0.77, 0.79, 0.78, 0.79, 0.77, 0.78, 0.79, 0.79, 0.78, 0.77, 0.79, 0.79, 0.77, 0.78, 0.78, 0.78, 0.80, 0.79]
```

Caveat recorded in the calibration note: an earlier end-to-end probe
(Python UDP receiver in-container) showed 22–42 ms outliers in ~15% of
trials — probe scheduling stalls, not data-path latency. Sub-ms claims come
from kernel counters; userspace probes are for end-to-end sanity only.

## Spine contention — the packet arm congests as designed

Two inter-pod TCP flows into the same node split the spine class exactly;
each achieves its fair share × the 94.9% efficiency factor
(250 Mbit × 0.949 = 237.3 predicted; 237.4 / 237.2 measured).

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2a78d6"}}}}%%
xychart-beta
    title "Two inter-pod flows into node0, 4:1 spine (Mbit/s)"
    x-axis ["flow 3→0", "flow 4→0", "fair share × 0.949", "spine capacity"]
    y-axis "Mbit/s" 0 --> 550
    bar [237.4, 237.2, 237.3, 474.6]
```

Mixed traffic behaves like a real switch's destination port: a concurrent
spine flow holds its full 474.6 Mbit while an intra-pod flow takes the
remaining port capacity (1423.4 Mbit; sum = 1898 ≈ the full achieved port
rate). Port saturation, not spine leakage.

| mixed test (into node0) | Mbit/s | share of achieved port (1898) |
|---|---|---|
| inter-pod 3→0 (spine class) | 474.6 | 25.0% |
| intra-pod 1→0 | 1423.4 | 75.0% |
| **sum** | **1898.0** | **100%** |

## What transfers off-testbed

- Overheads are reported as % above the shared floor, never absolute rates;
  the 94.9% factor cancels in A-vs-B comparisons.
- The ε axis transfers as σ_ε / T_collective: at 2 Gbit both the collective
  duration and the tolerable error are ~100× a 400G fabric's, so the
  normalized curve is the portable result.
- Flip latency (~1 ms) ≪ default reconfiguration dark period δ_r (10 ms):
  the emulated OCS's actuation is not the bottleneck being studied, the
  prediction is — as intended.
