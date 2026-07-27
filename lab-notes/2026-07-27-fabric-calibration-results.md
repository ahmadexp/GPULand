# Fabric calibration: GO — flip ≈ 1 ms, rates uniform 94.9%, contention verified

**Date:** 2026-07-27
**Setup:** GPUland, 7 containers restarted (`docker start`, iperf3 preserved),
scoped NOPASSWD sudoers in place (`poweroff, tc, python3`), pyroute2 0.9.6
installed by unpacking the pure-python wheel into
`/usr/local/lib/python3.10/dist-packages` via `sudo python3 -m zipfile`
(no pip/ensurepip exists on the host).

## Verdict

**All three gates pass. The fabric layer is calibrated; controller build is
unblocked.** Circuit-flip latency (~1 ms) is far below the default
reconfiguration dark period δ_r = 10 ms and at the bottom of the ε sweep
range — no eBPF escalation needed.

## Measured numbers

**Rates (iperf3 TCP, 5 s, oversub 4:1).** Uniform HTB efficiency 94.9% of
nominal on every path — use *achieved* rates as effective R in analysis:

| path | nominal | achieved |
|---|---|---|
| intra-pod 1→0 (port) | 2000 Mbit | 1898.0 (94.9%) |
| inter-pod 3→0 (spine) | 500 Mbit | 474.6 (94.9%) |
| trickle 0→3 | 50 Mbit | 47.5 (94.9%) |
| circuit 0→3 | 2000 Mbit | 1897.6 (94.9%) |

**Flip latency (kernel counters, 30 trials): p50 0.78 ms · p99 1.40 ms ·
max 1.57 ms** at ~0.8 ms poll resolution — effectively resolution-limited.
Measured by polling the pair leaf's TCA_STATS byte counter over netlink
while a saturating UDP stream keeps the trickle queue full; latency = flip
command → dequeue-rate step (backlog draining at the new rate). API
latency: ~1.26 ms netlink (pyroute2), ~3.4 ms shell-tc fallback; the kernel
applies the change partway through the netlink call.

**Contention (oversub 4:1).** Two inter-pod flows into node0: 237.4 +
237.2 Mbit — an exact split of the spine class. Mixed inter+intra into
node0: spine flow holds its full 474.6, intra takes the remaining port
capacity (1423.4; sum 1898 = the full port) — that is destination-port
saturation, which a real switch also has, *not* spine leakage. The
"intra unaffected" expectation printed by the test is mis-specified;
interpret as: spine flow must not exceed R_spine, total must not exceed
port. Both hold.

## Measurement lesson (worth a sentence in the paper's methods)

The first flip measurement (in-container UDP probe, `flip-e2e`) showed
p50 1.03 ms but 10–15% outliers at 22–42 ms with flat API latency. The
kernel-counter method eliminated them entirely → the outliers were Python
probe scheduling stalls smearing burst arrivals, not data-path latency.
Rule: **measure kernel state from the kernel, keep userspace probes for
end-to-end sanity only.** Same reasoning applies to the workload harness:
UDP event timestamps are fine (hundreds-of-ms phases) but any sub-ms claim
must come from tc counters or the fabric event log.

## Bugs fixed during shakedown

1. HTB rejects qdisc `replace` over an existing HTB root ("Change operation
   not supported") — builds now delete the root first (idempotent).
2. `iperf3_pair` killed its own first server when two flows shared a
   destination (pkill per flow instead of per dst, before starting any).
3. Detached probe processes raced the analysis and hid crashes — now
   attached with stderr surfaced.

## Next

- [ ] Controller daemon (`controller.py`): crossbar state, timed flips on
      CLOCK_MONOTONIC, δ_r dark period, oracle / corrupted-oracle(b, σ,
      dist) / EWMA modes. Reuse the kernel-counter poller for its
      self-calibration check.
- [ ] Workload harness (`train_loop.py`).
- [ ] Box state: containers left running; fabric cleared.
