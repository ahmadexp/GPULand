#!/usr/bin/env python3
"""UDP arrival logger — runs INSIDE a container (stdlib only).

Records (arrival CLOCK_MONOTONIC ns, sequence number) for every datagram and
dumps them as JSON lines on exit. The analysis side (calibrate_fabric.py, on
the host) buckets arrivals to locate rate-step changepoints; host and
container share the kernel, so these timestamps are directly comparable with
the host's flip timestamps.
"""
import argparse
import json
import socket
import struct
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, default=10.0)
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(0.5)
    deadline = time.perf_counter() + args.duration
    rows = []
    while time.perf_counter() < deadline:
        try:
            data, _ = sock.recvfrom(2048)
        except socket.timeout:
            continue
        t_rx = time.monotonic_ns()
        seq, t_tx = struct.unpack("!Qq", data[:16])
        rows.append((t_rx, seq, t_tx))
    with open(args.out, "w") as f:
        for t_rx, seq, t_tx in rows:
            f.write(json.dumps({"t_rx_ns": t_rx, "seq": seq, "t_tx_ns": t_tx}) + "\n")
    print(f"logged {len(rows)} packets -> {args.out}")


if __name__ == "__main__":
    main()
