#!/usr/bin/env python3
"""Paced UDP blaster — runs INSIDE a container (stdlib only).

Sends fixed-size datagrams at a fixed packet rate so the receiver can detect
rate-limit changes with ~packet-spacing time resolution. Each payload carries
a sequence number and the sender's CLOCK_MONOTONIC timestamp (containers
share the host kernel, so monotonic clocks agree across the whole testbed).
"""
import argparse
import socket
import struct
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", required=True)
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--pps", type=int, default=8000)
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--duration", type=float, default=8.0)
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 21)
    pad = b"\x00" * (args.size - 16)
    period = 1.0 / args.pps
    t0 = time.perf_counter()
    seq = 0
    while True:
        now = time.perf_counter()
        if now - t0 >= args.duration:
            break
        target = t0 + seq * period
        if target - now > 0.001:
            time.sleep(target - now - 0.0005)
        while time.perf_counter() < target:
            pass
        payload = struct.pack("!Qq", seq, time.monotonic_ns()) + pad
        try:
            sock.sendto(payload, (args.dst, args.port))
        except OSError:
            pass  # buffer pressure under heavy shaping; the gap is the signal
        seq += 1
    print(f"sent {seq} packets in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
