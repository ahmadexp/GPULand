#!/bin/bash
# Launch 7 GPU containers (node0..node6), one T4 each, on the ocsnet bridge.
# Each container impersonates a separate host: own netns, hostname, fixed IP.
# NCCL is forced onto socket transport through eth0 (veth) — the emulated fabric.
#
# Ported from ocs-experiments/testbed (validated 2026-07-24). One-time host
# provisioning (docker, nvidia-container-toolkit, `docker network create
# --subnet 10.99.0.0/24 ocsnet`) is documented in docs/design.md.
set -euo pipefail

IMG=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
WORKDIR=${GPULAND_WORKDIR:-/home/user/ocs-testbed}   # must contain this repo as gpuland/

for i in $(seq 0 6); do
  docker rm -f "node$i" >/dev/null 2>&1 || true
  docker run -d --name "node$i" --hostname "node$i" \
    --network ocsnet --ip "10.99.0.1$i" \
    --gpus "\"device=$i\"" \
    --shm-size 2g \
    --cap-add NET_ADMIN \
    -e NCCL_P2P_DISABLE=1 \
    -e NCCL_SHM_DISABLE=1 \
    -e NCCL_IB_DISABLE=1 \
    -e NCCL_NET=Socket \
    -e NCCL_SOCKET_IFNAME==eth0 \
    -e NCCL_HOSTID="node$i" \
    -e NCCL_ALGO=Ring \
    -e NCCL_PROTO=Simple \
    -e NCCL_DEBUG=WARN \
    -e MASTER_ADDR=10.99.0.10 \
    -e MASTER_PORT=29500 \
    -e WORLD_SIZE=7 \
    -e RANK="$i" \
    -v "$WORKDIR":/work \
    "$IMG" sleep infinity
done
docker ps --format '{{.Names}} {{.Status}}' | sort

# Containers moved to new veths: refresh the cached map.
echo "refreshing veth map..."
python3 -m gpuland.fabric discover >/dev/null && echo "veth map cached"
