#!/bin/bash
# One-time per container generation: install calibration tooling (iperf3)
# into the running node0..node6 containers. Rerun after launch_nodes.sh only
# if the containers were recreated.
set -euo pipefail
for i in $(seq 0 6); do
  echo "== node$i"
  docker exec "node$i" bash -c 'command -v iperf3 >/dev/null || (apt-get update -qq && apt-get install -y -qq iperf3)'
done
echo "all containers provisioned"
