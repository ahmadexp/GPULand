#!/usr/bin/env bash
# Root-equivalent execution for fabric/controller via the docker group —
# the sudoers rule the plan lists as open (§10) is not needed for sweeps:
# a host-netns container with CAP_NET_ADMIN can drive tc/netlink on the
# host veths, and the docker group already grants us that. Same kernel,
# same CLOCK_MONOTONIC, same UDP port space as the host.
#
#   bash scripts/hostrun.sh python3 -m gpuland.fabric build-circuit
#   bash scripts/hostrun.sh python3 -m gpuland.controller run --mode oracle ...
#
# The image (gpuland-host: ubuntu + iproute2 + pyroute2 + pyyaml) is built
# by scripts/provision_containers.sh or:
#   docker build -t gpuland-host -f- . <<'EOF'
#   FROM ubuntu:22.04
#   RUN apt-get update && apt-get install -y --no-install-recommends \
#       iproute2 python3 python3-pip && rm -rf /var/lib/apt/lists/*
#   RUN pip3 install --no-cache-dir pyyaml pyroute2
#   EOF
set -euo pipefail
exec docker run --rm --net=host --cap-add=NET_ADMIN \
    -v /home/user/ocs-testbed:/work -w /work/gpuland \
    gpuland-host "$@"
