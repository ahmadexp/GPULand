#!/usr/bin/env bash
# Launch train_loop.py on all 7 nodes and wait for completion.
#
#   bash scripts/run_workload.sh <run_id> [train_loop args...]
#
# Per-rank stdout/stderr -> var/runs/<run_id>/rank<i>.log (host side);
# per-iteration timing records -> var/runs/<run_id>/rank<i>.jsonl.
# Build a fabric (and start the controller, for arm B) before running.
set -euo pipefail

RUN_ID=${1:?usage: run_workload.sh <run_id> [train_loop args...]}
shift

REPO_HOST="$(cd "$(dirname "$0")/.." && pwd)"   # this repo on the host
WORLD=7
MASTER=10.99.0.10   # node0
PORT=29500

LOG_DIR="$REPO_HOST/var/runs/$RUN_ID"
mkdir -p "$LOG_DIR"

# clear any leftover ranks from a crashed run
for i in $(seq 0 $((WORLD - 1))); do
    docker exec "node$i" pkill -f gpuland.train_loop 2>/dev/null || true
done
sleep 0.5

pids=()
for i in $(seq 0 $((WORLD - 1))); do
    docker exec \
        -e RANK="$i" -e WORLD_SIZE="$WORLD" \
        -e MASTER_ADDR="$MASTER" -e MASTER_PORT="$PORT" \
        -w /work/gpuland "node$i" \
        python3 -m gpuland.train_loop --run-id "$RUN_ID" "$@" \
        > "$LOG_DIR/rank$i.log" 2>&1 &
    pids+=($!)
done

fail=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "rank$i FAILED — tail of its log:"; tail -5 "$LOG_DIR/rank$i.log"; fail=1; }
done
echo "--- rank0 summary ($RUN_ID)"
tail -6 "$LOG_DIR/rank0.log"
exit $fail
