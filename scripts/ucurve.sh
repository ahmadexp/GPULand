#!/bin/bash
# 3-sigma U-curve: E[cost] vs slack at fixed sigma (2026-07-30).
# One invocation per SLACK_MS condition; warm cell per condition (fabric-build
# transient); mitigation flags match the resumed full sweep.
cd ~/ocs-testbed/gpuland
run() { s=$1; shift; SLACK_MS=$s python3 scripts/run_cells.py cell "$@" \
  --power-budget-w 900 --gpu-cap-w 60 --gemm-duty 0.5 --resume || echo "UCURVE-FAIL s=$s"; }
run 90  u90-warm:oracle:-  u90-oracle:oracle:-  u90-n30:corrupted:30  u90-n60:corrupted:60
run 120 u120-warm:oracle:- u120-oracle:oracle:- u120-n60:corrupted:60 u120-n120:corrupted:120
run 180 u180-warm:oracle:- u180-oracle:oracle:- u180-n60:corrupted:60
run 240 u240-warm:oracle:- u240-oracle:oracle:- u240-n60:corrupted:60 u240-n120:corrupted:120
run 360 u360-warm:oracle:- u360-oracle:oracle:- u360-n120:corrupted:120
run 720 u720-warm:oracle:- u720-oracle:oracle:- u720-n240:corrupted:240
echo UCURVE-DONE
