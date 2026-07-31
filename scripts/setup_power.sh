#!/usr/bin/env bash
# One-time (per boot) host-side power mitigations for the GPUland box.
#
#   sudo bash scripts/setup_power.sh          # apply
#   bash scripts/setup_power.sh --check       # report only, no root needed
#
# Context: the box hard-power-cut six times on 2026-07-28, AC-side (BMC
# standby died each time; CPU was 52 C at the last one). Diagnosis is a
# failing PSU; this script shrinks and smooths the load the supply sees while
# that is resolved, and records what it actually applied so a manifest can be
# matched to the machine state that produced it.
#
# What it does NOT do: touch the BMC, or the physical NICs. See CLAUDE.md.
set -uo pipefail

CHECK=0
[[ "${1:-}" == "--check" ]] && CHECK=1
GPU_CAP_W=${GPU_CAP_W:-60}      # T4 floor; the range is only 60-70 W
REPO="$(cd "$(dirname "$0")/.." && pwd)"

say() { printf '%s\n' "$*"; }
hdr() { printf '\n== %s\n' "$*"; }
run() {
    if [[ $CHECK == 1 ]]; then say "   would run: $*"; else "$@"; fi
}

if [[ $CHECK == 0 && $EUID -ne 0 ]]; then
    say "needs root (or use --check). Try: sudo bash scripts/setup_power.sh"
    exit 1
fi

hdr "GPU power caps and persistence"
# Persistence mode keeps the driver resident: without it every container start
# re-initialises the GPUs, which is both a latency spike and a current spike.
run nvidia-smi -pm 1
run nvidia-smi -pl "$GPU_CAP_W"
nvidia-smi --query-gpu=index,power.limit,power.min_limit,power.max_limit \
    --format=csv 2>/dev/null || say "   (nvidia-smi unavailable)"

hdr "CPU: hold at base clock"
# Boost is where the EPYC's current transients live. cpupower may be absent;
# the sysfs path works either way.
if command -v cpupower >/dev/null; then
    run cpupower frequency-set -g powersave
fi
if [[ -w /sys/devices/system/cpu/cpufreq/boost ]]; then
    run sh -c 'echo 0 > /sys/devices/system/cpu/cpufreq/boost'
    say "   boost: $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null)"
else
    say "   /sys/.../cpufreq/boost not writable — check the BIOS instead"
fi

hdr "RAPL readability (powerwatch needs this for real CPU watts)"
found=0
for d in /sys/class/powercap/*:*; do
    [[ -e "$d/name" ]] || continue
    case "$(cat "$d/name")" in package*) ;; *) continue ;; esac
    found=1
    # NB: [[ -r ]] is useless here — this script runs as root, and root can
    # read anything. Test the world-read bit: powerwatch runs as user.
    if [[ "$(stat -c '%A' "$d/energy_uj" 2>/dev/null)" == *r-- ]]; then
        say "   $d world-readable"
    else
        say "   $d root-only -> chmod a+r (else powerwatch assumes the 225 W TDP)"
        run chmod a+r "$d/energy_uj"
    fi
done
[[ $found == 1 ]] || say "   no powercap package domain (load intel_rapl_msr?) — \
CPU watts will be assumed, not measured"

hdr "Auto-recovery after a cut"
# A cut costs one cell instead of the day only if the box comes back by itself
# and the sweep resumes. The AC-loss policy is a BIOS setting (Advanced ->
# ACPI -> Restore on AC Power Loss = Power On) — this only reports it.
if command -v ipmitool >/dev/null; then
    ipmitool chassis policy list 2>/dev/null || say "   (ipmitool present, no local BMC access)"
else
    say "   ipmitool absent; set 'Restore on AC Power Loss = Power On' in the BIOS"
fi
say "   resume after reboot:  python3 scripts/run_cells.py full --resume --power-budget-w N"

hdr "State"
say "   kernel:  $(uname -r)"
say "   boot_id: $(cat /proc/sys/kernel/random/boot_id 2>/dev/null)"
say "   uptime:  $(uptime -p 2>/dev/null)"
if [[ -f "$REPO/var/power/state.json" ]]; then
    clean=$(python3 -c "import json;print(json.load(open('$REPO/var/power/state.json')).get('clean_exit'))" 2>/dev/null)
    say "   last powerwatch session clean_exit=$clean"
    [[ "$clean" == "False" ]] && say "   -> run: python3 scripts/powerwatch.py postmortem"
fi

hdr "Not automatable — check by hand"
cat <<'EOF'
   * PSU fan spins under load. The RM850x runs Zero RPM below ~40% load, so a
     still fan at idle is normal; a still fan at 600 W+ is a dead fan.
   * The box is on its own 15 A circuit, not sharing with a heater/kettle.
     15 A x 120 V derates to ~1440 W continuous.
   * IEC cord fully seated at both ends, and not warm after a run. A cord with
     rising contact resistance produces exactly the "dies minutes into load"
     signature and is not a PSU fault at all.
   * If a UPS is in line, read its event log — it may already have recorded
     the input event that killed the box.
EOF
