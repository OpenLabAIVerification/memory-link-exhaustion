#!/bin/bash
#SBATCH --job-name=mcl-remote-auditor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --output=mcl-%x-%j.out
#SBATCH --open-mode=append

: "${MCL_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
AUD="$MCL_ROOT/code/measure-cost-law/pi/auditor.py"
[ -f "$AUD" ] || { echo "ERROR: cannot find $AUD; set MCL_ROOT to the repository root" >&2; exit 2; }
if [ -z "${MCL_REMOTE_GPU_JOB:-}" ]; then
    echo "ERROR: MCL_REMOTE_GPU_JOB (the id of the GPU job) is not set: submit with run_all.sh --only remote" >&2; exit 2
fi
case "$MCL_REMOTE_GPU_JOB" in ''|*[!0-9]*) echo "ERROR: the GPU job's id must be a number; nothing run" >&2; exit 2 ;; esac
OUT="$MCL_ROOT/experiments/measure-cost-law"
RV="$OUT/remote-rendezvous"
PY="$(command -v python3 || true)"
[ -n "$PY" ] || { echo "ERROR: no python3 on this node" >&2; exit 2; }
CPU_MODEL="$(awk -F': *' '/^model name/ { print $2; exit }' /proc/cpuinfo 2>/dev/null)"
CLOCKSRC="$(cat /sys/devices/system/clocksource/clocksource0/current_clocksource 2>/dev/null)"
echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) auditor job ${SLURM_JOB_ID:-none} on node $(hostname) (partition ${SLURM_JOB_PARTITION:-?}, CPUs ${SLURM_CPUS_PER_TASK:-?}); CPU model: ${CPU_MODEL:-unknown}; clock source: ${CLOCKSRC:-unknown}; GPU job $MCL_REMOTE_GPU_JOB; $("$PY" --version 2>&1) ($PY); file sha256: $(sha256sum "$AUD" 2>/dev/null | cut -d' ' -f1)"

SPIN_ARGS=()
TAGSFX=""
case "${MCL_REMOTE_SPIN:-0}" in
    0) ;;
    1) SPIN_ARGS=(--spin); TAGSFX="-spin" ;;
    *) echo "ERROR: MCL_REMOTE_SPIN must be 0 or 1; nothing run" >&2; exit 2 ;;
esac
GRID_ARGS=()
if [ -n "${MCL_REMOTE_PGRID:-}" ]; then
    case "$MCL_REMOTE_PGRID" in
        *[!0-9.,]*) echo "ERROR: MCL_REMOTE_PGRID must be shares of lines separated by commas (digits, dots, commas); nothing run" >&2; exit 2 ;;
    esac
    GRID_ARGS=(--p-grid "$MCL_REMOTE_PGRID")
fi

rc=0
i=0
for v in "64 64" "64 8" "128 64" "128 8"; do
    read -r B NU <<< "$v"
    RVF="$RV/j$MCL_REMOTE_GPU_JOB-b$B-nu$NU.json"
    if [ $i -eq 0 ]; then
        PINGS=2000; AFTER=500; WAIT=600
    else
        PINGS=500; AFTER=0; WAIT=300
    fi
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) auditor.py variant b$B-nu$NU (rendezvous $(basename "$RVF"))"
    "$PY" "$AUD" --rendezvous "$RVF" --token-file "$RV/j$MCL_REMOTE_GPU_JOB.token" --out-dir "$OUT" \
        --nonce-seed $((MCL_REMOTE_GPU_JOB * 16 + i)) --schedule-seed $((7 + i)) --tag "b$B-nu$NU$TAGSFX" \
        ${SPIN_ARGS[@]+"${SPIN_ARGS[@]}"} ${GRID_ARGS[@]+"${GRID_ARGS[@]}"} \
        --pings "$PINGS" --pings-after "$AFTER" --ping-gap-ms 10 --blocks-per-p 4 --challenges-per-block 100 \
        --gap-ms 50 --connect-timeout-s "$WAIT"
    r=$?
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) auditor.py exit status $r"
    [ $r -eq 0 ] || rc=1
    if [ $r -eq 3 ] && [ ! -f "$RVF" ]; then
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) no rendezvous file for variant b$B-nu$NU within $WAIT s: the GPU job is gone or stuck; the other variants are not tried"
        break
    fi
    if [ $r -ge 128 ]; then
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) stopped by a signal; the other variants are not tried"
        break
    fi
    i=$((i + 1))
done
echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) job done, failed=$rc"
exit $rc
