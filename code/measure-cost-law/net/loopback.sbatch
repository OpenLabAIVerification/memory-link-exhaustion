#!/bin/bash
#SBATCH --job-name=net-loopback
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:20:00
#SBATCH --output=net-%x-%j.out
#SBATCH --open-mode=append

MCL_ROOT="${MCL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$MCL_ROOT/code/measure-cost-law/net/common.sh" ]; then
    MCL_ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || true)"
fi
if [ ! -f "$MCL_ROOT/code/measure-cost-law/net/common.sh" ]; then
    echo "ERROR: cannot find the repository; submit with net/run.sh or set MCL_ROOT" >&2; exit 6
fi
# shellcheck source=common.sh
source "$MCL_ROOT/code/measure-cost-law/net/common.sh"
[ "$NET_DIRECTION" = a2e ] || net_die "loopback: NET_DIRECTION must be a2e"

ECHO_PID=""
AUD_PID=""
net_cleanup() {
    local p
    for p in "$AUD_PID" "$ECHO_PID"; do
        if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then kill -TERM "$p" 2>/dev/null; fi
    done
    wait 2>/dev/null
}
trap 'net_cleanup; exit 143' TERM INT
trap net_cleanup EXIT

"$PY" "$NET_DIR/echo.py" --rendezvous "$NET_RUN_DIR" --direction a2e --proto "$NET_PROTO" --mode "$NET_MODE" \
    --bind 127.0.0.1 --advertise 127.0.0.1 --wait "$NET_WAIT" --idle "$NET_IDLE" --duration "$NET_DURATION" &
ECHO_PID=$!
"$PY" "$NET_DIR/auditor.py" --rendezvous "$NET_RUN_DIR" --direction a2e --proto "$NET_PROTO" --mode "$NET_MODE" \
    --n "$NET_N" --seed "$NET_SEED" --mean-gap-ms "$NET_MEAN_GAP_MS" --wait "$NET_WAIT" &
AUD_PID=$!
RC_AUD=0; RC_ECHO=0
wait "$AUD_PID" || RC_AUD=$?
AUD_PID=""
wait "$ECHO_PID" || RC_ECHO=$?
ECHO_PID=""
echo "=== loopback: auditor exit status $RC_AUD, echo exit status $RC_ECHO"
if [ "$RC_AUD" -ne 0 ]; then exit "$RC_AUD"; fi
exit "$RC_ECHO"
