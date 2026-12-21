#!/bin/bash
#SBATCH --job-name=net-echo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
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

exec "$PY" "$NET_DIR/echo.py" --rendezvous "$NET_RUN_DIR" --direction "$NET_DIRECTION" --proto "$NET_PROTO" \
    --mode "$NET_MODE" --wait "$NET_WAIT" --idle "$NET_IDLE" --duration "$NET_DURATION" \
    ${NET_LISTEN_ARGS[@]+"${NET_LISTEN_ARGS[@]}"}
