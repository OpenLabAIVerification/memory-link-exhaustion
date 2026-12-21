#!/bin/bash
#SBATCH --job-name=net-auditor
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

SAME_NODE_ARGS=(--require-different-node)
[ "${NET_ALLOW_SAME_NODE:-0}" != 1 ] || SAME_NODE_ARGS=()

exec "$PY" "$NET_DIR/auditor.py" --rendezvous "$NET_RUN_DIR" --direction "$NET_DIRECTION" --proto "$NET_PROTO" \
    --mode "$NET_MODE" --n "$NET_N" --seed "$NET_SEED" --mean-gap-ms "$NET_MEAN_GAP_MS" --wait "$NET_WAIT" \
    ${SAME_NODE_ARGS[@]+"${SAME_NODE_ARGS[@]}"} ${NET_LISTEN_ARGS[@]+"${NET_LISTEN_ARGS[@]}"}
