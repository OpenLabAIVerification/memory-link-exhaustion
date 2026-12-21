#!/bin/bash
#SBATCH --job-name=mcl-detect-peer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=mcl-%x-%j.out
#SBATCH --open-mode=append

MCL_ROOT="${MCL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$MCL_ROOT/code/measure-cost-law/slurm/common.sh" ]; then
    MCL_ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || true)"
fi
if [ ! -f "$MCL_ROOT/code/measure-cost-law/slurm/common.sh" ]; then
    echo "ERROR: cannot find the repository; submit from its root or set MCL_ROOT" >&2; exit 2
fi
# shellcheck source=common.sh
source "$MCL_ROOT/code/measure-cost-law/slurm/common.sh"

# shellcheck disable=SC2034
MCL_JOB_WIDE_STOP=1
P="0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9"
for B in 64 128; do
    mcl detect --slow-route peer --peer-device 1 --numa-node "$MCL_NUMA_NODE" --size "$MCL_HOST_SIZE" \
        --line-bytes "$B" --p "$P" --run-tag "peer-b$B" "$@"
    mcl detect --slow-route peer --peer-device 1 --numa-node "$MCL_NUMA_NODE" --size "$MCL_HOST_SIZE" \
        --line-bytes "$B" --fanout 8 --p "$P" --run-tag "peer-b$B-nu8" "$@"
done
mcl_finish
