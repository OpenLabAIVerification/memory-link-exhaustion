#!/bin/bash
#SBATCH --job-name=mcl-throughput
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=02:15:00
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

for B in 64 128 256; do
    mcl throughput --routes hbm,host,peer --numa-node "$MCL_NUMA_NODE" --line-bytes "$B" --sizes "$MCL_HOST_SIZE" "$@"
    mcl throughput --routes cpu --numa-node "$MCL_NUMA_NODE" --line-bytes "$B" --sizes "$MCL_HOST_SIZE" "$@"
done
mcl_finish
