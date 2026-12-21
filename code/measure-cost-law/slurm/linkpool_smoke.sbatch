#!/bin/bash
#SBATCH --job-name=mcl-linkpool-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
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
# shellcheck source=linkpool_lib.sh
source "$MCL_CODE/slurm/linkpool_lib.sh"

# shellcheck disable=SC2034
MCL_JOB_WIDE_STOP=1
MCL_TIME_LIMIT_S=900
mcl_deadline "$MCL_TIME_LIMIT_S"
mcl linkpool --numa-node "$MCL_NUMA_NODE" --pool-size 8GiB --region-size 4GiB --reps 4 --passes 2 --warmup 1 \
    --calib-windows 256 --run-tag lp-smoke "$@"
mcl_optional link --numa-node "$MCL_NUMA_NODE" --size 1GiB --line-sizes 64 --lines 1024 --threads 1 \
    --chunk-bytes 64KiB --streams 1 --bulk-sizes 32MiB --bulk-streams 1 --reps 3 --warmup 1 --run-tag lp-smoke-link
lp_finish_job lp-smoke
mcl_finish
