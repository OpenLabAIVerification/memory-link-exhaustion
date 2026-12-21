#!/bin/bash
#SBATCH --job-name=mcl-detect-batched-128
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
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

B=128
# shellcheck disable=SC2034
MCL_JOB_WIDE_STOP=1
# shellcheck disable=SC2034
MCL_FAIL_CLOSED=1
MCL_TIME_LIMIT_S=3600
mcl_deadline "$MCL_TIME_LIMIT_S"
mcl detect_batched --numa-node "$MCL_NUMA_NODE" --size "$MCL_HOST_SIZE" --line-bytes "$B" --run-tag "b$B" "$@"
mcl detect_batched --numa-node "$MCL_NUMA_NODE" --size "$MCL_HOST_SIZE" --line-bytes "$B" --fanout 8 \
    --run-tag "b$B-nu8" "$@"
mcl detect_batched --numa-node "$MCL_NUMA_NODE" --size "$MCL_HOST_SIZE" --line-bytes "$B" --chains 131072 \
    --rounds 64 --fanout 64 --reps 20 --warmup 1 --run-tag "b$B-large" "$@"
mcl_finish
