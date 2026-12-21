#!/bin/bash
#SBATCH --job-name=mcl-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=mcl-%x-%j.out
#SBATCH --open-mode=append

MCL_ROOT="${MCL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$MCL_ROOT/code/measure-cost-law/slurm/common.sh" ]; then
    MCL_ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || true)"
fi
if [ ! -f "$MCL_ROOT/code/measure-cost-law/slurm/common.sh" ]; then
    echo "ERROR: cannot find the repository; submit from its root or set MCL_ROOT" >&2; exit 2
fi
unset MCL_SMOKE_JOB
if [ "${MCL_SMOKE_BATCHED+set}" = set ]; then
    case "$MCL_SMOKE_BATCHED" in
        0|1) ;;
        *) echo "ERROR: MCL_SMOKE_BATCHED is set to '$MCL_SMOKE_BATCHED': it must be 1 (run the two optional batched steps), 0 (skip them) or unset (the default, 1); nothing measured" >&2
           exit 2 ;;
    esac
else
    MCL_SMOKE_BATCHED=1
fi
export MCL_SMOKE_BATCHED
# shellcheck disable=SC2034
MCL_SMOKE_REQUIRED_STOP=1
# shellcheck source=common.sh
source "$MCL_ROOT/code/measure-cost-law/slurm/common.sh"

TAG=smoke
mcl selfcheck --run-tag $TAG
mcl pinprobe --size "$MCL_HOST_SIZE" --run-tag $TAG
mcl chase --size 1GiB --chains 64,1024 --rounds 8 --fanout 1,8,64 --modes warp,thread \
    --reps 5 --warmup 1 --check-cpu --run-tag $TAG
mcl latency --numa-node "$MCL_NUMA_NODE" --sizes 1GiB --reads 5000 --warm-reads 200 --reps 2 --run-tag $TAG
mcl throughput --numa-node "$MCL_NUMA_NODE" --sizes 1GiB --concurrency 1,1024,65536 --target-reads 1048576 --max-rounds 4096 \
    --cpu-groups 1,16 --cpu-target-reads 1048576 --reps 2 --warmup 1 --run-tag $TAG
mcl cpu_route --size 1GiB --chains 64,1024 --rounds 8 --fanout 1,64 --groups 1,8 --reps 2 \
    --warmup 1 --run-tag $TAG
mcl detect --numa-node "$MCL_NUMA_NODE" --size 1GiB --chains 256 --rounds 8 --fanout 64 --reps 5 --warmup 1 --run-tag $TAG
if [ "$MCL_SMOKE_BATCHED" = 1 ]; then
mcl_optional link --numa-node "$MCL_NUMA_NODE" --size 1GiB --line-sizes 64,128,256 --lines 1024,65536 --threads 1,0 \
    --chunk-bytes 64KiB --streams 2 --staging-bytes 4MiB --bulk-sizes 64MiB --bulk-streams 1,2 --reps 3 --warmup 1 \
    --run-tag $TAG
mcl_optional detect_batched --numa-node "$MCL_NUMA_NODE" --size 1GiB --chains 256 --rounds 8 --fanout 64 \
    --p 0,0.01,0.1 --reps 5 --warmup 1 --run-tag $TAG
else
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) SKIPPED the two optional batched steps (link, detect_batched): MCL_SMOKE_BATCHED=0"
fi
mcl_optional detect --slow-route peer --peer-device 1 --numa-node "$MCL_NUMA_NODE" --size 1GiB --chains 256 \
    --rounds 8 --fanout 64 --p 0,0.01,0.1 --reps 5 --warmup 1 --run-tag $TAG
mcl_optional detect --slow-route regen-pad --numa-node "$MCL_NUMA_NODE" --size 1GiB --chains 64 \
    --rounds 8 --fanout 64 --p 0,0.01,0.1 --reps 5 --warmup 1 --run-tag $TAG
if [ "${MCL_SMOKE_REMOTE:-0}" = 1 ]; then
    mcl_optional remote --loopback --numa-node "$MCL_NUMA_NODE" --size 1GiB --chains 128 --rounds 8 --fanout 8 \
        --p 0,0.01,0.1 --warmup 3 --run-tag $TAG
    mcl_optional remote --loopback --spin --numa-node "$MCL_NUMA_NODE" --size 1GiB --chains 128 --rounds 8 --fanout 8 \
        --p 0,0.01,0.1 --warmup 3 --run-tag $TAG-spin
    mcl_optional remote --loopback --slow-route peer --peer-device 1 --numa-node "$MCL_NUMA_NODE" --size 1GiB --chains 128 \
        --rounds 8 --fanout 8 --p 0,0.01,0.1 --warmup 3 --run-tag $TAG-peer
    mcl_optional remote --loopback --slow-route peer --peer-device 1 --spin --numa-node "$MCL_NUMA_NODE" --size 1GiB \
        --chains 128 --rounds 8 --fanout 8 --p 0,0.01,0.1 --warmup 3 --run-tag $TAG-peer-spin
fi
mcl smoke_report
mcl_finish
