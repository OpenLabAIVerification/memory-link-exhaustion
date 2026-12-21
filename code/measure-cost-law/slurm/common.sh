set -uo pipefail
MCL_JOB_T0="$(date +%s)"

: "${MCL_VENV:=$HOME/mcl-venv}"
MCL_CODE="$MCL_ROOT/code/measure-cost-law"
PY="$MCL_VENV/bin/python"
# shellcheck source=lib.sh
source "$MCL_CODE/slurm/lib.sh"
echo "=== attempt: SLURM_RESTART_COUNT=${SLURM_RESTART_COUNT:-0} job ${SLURM_JOB_ID:-none} cluster ${SLURM_CLUSTER_NAME:-unknown} $(date +%Y-%m-%dT%H:%M:%S%z)"
if ! why="$(mcl_verified "$MCL_VENV" "$MCL_CODE")"; then
    echo "ERROR: $why. Run code/measure-cost-law/slurm/setup.sh on the login node first." >&2
    exit 2
fi
if [ -n "${MCL_MODULES:-}" ] && command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    module load $MCL_MODULES
fi

for v in $(compgen -e | grep '^PYTHON' || true); do unset "$v"; done
export PYTHONNOUSERSITE=1
export PYTHONPATH="$MCL_CODE"

export CUDA_MODULE_LOADING=EAGER
export CUPY_CACHE_DIR="$MCL_VENV/cupy-kernel-cache"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
cd "$MCL_CODE" || exit 2

MCL_HOST_SIZE="${MCL_HOST_SIZE:-60GiB}"
export MCL_HOST_SIZE

MCL_NUMA_NODE="${MCL_NUMA_NODE:-near}"
case "$MCL_NUMA_NODE" in
    near|none) ;;
    *) echo "ERROR: MCL_NUMA_NODE must be near or none (run_all.sh --numa-node); nothing measured" >&2; exit 2 ;;
esac
export MCL_NUMA_NODE

echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) job ${SLURM_JOB_ID:-none} (${SLURM_JOB_NAME:-}) on $(hostname)"
echo "MCL_ROOT=$MCL_ROOT MCL_VENV=$MCL_VENV CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "campaign: constraint=${MCL_CONSTRAINT:-unset} host_size=$MCL_HOST_SIZE numa_node=$MCL_NUMA_NODE" \
     "gated by smoke job ${MCL_SMOKE_JOB:-none (this is the smoke job, or not submitted by run_all.sh)}"
echo "partition: ${SLURM_JOB_PARTITION:-unknown}"
echo "git commit: $(git -C "$MCL_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
DEPS_ARGS=()
[ "${MCL_DEPS_NO_GPU:-}" != 1 ] || DEPS_ARGS=(--no-gpu)
echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) python -m mcl.deps ${DEPS_ARGS[*]:+${DEPS_ARGS[*]} }(pinned packages, as imported here)"
"$PY" -m mcl.deps ${DEPS_ARGS[@]+"${DEPS_ARGS[@]}"}
rc=$?
if [ $rc -ne 0 ]; then
    echo "ERROR: the job's Python does not import the pinned packages from $MCL_VENV (above);" \
         "nothing measured. Run setup.sh again, or check MCL_MODULES." >&2
    exit 6
fi

MCL_FAILED=0
MCL_SKIP_REST=""
mcl() {
    local prog="$1"; shift
    if [ -n "$MCL_SKIP_REST" ] && [ "$prog" != smoke_report ]; then
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) SKIPPED python -m mcl.$prog $*: $MCL_SKIP_REST"
        MCL_FAILED=1
        return 0
    fi
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) python -m mcl.$prog $*"
    "$PY" -m "mcl.$prog" "$@"
    local rc=$?
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) mcl.$prog exit status $rc"
    if [ $rc -ne 0 ]; then MCL_FAILED=1; fi
    if [ "${MCL_JOB_WIDE_STOP:-0}" = 1 ] || [ $rc -eq 11 ]; then
        case $rc in
            (10) MCL_SKIP_REST="an earlier run of this job ended with exit status 10 (job-wide: the peer GPU is not visible, or peer access to it could not be enabled); the remaining runs are not started, and nothing falls back to the host route" ;;
            (6|7|8|9) MCL_SKIP_REST="an earlier run of this job ended with exit status $rc (job-wide: 6 refused, 7 the NUMA binding, 8 a short or failed CPU pool, 9 the time budget); the remaining runs are not started" ;;
            (11) MCL_SKIP_REST="an earlier run of this job ended with exit status 11 (job-wide: a prerequisite all variants share failed, or the batched teardown failed closed; meta.json shared_failure); the remaining runs are not started" ;;
            (*) if [ $rc -ge 128 ]; then
                    MCL_SKIP_REST="an earlier run of this job was stopped by signal $((rc - 128)); the remaining runs are not started"
                elif [ "${MCL_FAIL_CLOSED:-0}" = 1 ] && [ $rc -ne 0 ] && [ $rc -ne 3 ] && [ $rc -ne 5 ]; then
                    MCL_SKIP_REST="an earlier run of this job ended with exit status $rc, a failure no status classifies (MCL_FAIL_CLOSED: the batched route's jobs fail closed); the remaining runs are not started"
                fi ;;
        esac
        if [ -n "$MCL_SKIP_REST" ]; then
            MCL_SMOKE_STOP="$MCL_SKIP_REST"
            export MCL_SMOKE_STOP
        fi
    fi
    if [ "${MCL_SMOKE_REQUIRED_STOP:-0}" = 1 ] && [ "$prog" != smoke_report ]; then
        if [ -z "$MCL_SKIP_REST" ]; then
            case $rc in
                (6|7) MCL_SKIP_REST="the required step mcl.$prog ended with exit status $rc (job-wide: 6 refused, 7 the NUMA binding); no further GPU step runs, and this job opens no gate" ;;
                (*) if [ $rc -ge 128 ]; then
                        MCL_SKIP_REST="the required step mcl.$prog was stopped by signal $((rc - 128)); no further GPU step runs, and this job opens no gate"
                    fi ;;
            esac
        fi
        if [ -n "$MCL_SKIP_REST" ]; then
            MCL_SMOKE_STOP="$MCL_SKIP_REST"
            export MCL_SMOKE_STOP
            echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) JOB-WIDE STOP: $MCL_SKIP_REST"
        fi
    fi
    return 0
}

# mcl_optional <program> [args...]: as mcl, but a failure of the program does not fail the job.
mcl_optional() {
    local prog="$1"; shift
    if [ -n "$MCL_SKIP_REST" ]; then
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) SKIPPED python -m mcl.$prog $* (optional step): $MCL_SKIP_REST"
        MCL_FAILED=1
        return 0
    fi
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) python -m mcl.$prog $* (optional step: its failure does not fail this job)"
    "$PY" -m "mcl.$prog" "$@"
    local rc=$?
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) mcl.$prog exit status $rc (optional step)"
    case $rc in
        (11) MCL_SKIP_REST="the optional step mcl.$prog ended with exit status 11 (job-wide: a shared prerequisite failed, or its teardown could not show the GPU idle or release its memory; meta.json shared_failure); no further GPU step runs, and this job opens no gate" ;;
        (6|7|8|9) MCL_SKIP_REST="the optional step mcl.$prog ended with exit status $rc (job-wide: 6 refused, 7 the NUMA binding, 8 a short or failed CPU pool, 9 the time budget); no further GPU step runs, and this job opens no gate" ;;
        (*) if [ $rc -ge 128 ]; then
                MCL_SKIP_REST="the optional step mcl.$prog was stopped by signal $((rc - 128)); no further GPU step runs, and this job opens no gate"
            fi ;;
    esac
    if [ -n "$MCL_SKIP_REST" ]; then
        MCL_FAILED=1
        MCL_SMOKE_STOP="$MCL_SKIP_REST"
        export MCL_SMOKE_STOP
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) JOB-WIDE STOP: $MCL_SKIP_REST"
    fi
    return 0
}


mcl_finish() {
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) job done, failed=$MCL_FAILED"
    exit $MCL_FAILED
}

mcl_deadline() {
    local limit="$1" start from dl
    if ! [[ "$limit" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: mcl_deadline needs the job's time limit in seconds; nothing measured" >&2
        exit 2
    fi
    if [[ "${SLURM_JOB_START_TIME:-}" =~ ^[0-9]+$ ]]; then
        start="$SLURM_JOB_START_TIME"; from="SLURM_JOB_START_TIME + $limit s"
    else
        start="$MCL_JOB_T0"; from="the job script's start (MCL_JOB_T0) + $limit s"
    fi
    dl=$((start + limit))
    if [[ "${SLURM_JOB_END_TIME:-}" =~ ^[0-9]+$ ]] && [ "$SLURM_JOB_END_TIME" -lt "$dl" ]; then
        dl="$SLURM_JOB_END_TIME"; from="SLURM_JOB_END_TIME"
    fi
    MCL_DEADLINE_UNIX="$dl"
    MCL_DEADLINE_FROM="$from"
    export MCL_DEADLINE_UNIX MCL_DEADLINE_FROM
    echo "=== deadline for the stop budget: $MCL_DEADLINE_UNIX ($MCL_DEADLINE_FROM; now $(date +%s))"
}
