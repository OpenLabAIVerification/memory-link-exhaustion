#!/bin/bash
# Network delay between two nodes: an echo program on one, the outside auditor on the other. One command
# per measurement. Run it on the login node (or anywhere with sbatch), from any directory.
#
#   net/run.sh cluster  (--auditor-constraint FEATURE | --auditor-node NODE) [options]
#         submits the echo job (no GPU), then the auditor job (on a node with FEATURE, or on NODE), with
#         no dependency between them: they must overlap in time
#   net/run.sh login    [options]
#         submits the echo job, runs the auditor here, on the login node, in the foreground
#   net/run.sh loopback [--here] [options]
#         echo and auditor on the same node through 127.0.0.1: one job; with --here, on this machine
#         without Slurm
#
# Options (all modes unless said):
#   --echo-constraint FEATURE   the echo job's node feature (default: MCL_GPU_FEATURE; unset: none)
#   --echo-node NODE            also ask for this node (-w) for the echo job
#   --proto tcp|udp             (default tcp)        --direction a2e|e2a   who connects (default a2e; tcp only for e2a)
#   --n N  --seed S  --mean-gap-ms MS               messages (default 10000), seed (1), mean gap (20)
#   --wait SECONDS              how long each side waits for the other (default 600)
#   --run-dir DIR               default: <repo>/experiments/net-delay/runs/<UTC time>-<mode>[-<label>]
#   --label TEXT                added to the default run directory's name
# Environment: MCL_SBATCH_ARGS  extra sbatch options for the echo job, only --account=NAME, --qos=NAME and
#                               --reservation=NAME
#              MCL_AUDITOR_SBATCH_ARGS  the same for the auditor job; if unset it is MCL_SBATCH_ARGS, if set (even
#                               to nothing) only this
#              MCL_AUDITOR_PARTITIONS   partitions separated by single spaces (not tabs); the first is the auditor job's
#                               partition (unset: the cluster's default)
#              MCL_EXCLUDE_NODES        nodes that no job uses (sbatch --exclude; unset: none)
#              MCL_REFUSED_NODES        a node name or feature containing this text is refused, and a job refuses
#                                       to run on a node whose name starts with it (unset: none)
#              NET_PYTHON       the python3 the jobs use (default python3, 3.6 or later)
# The run directory must be on a file system that both nodes share.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${NET_PYTHON:-python3}"

die() { echo "ERROR: $*" >&2; exit 2; }
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

[ $# -ge 1 ] || { usage; exit 2; }
case "$1" in -h|--help) usage; exit 0 ;; esac
MODE="$1"; shift
case "$MODE" in cluster|login|loopback) ;; *) die "mode must be cluster, login or loopback (got a different word)" ;; esac

ECHO_CONSTRAINT="${MCL_GPU_FEATURE:-}"; ECHO_NODE=""; AUD_CONSTRAINT=""; AUD_NODE=""
PROTO=tcp; DIRECTION=a2e; N=10000; SEED=1; GAP=20; WAIT=600; RUN_DIR=""; LABEL=""; HERE_ONLY=0

while [ $# -gt 0 ]; do
    case "$1" in
        --echo-constraint)    [ $# -ge 2 ] || die "$1 needs a value"; ECHO_CONSTRAINT="$2"; shift 2 ;;
        --echo-node)          [ $# -ge 2 ] || die "$1 needs a value"; ECHO_NODE="$2"; shift 2 ;;
        --auditor-constraint) [ $# -ge 2 ] || die "$1 needs a value"; AUD_CONSTRAINT="$2"; shift 2 ;;
        --auditor-node)       [ $# -ge 2 ] || die "$1 needs a value"; AUD_NODE="$2"; shift 2 ;;
        --proto)              [ $# -ge 2 ] || die "$1 needs a value"; PROTO="$2"; shift 2 ;;
        --direction)          [ $# -ge 2 ] || die "$1 needs a value"; DIRECTION="$2"; shift 2 ;;
        --n)                  [ $# -ge 2 ] || die "$1 needs a value"; N="$2"; shift 2 ;;
        --seed)               [ $# -ge 2 ] || die "$1 needs a value"; SEED="$2"; shift 2 ;;
        --mean-gap-ms)        [ $# -ge 2 ] || die "$1 needs a value"; GAP="$2"; shift 2 ;;
        --wait)               [ $# -ge 2 ] || die "$1 needs a value"; WAIT="$2"; shift 2 ;;
        --run-dir)            [ $# -ge 2 ] || die "$1 needs a value"; RUN_DIR="$2"; shift 2 ;;
        --label)              [ $# -ge 2 ] || die "$1 needs a value"; LABEL="$2"; shift 2 ;;
        --here)               HERE_ONLY=1; shift ;;
        -h|--help)            usage; exit 0 ;;
        *)                    die "unknown option (see net/run.sh --help)" ;;
    esac
done

RE_NAME='^[A-Za-z0-9_.-]+$'
RE_NODES='^[][A-Za-z0-9_.,-]+$'
RE_FEATURE='^[A-Za-z0-9_.|&-]+$'
RE_INT='^[0-9]+$'
RE_NUM='^[0-9]+(\.[0-9]+)?$'
case "$PROTO" in tcp|udp) ;; *) die "--proto must be tcp or udp" ;; esac
case "$DIRECTION" in a2e|e2a) ;; *) die "--direction must be a2e or e2a" ;; esac
[ "$PROTO" = tcp ] || [ "$DIRECTION" = a2e ] || die "--direction e2a is TCP only"
[[ "$N" =~ $RE_INT ]] && [ "$N" -ge 1 ] || die "--n must be a positive integer"
[[ "$SEED" =~ $RE_INT ]] || die "--seed must be a non-negative integer"
[[ "$GAP" =~ $RE_NUM ]] || die "--mean-gap-ms must be a number"
[[ "$WAIT" =~ $RE_INT ]] && [ "$WAIT" -ge 1 ] || die "--wait must be a positive integer (seconds)"
[ -z "$LABEL" ] || [[ "$LABEL" =~ $RE_NAME ]] || die "--label: letters, digits, _ . - only"
[ -z "$ECHO_CONSTRAINT" ] || [[ "$ECHO_CONSTRAINT" =~ $RE_FEATURE ]] || die "--echo-constraint: a node feature (letters, digits, _ . - | &)"
[ -z "$AUD_CONSTRAINT" ] || [[ "$AUD_CONSTRAINT" =~ $RE_FEATURE ]] || die "--auditor-constraint: a node feature (letters, digits, _ . - | &)"
for nm in "$ECHO_NODE" "$AUD_NODE"; do
    [ -z "$nm" ] || [[ "$nm" =~ $RE_NODES ]] || die "node names: letters, digits, _ . - and , only"
done
for v in "$ECHO_CONSTRAINT" "$ECHO_NODE" "$AUD_CONSTRAINT" "$AUD_NODE"; do
    [ -z "${MCL_REFUSED_NODES:-}" ] || case "$v" in *"$MCL_REFUSED_NODES"*) die "$MCL_REFUSED_NODES nodes are never used for these measurements" ;; esac
done
[ -z "${MCL_EXCLUDE_NODES:-}" ] || [[ "$MCL_EXCLUDE_NODES" =~ $RE_NODES ]] || die "MCL_EXCLUDE_NODES: node names and Slurm node lists only (letters, digits, _ . , - [ ])"
AUD_PARTITION="${MCL_AUDITOR_PARTITIONS:-}"
AUD_PARTITION="${AUD_PARTITION%% *}"
[ -z "$AUD_PARTITION" ] || [[ "$AUD_PARTITION" =~ $RE_NAME ]] || die "MCL_AUDITOR_PARTITIONS: partition names only (letters, digits, _ . -)"
if [ "$MODE" = cluster ]; then
    [ -n "$AUD_CONSTRAINT$AUD_NODE" ] || die "cluster mode needs --auditor-constraint FEATURE or --auditor-node NODE"
elif [ -n "$AUD_CONSTRAINT$AUD_NODE" ]; then
    die "--auditor-constraint/--auditor-node only go with the cluster mode"
fi
[ "$MODE" = loopback ] || [ "$HERE_ONLY" = 0 ] || die "--here only goes with the loopback mode"
[ "$MODE" != loopback ] || [ "$DIRECTION" = a2e ] || die "loopback: --direction a2e only"

if [ -z "$RUN_DIR" ]; then
    if [ -z "$LABEL" ] && [ "$MODE" = cluster ]; then
        LABEL="$(printf '%s' "${AUD_CONSTRAINT:-$AUD_NODE}" | tr -c 'A-Za-z0-9_.-' '_')"
    fi
    RUN_DIR="$ROOT/experiments/net-delay/runs/$(date -u +%Y%m%dT%H%M%SZ)-$MODE${LABEL:+-$LABEL}"
fi
case "$RUN_DIR" in /*) ;; *) RUN_DIR="$PWD/$RUN_DIR" ;; esac
[[ "$RUN_DIR" =~ ^[A-Za-z0-9_./+-]+$ ]] || die "--run-dir: letters, digits and _ . / + - only (no blanks or commas)"
[ ! -e "$RUN_DIR/endpoint.txt" ] && [ ! -e "$RUN_DIR/rtt.csv" ] && [ ! -e "$RUN_DIR/token.txt" ] || die "$RUN_DIR already holds a run: use a new run directory"

make_token() {
    local old_umask rc=0 t
    mkdir -p -m 700 "$RUN_DIR" || die "cannot create $RUN_DIR"
    t="$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
    [[ "$t" =~ ^[0-9a-f]{32}$ ]] || die "could not make a random token"
    old_umask="$(umask)"; umask 077
    printf '%s\n' "$t" > "$RUN_DIR/token.txt" || rc=$?
    umask "$old_umask"
    [ "$rc" = 0 ] || die "cannot write $RUN_DIR/token.txt"
}

for v in $(compgen -e | grep '^NET_' || true); do [ "$v" = NET_PYTHON ] || unset "$v"; done
export MCL_ROOT="$ROOT"
export NET_RUN_DIR="$RUN_DIR" NET_MODE="$MODE" NET_PROTO="$PROTO" NET_DIRECTION="$DIRECTION" NET_N="$N" \
       NET_SEED="$SEED" NET_MEAN_GAP_MS="$GAP" NET_WAIT="$WAIT"
EXPORT="ALL,MCL_ROOT=$ROOT,NET_RUN_DIR=$RUN_DIR,NET_MODE=$MODE,NET_PROTO=$PROTO,NET_DIRECTION=$DIRECTION,NET_N=$N,NET_SEED=$SEED,NET_MEAN_GAP_MS=$GAP,NET_WAIT=$WAIT"

if [ "$MODE" = loopback ] && [ "$HERE_ONLY" = 1 ]; then
    echo "loopback on this machine ($(hostname -s)), run dir $RUN_DIR"
    make_token
    rc=0
    bash "$HERE/loopback.sbatch" &
    LB_PID=$!
    trap 'kill -TERM "$LB_PID" 2>/dev/null; wait "$LB_PID" 2>/dev/null; exit 143' TERM INT
    wait "$LB_PID" || rc=$?
    trap - TERM INT
    echo "next: $PY $HERE/report.py $RUN_DIR"
    exit "$rc"
fi

SCHED_VARS="$(compgen -e | grep -E '^(SBATCH_|SLURM_)' | grep -vx 'SLURM_CONF' || true)"
[ -z "$SCHED_VARS" ] || die "these variables are set and can change what sbatch requests: $(echo "$SCHED_VARS" | tr '\n' ' '). Unset them or use a fresh login shell; nothing submitted."

parse_extra() {
    local __name="$1" __text="$2" __w
    local __out=()
    case "$__text" in *$'\n'*) die "$3 contains a newline (value not shown): give all options on one line" ;; esac
    read -r -a __w <<< "$__text" || true
    for opt in ${__w[@]+"${__w[@]}"}; do
        if [[ "$opt" =~ ^--(account|qos|reservation)=[A-Za-z0-9_.-]+$ ]]; then
            __out+=("$opt")
        else
            die "$3: a word is not accepted (value not shown). Only --account=NAME, --qos=NAME and --reservation=NAME are."
        fi
    done
    eval "$__name=(\${__out[@]+\"\${__out[@]}\"})"
}
ECHO_EXTRA=(); AUD_EXTRA=()
parse_extra ECHO_EXTRA "${MCL_SBATCH_ARGS:-}" MCL_SBATCH_ARGS
parse_extra AUD_EXTRA "${MCL_AUDITOR_SBATCH_ARGS-${MCL_SBATCH_ARGS:-}}" MCL_AUDITOR_SBATCH_ARGS
command -v sbatch >/dev/null 2>&1 || die "sbatch not found: run this on the login node (or use: loopback --here)"

make_token

cancel_echo() {
    local id="$1" cancel_err="" rc=0 state="" tries=0 live=1
    cancel_err="$(scancel "$id" 2>&1)" || rc=$?
    while [ "$tries" -lt 10 ]; do
        if state="$(squeue -h -j "$id" -o %T 2>&1)"; then
            state="$(printf '%s' "$state" | tr -d ' \n')"
            case "$state" in
                ""|CANCELLED*|COMPLETED|FAILED|TIMEOUT|NODE_FAIL|BOOT_FAIL|OUT_OF_MEMORY|DEADLINE) live=0 ;;
                *) live=1 ;;
            esac
        else
            live=2
        fi
        [ "$live" = 1 ] || break
        tries=$((tries + 1)); sleep 1
    done
    local sc="scancel exit status $rc" sq="squeue showed state ${state:-none}"
    [ -z "$cancel_err" ] || sc="$sc, saying: $cancel_err"
    [ "$live" != 2 ] || sq="squeue could not be read ($state)"
    if [ "$live" = 0 ] && [ "$rc" = 0 ]; then
        echo "The echo job $id was cancelled and squeue confirms it is gone ($sc; ${sq/showed state none/no longer lists it}); nothing is running." >&2
    elif [ "$live" = 0 ]; then
        echo "The echo job $id is gone although scancel failed ($sc; ${sq/showed state none/no longer lists it}); nothing is running." >&2
    else
        echo "WARNING: the echo job $id MAY STILL BE QUEUED OR RUNNING ($sc; $sq). Check: squeue -j $id   cancel by hand: scancel $id   (its own time limit is 20 minutes)." >&2
    fi
}

submit() {
    local name="$1"; shift
    echo "+ sbatch --parsable $*" >&2
    local out
    out="$(sbatch --parsable "$@")" || { echo "ERROR: sbatch refused the $name job" >&2; return 1; }
    JOB_ID="${out%%;*}"
    [[ "$JOB_ID" =~ $RE_INT ]] || { echo "ERROR: sbatch printed no job id for the $name job" >&2; return 1; }
}

PLACE=()
[ -z "$ECHO_CONSTRAINT" ] || PLACE=("--constraint=$ECHO_CONSTRAINT")
EXCLUDE=()
[ -z "${MCL_EXCLUDE_NODES:-}" ] || EXCLUDE=("--exclude=$MCL_EXCLUDE_NODES")
ECHO_ARGS=("--job-name=net-echo" ${PLACE[@]+"${PLACE[@]}"} ${EXCLUDE[@]+"${EXCLUDE[@]}"} "--export=$EXPORT"
           "--output=$RUN_DIR/slurm-%x-%j.out")
[ -z "$ECHO_NODE" ] || ECHO_ARGS+=("-w" "$ECHO_NODE")

if [ "$MODE" = loopback ]; then
    LB_ARGS=("--job-name=net-loopback" ${PLACE[@]+"${PLACE[@]}"} ${EXCLUDE[@]+"${EXCLUDE[@]}"} "--export=$EXPORT"
             "--output=$RUN_DIR/slurm-%x-%j.out")
    [ -z "$ECHO_NODE" ] || LB_ARGS+=("-w" "$ECHO_NODE")
    submit loopback ${ECHO_EXTRA[@]+"${ECHO_EXTRA[@]}"} "${LB_ARGS[@]}" "$HERE/loopback.sbatch" || exit 1
    echo "Submitted loopback job $JOB_ID. Run directory: $RUN_DIR"
    echo "Watch:  squeue -j $JOB_ID     log: $RUN_DIR/slurm-net-loopback-$JOB_ID.out     cancel: scancel $JOB_ID"
    echo "When it is done:  $PY $HERE/report.py $RUN_DIR"
    exit 0
fi

submit echo ${ECHO_EXTRA[@]+"${ECHO_EXTRA[@]}"} "${ECHO_ARGS[@]}" "$HERE/echo.sbatch" || exit 1
ECHO_ID="$JOB_ID"

if [ "$MODE" = cluster ]; then
    APART=()
    [ -z "$AUD_PARTITION" ] || APART=("--partition=$AUD_PARTITION")
    AUD_ARGS=("--job-name=net-auditor" ${APART[@]+"${APART[@]}"} ${EXCLUDE[@]+"${EXCLUDE[@]}"} "--export=$EXPORT"
              "--output=$RUN_DIR/slurm-%x-%j.out")
    [ -z "$AUD_CONSTRAINT" ] || AUD_ARGS+=("--constraint=$AUD_CONSTRAINT")
    [ -z "$AUD_NODE" ] || AUD_ARGS+=("-w" "$AUD_NODE")
    if ! submit auditor ${AUD_EXTRA[@]+"${AUD_EXTRA[@]}"} "${AUD_ARGS[@]}" "$HERE/auditor.sbatch"; then
        cancel_echo "$ECHO_ID"
        exit 1
    fi
    AUD_ID="$JOB_ID"
    echo "Submitted echo job $ECHO_ID and auditor job $AUD_ID (no dependency: they overlap). Run directory: $RUN_DIR"
    echo "Watch:  squeue -j $ECHO_ID,$AUD_ID      logs: $RUN_DIR/slurm-net-echo-$ECHO_ID.out  $RUN_DIR/slurm-net-auditor-$AUD_ID.out"
    echo "The auditor job waits up to $WAIT s for the echo side; if the echo job stays pending longer, resubmit."
    echo "When both are done:  $PY $HERE/report.py $RUN_DIR      Cancel:  scancel $ECHO_ID $AUD_ID"
    exit 0
fi

echo "Submitted echo job $ECHO_ID. Running the auditor on this node ($(hostname -s)); run directory: $RUN_DIR"
AUD_PID=""
cleanup() {
    if [ -n "$AUD_PID" ] && kill -0 "$AUD_PID" 2>/dev/null; then kill -TERM "$AUD_PID" 2>/dev/null; wait "$AUD_PID" 2>/dev/null; fi
    cancel_echo "$ECHO_ID"
}
trap 'cleanup; exit 143' TERM INT
rc=0
"$PY" "$HERE/auditor.py" --rendezvous "$RUN_DIR" --direction "$DIRECTION" --proto "$PROTO" --mode login --n "$N" \
    --seed "$SEED" --mean-gap-ms "$GAP" --wait "$WAIT" --require-different-node &
AUD_PID=$!
wait "$AUD_PID" || rc=$?
AUD_PID=""
trap - TERM INT
if [ "$rc" -ne 0 ]; then
    cleanup
    echo "The auditor ended with status $rc (the echo job $ECHO_ID: see above). See the messages above."
else
    echo "The echo job $ECHO_ID ends by itself (log: $RUN_DIR/slurm-net-echo-$ECHO_ID.out)."
fi
echo "When the echo job has finished:  $PY $HERE/report.py $RUN_DIR"
exit "$rc"
