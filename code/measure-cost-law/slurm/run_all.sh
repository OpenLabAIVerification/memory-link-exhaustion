#!/bin/bash
# Submit the measurement jobs to Slurm, from the login node, from the repository root:
#
#     bash code/measure-cost-law/slurm/run_all.sh --constraint FEATURE
#
# One submission is one series of jobs: the smoke job first, then each other job with afterok on the
# smoke job and afterany on the previous job (--kill-on-invalid-dep=yes), so that no two jobs share
# a node's GPUs. A production job also checks, before it measures, that the smoke job's report passed.
#
# Options:
#   --constraint FEATURE   node feature of the GPU node, for every job (default: MCL_GPU_FEATURE; one
#                          of the two is required). It must be a feature that sinfo lists.
#   --exclusive            whole nodes for every job. By itself it
#                          does not make the CPU route use all cores (the job's CPU mask decides),
#                          so the jobs that measure the processor route (throughput, cpu_route_*)
#                          also ask for every schedulable CPU of the nodes with FEATURE
#   --host-size SIZE       the pinned host region (default 60GiB): the smoke job's pinprobe allocates
#                          it, and latency, throughput and detect use it as their largest region
#   --numa-node MODE       near (default: bind to the GPU's NUMA node; a program whose binding cannot
#                          be made measures nothing, exit status 7) or none (unbound on purpose)
#   --only "JOB ..."       a subset of the jobs, which are submitted in this order: smoke latency
#                          throughput detect_64 detect_128 chase cpu_route_64 cpu_route_128
#                          cpu_route_256 (groups: cpu_route, detect). A subset without smoke needs
#                          --smoke-passed. Optional jobs, only with --only and --smoke-passed, each
#                          gated by the smoke report's own items for it:
#                          link, detect_batched_64, detect_batched_128 (group detect_batched; one
#                          per submission); detect_peer (the slow lines on the neighbouring GPU);
#                          OPTIONAL job detect_regen (the slow lines rebuilt from the seed);
#                          OPTIONAL job remote (alone: the GPU job and the outside auditor's
#                          CPU-only job, which starts when the GPU job has started).
#   --smoke-passed JOBID   the earlier smoke job whose report gates this submission (mcl.gate)
#   --smoke-no-batched     the smoke job skips its two batched steps (MCL_SMOKE_BATCHED=0)
#   --smoke-remote         the smoke job also runs the outside auditor's loopback step
#   --auditor-constraint FEATURE   (remote) node feature of the outside auditor's job
#   --auditor-partition P  (remote) partition of the outside auditor's job
#   --remote-port PORT     (remote) auto (default: each variant takes a free port of 20000-29999) or
#                          the first of four consecutive fixed ports (20000-29996)
#   --remote-bind IP       (remote) the IPv4 address the GPU job listens on
#   --remote-route R       (remote) host (default) or peer: the slow lines on the neighbouring GPU
#   --remote-spin          (remote) both sides poll instead of sleeping
#   --dry-run              check everything and print the sbatch commands; submit nothing
#
# Environment:
#   MCL_VENV               the environment made by setup.sh (default: $HOME/mcl-venv)
#   MCL_MODULES            environment modules the jobs load
#   MCL_SBATCH_ARGS        extra sbatch options for every job: only --account=NAME, --qos=NAME and
#                          --reservation=NAME (the reservation is not given to the auditor's job)
#   MCL_GPU_FEATURE        the default of --constraint
#   MCL_AUDITOR_FEATURES   the accepted values of --auditor-constraint, separated by single spaces (not
#                          tabs); the first is the default of --auditor-constraint, which takes one name
#                          (unset: any feature name, no default)
#   MCL_AUDITOR_PARTITIONS the same for --auditor-partition (one name)
#   MCL_EXCLUDE_NODES      nodes the auditor's job never uses (sbatch --exclude; unset: none)
# Other inherited MCL_* variables do not reach the jobs. SBATCH_* and SLURM_* variables (except
# SLURM_CONF) are refused: they can change what sbatch requests.
#
# The job ids go to a new file experiments/measure-cost-law/slurm-logs/submitted-*, which collect.sh
# reads. Slurm logs: experiments/measure-cost-law/slurm-logs/<job name>-<job id>.out.
# Exit status: 0 submitted (or a dry run); 2 refused, nothing submitted; 3 a job of an earlier
# submission is still queued or running, or the smoke gate of --smoke-passed is closed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
ALL_JOBS="smoke latency throughput detect_64 detect_128 chase cpu_route_64 cpu_route_128 cpu_route_256"
OPT_JOBS="link detect_batched_64 detect_batched_128"
PEER_JOBS="detect_peer"
REGEN_JOBS="detect_regen"
REMOTE_JOBS="remote"
AUD_FEATURES="${MCL_AUDITOR_FEATURES:-}"
AUD_PARTITIONS="${MCL_AUDITOR_PARTITIONS:-}"
EXCLUDE_NODES="${MCL_EXCLUDE_NODES:-}"
AUD_CONSTRAINT="${AUD_FEATURES%% *}"
AUD_PARTITION="${AUD_PARTITIONS%% *}"
REMOTE_PORT="auto"
REMOTE_BIND=""
BIND_SET=0
REMOTE_ROUTE="host"
REMOTE_SPIN=0
ROUTE_SET=0
SMOKE_BATCHED=1
SMOKE_REMOTE=0
ONLY=""
EXCL=()
CONSTRAINT="${MCL_GPU_FEATURE:-}"
HOST_SIZE="60GiB"
NUMA_NODE="near"
SMOKE_PASSED=""
AUD_SET=0
PORT_SET=0
DRY=0

usage() { awk 'NR >= 2 && /^set -euo pipefail$/ { exit } NR >= 2 { print }' "$0"; }
die() { echo "run_all.sh: $*" >&2; exit 2; }
KNOWN_NAMES=" account qos reservation partition constraint output error input export dependency
 open-mode gres gpus gpus-per-node comment time nodes ntasks mem mem-per-cpu job-name chdir
 mail-user mail-type array cpus-per-task kill-on-invalid-dep exclusive host-size only
 smoke-passed smoke-no-batched smoke-remote dry-run help parsable wrap numa-node auditor-constraint auditor-partition remote-port remote-bind remote-route remote-spin "
word_name() {
    if [[ "$1" =~ ^--([a-z][a-z-]*)(=.*)?$ ]] && [[ "$KNOWN_NAMES" == *" ${BASH_REMATCH[1]}"[$' \n']* ]]; then
        echo "option --${BASH_REMATCH[1]}"
    elif [[ "$1" =~ ^-[A-Za-z]$ ]]; then echo "option $1"
    else echo "a word (not shown: its name cannot be separated from a value)"; fi
}
need_value() { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || die "$1 needs a value"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --exclusive) EXCL=(--exclusive); shift ;;
        --constraint) need_value "$@"; CONSTRAINT="$2"; shift 2 ;;
        --host-size) need_value "$@"; HOST_SIZE="$2"; shift 2 ;;
        --numa-node) need_value "$@"; NUMA_NODE="$2"; shift 2 ;;
        --only) need_value "$@"; ONLY="$2"; shift 2 ;;
        --smoke-passed) need_value "$@"; SMOKE_PASSED="$2"; shift 2 ;;
        --smoke-no-batched) SMOKE_BATCHED=0; shift ;;
        --smoke-remote) SMOKE_REMOTE=1; shift ;;
        --auditor-constraint) need_value "$@"; AUD_CONSTRAINT="$2"; AUD_SET=1; shift 2 ;;
        --auditor-partition) need_value "$@"; AUD_PARTITION="$2"; AUD_SET=1; shift 2 ;;
        --remote-port) need_value "$@"; REMOTE_PORT="$2"; PORT_SET=1; shift 2 ;;
        --remote-bind) need_value "$@"; REMOTE_BIND="$2"; BIND_SET=1; shift 2 ;;
        --remote-route) need_value "$@"; REMOTE_ROUTE="$2"; ROUTE_SET=1; shift 2 ;;
        --remote-spin) REMOTE_SPIN=1; ROUTE_SET=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "run_all.sh: $(word_name "$1") is not an option of run_all.sh (value not shown;" \
                "the options are listed by --help; do not type brackets)" >&2; exit 2 ;;
    esac
done

[[ "$CONSTRAINT" =~ ^[A-Za-z0-9_.-]+$ ]] || die "--constraint must be one feature name (letters, digits, _ . -); the value given is not (not shown)"
[[ "$HOST_SIZE" =~ ^[1-9][0-9]*(KiB|MiB|GiB|TiB|KB|MB|GB|TB)?$ ]] \
    || die "--host-size must be a size like 60GiB or 32GiB; the value given is not (not shown)"
if [ -n "$AUD_FEATURES" ]; then
    case " $AUD_FEATURES " in
        (*" $AUD_CONSTRAINT "*) ;;
        (*) die "--auditor-constraint must be ${AUD_FEATURES// / or } (the value given is not shown)" ;;
    esac
else
    [[ "$AUD_CONSTRAINT" =~ ^[A-Za-z0-9_.-]*$ ]] || die "--auditor-constraint must be one feature name (letters, digits, _ . -); the value given is not (not shown)"
fi
if [ -n "$AUD_PARTITIONS" ]; then
    case " $AUD_PARTITIONS " in
        (*" $AUD_PARTITION "*) ;;
        (*) die "--auditor-partition must be ${AUD_PARTITIONS// / or } (the value given is not shown)" ;;
    esac
else
    [[ "$AUD_PARTITION" =~ ^[A-Za-z0-9_.-]*$ ]] || die "--auditor-partition must be one partition name (letters, digits, _ . -); the value given is not (not shown)"
fi
RE_NODES='^[][A-Za-z0-9_.,-]*$'
[[ "$EXCLUDE_NODES" =~ $RE_NODES ]] || die "MCL_EXCLUDE_NODES must be a node list (letters, digits, _ . , - [ ]); the value given is not (not shown)"
case "$REMOTE_ROUTE" in
    (host|peer) ;;
    (*) die "--remote-route must be host or peer (the value given is not shown)" ;;
esac
[ "$REMOTE_PORT" = auto ] || { [[ "$REMOTE_PORT" =~ ^[0-9]+$ ]] && [ "$REMOTE_PORT" -ge 20000 ] && [ "$REMOTE_PORT" -le 29996 ]; } \
    || die "--remote-port must be auto or a number from 20000 to 29996 (four consecutive ports are used; the value given is not shown)"
if [ "$BIND_SET" -eq 1 ]; then
    [[ "$REMOTE_BIND" =~ ^(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})$ ]] \
        || die "--remote-bind must be an IPv4 address of four numbers separated by dots (digits and dots only, no leading zeros); the value given is not (not shown)"
    for o in "${BASH_REMATCH[@]:1}"; do
        [ "$o" -le 255 ] || die "--remote-bind must be an IPv4 address (every number 0-255); the value given is not (not shown)"
    done
    case "${BASH_REMATCH[1]}" in
        (127) die "--remote-bind must not be a loopback address (127.x.x.x): the auditor's node could not reach it (not shown)" ;;
        (0) die "--remote-bind must not be 0.0.0.0 or any 0.x.x.x address: the job binds one address, never all interfaces (not shown)" ;;
    esac
    [ "${BASH_REMATCH[1]}" -lt 224 ] || die "--remote-bind must not be a multicast, reserved or broadcast address (224.0.0.0 and above; not shown)"
fi
case "$NUMA_NODE" in
    near|none) ;;
    *) die "--numa-node must be near or none; the value given is not (not shown)" ;;
esac
if [ -n "$SMOKE_PASSED" ]; then
    [[ "$SMOKE_PASSED" =~ ^[0-9]+$ ]] || die "--smoke-passed needs a numeric job id; the value given is not (not shown)"
fi
[ -z "${MCL_ARGS:-}" ] || die "MCL_ARGS is not accepted (program options are fixed by the job" \
    "scripts; the host-memory size is --host-size). Unset it: unset MCL_ARGS"
[ -z "${MCL_PIN_SIZE:-}" ] || die "MCL_PIN_SIZE is not accepted: use --host-size (it sets the probe" \
    "AND the production regions together). Unset it: unset MCL_PIN_SIZE"

SCHED_VARS="$(compgen -e | grep -E '^(SBATCH_|SLURM_)' | grep -vx 'SLURM_CONF' || true)"
if [ -n "$SCHED_VARS" ]; then
    die "these variables are set and can change what sbatch requests: $(echo $SCHED_VARS)." \
        "Unset them (unset NAME ...) or use a fresh login shell outside any Slurm job; nothing submitted."
fi

EXTRA=()
case "${MCL_SBATCH_ARGS:-}" in
    *$'\n'*) die "MCL_SBATCH_ARGS contains a newline (value not shown): give all options on one line," \
                  "separated by blanks. Nothing submitted." ;;
esac
read -r -a WORDS <<< "${MCL_SBATCH_ARGS:-}" || true
for opt in ${WORDS[@]+"${WORDS[@]}"}; do
    if [[ "$opt" =~ ^--(account|qos|reservation)=[A-Za-z0-9_.-]+$ ]]; then
        EXTRA+=("$opt")
    else
        die "MCL_SBATCH_ARGS: $(word_name "$opt") is not accepted (value not shown). Only --account=NAME," \
            "--qos=NAME and --reservation=NAME are (the campaign sets constraint, dependencies," \
            "output and environment itself; never put a credential in an option)."
    fi
done

JOBS=""
if [ -n "$ONLY" ]; then
    set -f
    # shellcheck disable=SC2206
    ONLY_WORDS=($ONLY)
    set +f
    [ ${#ONLY_WORDS[@]} -gt 0 ] || die "--only names no job (an empty list; not shown; jobs: $ALL_JOBS)"
    SEL_WORDS=()
    for j in "${ONLY_WORDS[@]}"; do
        case "$j" in
            cpu_route) SEL_WORDS+=(cpu_route_64 cpu_route_128 cpu_route_256) ;;
            detect) SEL_WORDS+=(detect_64 detect_128) ;;
            detect_batched) SEL_WORDS+=(detect_batched_64 detect_batched_128) ;;
            *) SEL_WORDS+=("$j") ;;
        esac
    done
    for j in "${SEL_WORDS[@]}"; do
        case " $ALL_JOBS $OPT_JOBS $PEER_JOBS $REGEN_JOBS $REMOTE_JOBS " in *" $j "*) ;; *) die "--only names a job that does not exist (not shown; jobs: $ALL_JOBS; groups: cpu_route detect; optional jobs: $OPT_JOBS $PEER_JOBS $REGEN_JOBS $REMOTE_JOBS; group detect_batched)" ;; esac
    done
    for j in $ALL_JOBS $OPT_JOBS $PEER_JOBS $REGEN_JOBS $REMOTE_JOBS; do
        for w in "${SEL_WORDS[@]}"; do
            if [ "$w" = "$j" ]; then JOBS="$JOBS $j"; break; fi
        done
    done
    JOBS="${JOBS# }"
    [ -n "$JOBS" ] || die "--only names no job (not shown; jobs: $ALL_JOBS)"
else
    JOBS="$ALL_JOBS"
fi
case " $JOBS " in
    *" smoke "*) [ -z "$SMOKE_PASSED" ] || die "--smoke-passed makes no sense when smoke itself is submitted" ;;
    *) [ -n "$SMOKE_PASSED" ] || die "--only $JOBS has no smoke job: the production jobs would start" \
           "without the smoke gate. Submit smoke first (--only smoke) and, once its report passed," \
           "rerun with --smoke-passed <its job id>." ;;
esac
if [ "$SMOKE_BATCHED" = 0 ]; then
    case " $JOBS " in
        (*" smoke "*) ;;
        (*) die "--smoke-no-batched only goes with the smoke job (--only smoke ...): this submission has none" ;;
    esac
fi
if [ "$SMOKE_REMOTE" = 1 ]; then
    case " $JOBS " in
        (*" smoke "*) ;;
        (*) die "--smoke-remote only goes with the smoke job (--only smoke ...): this submission has none" ;;
    esac
fi
OPT_PROGS=""
for j in $JOBS; do
    case "$j" in
        (link) OPT_PROGS="$OPT_PROGS,link" ;;
        (detect_peer) OPT_PROGS="$OPT_PROGS,detect_peer" ;;
        (detect_regen) OPT_PROGS="$OPT_PROGS,detect_regen" ;;
        (remote) OPT_PROGS="$OPT_PROGS,remote" ;;
        (detect_batched_64|detect_batched_128)
            case "$OPT_PROGS," in (*",detect_batched,"*) ;; (*) OPT_PROGS="$OPT_PROGS,detect_batched" ;; esac ;;
    esac
done
OPT_PROGS="${OPT_PROGS#,}"
[ "$REMOTE_ROUTE" != peer ] || OPT_PROGS="${OPT_PROGS/remote/remote_peer}"
if [ -n "$OPT_PROGS" ]; then
    case " $JOBS " in
        (*" smoke "*) die "the optional jobs ($OPT_PROGS) are not queued behind a smoke job submitted now: its" \
            "success (afterok) does not say whether their own smoke items passed. Submit smoke" \
            "alone (--only smoke), inspect its report, then rerun with --smoke-passed <its job id> and --only" \
            "naming the optional jobs." ;;
    esac
    n_opt=0
    for j in $JOBS; do
        case " $OPT_JOBS " in (*" $j "*) n_opt=$((n_opt + 1)) ;; esac
    done
    if [ "$n_opt" -ge 1 ] && { [ "$n_opt" -ne 1 ] || [ "$(echo $JOBS | wc -w | tr -d ' ')" -ne 1 ]; }; then
        die "the batched route's production jobs are booked one at a time: --only names" \
            "$(echo $JOBS | wc -w | tr -d ' ') jobs ($JOBS). Submit one (--only link, then --only detect_batched_64," \
            "then --only detect_batched_128, each with --smoke-passed), and inspect its passes before the next."
    fi
fi

case " $JOBS " in
    (*" remote "*)
        NJOBS="$(wc -w <<< "$JOBS" | tr -d ' ')"
        [ "$NJOBS" -eq 1 ] || die "the job remote is booked alone (--only remote): it submits the GPU job and the" \
            "auditor's CPU-only job together; --only names $NJOBS jobs"
        [ -n "$AUD_CONSTRAINT" ] && [ -n "$AUD_PARTITION" ] || die "the job remote needs the auditor's node feature" \
            "and partition: --auditor-constraint and --auditor-partition, or MCL_AUDITOR_FEATURES and MCL_AUDITOR_PARTITIONS"
        ;;
    (*)
        [ "$AUD_SET" -eq 0 ] && [ "$PORT_SET" -eq 0 ] && [ "$BIND_SET" -eq 0 ] && [ "$ROUTE_SET" -eq 0 ] || die "--auditor-constraint, --auditor-partition, --remote-port, --remote-bind, --remote-route and --remote-spin only go with --only remote"
        ;;
esac

VENV="${MCL_VENV:-$HOME/mcl-venv}"
PY="$VENV/bin/python"
if ! why="$(mcl_verified "$VENV" "$CODE")"; then
    die "$why. Run bash code/measure-cost-law/slurm/setup.sh first, until it ends with 'setup done'."
fi
if [ $DRY -eq 0 ]; then
    command -v sbatch >/dev/null || die "sbatch not found: run this on the cluster login node"
fi
if command -v sinfo >/dev/null; then
    if ! sinfo -h -o '%f' 2>/dev/null | tr ',' '\n' | tr -d ' ()' | grep -qx -- "$CONSTRAINT"; then
        echo "run_all.sh: no node of this cluster lists the feature given with --constraint (not shown). Features listed by sinfo:" >&2
        sinfo -h -o '%f' 2>/dev/null | tr ',' '\n' | tr -d ' ()' | sort -u | sed 's/^/    /' >&2
        die "pick one with --constraint (see README, 'Before the first submission')"
    fi
else
    [ $DRY -eq 1 ] || die "sinfo not found: cannot check the node feature"
    echo "run_all.sh: sinfo not found; feature not checked (dry run)" >&2
fi
case " $JOBS " in
    (*" remote "*)
        if command -v sinfo >/dev/null && ! sinfo -h -o '%f' 2>/dev/null | tr ',' '\n' | tr -d ' ()' | grep -qx -- "$AUD_CONSTRAINT"; then
            die "no node of this cluster lists the feature given with --auditor-constraint (not shown)"
        fi ;;
esac
CLUSTER="$(mcl_cluster_name || true)"
if [ -z "$CLUSTER" ]; then
    [ $DRY -eq 1 ] || die "cannot establish the cluster's name (scontrol show config gave no ClusterName, or one" \
        "that is not a plain name, or the literal 'unknown', which queue.sh reads as 'no cluster recorded');" \
        "nothing submitted. The manifest must record it before the first job. Try again later;" \
        "if it persists, ask the cluster's administrators."
    echo "run_all.sh: cluster name unknown (dry run)" >&2
fi
if ! why="$(mcl_single_cluster)"; then
    [ $DRY -eq 1 ] || die "$why; nothing submitted. The recovery rule after a lost submission reply assumes" \
        "one Slurm cluster (README). Ask the cluster's administrators."
    echo "run_all.sh: WARNING (dry run): $why" >&2
fi
CPU_ROUTE_JOBS=" throughput cpu_route_64 cpu_route_128 cpu_route_256 "
NODE_CPUS=""
NODE_NOTE="their #SBATCH --cpus-per-task (no --exclusive)"
need_cpus=0
for j in $JOBS; do case "$CPU_ROUTE_JOBS" in *" $j "*) need_cpus=1 ;; esac; done
if [ ${#EXCL[@]} -gt 0 ] && [ $need_cpus -eq 1 ]; then
    if ! node_out="$(mcl_node_cpus "$CONSTRAINT")"; then
        die "--exclusive: the CPU-route jobs must ask for the node's schedulable CPUs, and $node_out;" \
            "nothing submitted. Check scontrol -o show node, or ask the cluster's administrators."
    fi
    NODE_CPUS="$(printf '%s\n' "$node_out" | head -1)"
    NODE_NOTE="--cpus-per-task=$NODE_CPUS (--exclusive; from scontrol -o show node, feature $CONSTRAINT: $(printf '%s\n' "$node_out" | sed -n '2,$p' | tr '\n' ';' | sed 's/;$//'))"
fi

LOGDIR="$ROOT/experiments/measure-cost-law/slurm-logs"
LOCK="$LOGDIR/.run_all.lock"

if [ $DRY -eq 0 ]; then
    mkdir -p "$LOGDIR"
    if ! mkdir "$LOCK" 2>/dev/null; then
        die "another run_all.sh is submitting ($LOCK exists). Run one at a time. If none is" \
            "running (e.g. one was killed), remove that directory: rmdir $LOCK"
    fi
    trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
fi

QUEUE=""
if ! command -v squeue >/dev/null; then
    [ $DRY -eq 1 ] || die "squeue not found: cannot tell whether an earlier campaign is still running"
    echo "run_all.sh: squeue not found; earlier campaigns not checked (dry run)" >&2
elif ! QUEUE="$(mcl_queue 2>&1)"; then
    [ $DRY -eq 1 ] || die "squeue failed, cannot tell whether an earlier campaign is still running"
    echo "run_all.sh: squeue failed; earlier campaigns not checked (dry run)" >&2
    QUEUE=""
fi
busy=""
for m in "$LOGDIR"/submitted-*; do
    [ -f "$m" ] || continue
    while read -r kw _ id _; do
        [ "$kw" = "job" ] || continue
        while read -r qid state _; do
            [ -n "$qid" ] && [ "${qid%%_*}" = "$id" ] && mcl_job_active "$state" \
                && busy="$busy $id($(basename "$m"))"
        done <<< "$QUEUE"
    done < "$m"
done
# The overlap check: on a real submission (not --dry-run, which only warns), the overlap check refuses (exit 3) when
#   (a) a job whose ID is listed in a manifest, whatever its name, is in squeue in a state that is not an end state; or
#   (b) a job whose ID no manifest lists, whose name starts with mcl-, is COMPLETING.
# In (a) only the ID is compared, because Slurm reuses IDs; in (b) the name is a hint, not proof. The check considers
# no other job of the user, and no other state of such a job is checked (queue.sh lists them).
# run_all.sh also exits 3 when the smoke gate of --smoke-passed is closed; every other refusal exits 2.
RECORDED=" "
for m in "$LOGDIR"/submitted-*; do
    [ -f "$m" ] || continue
    while read -r kw _ id _; do
        [ "$kw" = "job" ] && RECORDED="$RECORDED$id "
    done < "$m"
done
unrec=""
while read -r qid state qname; do
    [ "$state" = "COMPLETING" ] || continue
    case "$RECORDED" in *" ${qid%%_*} "*) continue ;; esac
    mcl_is_campaign_name "$qname" && unrec="$unrec $qid"
done <<< "$QUEUE"
if [ -n "$busy" ] || [ -n "$unrec" ]; then
    QCMD="bash code/measure-cost-law/slurm/queue.sh"
    STOP="Submit again only when a successful \`$QCMD\` shows them absent or in an end state (COMPLETED, FAILED, CANCELLED, TIMEOUT, ...); COMPLETING is not an end state. If that command fails, nothing is known: wait, and if in doubt ask the cluster's administrators."
    msg=""
    [ -z "$busy" ] || msg="a manifest lists the ID of a job of yours that is in squeue and not in an end state:$busy (rule a: only the ID is compared, and IDs can be reused, so it may be another job; do not cancel it on this evidence)."
    if [ -n "$unrec" ]; then
        msg="$msg${msg:+ }a job of yours whose ID no manifest lists, named mcl- (the campaign's job names), is COMPLETING:$unrec (rule b). It may be a job of a submission whose reply was lost; do not cancel it on this evidence."
    fi
    msg="$msg $STOP"
    if [ $DRY -eq 1 ]; then echo "run_all.sh: WARNING (dry run): $msg" >&2; else
        echo "run_all.sh: $msg" >&2; echo "run_all.sh: nothing submitted." >&2; exit 3; fi
fi

GATE_NOTE="smoke job submitted now (production jobs: afterok on it)"
if [ -n "$SMOKE_PASSED" ]; then
    if ! GATE_OUT="$(cd "$CODE" && "$PY" -m mcl.gate --smoke-passed "$SMOKE_PASSED" \
                     --constraint "$CONSTRAINT" --host-size "$HOST_SIZE" --cluster "$CLUSTER" \
                     --programs "$OPT_PROGS" --remote-spin "$REMOTE_SPIN" --out-root "$ROOT/experiments/measure-cost-law")"; then
        echo "$GATE_OUT" >&2
        echo "run_all.sh: nothing submitted." >&2
        exit 3
    fi
    echo "$GATE_OUT"
    GATE_NOTE="$GATE_OUT"
fi

for v in $(compgen -e | grep '^MCL_' || true); do
    case "$v" in MCL_VENV|MCL_MODULES) ;; *) unset "$v" ;; esac
done
export MCL_ROOT="$ROOT" MCL_VENV="$VENV" MCL_CONSTRAINT="$CONSTRAINT" MCL_HOST_SIZE="$HOST_SIZE"
export MCL_NUMA_NODE="$NUMA_NODE"
JOB_ENV="MCL_ROOT=$ROOT MCL_VENV=$VENV MCL_CONSTRAINT=$CONSTRAINT MCL_HOST_SIZE=$HOST_SIZE MCL_MODULES=${MCL_MODULES:-} MCL_NUMA_NODE=$NUMA_NODE"
case " $JOBS " in
    (*" remote "*)
        export MCL_REMOTE_PORT="$REMOTE_PORT"
        JOB_ENV="$JOB_ENV MCL_REMOTE_PORT=$REMOTE_PORT"
        if [ "$BIND_SET" -eq 1 ]; then
            export MCL_REMOTE_BIND="$REMOTE_BIND"
            JOB_ENV="$JOB_ENV MCL_REMOTE_BIND=$REMOTE_BIND"
        fi
        if [ "$REMOTE_ROUTE" = peer ]; then
            export MCL_REMOTE_ROUTE=peer
            JOB_ENV="$JOB_ENV MCL_REMOTE_ROUTE=peer"
        fi
        if [ "$REMOTE_SPIN" -eq 1 ]; then
            export MCL_REMOTE_SPIN=1
            JOB_ENV="$JOB_ENV MCL_REMOTE_SPIN=1"
        fi ;;
esac
JOBNAME_REMOTE="remote"
[ "$REMOTE_ROUTE" != peer ] || JOBNAME_REMOTE="remote_peer"

STAMP="$(date +%Y%m%dT%H%M%S)"
if [ $DRY -eq 1 ]; then
    RECORD=/dev/null
else
    RECORD="$(mktemp "$LOGDIR/submitted-$STAMP-XXXXXX")"
    {
        echo "# submitted $(date +%Y-%m-%dT%H:%M:%S%z) from $(hostname) commit $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "# campaign: constraint=$CONSTRAINT host_size=$HOST_SIZE numa_node=$NUMA_NODE exclusive=${EXCL[*]:-no} cluster=${CLUSTER:-unknown} sbatch_options=${EXTRA[*]:-none}"
        echo "# job environment: $JOB_ENV (+ MCL_SMOKE_JOB for production jobs)"
        [ "$SMOKE_BATCHED" = 1 ] || echo "# smoke optional steps: batched (link, detect_batched) OFF (--smoke-no-batched: MCL_SMOKE_BATCHED=0 for the smoke job)"
        [ "$SMOKE_REMOTE" = 0 ] || echo "# smoke optional steps: remote loopback ON (--smoke-remote: MCL_SMOKE_REMOTE=1 for the smoke job)"
        echo "# cpu-route jobs (throughput, cpu_route_*): $NODE_NOTE"
        echo "# gate: $GATE_NOTE"
        case " $JOBS " in (*" remote "*) echo "# planned: ${JOBS/remote/$JOBNAME_REMOTE} remote_auditor" ;; (*) echo "# planned: $JOBS" ;; esac
        [ "$REMOTE_ROUTE" = host ] && [ "$REMOTE_SPIN" -eq 0 ] || echo "# remote options: route $REMOTE_ROUTE, spin $REMOTE_SPIN (--remote-route, --remote-spin)"
        echo "# format: job <name> <slurm job id> [dependency]"
    } > "$RECORD"
fi

[ -z "$NODE_CPUS" ] || echo "cpu-route jobs: $NODE_NOTE"
cd "$ROOT"
smoke="$SMOKE_PASSED"
own_smoke=""
prev=""
n=0
for job in $JOBS; do
    script="$HERE/$job.sbatch"
    [ -f "$script" ] || die "no such job script: $script"
    dep=()
    conds=()
    if [ -n "$own_smoke" ]; then conds+=("afterok:$own_smoke"); fi
    if [ -n "$prev" ] && [ "$prev" != "$own_smoke" ]; then conds+=("afterany:$prev"); fi
    if [ ${#conds[@]} -gt 0 ]; then
        dep=(--dependency="$(IFS=,; echo "${conds[*]}")" --kill-on-invalid-dep=yes)
    fi
    if [ "$job" = "smoke" ]; then unset MCL_SMOKE_JOB; else export MCL_SMOKE_JOB="$smoke"; fi
    if [ "$job" = "smoke" ] && [ "$SMOKE_BATCHED" = 0 ]; then export MCL_SMOKE_BATCHED=0; else unset MCL_SMOKE_BATCHED; fi
    if [ "$job" = "smoke" ] && [ "$SMOKE_REMOTE" = 1 ]; then export MCL_SMOKE_REMOTE=1; else unset MCL_SMOKE_REMOTE; fi
    jcpus=()
    if [ -n "$NODE_CPUS" ]; then
        case "$CPU_ROUTE_JOBS" in *" $job "*) jcpus=(--cpus-per-task="$NODE_CPUS") ;; esac
    fi
    jpeer=()
    jname="$job"
    if [ "$job" = "remote" ] && [ "$REMOTE_ROUTE" = peer ]; then
        jpeer=(--gpus=2 --job-name=mcl-remote-peer --time=00:40:00)
        jname="$JOBNAME_REMOTE"
    fi
    cmd=(sbatch --parsable ${EXTRA[@]+"${EXTRA[@]}"} --constraint="$CONSTRAINT"
         --export=ALL --output="$LOGDIR/%x-%j.out" --open-mode=append
         ${jpeer[@]+"${jpeer[@]}"}
         ${EXCL[@]+"${EXCL[@]}"} ${jcpus[@]+"${jcpus[@]}"} ${dep[@]+"${dep[@]}"} "$script")
    if [ $DRY -eq 1 ]; then
        n=$((n + 1))
        id="DRYRUN$n"
        echo "would run: ${cmd[*]}    (environment: $JOB_ENV MCL_SMOKE_JOB=${MCL_SMOKE_JOB:-unset}${MCL_SMOKE_BATCHED:+ MCL_SMOKE_BATCHED=$MCL_SMOKE_BATCHED}${MCL_SMOKE_REMOTE:+ MCL_SMOKE_REMOTE=$MCL_SMOKE_REMOTE})"
    else
        if ! id="$("${cmd[@]}")"; then
            echo "# submission: FAILED at $job (sbatch exit status non-zero)" >> "$RECORD"
            die "sbatch failed for $job; stopped. PARTIAL submission recorded in $RECORD"
        fi
        id="${id%%;*}"
        if ! [[ "$id" =~ ^[0-9]+$ ]]; then
            echo "# submission: FAILED at $job (sbatch returned no job id)" >> "$RECORD"
            die "sbatch returned no job id for $job (its output is not shown); stopped. PARTIAL submission recorded in $RECORD"
        fi
    fi
    echo "job $jname $id ${dep[*]:-}" | tee -a "$RECORD"
    if [ "$job" = "smoke" ]; then smoke="$id"; own_smoke="$id"; fi
    prev="$id"
    if [ "$job" = "remote" ]; then
        AUD_EXTRA=()
        for o in ${EXTRA[@]+"${EXTRA[@]}"}; do case "$o" in --reservation=*) ;; *) AUD_EXTRA+=("$o") ;; esac; done
        unset MCL_REMOTE_BIND
        unset MCL_REMOTE_ROUTE
        export MCL_REMOTE_GPU_JOB="$id" MCL_REMOTE_PORT="$REMOTE_PORT"
        apeer=()
        AUD_ENV="${JOB_ENV/ MCL_REMOTE_BIND=$REMOTE_BIND/}"
        AUD_ENV="${AUD_ENV/ MCL_REMOTE_ROUTE=peer/}"
        if [ "$REMOTE_ROUTE" = peer ]; then
            export MCL_REMOTE_PGRID="0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9"
            AUD_ENV="$AUD_ENV MCL_REMOTE_PGRID=$MCL_REMOTE_PGRID"
            apeer=(--time=00:50:00)
        fi
        AUD_EXCLUDE=()
        [ -z "$EXCLUDE_NODES" ] || AUD_EXCLUDE=(--exclude="$EXCLUDE_NODES")
        acmd=(sbatch --parsable ${AUD_EXTRA[@]+"${AUD_EXTRA[@]}"} --constraint="$AUD_CONSTRAINT" --partition "$AUD_PARTITION" ${AUD_EXCLUDE[@]+"${AUD_EXCLUDE[@]}"}
              --export=ALL --output="$LOGDIR/%x-%j.out" --open-mode=append ${apeer[@]+"${apeer[@]}"} --dependency="after:$id" "$HERE/remote_auditor.sbatch")
        if [ $DRY -eq 1 ]; then
            n=$((n + 1))
            aid="DRYRUN$n"
            echo "would run: ${acmd[*]}    (environment: $AUD_ENV MCL_REMOTE_GPU_JOB=$id)"
        else
            if ! aid="$("${acmd[@]}")"; then
                echo "# submission: FAILED at remote_auditor (sbatch exit status non-zero)" >> "$RECORD"
                die "sbatch failed for remote_auditor; stopped. PARTIAL submission recorded in $RECORD (the GPU job $id is queued: cancel it by hand, or let it end: it waits 10 minutes for an auditor, then stops)"
            fi
            aid="${aid%%;*}"
            if ! [[ "$aid" =~ ^[0-9]+$ ]]; then
                echo "# submission: FAILED at remote_auditor (sbatch returned no job id)" >> "$RECORD"
                die "sbatch returned no job id for remote_auditor (its output is not shown); stopped. PARTIAL submission recorded in $RECORD (the GPU job $id is queued)"
            fi
        fi
        echo "job remote_auditor $aid after:$id" | tee -a "$RECORD"
        prev="$aid"
    fi
done
if [ $DRY -eq 1 ]; then
    echo "dry run: nothing submitted"
else
    echo "# submission: finished" >> "$RECORD"
    echo "recorded in $RECORD (cluster: ${CLUSTER:-unknown})"
    echo "watch with: squeue -u $USER    then, when nothing of it is left: bash code/measure-cost-law/slurm/collect.sh $RECORD"
fi
