#!/bin/bash
set -euo pipefail
shopt -s nullglob

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd -P)"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
EXP="$ROOT/experiments/measure-cost-law"
LOGDIR="$EXP/slurm-logs"
die() { echo "collect.sh: $*" >&2; exit 2; }

if [ $# -gt 1 ]; then die "at most one argument (a manifest file)"; fi
if [ $# -eq 1 ]; then
    MANIFEST="$1"
else
    cands=("$LOGDIR"/submitted-*)
    [ ${#cands[@]} -gt 0 ] || die "no manifest under $LOGDIR: run run_all.sh first"
    # shellcheck disable=SC2012
    MANIFEST="$(ls -t "${cands[@]}" | head -1)"
fi
[ -f "$MANIFEST" ] || die "no such manifest: $MANIFEST"
MANIFEST="$(cd "$(dirname "$MANIFEST")" && pwd -P)/$(basename "$MANIFEST")"
case "$MANIFEST" in "$ROOT"/*) ;; *) die "the manifest must be inside the repository ($ROOT)" ;; esac
echo "manifest: $MANIFEST"

NAMES=(); IDS=()
while read -r kw name id _; do
    [ "$kw" = "job" ] || continue
    [[ "$id" =~ ^[0-9]+$ ]] || die "bad job id '$id' in $MANIFEST"
    NAMES+=("$name"); IDS+=("$id")
done < "$MANIFEST"
if [ ${#IDS[@]} -eq 0 ] && grep -qx '# submission: finished' "$MANIFEST"; then
    die "no job in $MANIFEST"
fi

PLANNED="$(sed -n 's/^# planned: //p' "$MANIFEST" | head -1)"
submission_ok=1
if ! grep -qx '# submission: finished' "$MANIFEST"; then
    submission_ok=0
    sub_line="PARTIAL: the manifest has no '# submission: finished' line (run_all.sh stopped, or an old manifest)"
elif [ -z "$PLANNED" ] || [ "$PLANNED" != "${NAMES[*]}" ]; then
    submission_ok=0
    sub_line="PARTIAL: planned '${PLANNED:-unknown}', submitted '${NAMES[*]}'"
else
    sub_line="FINISHED (planned and submitted: $PLANNED)"
fi

MCLUSTER="$(sed -n 's/^# campaign: .* cluster=\([^ ]*\).*/\1/p' "$MANIFEST" | head -1)"
cluster_ok=1
cluster_why=""
if [ -z "$MCLUSTER" ] || [ "$MCLUSTER" = "unknown" ]; then
    cluster_ok=0; cluster_why="the manifest records no cluster (cluster=${MCLUSTER:-missing})"
elif ! command -v scontrol >/dev/null; then
    cluster_ok=0; cluster_why="scontrol not found: the cluster this node reaches cannot be established"
elif ! REACHED="$(mcl_cluster_name)"; then
    cluster_ok=0; cluster_why="the cluster this node reaches cannot be established (scontrol failed or gave no ClusterName)"
elif [ "$REACHED" != "$MCLUSTER" ]; then
    cluster_ok=0; cluster_why="this node reaches cluster '$REACHED', but the manifest's jobs were submitted to '$MCLUSTER'"
elif ! cluster_why="$(mcl_single_cluster)"; then
    cluster_ok=0
fi
SMOKE_ID="$(awk '$1 == "job" && $2 == "smoke" { print $3; exit }' "$MANIFEST")"
if [ -z "$SMOKE_ID" ]; then
    SMOKE_ID="$(sed -n 's/^# gate: GATE OPEN: smoke job \([0-9][0-9]*\) passed .*/\1/p' "$MANIFEST" | head -1)"
fi

EXPECT_ROUTE=host; EXPECT_SPIN=0; EXPECT_BAD=""
if grep -q '^# remote options:' "$MANIFEST"; then
    ropt="$(sed -n 's/^# remote options: route \([a-z]*\), spin \([0-9]*\).*/\1 \2/p' "$MANIFEST" | head -1)"
    if [ -n "$ropt" ]; then
        EXPECT_ROUTE="${ropt% *}"; EXPECT_SPIN="${ropt#* }"
    fi
    case "$EXPECT_ROUTE:$EXPECT_SPIN" in
        (host:0|host:1|peer:0|peer:1) ;;
        (*) EXPECT_BAD="the manifest's '# remote options' line does not name a route (host|peer) and a spin (0|1)" ;;
    esac
fi
EXPECT_ARGS=(--expect-route "$EXPECT_ROUTE" --expect-spin "$EXPECT_SPIN")
[ "$EXPECT_ROUTE" != peer ] || EXPECT_ARGS+=(--expect-peer-device 1)

command -v squeue >/dev/null || die "squeue not found: run this on the cluster login node"
if ! QUEUE="$(mcl_queue 2>&1)"; then
    die "squeue failed, cannot tell whether the jobs ended: $QUEUE"
fi
busy=()
for id in ${IDS[@]+"${IDS[@]}"}; do
    while read -r qid state _; do
        [ "${qid%%_*}" = "$id" ] && mcl_job_active "$state" && busy+=("$id:${state:-UNKNOWN}")
    done <<< "$QUEUE"
done
if [ ${#busy[@]} -gt 0 ]; then
    echo "collect.sh: not finished yet: ${busy[*]}" >&2
    echo "collect.sh: nothing written. Run this command again when squeue -u \$USER no longer lists them." >&2
    exit 3
fi

PYE=""
if mcl_verified "${MCL_VENV:-$HOME/mcl-venv}" "$CODE" >/dev/null; then
    PYE="${MCL_VENV:-$HOME/mcl-venv}/bin/python"
elif command -v python3 >/dev/null; then
    PYE="$(command -v python3)"
fi
evidence() { (cd "$CODE" && "$PYE" -m mcl.evidence --out-root "$EXP" "$@"); }

mkdir -p "$EXP/bundles"
STAGE="$(mktemp -d "$EXP/bundles/mcl-results-$(hostname -s)-$(date +%Y%m%dT%H%M%S)-XXXXXX")"
NAME="$(basename "$STAGE")"
REPORT="$STAGE/collect-report.txt"
LIST="$STAGE/files.txt"
rel() { echo "${1#"$ROOT"/}"; }
jobs_ok=1
results_ok=1
not_completed=()
problems=()
{
    echo "collect.sh $(date +%Y-%m-%dT%H:%M:%S%z) on $(hostname)"
    echo "repository commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "manifest: $(rel "$MANIFEST")"
    if [ $cluster_ok -eq 1 ]; then
        echo "cluster: $MCLUSTER (the manifest's; this node reaches it, one cluster, no federation)"
    else
        echo "cluster: NOT ESTABLISHED: $cluster_why"
    fi
    echo "evidence checked with: ${PYE:-nothing (no python: results NOT checked)}"
    echo
} > "$REPORT"
rel "$MANIFEST" > "$LIST"
for k in ${IDS[@]+"${!IDS[@]}"}; do
    id="${IDS[$k]}"; name="${NAMES[$k]}"
    want="mcl-${name//_/-}"
    if [ $cluster_ok -ne 1 ]; then
        acct="not queried: cluster not established"; state="NOT ESTABLISHED"
    elif command -v sacct >/dev/null && acct="$(mcl_clean sacct -M "$MCLUSTER" -n -X -P -j "$id" \
            -o JobID,JobName,State,ExitCode,Elapsed,NodeList,Cluster 2>&1)"; then
        rows="$(printf '%s\n' "$acct" | tr -d '\r' | awk -F'|' -v id="$id" '$1 == id')"
        nrows="$(printf '%s' "$rows" | grep -c . || true)"
        if [ "$nrows" != 1 ]; then
            state="NO SINGLE RECORD ($nrows allocation records of job $id on $MCLUSTER)"
        elif [ "$(printf '%s' "$rows" | cut -d'|' -f7)" != "$MCLUSTER" ]; then
            state="OTHER CLUSTER (the record names cluster '$(printf '%s' "$rows" | cut -d'|' -f7)')"
        elif [ "$(printf '%s' "$rows" | cut -d'|' -f2)" != "$want" ]; then
            state="OTHER JOB (the record of job $id is named '$(printf '%s' "$rows" | cut -d'|' -f2)', not $want)"
        else
            state="$(printf '%s' "$rows" | cut -d'|' -f3)"
        fi
    else
        acct="sacct unavailable"; state="UNKNOWN"
    fi
    if [ "$state" != "COMPLETED" ]; then jobs_ok=0; not_completed+=("$name/$id:${state:-UNKNOWN}"); fi
    {
        echo "job $name $id: Slurm state ${state:-UNKNOWN}"
        echo "    sacct: ${acct:-none}"
    } >> "$REPORT"
    if [ -z "$PYE" ]; then
        out="PROBLEM results not checked (no python)"; rc=1
    elif [ -z "$MCLUSTER" ] || [ "$MCLUSTER" = "unknown" ]; then
        out="PROBLEM results not checked: the manifest records no cluster, so no run directory can be attributed to it"; rc=1
    elif [ -n "$EXPECT_BAD" ] && [ "${name#remote}" != "$name" ]; then
        out="PROBLEM results not checked: $EXPECT_BAD"; rc=1
    else
        rc=0
        eargs=()
        case "$name" in (remote|remote_peer|remote_auditor) eargs=("${EXPECT_ARGS[@]}") ;; esac
        out="$(evidence --job-name "$name" --job "$id" --cluster "$MCLUSTER" --smoke-job "$SMOKE_ID" ${eargs[@]+"${eargs[@]}"} 2>&1)" || rc=$?
        [ ${#eargs[@]} -eq 0 ] || out="$out"$'\n'"requested modes compared with every shape, both sides: ${eargs[*]}"
    fi
    printf '%s\n' "$out" | sed "s|$ROOT/||; s/^/    /" >> "$REPORT"
    if [ "$rc" -ne 0 ]; then
        results_ok=0
        problems+=("$name/$id")
    fi
    if [ -n "$PYE" ] && [ -n "$MCLUSTER" ] && [ "$MCLUSTER" != "unknown" ]; then
        left="$STAGE/left-out-$id.txt"
        if files="$(evidence --job-files --job "$id" --cluster "$MCLUSTER" 2>"$left")"; then
            while IFS= read -r f; do
                [ -n "$f" ] && [ -e "$EXP/$f" ] && rel "$EXP/$f" >> "$LIST"
            done <<< "$files"
        else
            echo "    LEFT OUT: the files of job $id could not be listed (mcl.evidence --job-files failed): none bundled" >> "$REPORT"
        fi
        sed 's/^/    /' "$left" >> "$REPORT"
        rm -f "$left"
    else
        echo "    LEFT OUT: the run directories of job $id (not attributable: no python or no cluster in the manifest)" >> "$REPORT"
    fi
    for f in "$LOGDIR"/*-"$id".out; do
        [ -f "$f" ] || continue
        if grep '^=== attempt: ' "$f" | grep -v " cluster $MCLUSTER " | grep -q ' cluster '; then
            echo "    LEFT OUT $(rel "$f"): an attempt line names another cluster than $MCLUSTER" >> "$REPORT"
        else
            rel "$f" >> "$LIST"
        fi
    done
done
SBATCH_ERR=0
grep -qx '# submission: FAILED at .* (sbatch exit status non-zero)' "$MANIFEST" && SBATCH_ERR=1
if [ ${#IDS[@]} -eq 0 ]; then
    jobs_ok=0; results_ok=0
    if [ $SBATCH_ERR -eq 1 ]; then jobs_line="NONE (the manifest records that sbatch reported an error; a job may still have been accepted: see the README recovery rule)"
    else jobs_line="NONE (no usable job ID was recorded; a job may still have been accepted: see the README recovery rule)"; fi
elif [ $cluster_ok -ne 1 ]; then jobs_ok=0; jobs_line="NOT ESTABLISHED: $cluster_why"
elif [ $jobs_ok -eq 1 ]; then jobs_line="ALL COMPLETED (${#IDS[@]} jobs) on cluster $MCLUSTER"; else jobs_line="NOT ALL COMPLETED: ${not_completed[*]}"; fi
if [ ${#IDS[@]} -eq 0 ]; then results_line="NONE (no results to check; the bundle holds the manifest only; jobs not recorded in it are not checked or bundled)"
elif [ $results_ok -eq 1 ]; then results_line="COMPLETE"; else results_line="INCOMPLETE: ${problems[*]} (see above)"; fi
if [ $submission_ok -eq 0 ]; then status="PARTIAL"
elif [ $jobs_ok -eq 1 ] && [ $results_ok -eq 1 ]; then status="COMPLETE"
else status="INCOMPLETE"; fi
{
    echo
    echo "submission: $sub_line"
    echo "jobs: $jobs_line"
    echo "results: $results_line"
    echo "status: $status"
} >> "$REPORT"
rel "$REPORT" >> "$LIST"

ARCHIVE="$STAGE/$NAME.tar.gz"
tar -czf "$ARCHIVE" -C "$ROOT" -T "$LIST"
SUM="$(mcl_sha256 "$ARCHIVE")  $ARCHIVE"
echo "$SUM" > "$ARCHIVE.sha256"
cat "$REPORT"
echo
ls -l "$ARCHIVE"
echo "$SUM"
echo "status: $status. Send this file back (do not unpack it into the repository): $ARCHIVE"

pending=()
for m in "$LOGDIR"/submitted-*; do
    r="$(rel "$m")"
    [ "$m" = "$MANIFEST" ] && continue
    if ! grep -qsxF "manifest: $r" "$EXP"/bundles/*/collect-report.txt; then pending+=("$r"); fi
done
if [ ${#pending[@]} -gt 0 ]; then
    echo
    echo "NOTE: these submissions have not been collected yet; collect each one (when squeue no longer lists its jobs):"
    for r in "${pending[@]}"; do echo "    bash code/measure-cost-law/slurm/collect.sh $r"; done
fi
