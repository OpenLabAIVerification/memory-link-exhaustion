#!/bin/bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"

usage() { echo "usage: bash code/measure-cost-law/slurm/queue.sh" >&2; exit 2; }
[ $# -eq 0 ] || usage

for c in squeue scontrol; do
    command -v "$c" >/dev/null || { echo "queue.sh: $c not found: run this on the cluster's login node; nothing known" >&2; exit 4; }
done
if ! REACHED="$(mcl_cluster_name)"; then
    echo "queue.sh: cannot establish which cluster squeue reaches (scontrol failed or gave no ClusterName); nothing listed." >&2
    echo "queue.sh: nothing is known: wait, do not submit again; if in doubt, ask the cluster's administrators." >&2
    exit 4
fi
if ! why="$(mcl_single_cluster)"; then
    echo "queue.sh: $why; nothing listed. The recovery rule assumes a single cluster: ask the cluster's administrators before submitting again." >&2
    exit 4
fi
for m in "$ROOT"/experiments/measure-cost-law/slurm-logs/submitted-*; do
    [ -f "$m" ] || continue
    rec="$(sed -n 's/^# campaign: .* cluster=\([^ ]*\).*/\1/p' "$m" | head -1)"
    [ -n "$rec" ] && [ "$rec" != "unknown" ] || continue
    if [ "$rec" != "$REACHED" ]; then
        echo "queue.sh: this login node reaches cluster '$REACHED', but $(basename "$m") was submitted to '$rec'; nothing listed." >&2
        echo "queue.sh: an answer from another cluster says nothing about those jobs: run this where you submitted them." >&2
        exit 4
    fi
done
if ! QUEUE="$(mcl_queue 2>&1)"; then
    echo "queue.sh: squeue failed, so nothing is known: $QUEUE" >&2
    exit 4
fi
echo "# cluster $REACHED (one cluster, no federation; selectors removed); jobid state name of your jobs, every state:"
[ -z "$QUEUE" ] || printf '%s\n' "$QUEUE"
active=""
while read -r qid state qname; do
    [ -n "$qid" ] || continue
    if mcl_is_campaign_name "$qname" && mcl_job_active "$state"; then active="$active $qid($state)"; fi
done <<< "$QUEUE"
if [ -n "$active" ]; then
    echo "# jobs named mcl- that have not ended:$active. Wait until they have ended, then run this again."
    exit 3
fi
echo "# no job of yours named mcl- that has not ended."
