#!/bin/bash
#SBATCH --job-name=mcl-remote
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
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

PORT0="${MCL_REMOTE_PORT:-auto}"
if [ "$PORT0" != auto ]; then
    case "$PORT0" in
        ''|*[!0-9]*) echo "ERROR: MCL_REMOTE_PORT must be auto or a number (20000-29996); nothing measured" >&2; exit 2 ;;
    esac
    if [ "$PORT0" -lt 20000 ] || [ "$PORT0" -gt 29996 ]; then
        echo "ERROR: MCL_REMOTE_PORT=$PORT0 is outside 20000-29996 (the cluster administrators' advice); nothing measured" >&2; exit 2
    fi
fi
ADDR="${MCL_REMOTE_BIND:-}"
if [ -z "$ADDR" ]; then
    ADDR="$(getent ahostsv4 "$(hostname)" 2>/dev/null | awk 'NR == 1 { print $1 }')"
fi
case "$ADDR" in
    ''|127.*|0.0.0.0) echo "ERROR: this node's own address could not be established (got '${ADDR}'): set MCL_REMOTE_BIND to an address the auditor's node can reach; nothing measured" >&2; exit 2 ;;
esac
RV="$MCL_ROOT/experiments/measure-cost-law/remote-rendezvous"
mkdir -p "$RV"
TOKF="$RV/j${SLURM_JOB_ID:-0}.token"
TOKT="$TOKF.tmp-$$"
rm -f "$TOKF" "$TOKT"
old_umask="$(umask)"; umask 077
od -An -N16 -tx1 /dev/urandom | tr -d ' \n' > "$TOKT"
umask "$old_umask"
chmod 600 "$TOKT" 2>/dev/null || true
case "$(cat "$TOKT" 2>/dev/null)" in
    *[!0-9a-f]*|'') echo "ERROR: could not make the pairing token $TOKT; nothing measured" >&2; rm -f "$TOKT"; exit 2 ;;
esac
if [ "$(wc -c < "$TOKT" | tr -d ' ')" != 32 ]; then echo "ERROR: the pairing token $TOKT is not 32 characters; nothing measured" >&2; rm -f "$TOKT"; exit 2; fi
mv -f "$TOKT" "$TOKF" || { echo "ERROR: could not move the pairing token into place ($TOKF); nothing measured" >&2; rm -f "$TOKT"; exit 2; }
if [ "$PORT0" = auto ]; then PORTS="a free port of 20000-29999 per variant"; else PORTS="ports $PORT0..$((PORT0 + 3))"; fi
echo "=== remote: node $(hostname), binding only $ADDR, $PORTS, rendezvous files in $RV (job ${SLURM_JOB_ID:-none})"

rv_closed() {
    printf '{"connected": false, "side": "job", "state": "closed", "why": "%s"}\n' "$2" > "$1.tmp-$$" && mv -f "$1.tmp-$$" "$1"
}

ROUTE="${MCL_REMOTE_ROUTE:-host}"
case "$ROUTE" in
    host|peer) ;;
    *) echo "ERROR: MCL_REMOTE_ROUTE must be host or peer; nothing measured" >&2; exit 2 ;;
esac
SPIN="${MCL_REMOTE_SPIN:-0}"
case "$SPIN" in
    0|1) ;;
    *) echo "ERROR: MCL_REMOTE_SPIN must be 0 or 1; nothing measured" >&2; exit 2 ;;
esac
ROUTE_ARGS=()
TAGSFX=""
if [ "$ROUTE" = peer ]; then
    ROUTE_ARGS=(--slow-route peer --peer-device 1 --p "0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9")
    TAGSFX="-peer"
    # shellcheck disable=SC2034
    MCL_JOB_WIDE_STOP=1
fi
if [ "$SPIN" = 1 ]; then
    ROUTE_ARGS+=(--spin)
    TAGSFX="$TAGSFX-spin"
fi
echo "=== remote route: $ROUTE, spin: $SPIN"

PASS_ON=("$@")
SKIP=""
i=0
for v in "64 64" "64 8" "128 64" "128 8"; do
    read -r B NU <<< "$v"
    RVF="$RV/j${SLURM_JOB_ID:-0}-b$B-nu$NU.json"
    rm -f "$RVF"
    if [ -n "$SKIP" ]; then
        rv_closed "$RVF" "$SKIP"
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) SKIPPED variant b$B-nu$NU: $SKIP"
        i=$((i + 1))
        continue
    fi
    if [ "$PORT0" = auto ]; then LISTEN="$ADDR:auto"; else LISTEN="$ADDR:$((PORT0 + i))"; fi
    if [ $i -eq 0 ]; then WAIT=600; SESS=600; else WAIT=300; SESS=300; fi
    if [ "$ROUTE" = peer ]; then SESS=600; fi
    mcl remote --numa-node "$MCL_NUMA_NODE" --size "$MCL_HOST_SIZE" --line-bytes "$B" --fanout "$NU" \
        --listen "$LISTEN" --rendezvous-file "$RVF" --token-file "$TOKF" \
        --accept-timeout-s "$WAIT" --max-session-s "$SESS" --run-tag "b$B-nu$NU$TAGSFX" \
        ${ROUTE_ARGS[@]+"${ROUTE_ARGS[@]}"} ${PASS_ON[@]+"${PASS_ON[@]}"}
    if [ ! -f "$RVF" ]; then
        rv_closed "$RVF" "the GPU side of this variant ended before it listened"
    elif grep -q '"connected": false' "$RVF"; then
        SKIP="no auditor connected to variant b$B-nu$NU within $WAIT s (the auditor's job did not appear)"
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) remote: $SKIP; the other variants are not started"
    fi
    i=$((i + 1))
done
mcl_finish
