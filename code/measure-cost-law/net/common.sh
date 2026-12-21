set -uo pipefail

NET_DIR="$MCL_ROOT/code/measure-cost-law/net"
PY="${NET_PYTHON:-python3}"

for v in $(compgen -e | grep '^PYTHON' || true); do unset "$v"; done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

: "${NET_MODE:=cluster}" "${NET_PROTO:=tcp}" "${NET_DIRECTION:=a2e}" "${NET_N:=10000}" "${NET_SEED:=1}"
: "${NET_MEAN_GAP_MS:=20}" "${NET_WAIT:=600}" "${NET_IDLE:=60}" "${NET_DURATION:=900}"

net_die() { echo "ERROR: $*" >&2; exit 6; }

[ -n "${NET_RUN_DIR:-}" ] || net_die "NET_RUN_DIR is not set (submit with net/run.sh)"
case "$NET_RUN_DIR" in /*) ;; *) net_die "NET_RUN_DIR must be an absolute path" ;; esac
case "$NET_MODE" in *[!A-Za-z0-9_.-]*) net_die "NET_MODE: letters, digits, _ . - only" ;; esac
case "$NET_PROTO" in tcp|udp) ;; *) net_die "NET_PROTO must be tcp or udp" ;; esac
case "$NET_DIRECTION" in a2e|e2a) ;; *) net_die "NET_DIRECTION must be a2e or e2a" ;; esac
for v in NET_N NET_SEED NET_WAIT NET_IDLE NET_DURATION; do
    case "${!v}" in ''|*[!0-9]*) net_die "$v must be a non-negative integer" ;; esac
done
case "$NET_MEAN_GAP_MS" in ''|*[!0-9.]*) net_die "NET_MEAN_GAP_MS must be a number" ;; esac
NET_LISTEN_ARGS=()
case "${NET_BIND:-}" in *[!A-Za-z0-9_.-]*) net_die "NET_BIND: letters, digits, . - _ only" ;; esac
case "${NET_ADVERTISE:-}" in *[!A-Za-z0-9_.-]*) net_die "NET_ADVERTISE: letters, digits, . - _ only" ;; esac
[ -z "${NET_BIND:-}" ] || NET_LISTEN_ARGS+=(--bind "$NET_BIND")
[ -z "${NET_ADVERTISE:-}" ] || NET_LISTEN_ARGS+=(--advertise "$NET_ADVERTISE")

host="$(hostname -s 2>/dev/null || hostname)"
[ -z "${MCL_REFUSED_NODES:-}" ] || case "$host" in "$MCL_REFUSED_NODES"*) net_die "this node ($host) is a $MCL_REFUSED_NODES node: never used for these measurements" ;; esac

if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 6) else 1)'; then
    echo "ERROR: $PY is not Python 3.6 or later ($("$PY" --version 2>&1)); set NET_PYTHON" >&2
    exit 6
fi
mkdir -p -m 700 "$NET_RUN_DIR" || net_die "cannot create $NET_RUN_DIR"

echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) job ${SLURM_JOB_ID:-none} (${SLURM_JOB_NAME:-}) on $host, partition ${SLURM_JOB_PARTITION:-unknown}"
echo "python: $("$PY" --version 2>&1) at $(command -v "$PY")"
echo "run dir: $NET_RUN_DIR mode=$NET_MODE proto=$NET_PROTO direction=$NET_DIRECTION n=$NET_N seed=$NET_SEED mean_gap_ms=$NET_MEAN_GAP_MS wait=$NET_WAIT"
echo "git commit: $(git -C "$MCL_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
cd "$NET_DIR" || net_die "cannot enter $NET_DIR"
