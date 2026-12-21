mcl_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

mcl_venv_identity() {
    local venv="$1"
    if [ ! -f "$venv/pyvenv.cfg" ]; then
        echo "$venv has no pyvenv.cfg: it is not a virtual environment (any more)"
        return 1
    fi
    if [ ! -x "$venv/bin/python" ]; then
        echo "$venv has no bin/python"
        return 1
    fi
    local why
    if ! why="$("$venv/bin/python" -I - "$venv" 2>&1 <<'EOF'
import os, sys
venv = os.path.realpath(sys.argv[1])
if sys.prefix == sys.base_prefix:
    sys.exit("%s is not the interpreter of a virtual environment: sys.prefix == sys.base_prefix" % sys.executable)
if os.path.realpath(sys.prefix) != venv:
    sys.exit("the prefix of the interpreter is %s, not %s" % (sys.prefix, venv))
EOF
)"; then
        echo "${why:-$venv/bin/python does not run}"
        return 1
    fi
    return 0
}

mcl_verified() {
    local venv="$1" code="$2"
    local stamp="$venv/.mcl-verified"
    if [ ! -x "$venv/bin/python" ] || [ ! -f "$venv/.mcl-venv" ]; then
        echo "$venv is not an environment made by setup.sh"
        return 1
    fi
    local idw
    if ! idw="$(mcl_venv_identity "$venv")"; then
        echo "$idw"
        return 1
    fi
    if [ ! -f "$stamp" ]; then
        echo "$venv has not been verified: setup.sh did not end with 'setup done' (it failed, or is still running)"
        return 1
    fi
    local want got_req got_venv here
    want="$(mcl_sha256 "$code/requirements.txt")"
    got_req="$(sed -n 's/^requirements_sha256=//p' "$stamp")"
    got_venv="$(sed -n 's/^venv=//p' "$stamp")"
    here="$(cd "$venv" && pwd -P)"
    if [ "$got_req" != "$want" ]; then
        echo "$venv was verified for another requirements.txt (stamp $got_req, now $want): run setup.sh again"
        return 1
    fi
    if [ "$got_venv" != "$here" ]; then
        echo "the verification stamp of $venv names another environment ($got_venv)"
        return 1
    fi
    if [ "$(sed -n 's/^pyvenv_cfg_sha256=//p' "$stamp")" != "$(mcl_sha256 "$venv/pyvenv.cfg")" ]; then
        echo "$venv/pyvenv.cfg is not the one setup.sh verified: run setup.sh again"
        return 1
    fi
    return 0
}

mcl_queue() {
    mcl_clean squeue -h -a -u "$(id -un)" --states=all -o '%i %T %j'
}

mcl_clean() {
    local drop=() v
    for v in $(compgen -e | grep -E '^(SQUEUE_[A-Za-z0-9_]*|SACCT_[A-Za-z0-9_]*|SLURM_CLUSTERS)$' || true); do
        drop+=(-u "$v")
    done
    env ${drop[@]+"${drop[@]}"} "$@"
}

mcl_single_cluster() {
    local fed conf params name rows
    if ! fed="$(mcl_clean scontrol show federation 2>&1)"; then
        echo "scontrol show federation failed, so it is not known whether this cluster is part of a Slurm federation"
        return 1
    fi
    if printf '%s\n' "$fed" | grep -Eiq '^[[:space:]]*(Federation:[[:space:]]*[^[:space:](]|Sibling:)'; then
        echo "scontrol show federation reports a Slurm federation: the recovery rule assumes one cluster"
        return 1
    fi
    if ! conf="$(mcl_clean scontrol show config 2>/dev/null)"; then
        echo "scontrol show config failed"
        return 1
    fi
    params="$(printf '%s\n' "$conf" | sed -n 's/^FederationParameters *= *//p' | head -1)"
    case "$params" in
        *fed_display*) echo "FederationParameters contains fed_display: squeue would show a federation"; return 1 ;;
    esac
    name="$(printf '%s\n' "$conf" | sed -n 's/^ClusterName *= *//p' | head -1)"
    case "$name" in
        ''|unknown|*[!A-Za-z0-9_.-]*) echo "scontrol show config gives no plain ClusterName"; return 1 ;;
    esac
    rows="$(mcl_clean sacctmgr -n -P show cluster format=Cluster,Federation 2>/dev/null | tr -d '\r' |
        awk -F'|' -v c="$name" '$1 == c')" || rows=""
    if [ "$(printf '%s' "$rows" | grep -c .)" != 1 ] || [ "$rows" != "$name|" ]; then
        echo "whether cluster $name is part of a Slurm federation is not established: scontrol show federation gives the same empty answer for a failed query as for a cluster outside any federation, and sacctmgr show cluster gave no single record of $name with an empty federation. Check by hand, ask the cluster's administrators"
        return 1
    fi
    return 0
}

mcl_cluster_name() {
    local out name
    out="$(mcl_clean scontrol show config 2>/dev/null)" || return 1
    name="$(printf '%s\n' "$out" | sed -n 's/^ClusterName *= *//p' | head -1)"
    case "$name" in ''|unknown|*[!A-Za-z0-9_.-]*) return 1 ;; esac
    printf '%s\n' "$name"
}

mcl_node_cpus() {
    local want="$1" out rows counts
    if ! out="$(mcl_clean scontrol -o show node 2>/dev/null)"; then
        echo "scontrol -o show node failed: the nodes' schedulable CPU count is not known"
        return 1
    fi
    rows="$(printf '%s\n' "$out" | tr -d '\r' | awk -v want="$want" '
        {
            name = ""; tot = ""; ef = ""; feats = ""; tpc = ""; so = ""; cps = ""; spec = ""; speclist = ""
            for (i = 1; i <= NF; i++) {
                p = index($i, "=")
                if (p == 0) continue
                k = substr($i, 1, p - 1); v = substr($i, p + 1)
                if (k == "NodeName") name = v
                else if (k == "CPUTot") tot = v
                else if (k == "CPUEfctv") ef = v
                else if (k == "AvailableFeatures") feats = v
                else if (k == "ThreadsPerCore") tpc = v
                else if (k == "Sockets") so = v
                else if (k == "CoresPerSocket") cps = v
                else if (k == "CoreSpecCount") spec = v
                else if (k == "CPUSpecList") speclist = v
            }
            n = split(feats, f, ",")
            has = 0
            for (j = 1; j <= n; j++) if (f[j] == want) has = 1
            if (!has) next
            cpus = ef
            if (cpus == "") {
                if ((spec == "" || spec == "0") && (speclist == "" || speclist == "(null)")) cpus = tot
                else cpus = "unknown(specialised-cores)"
            }
            if (cpus !~ /^[1-9][0-9]*$/ && cpus !~ /^unknown/) cpus = "unknown(" (cpus == "" ? "none" : cpus) ")"
            print name, cpus, (tot == "" ? "?" : tot), (tpc == "" ? "?" : tpc), (so == "" ? "?" : so), (cps == "" ? "?" : cps)
        }')"
    if [ -z "$rows" ]; then
        echo "no node record of scontrol -o show node lists the feature $want in AvailableFeatures"
        return 1
    fi
    if printf '%s\n' "$rows" | awk '$2 !~ /^[1-9][0-9]*$/ { bad = 1 } END { exit bad ? 0 : 1 }'; then
        echo "a node with the feature $want gives no usable schedulable CPU count (CPUEfctv, or CPUTot without" \
             "specialised cores): $(printf '%s\n' "$rows" | awk '{ printf "%s%s CPUs=%s", (NR > 1 ? "; " : ""), $1, $2 }')"
        return 1
    fi
    counts="$(printf '%s\n' "$rows" | awk '{ print $2 }' | sort -u)"
    if [ "$(printf '%s\n' "$counts" | grep -c .)" != 1 ]; then
        echo "the nodes with the feature $want do not all have the same schedulable CPU count:" \
             "$(printf '%s\n' "$rows" | awk '{ printf "%s%s CPUs=%s", (NR > 1 ? "; " : ""), $1, $2 }')"
        return 1
    fi
    printf '%s\n' "$counts"
    printf '%s\n' "$rows" | awk '{ printf "node %s: CPUs=%s CPUTot=%s ThreadsPerCore=%s Sockets=%s CoresPerSocket=%s\n", $1, $2, $3, $4, $5, $6 }'
}

mcl_is_campaign_name() { case "$1" in mcl-*) return 0 ;; *) return 1 ;; esac; }

mcl_job_active() {
    case "$1" in
        COMPLETED|CANCELLED|CANCELLED+|FAILED|TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|OUT_OF_MEMORY|REVOKED) return 1 ;;
        *) return 0 ;;
    esac
}
