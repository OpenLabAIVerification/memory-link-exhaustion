# shellcheck shell=bash disable=SC2034

lp_run_dirs() {
    local prog="$1" tag="$2" out="$MCL_ROOT/experiments/measure-cost-law" d
    for d in "$out/$prog"-*; do
        [ -d "$d" ] || continue
        case "$(basename "$d")" in
            (*"-j${SLURM_JOB_ID:-none}-$tag"|*"-j${SLURM_JOB_ID:-none}-$tag"-[0-9]*) echo "$d" ;;
            (*) if [ -z "${SLURM_JOB_ID:-}" ]; then
                    case "$(basename "$d")" in (*"-$tag"|*"-$tag"-[0-9]*) echo "$d" ;; esac
                fi ;;
        esac
    done
}

lp_sha256sums() {
    local dir="$1" f tmp
    tmp="$dir/SHA256SUMS.tmp"
    : > "$tmp" || return 1
    for f in $(cd "$dir" && ls -1 | LC_ALL=C sort); do
        [ "$f" = SHA256SUMS ] && continue
        [ "$f" = SHA256SUMS.tmp ] && continue
        [ -f "$dir/$f" ] || continue
        echo "$(mcl_sha256 "$dir/$f")  $f" >> "$tmp" || return 1
    done
    mv "$tmp" "$dir/SHA256SUMS"
}

lp_finish_job() {
    local tag="$1" lp link args rc d
    lp="$(lp_run_dirs linkpool "$tag" | tail -1)"
    link="$(lp_run_dirs link "$tag-link" | tail -1)"
    if [ -n "$lp" ] && [ -f "$lp/results.csv" ]; then
        args=("$lp")
        [ -n "$link" ] && args+=(--link-run "$link")
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) python -m mcl.linkpool summarize ${args[*]}"
        "$PY" -m mcl.linkpool summarize "${args[@]}"
        rc=$?
        echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) summary exit status $rc"
        [ $rc -eq 0 ] || MCL_FAILED=1
    else
        echo "=== no link-pool results.csv for run tag $tag in this job: no summary"
        MCL_FAILED=1
    fi
    for d in $(lp_run_dirs linkpool "$tag") $(lp_run_dirs link "$tag-link"); do
        if lp_sha256sums "$d"; then
            echo "=== SHA256SUMS written: $d"
        else
            echo "=== ERROR: SHA256SUMS not written: $d"
            MCL_FAILED=1
        fi
    done
    echo "=== this job's run directories (copy them back with this log):"
    for d in $(lp_run_dirs linkpool "$tag") $(lp_run_dirs link "$tag-link"); do echo "    $d"; done
}
