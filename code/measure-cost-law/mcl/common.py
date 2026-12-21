import math
import os
import sys
import time

_SAMPLE_KEYS = ("sm_mhz", "mem_mhz", "temp_c", "power_w", "clock_reasons")
CLOCK_COLS = tuple("%s_%s" % (k, w) for w in ("before", "after") for k in _SAMPLE_KEYS)

TIMING_COLS = ("timing", "device_service_ms", "chain_ms", "hold_ok", "enqueue_us", "held_us",
               "host_response_ms")

EXIT_CHECK_FAILED = 3
EXIT_INCOMPLETE = 5
EXIT_REFUSED = 6
EXIT_SHORT_POOL = 8
EXIT_STOPPED_BUDGET = 9
EXIT_PEER_UNAVAILABLE = 10
EXIT_SHARED_FAILURE = 11


def clocks(nv, gpu, when):
    s = nv.sample(gpu)
    return {"%s_%s" % (k, when): s[k] for k in _SAMPLE_KEYS}


PEER_CLOCK_COLS = tuple("peer_" + c for c in CLOCK_COLS)


def peer_clocks(nv, gpu, when):
    return {"peer_" + k: v for k, v in clocks(nv, gpu, when).items()}


def timing_fields(r):
    f = {"timing": r["timing"], "device_service_ms": "", "chain_ms": "", "hold_ok": "",
         "enqueue_us": "", "held_us": "", "host_response_ms": ""}
    if r["timing"] == "service":
        f.update({"device_service_ms": "%.6f" % r["device_service_ms"],
                  "chain_ms": "%.6f" % r["chain_ms"], "hold_ok": r["hold_ok"],
                  "enqueue_us": "%.3f" % (r["enqueue_ns"] / 1e3),
                  "held_us": "%.3f" % (r["held_ns"] / 1e3)})
    else:
        f["host_response_ms"] = "%.6f" % (r["host_response_ns"] / 1e6)
    return f


def finite_pos(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


def valid_service(row):
    return (row.get("timing") == "service" and row.get("hold_ok") == "1"
            and finite_pos(row.get("device_service_ms")) and finite_pos(row.get("chain_ms")))


def is_response(row):
    return row.get("timing") == "response" and finite_pos(row.get("host_response_ms"))


def unusable_service(row):
    return row.get("timing") == "service" and row.get("hold_ok") == "1" and not valid_service(row)


def str_row(row):
    return {k: (None if v is None else str(v)) for k, v in row.items()}


def unix_ns():
    return time.time_ns()


def finish_checks(run, checks_ok, ran=True):
    if not ran:
        run.meta["checks_ok"] = None
        run.meta["checks_status"] = "unchecked"
        print("NO CORRECTNESS CHECK RAN: meta.json checks_ok=null, checks_status=unchecked; "
              "this run is refused as evidence", file=sys.stderr)
        return
    run.meta["checks_ok"] = bool(checks_ok)
    run.meta["checks_status"] = "passed" if checks_ok else "failed"
    if not checks_ok:
        run.meta["status_override"] = "check_failed"
        print("CORRECTNESS CHECK FAILED: see meta.json 'checks'", file=sys.stderr)


def finish_coverage(run, requested, measured, data_rows):
    missing = [str(x) for x in requested if not measured.get(x)]
    run.meta["coverage"] = {"requested": [str(x) for x in requested],
                            "rows": {str(k): v for k, v in measured.items()},
                            "missing": missing, "data_rows": data_rows}
    if (missing or data_rows <= 0) and run.meta.get("status_override") != "check_failed":
        run.meta["status_override"] = "incomplete"
        print("INCOMPLETE: no measurement for %s (data rows: %d)" % (", ".join(missing) or "-", data_rows),
              file=sys.stderr)


def finish_support(run, prog, measured):
    from . import support
    rec, probs = support.evaluate(prog, run.meta, measured)
    run.meta["support"] = rec
    if probs and run.meta.get("status_override") != "check_failed":
        run.meta["status_override"] = "incomplete"
        print("INCOMPLETE: %s" % "; ".join(probs), file=sys.stderr)


def exit_code(run):
    o = run.meta.get("status_override")
    return {"check_failed": EXIT_CHECK_FAILED, "incomplete": EXIT_INCOMPLETE,
            "stopped_budget": EXIT_STOPPED_BUDGET}.get(o, 0)


def stop_before_measuring(run, status, code, reason, **extra):
    run.meta["stopped_before_measuring"] = dict(extra, status=status, exit_status=code, reason=reason)
    sys.stderr.write("NOT MEASURED (%s, exit status %d): %s\n" % (status, code, reason))
    raise SystemExit(code)


def campaign_check(out_root, program, pinned_bytes_max, spin=None):
    job = os.environ.get("MCL_SMOKE_JOB", "")
    if not job:
        return {"smoke_job": None, "note": "MCL_SMOKE_JOB not set: not run by run_all.sh, not bound"}
    from . import evidence
    from .runlog import code_tree_sha256

    def refuse(why):
        sys.stderr.write("REFUSED (%s, campaign gated by smoke job %s): %s\n" % (program, job, why))
        raise SystemExit(EXIT_REFUSED)

    if not job.isdigit():
        refuse("MCL_SMOKE_JOB=%r is not a job id" % job)
    rep, path, err = evidence.load_report(out_root, job)
    if rep is None:
        refuse(err)
    problems = evidence.report_problems(rep, job) + evidence.report_file_problems(out_root, rep)
    problems += evidence.gate_problems(rep, program, spin if program in ("remote", "remote_peer") else evidence.SPIN_UNCHECKED)
    if problems:
        refuse("; ".join(problems))
    binding = rep.get("binding") or {}
    here = code_tree_sha256()
    if binding.get("code_tree_sha256") != here:
        refuse("the smoke report was made with code tree %s, this job runs %s (the code changed "
               "between smoke and production)" % (binding.get("code_tree_sha256"), here))
    for key, env in (("cluster", "SLURM_CLUSTER_NAME"), ("constraint", "MCL_CONSTRAINT")):
        here_v = os.environ.get(env) or None
        if binding.get(key) != here_v:
            refuse("the smoke report's %s is %r, this job's (%s) is %r"
                   % (key, binding.get(key), env, here_v))
    probed = binding.get("pinned_bytes_probed")
    if pinned_bytes_max:
        if not isinstance(probed, int) or probed <= 0:
            refuse("the smoke report records no successful pinned allocation")
        if pinned_bytes_max > probed:
            refuse("this run would pin %d bytes in one allocation, but the smoke job's pinprobe "
                   "allocated only %d bytes; submit again with run_all.sh --host-size no larger "
                   "than the probed size" % (pinned_bytes_max, probed))
    return {"smoke_job": job, "report": os.path.basename(path),
            "report_sha256": evidence.sha256_file(path), "pinned_bytes_probed": probed,
            "pinned_bytes_max_here": pinned_bytes_max, "code_tree_sha256": here}
