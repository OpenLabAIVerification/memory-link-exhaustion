"""evidence: the rules for a complete run, a complete job and a passing smoke report.

smoke_report, gate, common.campaign_check and slurm/collect.sh use these rules. They fail closed: a missing or
unreadable file, field or row, or a non-finite rate is a problem, never a pass. They read the raw files (meta.json,
results.csv, launches.csv), never the derived summaries.

  python -m mcl.evidence --program chase RUN_DIR ...          one line per run directory
  python -m mcl.evidence --job-name chase --job JOB --cluster NAME --smoke-job SMOKE
  python -m mcl.evidence --smoke-report SMOKE
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys

REPORT_FORMAT = 4
SMOKE_PROGRAMS = ("selfcheck", "pinprobe", "chase", "latency", "throughput", "cpu_route", "detect")
BATCHED_PROGRAMS = ("link", "detect_batched")
MEASURING = ("chase", "latency", "throughput", "cpu_route", "detect") + BATCHED_PROGRAMS
_LOGS = ("meta.json", "stdout.log", "stderr.log")
REQUIRED_FILES = {
    "selfcheck": _LOGS, "pinprobe": _LOGS,
    "chase": _LOGS + ("results.csv",), "throughput": _LOGS + ("results.csv",),
    "cpu_route": _LOGS + ("results.csv",), "detect": _LOGS + ("results.csv",),
    "latency": _LOGS + ("results.csv", "launches.csv"),
    "link": _LOGS + ("results.csv",), "detect_batched": _LOGS + ("results.csv",),
    "remote": _LOGS + ("results.csv", "pings.csv", "blocks.csv"),
    "auditor": ("meta.json", "pings.csv", "challenges.csv", "blocks.csv"),
}
GATE_KINDS = {p: ("run/" + p, "batched/" + p, "attempt/" + p, "scope/" + p) for p in BATCHED_PROGRAMS}
PEER_PROGRAM = "detect_peer"
REMOTE_PROGRAM = "remote"
AUDITOR_PROGRAM = "auditor"
REMOTE_PEER_PROGRAM = "remote_peer"
REGEN_PROGRAM = "detect_regen"
REGEN_ROUTE = "regen-pad"
SLOW_ROUTES = ("host", "peer", REGEN_ROUTE)
OPTIONAL_PROGRAMS = BATCHED_PROGRAMS + (PEER_PROGRAM, REGEN_PROGRAM, REMOTE_PROGRAM, REMOTE_PEER_PROGRAM)
GATE_KINDS[PEER_PROGRAM] = ("run/" + PEER_PROGRAM, "peer/" + PEER_PROGRAM, "attempt/" + PEER_PROGRAM)
GATE_KINDS[REGEN_PROGRAM] = ("run/" + REGEN_PROGRAM, "regen/" + REGEN_PROGRAM, "attempt/" + REGEN_PROGRAM)
GATE_KINDS[REMOTE_PROGRAM] = ("run/" + REMOTE_PROGRAM, "remote/" + REMOTE_PROGRAM, "attempt/" + REMOTE_PROGRAM)
GATE_KINDS[REMOTE_PEER_PROGRAM] = ("run/" + REMOTE_PEER_PROGRAM, "remote/" + REMOTE_PEER_PROGRAM,
                                   "attempt/" + REMOTE_PEER_PROGRAM)


def program_of(meta):
    prog = (meta or {}).get("program") if isinstance(meta, dict) else None
    if prog == "detect" and ((meta or {}).get("args") or {}).get("slow_route") == "peer":
        return PEER_PROGRAM
    if prog == "detect" and ((meta or {}).get("args") or {}).get("slow_route") == REGEN_ROUTE:
        return REGEN_PROGRAM
    if prog == REMOTE_PROGRAM and ((meta or {}).get("args") or {}).get("slow_route") == "peer":
        return REMOTE_PEER_PROGRAM
    return prog
THROUGHPUT_HALVES = (["hbm", "host", "peer"], ["cpu"])
JOB_VARIANTS = {
    "smoke": [(p, {}) for p in SMOKE_PROGRAMS],
    "chase": [("chase", {"line_bytes": b}) for b in (64, 128, 256)],
    "latency": [("latency", {"line_bytes": b}) for b in (64, 128, 256)],
    "throughput": [("throughput", {"line_bytes": b, "routes": list(r)}) for b in (64, 128, 256)
                   for r in THROUGHPUT_HALVES],
    "cpu_route_64": [("cpu_route", {"line_bytes": 64})],
    "cpu_route_128": [("cpu_route", {"line_bytes": 128})],
    "cpu_route_256": [("cpu_route", {"line_bytes": 256})],
    "detect_64": [("detect", {"line_bytes": 64, "fanout": nu}) for nu in (64, 8)],
    "detect_128": [("detect", {"line_bytes": 128, "fanout": nu}) for nu in (64, 8)],
    "detect_peer": [("detect", {"line_bytes": b, "fanout": nu, "slow_route": "peer"}) for b in (64, 128)
                    for nu in (64, 8)],
    "detect_regen": [("detect", {"line_bytes": b, "fanout": nu, "slow_route": REGEN_ROUTE}) for b in (64, 128)
                     for nu in (64, 8)],
    "remote": [("remote", {"line_bytes": b, "fanout": nu, "loopback": False}) for b in (64, 128) for nu in (64, 8)],
    "remote_peer": [("remote", {"line_bytes": b, "fanout": nu, "loopback": False, "slow_route": "peer"})
                    for b in (64, 128) for nu in (64, 8)],
    "remote_auditor": [("auditor", {"line_bytes": b, "fanout": nu}) for b in (64, 128) for nu in (64, 8)],
    "link": [("link", {})],
    "detect_batched_64": [("detect_batched", {"line_bytes": 64, "fanout": nu, "chains": 1024}) for nu in (64, 8)]
    + [("detect_batched", {"line_bytes": 64, "fanout": 64, "chains": 131072})],
    "detect_batched_128": [("detect_batched", {"line_bytes": 128, "fanout": nu, "chains": 1024}) for nu in (64, 8)]
    + [("detect_batched", {"line_bytes": 128, "fanout": 64, "chains": 131072})],
}
JOB_GROUPS = {"cpu_route": ("cpu_route_64", "cpu_route_128", "cpu_route_256"), "detect": ("detect_64", "detect_128"),
              "detect_batched": ("detect_batched_64", "detect_batched_128")}
REQUIRED_KINDS = tuple(["attempt"] + ["run/" + p for p in SMOKE_PROGRAMS] + [
    "binding/code", "binding/env", "profile", "selfcheck/routes", "selfcheck/matrix",
    "hold/selfcheck", "hold/chase", "hold/throughput", "hold/detect", "timing/chase",
    "timing/detect", "pinprobe", "latency/hbm", "latency/host", "latency/peer",
    "throughput/routes", "throughput/hbm", "latency/refcheck"])
STOP_KIND = "stop/job-wide"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finite_pos(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _sortnum(s):
    return (0, int(s), "") if str(s).isdigit() else (1, 0, str(s))


def job_dirs(out_root, job):
    suffix = "-j%s" % job
    if not os.path.isdir(out_root):
        return []
    return sorted(d for d in os.listdir(out_root)
                  if os.path.isdir(os.path.join(out_root, d)) and (d.endswith(suffix) or (suffix + "-") in d))


def read_meta(run_dir):
    try:
        with open(os.path.join(run_dir, "meta.json")) as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        return None, "no readable meta.json (%s)" % e
    if not isinstance(m, dict):
        return None, "meta.json is not an object"
    return m, None


def read_rows(path):
    if not os.path.isfile(path):
        return [], "%s missing" % os.path.basename(path)
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError) as e:
        return [], "%s unreadable (%s)" % (os.path.basename(path), e)
    return rows, None


def data_rows(rows):
    return [r for r in rows if r.get("warmup", "0") == "0"]


def latency_unchecked(run_dir):
    meta, err = read_meta(run_dir)
    if meta is None:
        return None, err
    cov = meta.get("coverage")
    req = (cov.get("requested") or []) if isinstance(cov, dict) else []
    lrows, lerr = read_rows(os.path.join(run_dir, "launches.csv"))
    if lerr:
        return None, lerr
    checked = {"%s/%s" % (r.get("route"), _size(r.get("size_bytes")))
               for r in lrows if r.get("ref_checked") == "1" and r.get("ref_ok") == "1"}
    return list(req), [x for x in req if x not in checked]


def _size(s):
    from .params import fmt_size
    try:
        return fmt_size(int(s))
    except (TypeError, ValueError):
        return str(s)


def raw_counts(prog, rows, launches=None, meta=None):
    out = {}
    checks = (meta or {}).get("checks") if isinstance(meta, dict) else None
    if prog == "throughput":
        from . import throughput

    def add(lab):
        out[lab] = out.get(lab, 0) + 1

    if prog == "latency":
        from . import latency
        return latency.read_check(launches or [], rows)["counts"]
    from . import common
    seen = set()
    for r in rows:
        g = r.get
        if prog in BATCHED_PROGRAMS:
            key = observation_key(prog, r)
            if key in seen:
                continue
            seen.add(key)
        if prog in ("chase", "detect"):
            if g("warmup") != "0":
                continue
            if common.valid_service(r) or common.is_response(r):
                if prog == "chase":
                    add("%s/c=%s/l=%s/nu=%s/b=%s/%s" % (g("mode"), g("chains"), g("rounds"), g("fanout"),
                                                       g("line_bytes"), g("timing")))
                else:
                    add("p=%s/%s" % (g("p"), g("timing")))
        elif prog == "cpu_route":
            from . import cpu_route
            if cpu_route.valid_row(r):
                add("chains=%s/rounds=%s/fanout=%s/group=%s" % (g("chains"), g("rounds"), g("fanout"), g("group")))
        elif prog == "throughput":
            if not throughput.eligible(r, checks):
                continue
            if g("route") == "cpu":
                add("cpu/%s/G=%s" % (_size(g("size_bytes")), g("group")))
            else:
                add("%s/%s/c=%s" % (g("route"), _size(g("size_bytes")), g("chains")))
        elif prog == "link":
            from . import link
            if link.valid_row(r):
                add(link.label(r))
        elif prog == "detect_batched":
            from . import detect_batched
            if detect_batched.valid_row(r):
                add(detect_batched.label(g("mode"), g("p"), g("timing")))
    return out


_HEX64 = re.compile(r"\A[0-9a-f]{16}\Z")
_NAT = re.compile(r"\A[0-9]+\Z")


def _nat(x):
    return int(x) if isinstance(x, str) and _NAT.match(x) else None


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _close(stored, exact, rel=2e-6, absolute=0.0):
    v = _num(stored)
    return v is not None and abs(v - exact) <= rel * abs(exact) + absolute


def _db_row_problems(r):
    from . import detect_batched
    why = []
    mode = r.get("mode")
    vals = (r.get("answer"), r.get("ref_answer"), r.get("ref_reduced"))
    if not all(isinstance(x, str) and _HEX64.match(x) for x in vals):
        why.append("answer, ref_answer and ref_reduced are not all 64-bit hexadecimal values (%r)" % (vals,))
    elif not vals[0] == vals[1] == vals[2]:
        why.append("answer %s, reference %s, the reference's finals reduce to %s: not equal" % vals)
    if r.get("answer_ok") != "1":
        why.append("answer_ok is %r" % r.get("answer_ok"))
    if mode not in detect_batched.ALL_MODES:
        why.append("mode %r" % mode)
    n = {k: _nat(r.get(k)) for k in ("slow_visits", "staged_visits", "direct_visits", "h2d_staged_payload_bytes",
                                     "line_bytes", "rounds")}
    bad = [k for k, v in n.items() if v is None]
    if bad:
        why.append("not counts: %s" % ", ".join(bad))
    else:
        if n["staged_visits"] + n["direct_visits"] != n["slow_visits"]:
            why.append("staged %d + direct %d visits != slow visits %d" % (n["staged_visits"], n["direct_visits"],
                                                                          n["slow_visits"]))
        if n["h2d_staged_payload_bytes"] != n["staged_visits"] * n["line_bytes"]:
            why.append("h2d_staged_payload_bytes %d != staged visits x line size" % n["h2d_staged_payload_bytes"])
        if mode == "honest" and n["slow_visits"]:
            why.append("an honest run (p = 0) with %d slow visits" % n["slow_visits"])
        if mode == "batched" and n["direct_visits"]:
            why.append("a batched run with %d direct visits" % n["direct_visits"])
        if mode in ("honest", "gpuload", "gpuload_cycle") and n["staged_visits"]:
            why.append("a %s run with %d staged visits" % (mode, n["staged_visits"]))
    tp, tn, ta = _nat(r.get("t_prepared_ns")), _nat(r.get("t_nonce_ns")), _nat(r.get("t_answer_ns"))
    if tp is None or tn is None:
        why.append("no preparation/release instants (t_prepared_ns, t_nonce_ns)")
    elif tp > tn:
        why.append("the preparation ended after the nonce's release")
    if r.get("timing") == "response":
        if ta is None or tn is None or ta <= tn:
            why.append("no answer instant after the release (t_answer_ns)")
        elif not _close(r.get("host_response_ms"), (ta - tn) / 1e6, rel=0.0, absolute=2e-6):
            why.append("host_response_ms %r is not (t_answer_ns - t_nonce_ns) / 1e6 = %.6f" % (
                r.get("host_response_ms"), (ta - tn) / 1e6))
    elif r.get("timing") != "service":
        why.append("timing %r" % r.get("timing"))
    if mode in detect_batched.C_PATH:
        c = {k: _nat(r.get(k)) for k in ("cycles", "batches", "chain_rounds_slow", "chain_rounds_posted",
                                         "chain_rounds_direct", "c_ns_total", "worker_batches", "piece_batches",
                                         "workers_allowed", "workers_used_max", "workers_used_sum",
                                         "max_batch_lines", "copies", "c_ns_wait_gpu", "c_ns_deliver", "c_ns_launch")}
        bad = [k for k, v in c.items() if v is None]
        if bad:
            why.append("not counts: %s" % ", ".join(bad))
        else:
            if n.get("rounds") is not None and not 1 <= c["cycles"] <= n["rounds"] + 1:
                why.append("%d cycles (1 .. rounds + 1 allowed)" % c["cycles"])
            if c["batches"] != c["cycles"] - 1:
                why.append("%d batches for %d cycles (every cycle but the last delivers one)" % (c["batches"],
                                                                                                 c["cycles"]))
            if c["chain_rounds_slow"] != c["chain_rounds_posted"] + c["chain_rounds_direct"]:
                why.append("chain_rounds_slow != posted + direct")
            if mode == "batched" and c["chain_rounds_direct"]:
                why.append("a batched run with direct chain-rounds")
            if mode == "gpuload_cycle" and (c["cycles"] != 1 or c["batches"] or c["chain_rounds_posted"]):
                why.append("a gpuload_cycle run with %d cycles, %d batches, %d posted chain-rounds (1, 0, 0 "
                           "expected)" % (c["cycles"], c["batches"], c["chain_rounds_posted"]))
            if not c["piece_batches"] <= c["worker_batches"] <= c["batches"]:
                why.append("%d even-piece and %d worker batches of %d" % (c["piece_batches"], c["worker_batches"],
                                                                          c["batches"]))
            if c["workers_used_max"] > c["workers_allowed"] or c["workers_used_max"] > c["workers_used_sum"] \
                    or c["workers_used_sum"] > c["workers_used_max"] * c["worker_batches"] \
                    or (c["worker_batches"] == 0) != (c["workers_used_sum"] == 0) \
                    or c["workers_used_sum"] < 2 * c["piece_batches"]:
                why.append("worker counts do not fit: %d allowed, at most %d and %d in total over %d worker "
                           "batches (%d of even pieces)" % (c["workers_allowed"], c["workers_used_max"],
                                                            c["workers_used_sum"], c["worker_batches"],
                                                            c["piece_batches"]))
            if ta is not None and tn is not None and ta > tn and c["c_ns_total"] > (ta - tn) + 2000:
                why.append("the C call's %d ns exceed the host interval %d ns" % (c["c_ns_total"], ta - tn))
    return why


def _geometry_problems(prog, rows, meta):
    args = (meta or {}).get("args") if isinstance(meta, dict) else None
    plan = (meta or {}).get("plan") if isinstance(meta, dict) else None
    if not isinstance(args, dict) or not isinstance(plan, dict):
        return []
    bad = {}

    def note(what, r):
        bad.setdefault(what, []).append(str(r.get("launch") or "-"))
    if prog == "detect_batched":
        from . import spec
        thr = plan.get("thresholds") or {}
        modes = plan.get("modes") or []
        lines_m = (plan.get("region") or {}).get("lines_M")
        dmax = {"batched": 0, "hybrid": args.get("hybrid_max"), "gpuload_cycle": args.get("fanout")}
        for r in rows:
            v = {k: _nat(r.get(k)) for k in ("chains", "rounds", "fanout", "line_bytes", "k_lines", "lines_M")}
            for k in ("chains", "rounds", "fanout", "line_bytes"):
                if v[k] is None or v[k] != args.get(k):
                    note("%s not the arguments' %r" % (k, args.get(k)), r)
            if None not in (v["chains"], v["rounds"], v["fanout"], v["k_lines"]) and \
                    v["k_lines"] != v["chains"] * v["rounds"] * v["fanout"]:
                note("k_lines not chains x rounds x fan-out of the row", r)
            if v["k_lines"] is None or v["k_lines"] != plan.get("k_lines"):
                note("k_lines not the plan's %r" % plan.get("k_lines"), r)
            if v["lines_M"] is None or v["lines_M"] != lines_m:
                note("lines_M not the plan's %r" % lines_m, r)
            mode, ps = r.get("mode"), r.get("p")
            if mode not in modes:
                note("mode not among the plan's %s" % ",".join(modes), r)
            want_dm = str(dmax[mode]) if mode in dmax else ""
            if str(r.get("direct_max", "")) != want_dm:
                note("direct_max not its mode's", r)
            want_thr = "0" if mode == "honest" else thr.get(ps)
            if mode == "honest" and ps != "0":
                note("an honest row at p != 0", r)
            try:
                ok_thr = want_thr is not None and r.get("thr") == want_thr == str(spec.threshold(ps))
            except (ValueError, ArithmeticError, TypeError):
                ok_thr = False
            if mode != "honest" and not ok_thr:
                note("thr not the threshold of its p", r)
            elif mode == "honest" and r.get("thr") != "0":
                note("an honest row with thr != 0", r)
    elif prog == "link":
        gi = {(str(b), str(n), str(t), str(c), str(s)) for b, n, t, c, s in
              [tuple(x) for x in _link_items(args)[0]]}
        bi = {(d, str(z), str(s)) for d, z, s in _link_items(args)[1]}
        for r in rows:
            if r.get("kind") == "gather":
                k = (r.get("line_bytes"), r.get("lines"), r.get("threads_requested"), r.get("chunk_bytes"),
                     r.get("streams"))
                if k not in gi:
                    note("a gather configuration not in the plan", r)
                cl, b, c = _nat(r.get("chunk_lines")), _nat(r.get("line_bytes")), _nat(r.get("chunk_bytes"))
                if None in (cl, b, c) or cl * b != c:
                    note("chunk_lines x line_bytes != chunk_bytes", r)
                if str(r.get("staging_bytes")) != str(args.get("staging_bytes")):
                    note("staging_bytes not the arguments'", r)
            elif r.get("kind") == "bulk":
                if (r.get("direction"), r.get("bytes"), r.get("streams")) not in bi:
                    note("a bulk configuration not in the plan", r)
    if not bad:
        return []
    return ["raw geometry contradicts the record: %s" % "; ".join(
        "%s (row%s at launch %s)" % (w, "s" if len(ls) > 1 else "", ", ".join(ls[:4])) for w, ls in sorted(bad.items()))]


def _link_items(args):
    from . import link
    _, gi, bi = link.plan_of(argparse.Namespace(**args))
    return gi, bi


def pool_problems(meta, production=False):
    w = meta.get("workers") if isinstance(meta, dict) else None
    if not isinstance(w, dict):
        return ["no worker record (meta.json workers): the CPU scope of the gathered rates is not known"]
    out = []
    sc = w.get("scope")
    if not isinstance(sc, dict) or not sc.get("scope") or not isinstance(sc.get("allowed_logical"), int):
        out.append("no CPU scope recorded (meta.json workers.scope): a batched number without its CPU scope")
    allowed, n_allowed = w.get("allowed_cpus"), w.get("allowed_count")
    if not isinstance(allowed, list) or not isinstance(n_allowed, int) or n_allowed != len(allowed):
        return out + ["the worker record's allowed CPUs do not match their count (%r)" % (n_allowed,)]
    if isinstance(sc, dict) and sc.get("allowed_logical") not in (None, n_allowed):
        out.append("the CPU scope names %r allowed CPUs, the worker record %d" % (sc.get("allowed_logical"), n_allowed))
    req_t = w.get("requested")
    spare = max(n_allowed - 1, 0)
    want = spare if req_t == 0 else (min(req_t, spare) if isinstance(req_t, int) else None)
    pool = w.get("pool") if isinstance(w.get("pool"), dict) else {}
    if want is None or w.get("workers") != want or pool.get("workers") != want:
        out.append("the gather pool has %r workers (record %r), the mask gives %r" % (pool.get("workers"),
                                                                                    w.get("workers"), want))
    if w.get("pinned_per_worker") and pool.get("pinned") != pool.get("workers"):
        out.append("a smaller pool than started: %r of %r workers pinned to their CPUs" % (pool.get("pinned"),
                                                                                         pool.get("workers")))
    env = ((meta.get("host") or {}).get("env") or {}) if isinstance(meta.get("host"), dict) else {}
    req = env.get("SLURM_CPUS_PER_TASK") or w.get("slurm_cpus_per_task")
    if isinstance(req, str) and req.isdigit() and n_allowed < int(req):
        nb = meta.get("numa") if isinstance(meta.get("numa"), dict) else {}
        out.append("a smaller pool than requested: %d allowed logical CPUs, the job asked for %s "
                   "(SLURM_CPUS_PER_TASK)%s: not the requested CPU scope" % (
                       n_allowed, req, " (the NUMA binding to node %s kept %s)" % (nb.get("target_node"),
                                                                                    nb.get("bind_cpus"))
                       if nb.get("numa_bound") else ""))
    return out


def observation_key(prog, r):
    if prog == "link" and r.get("kind") == "bulk":
        return ("bulk", r.get("warmup"), r.get("rep"), r.get("order_pos"))
    return ("launch", r.get("launch"))


def _wrp(rt, warm):
    return str(int(rt < warm)), str(rt - warm if rt >= warm else rt)


def expected_observations(prog, args):
    a = argparse.Namespace(**args)
    warm = args.get("warmup")
    launches, bulk = {}, {}
    if prog == "link":
        from . import link
        _, gi, bi = link.plan_of(a)
        bsched, gsched = link.schedule(a, gi, bi)
        for rt, order in enumerate(bsched):
            for pos, (d, z, s) in enumerate(order):
                bulk[_wrp(rt, warm) + (str(pos),)] = (d, str(z), str(s))
    else:
        from . import detect_batched
        gsched = detect_batched.schedule(a, detect_batched.items_of(a))
    L = 0
    for rt, order in enumerate(gsched):
        for pos, item in enumerate(order):
            launches[L] = _wrp(rt, warm) + (str(pos), tuple(str(x) for x in item))
            L += 1
    return launches, bulk


def _observation_problems(prog, rows, meta):
    from . import spec
    args = (meta or {}).get("args") if isinstance(meta, dict) else None
    nr = (meta or {}).get("nonce_range") if isinstance(meta, dict) else None
    if not isinstance(args, dict):
        return []
    base = nr.get("base") if isinstance(nr, dict) else None
    seed, warm = args.get("seed"), args.get("warmup")
    if not isinstance(base, int) or not isinstance(seed, int) or not isinstance(warm, int):
        return ["no nonce range, seed or warm-up count recorded: the observations cannot be identified"]
    oseed = args.get("order_seed")
    if "order_seed" not in args or not isinstance(oseed, int) or isinstance(oseed, bool):
        return ["%s: the planned order cannot be rebuilt, so the observations cannot be identified"
                % ("no order seed recorded (meta.json args.order_seed is missing)"
                                     if "order_seed" not in args else
                                     "the recorded order seed is not an integer (meta.json args.order_seed = %r)"
                                     % (oseed,))]
    try:
        want_l, want_b = expected_observations(prog, args)
    except (Exception, SystemExit) as e:
        return ["the planned order cannot be rebuilt from the recorded arguments (%s: %s): the observations cannot "
                "be identified" % (type(e).__name__, e)]
    why, launches, bulk = [], {}, {}
    for r in rows:
        if prog == "link" and r.get("kind") == "bulk":
            key = (r.get("warmup"), r.get("rep"), r.get("order_pos"))
            lab = (r.get("direction"), r.get("bytes"), r.get("streams"))
            bulk[key] = bulk.get(key, 0) + 1
            if key not in want_b:
                why.append("a bulk row at warm-up/repetition/position %s, not a planned observation" % "/".join(
                    str(x) for x in key))
            elif want_b[key] != lab:
                why.append("the bulk row at warm-up/repetition/position %s is %s, the plan puts %s there" % (
                    "/".join(key), "/".join(str(x) for x in lab), "/".join(want_b[key])))
            continue
        L = _nat(r.get("launch"))
        if L is None:
            why.append("a row without a launch number")
            continue
        launches[L] = launches.get(L, 0) + 1
        ni = _nat(r.get("nonce_index"))
        if ni != base + L:
            why.append("launch %d: nonce_index %r is not the run's base + launch" % (L, r.get("nonce_index")))
        elif r.get("nonce") != "%016x" % spec.nonce(seed, ni):
            why.append("launch %d: nonce %r is not the nonce of its index" % (L, r.get("nonce")))
        lab = (r.get("mode"), r.get("p"), r.get("timing")) if prog == "detect_batched" else (
            r.get("line_bytes"), r.get("lines"), r.get("threads_requested"), r.get("chunk_bytes"), r.get("streams"))
        if L not in want_l:
            why.append("launch %d is beyond the plan's %d launches" % (L, len(want_l)))
            continue
        wu, rep, pos, item = want_l[L]
        if (r.get("warmup"), r.get("rep"), r.get("order_pos")) != (wu, rep, pos):
            why.append("launch %d: warm-up/repetition/position %s/%s/%s, its launch's are %s/%s/%s" % (
                L, r.get("warmup"), r.get("rep"), r.get("order_pos"), wu, rep, pos))
        if tuple(str(x) for x in lab) != item:
            why.append("launch %d is %s, the plan puts %s there" % (L, "/".join(str(x) for x in lab),
                                                                    "/".join(item)))
    dup = sorted(L for L, c in launches.items() if c > 1)
    if dup:
        why.append("launch(es) %s appear more than once: one planned observation each (a duplicated row does not "
                   "stand in for a missing repetition)" % ", ".join(str(x) for x in dup[:5]))
    bdup = sorted(k for k, c in bulk.items() if c > 1)
    if bdup:
        why.append("bulk observation(s) %s appear more than once" % ", ".join("/".join(str(x) for x in k)
                                                                            for k in bdup[:5]))
    miss_l = sorted(set(want_l) - set(launches))
    miss_b = sorted(set(want_b) - set(bulk), key=lambda k: tuple(int(x) for x in k))
    if miss_l or miss_b:
        why.append("planned observations without a row (the expected set is incomplete): %d launch(es)%s, %d bulk "
                   "transfer(s)%s" % (len(miss_l), " (e.g. %s)" % ", ".join(str(x) for x in miss_l[:5]) if miss_l
                                      else "", len(miss_b), " (e.g. warm-up/repetition/position %s)" % ", ".join(
                                          "/".join(k) for k in miss_b[:3]) if miss_b else ""))
    if not why:
        return []
    return ["rows are not distinct planned observations: %s" % "; ".join(why[:6])]


def _binding_problems(prog, rows, meta):
    from . import detect_batched
    w = (meta or {}).get("workers") if isinstance(meta, dict) else None
    w = w if isinstance(w, dict) else {}
    pool = w.get("pool") if isinstance(w.get("pool"), dict) else {}
    nrec, npool = w.get("workers"), pool.get("workers")
    if not isinstance(nrec, int) or not isinstance(npool, int):
        return []
    bad = {}

    def note(what, r):
        bad.setdefault(what, []).append(str(r.get("launch") or "-"))
    c_cols = ("cycles", "batches", "worker_batches", "piece_batches", "workers_allowed", "workers_used_max",
              "workers_used_sum", "max_batch_lines", "copies", "c_ns_total", "c_ns_wait_gpu", "c_ns_deliver",
              "c_ns_launch")
    for r in rows:
        if prog == "detect_batched":
            mode = r.get("mode")
            if mode in detect_batched.CUPY_PATH:
                if any(r.get(k) not in (None, "") for k in c_cols):
                    note("a CuPy-path row with C-path values (%s)" % ", ".join(
                        k for k in c_cols if r.get(k) not in (None, "")), r)
                continue
            if mode not in detect_batched.C_PATH:
                continue
            v = {k: _nat(r.get(k)) for k in c_cols + ("staged_visits",)}
            if any(x is None for x in v.values()):
                continue
            want = min(nrec, npool)
            if v["workers_allowed"] != want:
                note("workers_allowed not the run's pool of %d workers (meta.json workers)" % want, r)
            if v["c_ns_wait_gpu"] + v["c_ns_deliver"] + v["c_ns_launch"] > v["c_ns_total"]:
                note("c_ns_wait_gpu + c_ns_deliver + c_ns_launch exceed c_ns_total", r)
            if v["batches"] == 0 and (v["c_ns_deliver"] or v["copies"] or v["max_batch_lines"]):
                note("delivery time, copies or a largest batch without a delivered batch", r)
            if v["batches"] and (v["copies"] < v["batches"] or v["max_batch_lines"] > v["staged_visits"]
                                 or v["max_batch_lines"] * v["batches"] < v["staged_visits"]):
                note("copies, largest batch and staged visits do not fit the batches", r)
        elif prog == "link" and r.get("kind") == "gather":
            v = {k: _nat(r.get(k)) for k in ("threads_requested", "workers_allowed", "c_ns_total", "c_ns_gathered",
                                             "c_ns_issued", "host_ns")}
            if any(x is None for x in v.values()):
                continue
            t = v["threads_requested"]
            want = min(nrec if t == 0 else min(t, nrec), npool)
            if v["workers_allowed"] != want:
                note("workers_allowed not threads_requested's share of the run's pool (%d)" % want, r)
            if not v["c_ns_gathered"] <= v["c_ns_issued"] <= v["c_ns_total"] <= v["host_ns"] + 2000:
                note("c_ns_gathered <= c_ns_issued <= c_ns_total <= host_ns does not hold", r)
    if not bad:
        return []
    return ["raw gather diagnostics contradict the run: %s" % "; ".join(
        "%s (row%s at launch %s)" % (w_, "s" if len(ls) > 1 else "", ", ".join(ls[:4]))
        for w_, ls in sorted(bad.items()))]


def _workers_problems(used, allowed, pieces, max_lines, by_workers, by_caller):
    why = []
    if used > allowed:
        why.append("%d workers used of %d allowed" % (used, allowed))
    if (used == 0) != (by_workers == 0):
        why.append("%d workers used, %d lines gathered by workers" % (used, by_workers))
    if pieces and (used != pieces or by_caller):
        why.append("%d even pieces gathered by %d workers and %d lines by the caller" % (pieces, used, by_caller))
    if max_lines > by_workers or (used and max_lines * used < by_workers):
        why.append("largest worker share %d lines does not fit %d lines by %d workers" % (max_lines, by_workers, used))
    return why


def _link_row_problems(r, args):
    why = []
    kind = r.get("kind")
    if kind == "gather":
        n = {k: _nat(r.get(k)) for k in ("lines", "line_bytes", "host_ns", "chunk_lines", "chunk_bytes", "chunks",
                                         "by_workers", "by_caller", "bad_lines", "host_sampled", "host_bad",
                                         "py_sampled", "py_bad", "lines_checked", "workers_allowed", "workers_used",
                                         "pieces", "max_worker_lines",
                                         "threads_requested", "c_ns_total", "c_ns_gathered", "c_ns_issued")}
        bad = [k for k, v in n.items() if v is None]
        if bad:
            return ["not counts: %s" % ", ".join(bad)]
        if r.get("verified") != "1":
            why.append("delivery not verified")
        else:
            vse, pys = args.get("verify_sample_every"), args.get("py_sample")
            if n["bad_lines"] or n["host_bad"] or n["py_bad"]:
                why.append("verified = 1 with %d bad lines, %d host-sample mismatches, %d host-checked mismatches"
                           % (n["bad_lines"], n["host_bad"], n["py_bad"]))
            if n["lines_checked"] != n["lines"]:
                why.append("%d of %d lines checked" % (n["lines_checked"], n["lines"]))
            if not isinstance(vse, int) or n["host_sampled"] != -(-n["lines"] // vse):
                why.append("%d host-sampled lines, not ceil(N / verify_sample_every)" % n["host_sampled"])
            if not isinstance(pys, int) or not min(2, n["lines"]) <= n["py_sampled"] <= pys:
                why.append("%d host-checked lines (%s requested)" % (n["py_sampled"], pys))
        if n["by_workers"] + n["by_caller"] != n["lines"]:
            why.append("gathered by workers %d + caller %d != N %d" % (n["by_workers"], n["by_caller"], n["lines"]))
        if n["chunk_lines"] * n["line_bytes"] != n["chunk_bytes"] or n["chunk_lines"] == 0 \
                or n["chunks"] != -(-n["lines"] // n["chunk_lines"]):
            why.append("chunks %d of %d lines do not cut N %d" % (n["chunks"], n["chunk_lines"], n["lines"]))
        why.extend(_workers_problems(n["workers_used"], n["workers_allowed"], n["pieces"], n["max_worker_lines"],
                                     n["by_workers"], n["by_caller"]))
        if n["host_ns"] <= 0:
            why.append("host_ns 0")
        else:
            if not _close(r.get("lines_per_s"), n["lines"] * 1e9 / n["host_ns"]):
                why.append("lines_per_s %r is not N x 1e9 / host_ns" % r.get("lines_per_s"))
            if not _close(r.get("bytes_per_s"), n["lines"] * n["line_bytes"] * 1e9 / n["host_ns"]):
                why.append("bytes_per_s %r is not N x b x 1e9 / host_ns" % r.get("bytes_per_s"))
    elif kind == "bulk":
        n = {k: _nat(r.get(k)) for k in ("bytes", "streams", "host_ns", "parts", "lines_checked", "pre_differing",
                                         "bad_lines")}
        bad = [k for k, v in n.items() if v is None]
        if bad:
            return ["not counts: %s" % ", ".join(bad)]
        if r.get("verified") != "1":
            why.append("bulk transfer not verified")
        elif n["bad_lines"] or n["lines_checked"] != n["bytes"] // 64 or n["pre_differing"] != n["lines_checked"]:
            why.append("verified = 1 with %d of %d lines checked, %d differing before, %d after" % (
                n["lines_checked"], n["bytes"] // 64, n["pre_differing"], n["bad_lines"]))
        if not 1 <= n["parts"] <= n["streams"]:
            why.append("%d parts on %d streams" % (n["parts"], n["streams"]))
        if n["host_ns"] <= 0:
            why.append("host_ns %d: a bulk transfer's host time must be positive (warm-ups included)" % n["host_ns"])
        elif not _close(r.get("bytes_per_s"), n["bytes"] * 1e9 / n["host_ns"]):
            why.append("bytes_per_s %r is not bytes x 1e9 / host_ns" % r.get("bytes_per_s"))
        ev = _num(r.get("event_ms"))
        if ev is None or ev != ev or ev in (float("inf"), float("-inf")) or ev <= 0:
            why.append("event_ms %r is missing, not finite or not positive: a bulk transfer's event time must be "
                       "(warm-ups included)" % r.get("event_ms"))
        elif not _close(r.get("bytes_per_s_event"), n["bytes"] / (ev / 1e3), rel=2e-6 + 2e-6 / ev):
            why.append("bytes_per_s_event %r is not bytes / event time" % r.get("bytes_per_s_event"))
    else:
        why.append("kind %r" % kind)
    return why


def _int_or_none(x):
    return x if isinstance(x, int) and not isinstance(x, bool) else None


def route_identity(meta, rows=None):
    meta = meta if isinstance(meta, dict) else {}
    args = meta.get("args") if isinstance(meta.get("args"), dict) else {}
    votes, bad = [], []

    def vote(src, route):
        votes.append((src, route))

    a = args.get("slow_route")
    if a is None:
        vote("args.slow_route absent (the schema of the 29 November runs)", "host")
    elif a in SLOW_ROUTES:
        vote("args.slow_route", a)
    else:
        bad.append("args.slow_route is %r (not host, peer or %s)" % (a, REGEN_ROUTE))
    sr = meta.get("slow_route")
    if sr is not None:
        if isinstance(sr, dict) and sr.get("route") in ("peer", REGEN_ROUTE):
            vote("meta.json slow_route record", sr.get("route"))
        else:
            bad.append("meta.json slow_route is not a peer-route or regen-route record (%r)" % (
                sr.get("route") if isinstance(sr, dict) else sr,))
    plan = meta.get("plan") if isinstance(meta.get("plan"), dict) else {}
    if plan.get("slow_route") is not None:
        if plan.get("slow_route") in ("peer", REGEN_ROUTE):
            vote("plan.slow_route", plan.get("slow_route"))
        else:
            bad.append("plan.slow_route is %r" % (plan.get("slow_route"),))
    preg = plan.get("region") if isinstance(plan.get("region"), dict) else {}
    if "peer_mirror_bytes" in preg:
        vote("plan.region.peer_mirror_bytes", "peer")
    if "content" in preg or "generator" in plan:
        vote("plan.region.content / plan.generator", REGEN_ROUTE)
    hp = _int_or_none(plan.get("host_pinned_bytes_max"))
    if hp is not None and hp > 0:
        vote("plan.host_pinned_bytes_max > 0", "host")
    regs = meta.get("regions")
    if isinstance(regs, list) and regs and isinstance(regs[0], dict) and (regs[0].get("route") == "pad"
                                                                          or "content" in regs[0]):
        vote("regions[0] is a pad region", REGEN_ROUTE)
    allocated = isinstance(regs, list) and len(regs) >= 2 and isinstance(regs[1], dict)
    if allocated:
        r1 = regs[1]
        if r1.get("route") in ("host", "peer"):
            vote("regions[1].route", r1["route"])
        else:
            bad.append("regions[1].route is %r" % (r1.get("route"),))
        if "pinned_bytes" in r1:
            vote("regions[1].pinned_bytes", "host")
        if "peer_device" in r1 or "peer_uuid" in r1:
            vote("regions[1].peer_device / peer_uuid", "peer")
        gp = meta.get("gpus")
        if isinstance(gp, list) and len(gp) in (1, 2):
            vote("%d GPU(s) recorded (meta.json gpus)" % len(gp), "host" if len(gp) == 1 else "peer")
        elif isinstance(gp, list):
            bad.append("%d GPUs recorded (meta.json gpus)" % len(gp))
    if rows:
        cols = set(rows[0])
        if "slow_route" in cols or any(c.startswith("peer_") for c in cols):
            vals = {r.get("slow_route") for r in rows}
            if len(vals) == 1 and next(iter(vals)) in SLOW_ROUTES:
                vote("results.csv slow_route column", next(iter(vals)))
            else:
                bad.append("results.csv rows name different routes (slow_route column values %s)"
                           % sorted(str(v) for v in vals))
        else:
            vote("results.csv has the columns of the 29 November runs (no slow_route column)", "host")
    routes = sorted({r for _, r in votes})
    probs = list(bad)
    if len(routes) > 1:
        probs.insert(0, "route identity contradictory: %s" % "; ".join(
            "%s says %s" % (s, r) for s, r in votes))
    if probs:
        return None, probs
    return (routes[0] if routes else "host"), []


def peer_route_problems(meta, rows):
    args = (meta.get("args") or {}) if isinstance(meta, dict) else {}
    if args.get("slow_route") != "peer":
        return []
    out = []
    sr = meta.get("slow_route")
    if not isinstance(sr, dict) or sr.get("route") != "peer":
        return ["no slow route record for a peer-route run (meta.json slow_route)"]
    if not (sr.get("measuring_uuid") and sr.get("peer_uuid")) or sr.get("measuring_uuid") == sr.get("peer_uuid"):
        out.append("the slow route record does not name two different GPUs (meta.json slow_route UUIDs)")
    if sr.get("peer_access_enabled_before_any_launch") is not True or sr.get("host_mirror_allocated") is not False:
        out.append("the slow route record does not say peer access was enabled before any launch and no host mirror "
                   "was allocated")
    regs = meta.get("regions")
    if not (isinstance(regs, list) and len(regs) == 2 and regs[1].get("route") == "peer"
            and regs[1].get("peer_device") == args.get("peer_device") and "pinned_bytes" not in regs[1]):
        out.append("the slow region is not a peer region on the peer device without a pinned mirror (meta.json regions)")
    out.extend(_peer_binding_problems(meta, args, sr, regs))
    bad = [r.get("launch") for r in rows if r.get("slow_route") != "peer"]
    if bad:
        out.append("%d row(s) of results.csv are not on the peer route (slow_route column, e.g. launch %s)"
                   % (len(bad), bad[0]))
    need = ["peer_" + c for c in ("sm_mhz_before", "sm_mhz_after")]
    if rows and any(c not in rows[0] for c in need):
        out.append("results.csv has no peer GPU NVML sample columns (peer_sm_mhz_before / _after)")
    return out


def regen_route_problems(meta, rows):
    args = (meta.get("args") or {}) if isinstance(meta, dict) else {}
    if args.get("slow_route") != REGEN_ROUTE:
        return []
    from . import spec
    out = []
    sr = meta.get("slow_route")
    if not isinstance(sr, dict) or sr.get("route") != REGEN_ROUTE:
        return ["no slow route record for a regen-pad run (meta.json slow_route)"]
    gen = sr.get("generator")
    if gen != spec.GENERATOR_RECORD:
        out.append("the slow route record does not name this package's generator (meta.json slow_route.generator: "
                   "%r)" % ((gen or {}).get("name") if isinstance(gen, dict) else gen,))
    seed = args.get("seed")
    if not (_int_or_none(seed) is not None and sr.get("pad_key") == "%016x" % spec.pad_key(seed)):
        out.append("the slow route record's pad key is not pad_key(seed) of the run's seed")
    if sr.get("host_mirror_allocated") is not False or sr.get("peer_gpu_used") is not False:
        out.append("the slow route record does not say that no host mirror and no peer GPU were used")
    regs = meta.get("regions")
    if not (isinstance(regs, list) and len(regs) == 1 and isinstance(regs[0], dict) and regs[0].get("route") == "pad"
            and regs[0].get("content") == "philox-pad" and regs[0].get("filled_by_device") == args.get("device", 0)
            and "pinned_bytes" not in regs[0]):
        out.append("the region is not ONE pad region in HBM filled by the measuring device (meta.json regions)")
    gp = meta.get("gpus")
    if not (isinstance(gp, list) and len(gp) == 1 and isinstance(gp[0], dict)
            and gp[0].get("device_index") == args.get("device", 0)):
        out.append("%s GPU(s) recorded, the regen-pad route uses the measuring GPU alone (meta.json gpus)"
                   % (len(gp) if isinstance(gp, list) else "no"))
    bad = [r.get("launch") for r in rows if r.get("slow_route") != REGEN_ROUTE]
    if bad:
        out.append("%d row(s) of results.csv are not on the regen-pad route (slow_route column, e.g. launch %s)"
                   % (len(bad), bad[0]))
    return out


def _peer_binding_problems(meta, args, sr, regs):
    out = []
    dev, pdev = args.get("device", 0), args.get("peer_device")
    if _int_or_none(dev) is None or _int_or_none(pdev) is None or dev == pdev:
        out.append("args.device / args.peer_device do not name two different devices (%r, %r)" % (dev, pdev))
        return out
    if sr.get("measuring_device") != dev or sr.get("peer_device") != pdev:
        out.append("the slow route record's devices (%r, %r) are not the arguments' (%r, %r)" % (
            sr.get("measuring_device"), sr.get("peer_device"), dev, pdev))
    gp = meta.get("gpus")
    by = {g.get("device_index"): g for g in gp if isinstance(g, dict)} if isinstance(gp, list) else {}
    if set(by) != {dev, pdev}:
        out.append("meta.json gpus are devices %s, not the measuring and peer devices %s" % (
            sorted(str(k) for k in by), sorted([str(dev), str(pdev)])))
    elif by[dev].get("uuid") != sr.get("measuring_uuid") or by[pdev].get("uuid") != sr.get("peer_uuid"):
        out.append("the slow route record's UUIDs are not those of meta.json gpus at the measuring and peer indices")
    if isinstance(regs, list) and len(regs) == 2 and all(isinstance(x, dict) for x in regs):
        if regs[0].get("route") != "hbm" or regs[0].get("filled_by_device") != dev:
            out.append("the HBM region is not an hbm region filled by the measuring device %s (meta.json regions[0])"
                       % dev)
        if regs[1].get("filled_by_device") != pdev or regs[1].get("peer_uuid") != sr.get("peer_uuid"):
            out.append("the peer region was not filled by the record's peer GPU (filled_by_device %r, peer_uuid %r; "
                       "record: device %s, uuid %r)" % (regs[1].get("filled_by_device"), regs[1].get("peer_uuid"),
                                                       pdev, sr.get("peer_uuid")))
    return out


_NATS = re.compile(r"\A[0-9]+\Z")


def count_problems(meta, rows):
    out = []
    try:
        plan = meta.get("plan") if isinstance(meta.get("plan"), dict) else {}
        real = meta.get("realised_slow_lines") if isinstance(meta.get("realised_slow_lines"), dict) else {}
        thr = plan.get("thresholds") if isinstance(plan.get("thresholds"), dict) else {}
        reg = plan.get("region") if isinstance(plan.get("region"), dict) else {}
        M = _int_or_none(reg.get("lines_M"))
        if M is None or M <= 0:
            M = None
        prev = None
        for ps in sorted(real, key=lambda s: float(s) if _finite(s) else 0.0):
            rec = real.get(ps)
            L = _int_or_none(rec.get("slow_lines")) if isinstance(rec, dict) else None
            if L is None or L < 0 or (M is not None and L > M):
                out.append("realised_slow_lines[%s].slow_lines is %r, not an integer in [0, %s]" % (
                    ps, rec.get("slow_lines") if isinstance(rec, dict) else rec, M))
                continue
            fr = rec.get("fraction")
            if M is not None and not (isinstance(fr, (int, float)) and not isinstance(fr, bool)
                                      and abs(float(fr) - L / float(M)) <= 1e-9 * max(1.0, L / float(M))):
                out.append("realised_slow_lines[%s].fraction %r is not slow_lines / M (%d / %d)" % (ps, fr, L, M))
            if thr.get(ps) == "0" and L != 0:
                out.append("realised_slow_lines[%s]: p = 0 realised %d slow line(s)" % (ps, L))
            if prev is not None and L < prev[1]:
                out.append("realised_slow_lines: p = %s realised %d lines, fewer than p = %s's %d (the placement is "
                           "nested: a line slow at p is slow at every larger p)" % (ps, L, prev[0], prev[1]))
            prev = (ps, L)
        bad = []
        for r in rows:
            why = _count_row_problems(r, real, M)
            if why:
                bad.append("launch %s (p=%s, %s): %s" % (r.get("launch"), r.get("p"), r.get("timing"), why))
        if bad:
            out.append("%d row(s) of results.csv have impossible slow-read counts: %s" % (
                len(bad), " | ".join(bad[:4])))
    except Exception as e:
        out.append("the slow-read counts could not be checked (%s: %s)" % (type(e).__name__, e))
    return out


def _count_row_problems(r, real, M):
    tot, mx = r.get("slow_reads_total"), r.get("slow_reads_max_chain")
    if not (isinstance(tot, str) and _NATS.match(tot)) or not (isinstance(mx, str) and _NATS.match(mx)):
        return "slow_reads_total %r / slow_reads_max_chain %r are not plain non-negative integers" % (tot, mx)
    tot, mx = int(tot), int(mx)
    geo = [r.get(k) for k in ("chains", "rounds", "fanout", "k_lines")]
    if not all(isinstance(x, str) and _NATS.match(x) and int(x) > 0 for x in geo):
        return "chains / rounds / fanout / k_lines %r are not positive integers" % (geo,)
    ch, rd, nu, k = (int(x) for x in geo)
    if k != ch * rd * nu:
        return "k_lines %d is not chains x rounds x fan-out (%d)" % (k, ch * rd * nu)
    if tot > k:
        return "%d slow visits exceed the k = %d visits of the launch" % (tot, k)
    if mx > rd * nu:
        return "a chain with %d slow visits, but a chain makes %d" % (mx, rd * nu)
    if mx > tot or tot > ch * mx:
        return "total %d and the per-chain maximum %d contradict each other (%d chains)" % (tot, mx, ch)
    fr = r.get("slow_frac_reads")
    try:
        f = float(fr)
    except (TypeError, ValueError):
        return "slow_frac_reads %r is not a number" % (fr,)
    if not (math.isfinite(f) and abs(f - tot / float(k)) <= 6e-7 * (tot / float(k)) + 1e-12):
        return "slow_frac_reads %r is not total / k (%d / %d)" % (fr, tot, k)
    p = r.get("p")
    rec = real.get(p) if isinstance(real, dict) else None
    L = _int_or_none(rec.get("slow_lines")) if isinstance(rec, dict) else None
    if r.get("thr") == "0" or L == 0:
        if tot:
            return "%d slow visits where no line is slow (p = %s, realised %s lines)" % (tot, p, L)
    elif M is not None and L == M and tot != k:
        return "every line is slow but %d of %d visits were slow" % (tot, k)
    return None


def batched_row_problems(prog, rows, meta=None):
    out = []
    args = ((meta or {}).get("args") or {}) if isinstance(meta, dict) else {}
    bad = []
    for r in rows:
        why = (_link_row_problems(r, args) if prog == "link" else
               _db_row_problems(r) if prog == "detect_batched" else [])
        if why:
            bad.append("launch %s (%s): %s" % (r.get("launch") or "-", "/".join(
                str(r.get(k)) for k in (("kind", "direction", "lines") if prog == "link" else ("mode", "p", "timing"))
                if r.get(k) not in (None, "")), "; ".join(why)))
    if bad:
        out.append("%d row(s) of results.csv are not evidence (warm-ups included): %s" % (
            len(bad), " | ".join(bad[:5])))
    return out


PROFILE_KEYS = {
    "link": ("line_sizes", "lines", "threads", "chunk_bytes", "streams", "staging_bytes", "bulk_sizes", "bulk_streams",
             "reps", "warmup", "verify_sample_every", "py_sample", "min_parallel_lines", "min_piece_lines"),
    "detect_batched": ("chains", "rounds", "p", "modes", "hybrid_max", "reps", "warmup", "block", "threads",
                       "chunk_bytes", "streams", "min_parallel_lines", "min_piece_lines", "placement_seed"),
}
def _profiles(prog):
    from . import detect_batched
    base = vars(_module(prog).build_parser().parse_args([]))
    out = [("default", base)]
    if prog == "detect_batched":
        out.append(("large", dict(base, **detect_batched.LARGE)))
    return out


def _module(prog):
    from . import detect_batched, link
    return {"link": link, "detect_batched": detect_batched}[prog]


def grid_problems(prog, meta, production):
    args = meta.get("args")
    if not isinstance(args, dict):
        return ["no recorded arguments (meta.json args): the grid cannot be rebuilt"]
    mod = _module(prog)
    norm = lambda v: json.loads(json.dumps(v))
    rec = meta.get("plan") if isinstance(meta.get("plan"), dict) else {}
    try:
        a = argparse.Namespace(**args)
        if prog == "link":
            plan, gi, bi = mod.plan_of(a)
            expected = mod.requested_labels(gi, bi)
            plan_ok = (isinstance(meta.get("plan"), dict) and (meta["plan"].get("gather") or {}).get("items") == len(gi)
                       and (meta["plan"].get("bulk") or {}).get("items") == len(bi))
            same = ("reps", "warmup", "launches", "staging_bytes", "verify_sample_every", "py_sample")
        else:
            items = mod.items_of(a)
            expected = [mod.label(*x) for x in items]
            plan_ok = isinstance(meta.get("plan"), dict) and meta["plan"].get("items") == [list(x) for x in items]
            plan = mod.plan_of(a)[0]
            same = ("reps", "warmup", "launches", "chains", "rounds", "fanout", "k_lines", "modes", "p", "thresholds",
                    "capacity_lines_per_cycle", "chunk_lines", "staging_bytes", "hybrid_max")
    except (TypeError, ValueError, AttributeError, KeyError, SystemExit) as e:
        return ["the recorded arguments do not expand into a plan (%s: %s)" % (type(e).__name__, e)]
    out = []
    diff = [k for k in same if norm(rec.get(k)) != norm(plan.get(k))]
    if prog == "detect_batched" and norm((rec.get("region") or {}).get("lines_M")) != plan["region"]["lines_M"]:
        diff.append("region.lines_M")
    if diff:
        out.append("meta.json plan.%s not what the recorded arguments give (the sample denominator and geometry "
                   "must be the arguments')" % ", plan.".join(diff))
    cov = meta.get("coverage")
    req = cov.get("requested") if isinstance(cov, dict) else None
    if not isinstance(req, list) or sorted(req) != sorted(expected):
        out.append("coverage.requested is not the grid of the recorded arguments (%d recorded, %d from the arguments)"
                   % (len(req) if isinstance(req, list) else 0, len(expected)))
    if not plan_ok:
        out.append("meta.json plan does not match the grid of the recorded arguments")
    if production:
        out.extend(profile_problems(prog, meta))
    return out


def profile_problems(prog, meta):
    from . import params
    args = meta.get("args") or {}
    norm = lambda v: json.loads(json.dumps(v))
    diffs = []
    for name, d in _profiles(prog):
        keys = PROFILE_KEYS[prog] + (("fanout",) if name == "large" else ())
        diffs.append((name, [k for k in keys if norm(args.get(k)) != norm(d[k])]))
    out = []
    if all(diff for _, diff in diffs):
        name, diff = min(diffs, key=lambda x: len(x[1]))
        out.append("not the promised production profile: %s differ from the job's (the program's defaults%s)"
                   % (", ".join("--" + k.replace("_", "-") for k in diff),
                      "; the closest profile: %s" % name if len(diffs) > 1 else ""))
    hs = (((meta.get("host") or {}).get("env") or {}).get("MCL_HOST_SIZE")) if isinstance(meta.get("host"), dict) \
        else None
    try:
        want = params.parse_size(hs) if hs else None
    except Exception:
        want = None
    if want is None or args.get("size") != want:
        out.append("--size %r is not the campaign's host size (MCL_HOST_SIZE %r)" % (args.get("size"), hs))
    return out


def _dig(d, path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def remote_problems(run_dir, meta):
    out = []
    args = meta.get("args") or {}
    sess = meta.get("session")
    if not isinstance(sess, dict):
        return ["no session record (meta.json session)"]
    if sess.get("status") != "ok":
        out.append("the session ended %r (%s)" % (sess.get("status"), "; ".join(sess.get("problems") or []) or "no reason recorded"))
    elif sess.get("problems"):
        out.append("the session recorded problems: %s" % "; ".join(sess["problems"][:3]))
    rows, err = read_rows(os.path.join(run_dir, "results.csv"))
    if err:
        out.append(err)
        return out
    if not rows:
        out.append("results.csv has no data row")
    for fn, path in (("pings.csv", ("counts", "pings")), ("blocks.csv", ("counts", "blocks")), ("results.csv", ("counts", "challenges"))):
        got, perr = read_rows(os.path.join(run_dir, fn))
        want = _dig(sess, path)
        if perr:
            out.append(perr)
        elif want != len(got):
            out.append("%s has %d rows, the session recorded %r" % (fn, len(got), want))
    planned = sess.get("planned_per_p")
    per = {}
    for r in rows:
        per[r.get("p")] = per.get(r.get("p"), 0) + 1
    if not isinstance(planned, dict) or not planned:
        out.append("no plan recorded: the auditor's HELLO named no shares (planned_per_p)")
    elif per != {k: v for k, v in planned.items()}:
        out.append("answered challenges per share %s differ from the auditor's plan %s" % (
            dict(sorted(per.items())), dict(sorted(planned.items()))))
    out.extend(booked_share_problems(meta))
    nonces = [r.get("nonce") for r in rows]
    if len(set(nonces)) != len(nonces):
        out.append("a nonce occurs twice in results.csv")
    bad = [r.get("seq") for r in rows
           if any(str(r.get(k)) != str(args.get(k)) for k in ("line_bytes", "fanout", "chains", "rounds"))]
    if bad:
        out.append("rows whose geometry is not the run's (seq %s)" % ", ".join(bad[:5]))
    disorder = []
    for r in rows:
        try:
            t = [int(r[k]) for k in ("t_recv_ns", "t_launch_ns", "t_done_ns", "t_sent_ns")]
        except (KeyError, TypeError, ValueError):
            disorder.append(r.get("seq"))
            continue
        if not (t[0] <= t[1] <= t[2] <= t[3]):
            disorder.append(r.get("seq"))
    if disorder:
        out.append("the job's timestamps are not in order, or missing, in %d row(s) (seq %s)" % (len(disorder), ", ".join(map(str, disorder[:5]))))
    ch = meta.get("checks")
    if isinstance(ch, dict):
        notok = sorted(k for k, v in ch.items() if (isinstance(v, dict) and v.get("ok") is False) or v is False)
        if notok:
            out.append("correctness check(s) not ok: %s" % ", ".join(notok))
        want_p = set((args.get("p") or []))
        missing = sorted(want_p - set(ch))
        if missing:
            out.append("no reference check for share(s) %s" % ", ".join(missing))
    out.extend(job_mode_problems(meta, rows, run_dir))
    out.extend(route_count_problems(meta, rows))
    if args.get("loopback"):
        ad = os.path.join(run_dir, "auditor")
        ameta, aerr = read_meta(ad)
        if ameta is None:
            out.append("loopback run without its auditor's record (auditor/meta.json: %s)" % aerr)
        else:
            out.extend("auditor: " + x for x in auditor_problems(ad, ameta))
            out.extend("join: " + x for x in _join_problems(rows, os.path.join(ad, "challenges.csv"), ameta))
            out.extend(auditor_mode_problems(meta, ameta))
    return out


def remote_route_problems(meta, args, rows, run_dir=None):
    out = list(route_identity(meta, rows or None)[1])
    if args.get("slow_route") != "peer":
        return out
    out.extend(peer_route_problems(meta, []))
    bad = [r.get("seq") for r in rows if r.get("slow_route") != "peer"]
    if bad:
        out.append("%d row(s) of results.csv are not on the peer route (slow_route column, e.g. seq %s)" % (len(bad), bad[0]))
    if run_dir is not None:
        brows, berr = read_rows(os.path.join(run_dir, "blocks.csv"))
        if berr:
            out.append(berr)
        elif brows and "peer_sm_mhz_at_block_start" not in brows[0]:
            out.append("blocks.csv has no peer GPU NVML sample columns (peer_sm_mhz_at_block_start)")
    return out


def _d(x):
    return x if isinstance(x, dict) else {}


def job_modes(meta):
    meta = _d(meta)
    args, plan, sess = _d(meta.get("args")), _d(meta.get("plan")), _d(meta.get("session"))
    spins = (("meta.json spin", meta, "spin"), ("args.spin", args, "spin"), ("plan.spin", plan, "spin"),
             ("session.spin", sess, "spin"))
    current = any(k in d for _, d, k in spins) or "slow_route" in args
    labels = {"schema": "current" if current else "earlier", "slow_route": "host", "peer_device": None, "spin": False}
    if not current:
        return labels, []
    out = []
    labels["slow_route"] = labels["spin"] = None
    for name, d, k in spins:
        if k not in d:
            out.append("the GPU side's %s is missing from a current-schema record: its spin mode is not recorded "
                       "(NOT read as off)" % name)
        elif not isinstance(d[k], bool):
            out.append("the GPU side's %s is %r, not true/false" % (name, d[k]))
    got = [d[k] for _, d, k in spins if isinstance(d.get(k), bool)]
    if got and len(set(got)) > 1:
        out.append("the GPU side's spin records differ: %s" % ", ".join(
            "%s %r" % (n, d[k]) for n, d, k in spins if k in d))
    elif got and len(got) == len(spins):
        labels["spin"] = got[0]
    sr = args.get("slow_route")
    if sr not in ("host", "peer"):
        out.append("the GPU side's args.slow_route is %s in a current-schema record" % (
            "missing" if "slow_route" not in args else repr(sr)))
    else:
        labels["slow_route"] = sr
        if sr == "peer":
            pd = args.get("peer_device")
            if isinstance(pd, int) and not isinstance(pd, bool):
                labels["peer_device"] = pd
            else:
                out.append("the GPU side's args.peer_device is %r on the peer route" % (pd,))
    return labels, out


def auditor_modes(aud_meta):
    aud_meta = _d(aud_meta)
    args, hello = _d(aud_meta.get("args")), _d(aud_meta.get("job_hello"))
    spins = (("meta.json spin", aud_meta, "spin"), ("args.spin", args, "spin"), ("job_hello.spin", hello, "spin"))
    current = any(k in d for _, d, k in spins)
    labels = {"schema": "current" if current else "earlier", "spin": None if current else False}
    if not current:
        return labels, []
    out = []
    for name, d, k in spins:
        if k not in d:
            out.append("the auditor's %s is missing from a current-schema record: its spin mode is not recorded "
                       "(NOT read as off)" % name)
        elif not isinstance(d[k], bool):
            out.append("the auditor's %s is %r, not true/false" % (name, d[k]))
    got = [d[k] for _, d, k in spins if isinstance(d.get(k), bool)]
    if got and len(set(got)) > 1:
        out.append("the auditor's spin records differ: %s" % ", ".join(
            "%s %r" % (n, d[k]) for n, d, k in spins if k in d))
    elif len(got) == len(spins):
        labels["spin"] = got[0]
    return labels, out


def _hello_problems(job_meta, aud_meta):
    out = []
    hello = aud_meta.get("job_hello")
    jargs = _d(job_meta.get("args"))
    if isinstance(hello, dict):
        if "slow_route" in hello and (hello.get("slow_route") or "host") != (jargs.get("slow_route") or "host"):
            out.append("the job's HELLO_ACK told the auditor slow route %r, the job recorded args.slow_route %r" % (
                hello.get("slow_route"), jargs.get("slow_route")))
        if jargs.get("slow_route") == "peer" and hello.get("peer_device") != jargs.get("peer_device"):
            out.append("the job's HELLO_ACK named peer device %r, the job recorded args.peer_device %r" % (
                hello.get("peer_device"), jargs.get("peer_device")))
    return out


def pair_modes(job_meta, aud_meta, rows=None, run_dir=None):
    job_meta, aud_meta = _d(job_meta), _d(aud_meta)
    jl, al = job_modes(job_meta)[0], auditor_modes(aud_meta)[0]
    problems = job_mode_problems(job_meta, rows, run_dir) + auditor_mode_problems(job_meta, aud_meta)
    labels = {"slow_route": jl["slow_route"], "peer_device": jl["peer_device"], "spin_job": jl["spin"],
              "spin_auditor": al["spin"], "schema_job": jl["schema"], "schema_auditor": al["schema"]}
    return labels, problems


def job_mode_problems(meta, rows=None, run_dir=None):
    meta = _d(meta)
    args = _d(meta.get("args"))
    out = list(remote_route_problems(meta, args, rows or [], run_dir))
    out.extend(job_modes(meta)[1])
    return out


def auditor_mode_problems(job_meta, aud_meta):
    job_meta, aud_meta = _d(job_meta), _d(aud_meta)
    jl, aud_ = job_modes(job_meta)[0], auditor_modes(aud_meta)
    al, out = aud_[0], list(aud_[1])
    if isinstance(jl["spin"], bool) and isinstance(al["spin"], bool) and jl["spin"] != al["spin"]:
        out.append("the GPU side's spin (%s) and the auditor's (%s) differ" % (jl["spin"], al["spin"]))
    hello = aud_meta.get("job_hello")
    if isinstance(hello, dict) and isinstance(hello.get("spin"), bool):
        if isinstance(jl["spin"], bool) and hello["spin"] != jl["spin"]:
            out.append("the job's HELLO_ACK told the auditor spin %r, the job recorded args.spin %r" % (
                hello["spin"], _d(job_meta.get("args")).get("spin")))
        if isinstance(al["spin"], bool) and hello["spin"] != al["spin"]:
            out.append("the job's HELLO_ACK told the auditor spin %r, the auditor ran with spin %r" % (
                hello["spin"], al["spin"]))
    out.extend(_hello_problems(job_meta, aud_meta))
    return out


def pair_mode_problems(job_meta, aud_meta, rows=None, run_dir=None):
    return pair_modes(job_meta, aud_meta, rows, run_dir)[1]


def expected_mode_problems(job_meta, aud_meta, expect):
    if not expect:
        return []
    labels, _ = pair_modes(job_meta, aud_meta)
    out = []
    want_route, want_spin, want_dev = expect.get("route"), expect.get("spin"), expect.get("peer_device")
    if labels["slow_route"] != want_route:
        out.append("EXPECTED MODE: the booking asked for the %s route, the GPU side recorded %s" % (
            want_route, labels["slow_route"] if labels["slow_route"] else "none (not recorded)"))
    if want_route == "peer" and want_dev is not None and labels["peer_device"] != want_dev:
        out.append("EXPECTED MODE: the booking asked for peer device %s, the GPU side recorded %s" % (
            want_dev, labels["peer_device"] if labels["peer_device"] is not None else "none"))
    for who in ("job", "auditor"):
        got = labels["spin_" + who]
        if got is not want_spin:
            out.append("EXPECTED MODE: the booking asked for spin %s, the %s side recorded %s" % (
                "on" if want_spin else "off", "GPU" if who == "job" else "auditor",
                "none (not recorded)" if got is None else ("on" if got else "off")))
    return out


ROUTE_CHECK = "ROUTE CHECK FAILED"


def booked_share_problems(meta):
    try:
        meta = _d(meta)
        planned = _d(meta.get("session")).get("planned_per_p")
        booked = _d(meta.get("args")).get("p")
        if not isinstance(planned, dict) or not planned:
            return []
        if not isinstance(booked, list) or not booked:
            return ["the GPU job's booked shares (args.p) are not recorded as a list: the auditor's plan cannot be compared "
                    "with the booking"]
        want, got = set(str(x) for x in booked), set(str(x) for x in planned)
        if want == got:
            return []
        key = lambda x: float(x) if _finite(x) else 0.0
        out = []
        for what, diff in (("booked for the GPU job (args.p) but not planned by the auditor", want - got),
                           ("planned by the auditor but not booked for the GPU job (args.p)", got - want)):
            if diff:
                out.append("shares %s %s" % (", ".join(sorted(diff, key=key)), what))
        return ["BOOKED SHARES differ from the auditor's plan: " + "; ".join(out)]
    except Exception as e:
        return ["BOOKED SHARES: the booking could not be compared with the plan (%s: %s)" % (type(e).__name__, e)]


def route_count_problems(meta, rows):
    out = []
    try:
        args = meta.get("args") if isinstance(meta.get("args"), dict) else {}
        sess = meta.get("session") if isinstance(meta.get("session"), dict) else {}
        geo = [args.get(k) for k in ("chains", "rounds", "fanout")]
        if not all(_int_or_none(x) is not None and x > 0 for x in geo):
            return ["%s: chains / rounds / fanout %r are not positive integers in the run's arguments" % (ROUTE_CHECK, geo)]
        k = geo[0] * geo[1] * geo[2]
        per, bad_int, over, zero_viol = {}, [], [], []
        total = 0
        for r in rows:
            c, p = r.get("slow_reads_total"), r.get("p")
            if not (isinstance(c, str) and _NATS.match(c)):
                bad_int.append(r.get("seq"))
                continue
            c = int(c)
            total += c
            if c > k:
                over.append(r.get("seq"))
            try:
                pos = float(p) > 0
            except (TypeError, ValueError):
                bad_int.append(r.get("seq"))
                continue
            per[p] = per.get(p, 0) + c
            if not pos and c:
                zero_viol.append(r.get("seq"))
        if bad_int:
            out.append("%s: %d row(s) with a slow_reads_total or p that is not a plain non-negative integer or number "
                       "(seq %s)" % (ROUTE_CHECK, len(bad_int), ", ".join(map(str, bad_int[:5]))))
        if over:
            out.append("%s: %d row(s) with more slow reads than the %d reads of a challenge (chains x rounds x fan-out; seq %s)"
                       % (ROUTE_CHECK, len(over), k, ", ".join(map(str, over[:5]))))
        if zero_viol:
            out.append("%s: %d row(s) at p = 0 with a slow read (seq %s)" % (
                ROUTE_CHECK, len(zero_viol), ", ".join(map(str, zero_viol[:5]))))
        shares = set(per)
        planned = sess.get("planned_per_p")
        if isinstance(planned, dict):
            shares |= set(str(x) for x in planned)
        dead, any_pos = [], False
        for p in sorted(shares, key=lambda x: float(x) if _finite(x) else 0.0):
            try:
                pos = float(p) > 0
            except (TypeError, ValueError):
                continue
            any_pos = any_pos or pos
            if pos and not per.get(p):
                dead.append(p)
        if not any_pos:
            out.append("%s: no share p > 0 in the plan or in results.csv (shares %s): the run read no marked line by "
                       "construction, so it cannot show that the timed challenges used the slow route"
                       % (ROUTE_CHECK, ", ".join(sorted(shares)) or "none"))
        if dead:
            out.append("%s: no routed read at all in the cell(s) p = %s: the timed challenges did not use the slow route "
                       "(the answers can still be right)" % (ROUTE_CHECK, ", ".join(dead)))
        rec = sess.get("slow_reads_total_all_challenges")
        if _int_or_none(rec) is None:
            out.append("%s: session.slow_reads_total_all_challenges is %r, not an integer" % (ROUTE_CHECK, rec))
        elif not bad_int and rec != total:
            out.append("%s: results.csv's slow reads sum to %d, the session recorded %d (slow_reads_total_all_challenges)"
                       % (ROUTE_CHECK, total, rec))
    except Exception as e:
        out.append("%s: the slow-read counts could not be checked (%s: %s)" % (ROUTE_CHECK, type(e).__name__, e))
    return out


def _join_problems(job_rows, auditor_challenges_csv, ameta):
    arows, err = read_rows(auditor_challenges_csv)
    if err:
        return [err]
    by_nonce = {r.get("nonce"): r for r in arows}
    out = []
    if len(by_nonce) != len(arows):
        out.append("a nonce occurs twice in the auditor's challenges.csv")
    jn = {r.get("nonce") for r in job_rows}
    if jn != set(by_nonce):
        out.append("the job answered %d nonces, the auditor sent %d (%d in common)" % (len(jn), len(by_nonce), len(jn & set(by_nonce))))
    diff = [r.get("seq") for r in job_rows if r.get("nonce") in by_nonce and
            any(str(r.get(k)) != str(by_nonce[r.get("nonce")].get(k)) for k in ("answer", "block", "p", "seq"))]
    if diff:
        out.append("answer, block, p or seq differ between the two sides for %d challenge(s) (seq %s)" % (len(diff), ", ".join(diff[:5])))
    return out


def partner_problems(out_root, d, meta, expect=None):
    prog = meta.get("program")
    try:
        names = sorted(os.listdir(out_root))
    except OSError:
        return ["output root unreadable"]
    if prog == REMOTE_PROGRAM:
        sid = (meta.get("session") or {}).get("auditor_session_id")
        if not sid:
            return ["no auditor session id recorded (meta.json session.auditor_session_id)"]
        found, fmeta = [], None
        for x in names:
            m, _ = read_meta(os.path.join(out_root, x))
            if m and m.get("program") == AUDITOR_PROGRAM and m.get("session") == sid:
                found.append(x)
                fmeta = m
        if len(found) != 1:
            return ["%d auditor session directories for session %s (the auditor job's output is needed; need exactly one)"
                    % (len(found), sid)]
        rows, err = read_rows(os.path.join(out_root, d, "results.csv"))
        if err:
            return []
        return (["auditor %s: %s" % (found[0], x) for x in
                 _join_problems(rows, os.path.join(out_root, found[0], "challenges.csv"), {})]
                + [x if x.startswith("EXPECTED MODE") else "auditor %s: %s" % (found[0], x)
                   for x in auditor_mode_problems(meta, fmeta) + expected_mode_problems(meta, fmeta, expect)])
    if prog == AUDITOR_PROGRAM:
        if meta.get("same_node_as_job") is not False:
            return ["the auditor did not run on another node than the GPU job (meta.json same_node_as_job = %r): "
                    "not an external auditor" % (meta.get("same_node_as_job"),)]
        sid = meta.get("session")
        found = []
        for x in names:
            m, _ = read_meta(os.path.join(out_root, x))
            if m and m.get("program") == REMOTE_PROGRAM and (m.get("session") or {}).get("auditor_session_id") == sid:
                found.append(x)
        if len(found) != 1:
            return ["%d remote run directories for session %s (the GPU job's output is needed; need exactly one)"
                    % (len(found), sid)]
        rows, err = read_rows(os.path.join(out_root, found[0], "results.csv"))
        if err:
            return ["the GPU side's %s" % err]
        jmeta, _ = read_meta(os.path.join(out_root, found[0]))
        return (["remote %s: %s" % (found[0], x) for x in
                 _join_problems(rows, os.path.join(out_root, d, "challenges.csv"), meta)]
                + ["remote %s: %s" % (found[0], x) for x in booked_share_problems(jmeta or {})]
                + [x for x in expected_mode_problems(jmeta or {}, meta, expect)])
    return []


def auditor_problems(run_dir, meta):
    out = []
    if meta.get("program") != AUDITOR_PROGRAM:
        out.append("program is %r, not %r" % (meta.get("program"), AUDITOR_PROGRAM))
    if meta.get("status") != "ok":
        out.append("the session ended %r (%s)" % (meta.get("status"), "; ".join(meta.get("problems") or []) or "no reason recorded"))
    c = meta.get("counts") or {}
    for fn, key in (("pings.csv", "pongs_received"), ("challenges.csv", "answers_received"), ("blocks.csv", "blocks_done")):
        rows, err = read_rows(os.path.join(run_dir, fn))
        if err:
            out.append(err)
        elif len(rows) != c.get(key):
            out.append("%s has %d rows, the session recorded %r %s" % (fn, len(rows), c.get(key), key))
    if c.get("pings_sent") != c.get("pongs_received") or c.get("challenges_sent") != c.get("answers_received") \
            or c.get("blocks_planned") != c.get("blocks_done"):
        out.append("the session did not complete its plan: %s" % json.dumps(c, sort_keys=True))
    a = meta.get("args") or {}
    if not isinstance(a.get("line_bytes"), int) or not isinstance(a.get("fanout"), int):
        out.append("the job's geometry is not recorded (args.line_bytes, args.fanout: from its HELLO_ACK)")
    if not meta.get("host", {}).get("hostname") or not meta.get("auditor_file_sha256"):
        out.append("no host or auditor file digest recorded")
    return out


SPIN_UNCHECKED = object()


def gate_problems(rep, program, spin=SPIN_UNCHECKED):
    kinds = GATE_KINDS.get(program)
    if kinds is None:
        return []
    got = {}
    for it in rep.get("items") or []:
        if isinstance(it, dict) and program in (it.get("gates") or []):
            got.setdefault(it.get("kind"), []).append(it.get("result"))
    out = []
    for k in kinds:
        if not got.get(k):
            out.append("the smoke report has no %s item (the smoke job did not run %s, or with older code)"
                       % (k, program))
        elif any(r != "PASS" for r in got[k]):
            out.append("the smoke report's %s item is not PASS" % k)
    if program in (REMOTE_PROGRAM, REMOTE_PEER_PROGRAM) and spin is not SPIN_UNCHECKED:
        for mode in (("off", "on") if not isinstance(spin, bool) else ("on",) if spin else ("off",)):
            tag = "%s:spin-%s" % (program, mode)
            res = [it.get("result") for it in rep.get("items") or []
                   if isinstance(it, dict) and tag in (it.get("gates") or []) and it.get("kind") == "spin/" + program]
            if not res:
                out.append("the smoke report has no spin/%s item for spin %s (the smoke job did not run %s with spin %s, "
                           "or with older code)" % (program, mode, program, mode))
            elif any(r != "PASS" for r in res):
                out.append("the smoke report's spin/%s item for spin %s is not PASS: %s was not run with spin %s in the "
                           "smoke job" % (program, mode, program, mode))
    return out


GPU_PROGRAMS = ("selfcheck", "pinprobe", "chase", "latency", "detect", "remote") + BATCHED_PROGRAMS


def used_gpu(prog, meta):
    if prog in GPU_PROGRAMS:
        return True
    if prog == "throughput":
        routes = (meta.get("args") or {}).get("routes")
        return not (isinstance(routes, list) and routes and all(r == "cpu" for r in routes))
    return False


def nvrtc_problems(prog, meta):
    if not used_gpu(prog, meta):
        return []
    rec = (meta.get("versions") or {}).get("nvrtc_library") if isinstance(meta.get("versions"), dict) else None
    if not isinstance(rec, dict):
        return ["no NVRTC record of the measuring process (meta.json versions.nvrtc_library): not evidence"]
    if rec.get("ok") is not True:
        return ["the measuring process's own NVRTC check failed (%s): not evidence"
                % ("; ".join(str(x) for x in (rec.get("problems") or [])) or "ok is %r" % rec.get("ok"))]
    from . import nvrtc
    dp = nvrtc.deps_problems(meta.get("deps"))
    if dp:
        return ["the measuring process's deps.check recorded NVRTC problems (%s): not evidence"
                % "; ".join(dp)]
    return []


def run_problems(run_dir, program=None, production=None):
    meta, err = read_meta(run_dir)
    if meta is None:
        return [err]
    out = []
    prog = meta.get("program")
    if program is not None and prog != program:
        out.append("program is %r, expected %r" % (prog, program))
    for fn in REQUIRED_FILES.get(prog, _LOGS):
        if not os.path.isfile(os.path.join(run_dir, fn)):
            out.append("%s missing" % fn)
    if meta.get("status") != "ok":
        out.append("status=%r" % meta.get("status"))
    if meta.get("checks_ok") is not True:
        out.append("checks_ok=%r (must be present and true)" % meta.get("checks_ok"))
    numa_rec = meta.get("numa")
    if isinstance(numa_rec, dict) and numa_rec.get("binding_verified") is False:
        out.append("numa.binding_verified is false (%s): a placement check contradicted the requested binding, so "
                   "this is not a run" % numa_rec.get("binding_verified_reason"))
    if meta.get("checks_status") == "unchecked":
        out.append("checks_status='unchecked': no correctness check ran")
    if prog in MEASURING and not meta.get("checks"):
        out.append("no correctness check recorded (meta.json 'checks' is missing or empty)")
    out.extend(nvrtc_problems(prog, meta))
    if prog in (REMOTE_PROGRAM, AUDITOR_PROGRAM):
        if prog == REMOTE_PROGRAM and not meta.get("checks"):
            out.append("no correctness check recorded (meta.json 'checks' is missing or empty)")
        out.extend((remote_problems if prog == REMOTE_PROGRAM else auditor_problems)(run_dir, meta))
        return out
    margs = meta.get("args") or {}
    if margs.get("no_check"):
        out.append("run with --no-check (args.no_check): checks were skipped")
    if margs.get("ref_check") == "none":
        out.append("run with --ref-check none (args.ref_check): no reference check ran")
    cov = meta.get("coverage")
    if isinstance(cov, dict) and cov.get("missing"):
        out.append("requested but not measured: %s" % ", ".join(cov["missing"]))
    if prog in MEASURING:
        rows, err = read_rows(os.path.join(run_dir, "results.csv"))
        launches = None
        if err:
            if err not in out:
                out.append(err)
        elif not data_rows(rows):
            out.append("results.csv has no data row")
        if prog == "detect":
            out.extend(route_identity(meta, rows if not err else None)[1])
        if prog == "latency":
            lrows, lerr = read_rows(os.path.join(run_dir, "launches.csv"))
            if lerr:
                if lerr not in out:
                    out.append(lerr)
            else:
                launches = lrows
                orphans = sorted({str(r.get("launch")) for r in rows} - {str(r.get("launch")) for r in lrows})
                if orphans:
                    out.append("launches.csv lacks launch(es) %s of results.csv" % ", ".join(orphans[:5]))
                bad = [str(r.get("launch")) for r in lrows if r.get("ref_checked") == "1" and r.get("ref_ok") != "1"]
                if bad:
                    out.append("reference check failed or missing in launches.csv (launch %s)" % ", ".join(bad[:5]))
                from . import latency
                chk = latency.read_check(lrows, rows)
                rej = sorted(chk["rejected"].items(), key=lambda kv: _sortnum(kv[0]))
                if rej:
                    out.append("%d launch(es) with an unusable timer record, their reads are not evidence: %s"
                               % (len(rej), "; ".join("launch %s: %s" % kv for kv in rej[:5])))
                if chk["invalid"]:
                    out.append("%d read row(s) of results.csv are not evidence: %s"
                               % (len(chk["invalid"]), "; ".join("row %d (launch %s): %s" % x
                                                                  for x in chk["invalid"][:5])))
                if (meta.get("args") or {}).get("ref_check", "first") != "none":
                    checked = {"%s/%s" % (r.get("route"), _size(r.get("size_bytes")))
                               for r in lrows if r.get("ref_checked") == "1" and r.get("ref_ok") == "1"}
                    req = (cov.get("requested") or []) if isinstance(cov, dict) else []
                    nochk = [x for x in req if x not in checked]
                    if nochk:
                        out.append("no passed reference check in launches.csv for %s" % ", ".join(nochk))
        if not isinstance(cov, dict) or not isinstance(cov.get("requested"), list) \
                or not isinstance(cov.get("rows"), dict):
            out.append("no coverage record in meta.json")
        elif not err:
            got = raw_counts(prog, rows, launches, meta)
            if prog == "throughput":
                from . import throughput
                bad = set()
                for r in data_rows(rows):
                    timed = r.get("route") == "cpu" or r.get("hold_ok") == "1"
                    if timed and not (r.get("config_check") == "passed"
                                      and throughput.config_passed(r, meta.get("checks"))):
                        bad.add("cpu/%s/G=%s" % (_size(r.get("size_bytes")), r.get("group"))
                                if r.get("route") == "cpu" else
                                "%s/%s/c=%s" % (r.get("route"), _size(r.get("size_bytes")), r.get("chains")))
                bad = sorted(bad)
                if bad:
                    out.append("timed rows without a passed check of their own configuration (route, size, chains, "
                               "rounds, fan-out): %s (diagnostic, not evidence)" % ", ".join(bad[:8]))
            out.extend(batched_row_problems(prog, rows, meta))
            if prog == "detect":
                out.extend(peer_route_problems(meta, rows))
                out.extend(regen_route_problems(meta, rows))
                out.extend(count_problems(meta, rows))
            if prog in BATCHED_PROGRAMS:
                from . import support as _sup
                prod = _sup.is_production(meta) if production is None else production
                out.extend(grid_problems(prog, meta, prod))
                out.extend(_geometry_problems(prog, rows, meta))
                out.extend(_observation_problems(prog, rows, meta))
                out.extend(pool_problems(meta, prod))
                out.extend(_binding_problems(prog, rows, meta))
            miss = [x for x in cov["requested"] if not got.get(x)]
            if miss:
                out.append("results.csv has no valid row for: %s" % ", ".join(miss[:8]))
            diff = ["%s (%d rows, the run recorded %s)" % (k, got.get(k, 0), cov["rows"].get(k, 0))
                    for k in sorted(set(got) | set(cov["rows"])) if got.get(k, 0) != cov["rows"].get(k, 0)]
            if diff:
                out.append("results.csv differs from what the run recorded: %s" % "; ".join(diff[:5]))
            from . import support
            _, sprobs = support.evaluate(prog, meta, got, requested=cov["requested"], production=production)
            out.extend(sprobs)
    elif prog == "selfcheck":
        res = meta.get("results")
        if not res:
            out.append("selfcheck recorded no results")
        elif any(isinstance(r, dict) and r.get("ok") is False for r in res):
            out.append("a selfcheck result is not ok")
    elif prog == "pinprobe":
        if meta.get("pinned_ok") is not True:
            out.append("pinned_ok=%r" % meta.get("pinned_ok"))
        if not isinstance((meta.get("region") or {}).get("bytes"), int):
            out.append("no allocated size recorded (region.bytes)")
    return out


def variant_matches(meta, want):
    args = meta.get("args") or {}
    if meta.get("program") == "detect":
        route, _ = route_identity(meta)
        if route is None or route != want.get("slow_route", "host"):
            return False
        want = {k: v for k, v in want.items() if k != "slow_route"}
    if meta.get("program") == REMOTE_PROGRAM:
        route, _ = route_identity(meta)
        if route is None or route != want.get("slow_route", "host"):
            return False
        want = {k: v for k, v in want.items() if k != "slow_route"}
    return all(args.get(k) == v for k, v in want.items())


def variant_row_problems(run_dir, want):
    rows, err = read_rows(os.path.join(run_dir, "results.csv"))
    if err:
        return None
    bad = sorted({"%s=%s" % (k, r.get(k)) for r in rows for k, v in want.items()
                  if not isinstance(v, (list, dict)) and k in r and str(r.get(k)) != str(v)})
    if not bad:
        return None
    return "raw rows are not the promised variant %s: %s" % (
        ", ".join("%s=%s" % kv for kv in sorted(want.items())), ", ".join(bad[:6]))


def identity_problems(meta, job, cluster):
    env = ((meta or {}).get("host") or {}).get("env") if isinstance(meta, dict) else None
    env = env if isinstance(env, dict) else {}
    out = []
    if str(env.get("SLURM_JOB_ID", "")) != str(job):
        out.append("recorded job %r, not %s" % (env.get("SLURM_JOB_ID"), job))
    if not cluster or env.get("SLURM_CLUSTER_NAME") != cluster:
        out.append("recorded cluster %r, not the manifest's %r" % (env.get("SLURM_CLUSTER_NAME"), cluster))
    return out


def job_members(out_root, job, cluster):
    mine, foreign = [], []
    for d in job_dirs(out_root, job):
        meta, err = read_meta(os.path.join(out_root, d))
        why = [err] if meta is None else identity_problems(meta, job, cluster)
        (foreign.append((d, "; ".join(why))) if why else mine.append(d))
    return mine, foreign


def report_candidates(out_root, job):
    pat = os.path.join(out_root, "smoke-report-j%s" % job)
    out = [pat + ".json"] if os.path.isfile(pat + ".json") else []
    for p in sorted(glob.glob(pat + "-*.json")):
        if p[len(pat) + 1:-len(".json")].isdigit():
            out.append(p)
    return out


def report_identity_problems(rep, job, cluster):
    b = rep.get("binding") if isinstance(rep, dict) else None
    b = b if isinstance(b, dict) else {}
    out = []
    if str((rep or {}).get("job")) != str(job):
        out.append("report of job %r, not %s" % ((rep or {}).get("job"), job))
    if not cluster or b.get("cluster") != cluster:
        out.append("binding cluster %r, not the manifest's %r" % (b.get("cluster"), cluster))
    return out


def job_files(out_root, job, cluster):
    mine, foreign = job_members(out_root, job, cluster)
    keep, left = list(mine), list(foreign)
    for p in report_candidates(out_root, job):
        rel = os.path.relpath(p, out_root)
        try:
            with open(p) as f:
                rep = json.load(f)
        except (OSError, ValueError) as e:
            left.append((rel, "unreadable (%s)" % e))
            continue
        why = report_identity_problems(rep, job, cluster)
        (left.append((rel, "; ".join(why))) if why else keep.append(rel))
    for p in sorted(glob.glob(os.path.join(out_root, "nonce-ranges", "j%s-k*.json" % job))):
        rel = os.path.relpath(p, out_root)
        try:
            with open(p) as f:
                rec = json.load(f)
        except (OSError, ValueError) as e:
            left.append((rel, "unreadable (%s)" % e))
            continue
        ok = isinstance(rec, dict) and str(rec.get("job")) == str(job) and cluster and rec.get("cluster") == cluster
        (keep.append(rel) if ok else left.append((rel, "recorded job %r, cluster %r" % (
            (rec or {}).get("job") if isinstance(rec, dict) else None,
            rec.get("cluster") if isinstance(rec, dict) else None))))
    return keep, left


def job_problems(out_root, name, job, cluster=None, smoke_job=None, expect=None):
    lines, ok = [], True
    variants = JOB_VARIANTS.get(name)
    if variants is None:
        return ["PROBLEM job %s %s: unknown job name" % (name, job)], False
    if not cluster:
        return ["PROBLEM job %s %s: no cluster given: the evidence of a job ID cannot be attributed"
                % (name, job)], False
    dirs, foreign = job_members(out_root, job, cluster)
    if foreign:
        ok = False
        lines.append("PROBLEM job %s %s: %d run director%s under this job ID %s not this submission's (cluster %s): "
                     "the job's evidence is ambiguous, refused; left out of the bundle: %s"
                     % (name, job, len(foreign), "y" if len(foreign) == 1 else "ies",
                        "is" if len(foreign) == 1 else "are", cluster,
                        "; ".join("%s (%s)" % x for x in foreign[:5])))
    status = {}
    for d in dirs:
        path = os.path.join(out_root, d)
        meta, _ = read_meta(path)
        probs = run_problems(path, production=(name != "smoke"))
        if name in ("remote", "remote_peer", "remote_auditor") and not (meta or {}).get("args", {}).get("loopback"):
            probs.extend(partner_problems(out_root, d, meta or {}, expect))
        if name not in ("smoke", "remote_auditor"):
            camp = (meta or {}).get("campaign") if isinstance(meta, dict) else None
            got = (camp or {}).get("smoke_job") if isinstance(camp, dict) else None
            if not smoke_job:
                probs.append("the manifest names no smoke job: the run's gate cannot be bound")
            elif str(got) != str(smoke_job):
                probs.append("gated by smoke job %r, not the manifest's smoke job %s" % (got, smoke_job))
        status[d] = (meta or {}, probs)
    for prog, want in variants:
        desc = prog + "".join(" %s=%s" % kv for kv in sorted(want.items()))
        mine = [d for d, (m, _) in status.items() if m.get("program") == prog and variant_matches(m, want)]
        if prog in BATCHED_PROGRAMS:
            for d in mine:
                vp = variant_row_problems(os.path.join(out_root, d), want)
                if vp and vp not in status[d][1]:
                    status[d][1].append(vp)
        good = [d for d in mine if not status[d][1]]
        if good:
            lines.append("OK %s: %s" % (desc, ", ".join(good)))
        else:
            ok = False
            lines.append("PROBLEM %s: no complete run directory (%d found)" % (desc, len(mine)))
    for d, (m, probs) in sorted(status.items()):
        if probs:
            lines.append("PROBLEM %s: %s" % (d, "; ".join(probs)))
    if name == "smoke":
        rep, path, err = load_report(out_root, job)
        probs = [err] if rep is None else report_problems(rep, job) + report_file_problems(out_root, rep)
        for p in report_candidates(out_root, job):
            try:
                with open(p) as f:
                    other = json.load(f)
            except (OSError, ValueError) as e:
                probs.append("%s unreadable (%s): the reports of this job ID are ambiguous" % (os.path.basename(p), e))
                continue
            why = report_identity_problems(other, job, cluster)
            if why:
                probs.append("%s is not this submission's (%s): the reports of this job ID are ambiguous"
                             % (os.path.basename(p), "; ".join(why)))
        if probs:
            ok = False
            lines.append("PROBLEM smoke report of job %s: %s" % (job, "; ".join(probs)))
        else:
            lines.append("OK smoke report of job %s: %s (PASS, files unchanged)" % (job, os.path.basename(path)))
    return lines, ok


def load_report(out_root, job):
    pat = os.path.join(out_root, "smoke-report-j%s" % job)
    cands = []
    if os.path.isfile(pat + ".json"):
        cands.append((1, pat + ".json"))
    for p in glob.glob(pat + "-*.json"):
        tail = p[len(pat) + 1:-len(".json")]
        if tail.isdigit():
            cands.append((int(tail), p))
    if not cands:
        return None, None, "no smoke report for job %s under %s" % (job, out_root)
    path = max(cands)[1]
    try:
        with open(path) as f:
            rep = json.load(f)
    except (OSError, ValueError) as e:
        return None, path, "unreadable smoke report %s (%s)" % (path, e)
    if not isinstance(rep, dict):
        return None, path, "smoke report %s is not an object" % path
    return rep, path, None


def report_problems(rep, job):
    out = []
    if rep.get("format") != REPORT_FORMAT:
        out.append("report format %r, need %d (an older report is not accepted)" % (rep.get("format"), REPORT_FORMAT))
    if str(rep.get("job")) != str(job):
        out.append("report is for job %r, not %s" % (rep.get("job"), job))
    if rep.get("full") is not True:
        out.append("diagnostic report (not every smoke program required): not a full smoke pass")
    if rep.get("fatal") is not False or rep.get("verdict") != "PASS":
        out.append("verdict %r" % rep.get("verdict"))
    items = rep.get("items")
    if not isinstance(items, list):
        out.append("no items")
        items = []
    kinds = {}
    for it in items:
        if isinstance(it, dict) and it.get("required"):
            kinds.setdefault(it.get("kind"), []).append(it.get("result"))
    for k in REQUIRED_KINDS:
        res = kinds.get(k)
        if not res:
            out.append("required item %s absent" % k)
        elif any(r != "PASS" for r in res):
            out.append("required item %s not PASS" % k)
    for k, res in kinds.items():
        if k not in REQUIRED_KINDS and any(r != "PASS" for r in res):
            out.append("required item %s not PASS" % k)
    b = rep.get("binding")
    if not isinstance(b, dict) or not b.get("code_tree_sha256"):
        out.append("no binding (code digest) in the report")
    if not isinstance(rep.get("files"), dict) or not rep.get("files"):
        out.append("no file digests in the report")
    return out


def raw_files(out_root, dirs):
    out = {}
    for d in dirs:
        meta, _ = read_meta(os.path.join(out_root, d))
        for fn in REQUIRED_FILES.get((meta or {}).get("program"), _LOGS):
            p = os.path.join(out_root, d, fn)
            if os.path.isfile(p):
                out[d + "/" + fn] = sha256_file(p)
        if (meta or {}).get("program") == REMOTE_PROGRAM and ((meta or {}).get("args") or {}).get("loopback"):
            for fn in REQUIRED_FILES[AUDITOR_PROGRAM]:
                p = os.path.join(out_root, d, "auditor", fn)
                if os.path.isfile(p):
                    out[d + "/auditor/" + fn] = sha256_file(p)
    return out


def report_file_problems(out_root, rep):
    files = rep.get("files")
    if not isinstance(files, dict) or not files:
        return ["the report records no file digests"]
    out = []
    now_dirs = job_dirs(out_root, rep.get("job"))
    if sorted(now_dirs) != sorted(rep.get("runs") or []):
        out.append("run directories of job %s changed since the report (now %d, judged %d)"
                   % (rep.get("job"), len(now_dirs), len(rep.get("runs") or [])))
    now = raw_files(out_root, now_dirs)
    for rel, digest in sorted(files.items()):
        if rel not in now:
            out.append("%s judged by the report is missing now" % rel)
        elif now[rel] != digest:
            out.append("%s changed since the report (sha256 differs)" % rel)
    for rel in sorted(set(now) - set(files)):
        out.append("%s was not judged by the report" % rel)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mcl.evidence", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--program", choices=SMOKE_PROGRAMS + BATCHED_PROGRAMS)
    p.add_argument("--job-name", choices=sorted(JOB_VARIANTS))
    p.add_argument("--job", metavar="JOBID")
    p.add_argument("--smoke-report", metavar="JOB",
                   help="instead: is the last smoke report of JOB a full pass on unchanged files?")
    p.add_argument("--cluster", default="", help="the manifest's cluster (required with --job-name "
                                                 "and --job-files)")
    p.add_argument("--smoke-job", default="", help="the manifest's smoke job (its own, or the --smoke-passed one): "
                                                   "a production job's runs must be gated by it")
    p.add_argument("--expect-route", choices=("host", "peer"), default=None,
                   help="with --job-name remote / remote_peer / remote_auditor: the route the "
                        "manifest requested; every pair's actual modes, both sides, must be this and --expect-spin")
    p.add_argument("--expect-spin", choices=("0", "1"), default=None,
                   help="the spin the manifest requested (1: both sides spin; 0: neither); needs --expect-route")
    p.add_argument("--expect-peer-device", type=int, default=None,
                   help="the peer GPU the booking names (the submission scripts pass none: the job's default, 1); "
                        "checked on the peer route only")
    p.add_argument("--job-files", action="store_true",
                   help="instead: print the files of --job on --cluster that belong to it (run directories, smoke "
                        "reports, nonce-range reservations, relative to the output root), one per line; those under "
                        "the same job ID that do not ('LEFT OUT <path>: why') go to stderr")
    p.add_argument("--out-root", default=None)
    p.add_argument("dirs", nargs="*")
    a = p.parse_args(argv)
    from . import params
    out_root = a.out_root or params.DEFAULT_OUT_ROOT
    if a.job_files:
        if not a.job or not a.job.isdigit() or not a.cluster:
            p.error("--job-files needs --job <numeric id> and --cluster NAME")
        keep, left = job_files(out_root, a.job, a.cluster)
        for rel in keep:
            print(rel)
        for rel, why in left:
            print("LEFT OUT %s: %s" % (rel, why), file=sys.stderr)
        return 0
    if a.smoke_report:
        rep, path, err = load_report(out_root, a.smoke_report)
        probs = [err] if rep is None else report_problems(rep, a.smoke_report) + report_file_problems(out_root, rep)
        if probs:
            print("PROBLEM smoke report of job %s: %s" % (a.smoke_report, "; ".join(probs)))
            return 1
        print("OK smoke report of job %s: %s (PASS, files unchanged)" % (a.smoke_report, os.path.basename(path)))
        return 0
    if a.job_name:
        if not a.job or not a.job.isdigit():
            p.error("--job-name needs --job <numeric id>")
        if (a.expect_route is None) != (a.expect_spin is None):
            p.error("--expect-route and --expect-spin go together")
        expect = None if a.expect_route is None else {"route": a.expect_route, "spin": a.expect_spin == "1",
                                                      "peer_device": a.expect_peer_device}
        lines, ok = job_problems(out_root, a.job_name, a.job, cluster=a.cluster, smoke_job=a.smoke_job, expect=expect)
        print("\n".join(lines))
        return 0 if ok else 1
    if not a.program or not a.dirs:
        p.error("--job-name and --job, --program and run directories, or --smoke-report JOB")
    bad = 0
    for d in a.dirs:
        probs = run_problems(d, a.program)
        if probs:
            bad += 1
            print("PROBLEM %s: %s" % (d, "; ".join(probs)))
        else:
            print("OK %s" % d)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
