"""smoke_report: the gate between the smoke job and the production jobs.

Reads the run directories of one Slurm job and judges a fixed list of required items. Each item is PASS, FLAG or
MISSING, computed from the raw files; everything fails closed. The exit status is 3 if any required item is not PASS,
so the production jobs, which depend on the smoke job with afterok, do not start.

Example:  python -m mcl.smoke_report --job 123456
"""
import argparse
import json
import os
import re
import socket
import sys
import time

from . import common, evidence, latency, params, stats, throughput

EST = "ns ESTIMATE (cycles x the launch-average ns/cycle, timer overhead subtracted; not a validated per-read time)"
from .runlog import code_tree_sha256, create_unique

PROGRAMS = evidence.SMOKE_PROGRAMS
HOLD_MAX_FAIL_FRACTION = 0.05
SELFCHECK_LINES = (64, 128, 256)
SELFCHECK_MODES = ("thread", "warp")
SELFCHECK_FANOUTS = (1, 5, 33, 64)
SELFCHECK_ROUTES = ("hbm", "host", "peer")


def _env(meta):
    return ((meta.get("host") or {}).get("env") or {})


STOP_RULE = ("an optional smoke step that ended for a job-wide reason (exit status 11: "
             "a shared prerequisite failed or the teardown could not show the GPU idle or release its memory; 6, 7, 8, "
             "9; or a termination signal) stops the smoke job's GPU steps (slurm/common.sh mcl_optional); such a smoke "
             "job opens no gate: the report's required item stop/job-wide is not PASS")


def job_stops(out_root, job, metas, selected=None):
    def judged(n):
        return selected is None or n == selected
    out = []
    try:
        names = sorted(os.listdir(out_root))
    except OSError:
        names = []
    pat = re.compile(r"^smoke-stop-j%s(-\d+)?\.json$" % re.escape(str(job)))
    for name in names:
        if pat.match(name):
            try:
                with open(os.path.join(out_root, name)) as f:
                    rec = json.load(f)
                rec = rec if isinstance(rec, dict) else {}
                why, n = rec.get("stop"), rec.get("attempt")
            except (OSError, ValueError) as e:
                why, n = "unreadable (%s)" % e, None
            if n is None or not isinstance(n, int) or judged(n):
                out.append("%s: the job script stopped the job's GPU steps: %s" % (name, why))
    for d in sorted(metas):
        m = metas[d]
        n, _ = attempt_of(m)
        sf = m.get("shared_failure")
        if isinstance(sf, dict):
            out.append("%s: exit status %s, job-wide (%s%s): %s" % (
                d, sf.get("exit_status"), sf.get("kind") or "a shared prerequisite failed",
                ", FAIL CLOSED" if sf.get("fail_closed") else "", sf.get("what")))
        if not (n is None or judged(n)):
            continue
        if m.get("terminated_by_signal") is not None or isinstance(m.get("terminated_during_finalisation"), dict):
            out.append("%s: ended by a termination signal" % d)
        if m.get("status") == "running":
            out.append("%s: no final record (status 'running': the process ended without finishing its record)" % d)
    return out


def selfcheck_matrix_lacks(meta):
    ok = set()
    for r in meta.get("results") or []:
        if not isinstance(r, dict) or r.get("ok") is not True:
            continue
        if r.get("kernel") == "latency":
            ok.add(("latency", r.get("line_bytes"), r.get("route")))
        elif r.get("route") == "detect p=0.3":
            ok.add(("detect", r.get("line_bytes"), r.get("mode")))
        else:
            ok.add(("chase", r.get("line_bytes"), r.get("mode"), r.get("fanout"), r.get("route")))
    want = [("chase", b, m, nu, rt) for b in SELFCHECK_LINES for m in SELFCHECK_MODES
            for nu in SELFCHECK_FANOUTS for rt in SELFCHECK_ROUTES]
    want += [("detect", b, m) for b in SELFCHECK_LINES for m in SELFCHECK_MODES]
    want += [("latency", b, rt) for b in SELFCHECK_LINES for rt in SELFCHECK_ROUTES]
    return [w for w in want if w not in ok]


def profile_lacks(prog, meta):
    a = meta.get("args") or {}
    out = []

    def has(key, items):
        miss = [x for x in items if x not in (a.get(key) or [])]
        if miss:
            out.append("%s without %s %s" % (prog, key, ",".join(miss)))

    if prog == "chase":
        if a.get("check_cpu") is not True or a.get("no_check"):
            out.append("chase without --check-cpu")
        checks = meta.get("checks") or {}
        n_cfg = len((meta.get("plan") or {}).get("configs") or [])
        agree = [c for c in checks.values() if isinstance(c, dict) and c.get("cpu_agrees") is True]
        if n_cfg == 0 or len(agree) != n_cfg:
            out.append("chase: %d of %d configurations checked against the C CPU route" % (len(agree), n_cfg))
        has("modes", ("warp", "thread"))
        has("timings", ("service", "response"))
    elif prog == "detect":
        thr = (meta.get("plan") or {}).get("thresholds") or {}
        if "0" not in thr.values() or not any(v != "0" for v in thr.values()):
            out.append("detect without both p = 0 and p > 0")
        has("timings", ("service", "response"))
    elif prog == "latency":
        has("routes", ("hbm", "host", "peer"))
    elif prog == "throughput":
        has("routes", ("hbm", "host", "peer", "cpu"))
    elif prog == "selfcheck":
        has("routes", SELFCHECK_ROUTES)
    return out


_ATTEMPT_RE = re.compile(r"^(0|[1-9][0-9]*)$")
ATTEMPT_RULE = ("the report judges ONE attempt of the job, the latest one: its attempt number is the "
                "SLURM_RESTART_COUNT each run directory recorded in meta.json host.env (missing = 0: Slurm sets it only "
                "in a restarted job). The programs, the smoke profile, hold, timing, pinprobe, the latency and "
                "throughput items and the reference checks are judged on that attempt's directories only, never on a "
                "union of attempts. Every directory of the job (all attempts) is listed and hashed (runs, files), must "
                "record the same job, cluster, constraint, host size and code (binding/code, binding/env), and must "
                "be attributable to an attempt; a correctness check that FAILED in an earlier attempt fails the report "
                "too. An earlier attempt's incomplete or failed run does not veto a complete later attempt")


def attempt_of(meta):
    v = _env(meta).get("SLURM_RESTART_COUNT")
    if v is None:
        return 0, None
    if isinstance(v, str) and _ATTEMPT_RE.match(v):
        return int(v), None
    return None, "recorded SLURM_RESTART_COUNT %r is not a decimal attempt number" % (v,)


def correctness_failures(run_dir, meta):
    out = []
    if meta.get("status") == "check_failed":
        out.append("status 'check_failed'")
    if meta.get("checks_status") == "failed" or meta.get("checks_ok") is False:
        out.append("checks_status %r, checks_ok %r" % (meta.get("checks_status"), meta.get("checks_ok")))
    if meta.get("program") == "selfcheck":
        bad = [r for r in (meta.get("results") or []) if isinstance(r, dict) and r.get("ok") is False]
        if bad:
            out.append("%d selfcheck result(s) not ok" % len(bad))
    if meta.get("program") == "latency":
        rows, _ = evidence.read_rows(os.path.join(run_dir, "launches.csv"))
        bad = [r.get("launch") for r in rows if r.get("ref_checked") == "1" and r.get("ref_ok") == "0"]
        if bad:
            out.append("reference check failed in launch(es) %s" % ", ".join(str(x) for x in bad[:5]))
    if meta.get("program") in evidence.BATCHED_PROGRAMS:
        out.extend(persisted_check_failures(meta))
        out.extend(flushed_failures(run_dir, meta.get("program")))
    return out


def persisted_check_failures(meta):
    checks = meta.get("checks") if isinstance(meta, dict) else None
    if not isinstance(checks, dict):
        return []
    bad = sorted(k for k, v in checks.items() if v is False or (isinstance(v, dict) and v.get("ok") is False))
    if not bad:
        return []
    return ["meta.json records an explicit failed check (%s), whatever its status (%r) and checks_ok (%r)" % (
        ", ".join("checks[%r].ok = false" % k if isinstance(checks[k], dict) else "checks[%r] = false" % k
                  for k in bad[:4]), meta.get("status"), meta.get("checks_ok"))]


def flushed_failures(run_dir, prog):
    rows, _ = evidence.read_rows(os.path.join(run_dir, "results.csv"))
    bad = []
    for r in rows:
        if prog == "link":
            if r.get("verified") == "0" or (r.get("bad_lines") not in (None, "", "0") and r.get("kind") == "gather"):
                bad.append("%s %s" % (r.get("kind"), r.get("launch") or r.get("direction") or "-"))
        elif prog == "detect_batched":
            a, ref = r.get("answer"), r.get("ref_answer")
            if r.get("answer_ok") == "0" or (a and ref and a != ref):
                bad.append("launch %s (%s, p=%s)" % (r.get("launch"), r.get("mode"), r.get("p")))
    if not bad:
        return []
    return ["%d flushed row(s) record an explicit failure (results.csv: %s)" % (len(bad), "; ".join(bad[:3]))]


def _even_split_due(r, a):
    def nat(k):
        v = r.get(k)
        return int(v) if isinstance(v, str) and v.isdigit() else None
    n, w, cl, slots = nat("lines"), nat("workers_allowed"), nat("chunk_lines"), nat("slots")
    m, mp = a.get("min_piece_lines"), a.get("min_parallel_lines")
    if None in (n, w, cl, slots) or not isinstance(m, int) or not isinstance(mp, int) or m <= 0 or not cl:
        return False
    return n >= mp and n > m and w >= 2 and n <= w * cl and -(-n // cl) <= slots


def _gating_note(note, prog):
    def gnote(kind, what, result, detail):
        note(kind, what, result, detail, required=False)
        note.items[-1]["gates"] = [prog]
    return gnote


def batched_judgement(prog, meta, rows):
    from . import detect_batched, link
    a = meta.get("args") or {}
    checks = meta.get("checks") or {}
    out = []
    if prog == "link":
        if not (checks.get("bulk_content") or {}).get("ok"):
            out.append("bulk content check not passed")
        if not (checks.get("deliveries") or {}).get("ok"):
            out.append("delivery check not passed")
        out.extend(evidence.batched_row_problems(prog, rows, meta))
        try:
            _, best = link.summaries(rows)
        except (ValueError, KeyError) as e:
            return False, "the link rows cannot be summarised: %s" % e
        rate = lambda r: float(r.get("best_observed_median_lines_per_s") if r["kind"] == "gather"
                               else r.get("best_observed_median_bytes_per_s"))
        got = {}
        for r in best:
            k = (r["kind"], str(r.get("line_bytes") if r["kind"] == "gather" else r.get("direction")))
            if evidence.finite_pos(rate(r)) and (k not in got or rate(r) > rate(got[k])):
                got[k] = r
        for d in ("h2d", "d2h"):
            if ("bulk", d) not in got:
                out.append("no finite bulk %s rate" % d)
        for b in a.get("line_sizes") or []:
            if ("gather", str(b)) not in got:
                out.append("no finite gathered rate at %s B" % b)
        if 0 not in (a.get("threads") or []):
            out.append("link without --threads 0 (all workers)")
        if not any(r.get("kind") == "gather" and r.get("ring_wraps") not in (None, "", "0") for r in rows):
            out.append("no delivery wrapped the staging ring (the smoke's link needs --staging-bytes smaller than its "
                       "largest delivery)")
        lone = [r for r in rows if r.get("kind") == "gather" and _even_split_due(r, a)
                and (r.get("pieces") in (None, "", "0", "1") or r.get("workers_used") in (None, "", "0", "1"))]
        if lone:
            out.append("%d batch(es) due an even split gathered by at most one worker (e.g. N=%s, %s allowed, %s "
                       "used, %s pieces)" % (len(lone), lone[0]["lines"], lone[0].get("workers_allowed"),
                                             lone[0].get("workers_used"), lone[0].get("pieces")))

        def where(r):
            if r["kind"] == "gather":
                return ("N=%s lines, threads requested %s (0 = all), workers allowed %s, workers used %s (counted: "
                        "gathered a non-empty share), even pieces %s, chunk %s B, %s stream(s)" % (
                            r["lines"], r["at_threads_requested"], r["at_workers_allowed"], r["at_workers_used"],
                            r["at_pieces"], r["at_chunk_bytes"], r["at_streams"]))
            return "%s bytes, %s stream(s)" % (r["bytes"], r["at_streams"])
        rates = "; ".join("%s %s: %.3e %s at %s" % (k[0], k[1] + (" B" if k[0] == "gather" else ""), rate(r),
                                                     "lines/s" if k[0] == "gather" else "B/s", where(r))
                          for k, r in sorted(got.items()))
        return not out, "; ".join(out) or (
            "verified deliveries and bulk transfers in both directions; per line size / direction, the highest best "
            "observed MEDIAN over the sampled sizes and configurations of this smoke (small sizes; diagnostic, not "
            "bounds, not to be quoted): %s; %s" % (rates, ((meta.get("workers") or {}).get("scope") or {}).get(
                "scope", "CPU scope not recorded")))
    if prog == "detect_batched":
        thr = (meta.get("plan") or {}).get("thresholds") or {}
        if "0" not in thr.values() or not any(v != "0" for v in thr.values()):
            out.append("detect_batched without both p = 0 and p > 0")
        miss = [m for m in detect_batched.MODES if m not in (a.get("modes") or [])]
        if miss:
            out.append("detect_batched without modes %s" % ",".join(miss))
        bad = evidence.batched_row_problems(prog, rows, meta)
        out.extend(bad)
        if not (checks.get("placements") or {}).get("ok"):
            out.append("placement check not passed")
        honest = [r for r in rows if r.get("mode") == "honest" and detect_batched.valid_row(r)]
        if not any(r.get("timing") == "service" for r in honest) or \
                not any(r.get("timing") == "response" for r in honest):
            out.append("the honest baseline lacks a timing")
        cheats = [r for r in rows if r.get("mode") in detect_batched.CHEATERS and detect_batched.valid_row(r)]
        cyc = [r for r in rows if r.get("mode") == "gpuload_cycle" and detect_batched.valid_row(r)]
        if not cyc:
            out.append("no valid gpuload_cycle run (the like-for-like comparator)")
        return not out, "; ".join(out) or (
            "%d cheating runs and %d gpuload_cycle runs (the GPU-load cheater in the cheater's own kernel and launch "
            "path), every answer the reference; honest baseline with both timings; p in %s; %s; %s" % (
                len(cheats), len(cyc), ",".join(sorted(thr)), detect_batched.geometry_label(
                    a.get("chains", 0), a.get("rounds", 0), a.get("fanout", 0)),
                ((meta.get("workers") or {}).get("scope") or {}).get("scope", "CPU scope not recorded")))
    return False, "unknown program"


PEER_SMOKE_PROFILE = {"slow_route": "peer", "device": 0, "peer_device": 1, "size": 1 << 30, "line_bytes": 64,
                      "chains": 256, "rounds": 8, "fanout": 64, "mode": "warp", "p": ["0", "0.01", "0.1"],
                      "timings": ["service", "response"], "reps": 5, "warmup": 1, "block": 256, "seed": 1,
                      "placement_seed": 7, "order_seed": 12345}


def peer_profile_lacks(meta):
    a = meta.get("args") or {}
    return ["%s %r (the stock smoke has %r)" % (k, a.get(k), v) for k, v in PEER_SMOKE_PROFILE.items()
            if a.get(k) != v]


def peer_check_problems(meta):
    a = meta.get("args") or {}
    checks = meta.get("checks") if isinstance(meta.get("checks"), dict) else {}
    out, answers = [], set()
    for p in a.get("p") or []:
        c = checks.get(p)
        if not isinstance(c, dict):
            out.append("no reference check recorded for p = %s" % p)
            continue
        if not (c.get("ok") is True and c.get("answer_kernel_ok") is True and not c.get("chain_mismatches")
                and c.get("chains_checked")):
            out.append("the reference check of p = %s did not pass (ok %r, answer_kernel_ok %r, %s chain mismatch(es), "
                       "%s chain(s) compared)" % (p, c.get("ok"), c.get("answer_kernel_ok"),
                                                  len(c.get("chain_mismatches") or []),
                                                  len(c.get("chains_checked") or [])))
        answers.add(c.get("answer_gpu"))
    if not a.get("p"):
        out.append("no p value recorded in the arguments")
    if checks.get("answer_independent_of_p") is not True or len(answers) != 1 or None in answers:
        out.append("the answer is not shown the same at every p (answer_independent_of_p %r; %d distinct recorded "
                   "answer(s))" % (checks.get("answer_independent_of_p"), len(answers)))
    return out


def peer_cell_problems(meta, rows):
    a = meta.get("args") or {}
    out = []
    want_w, want_r = a.get("warmup"), a.get("reps")
    if not (isinstance(want_w, int) and isinstance(want_r, int)):
        return ["no warm-up / repetition count recorded in the arguments"]
    for p in a.get("p") or []:
        for t in a.get("timings") or []:
            cell = [r for r in rows if r.get("p") == p and r.get("timing") == t]
            warm = [r for r in cell if r.get("warmup") == "1"]
            meas = [r for r in cell if r.get("warmup") == "0"]
            use = [r for r in meas if (common.valid_service(r) if t == "service" else common.is_response(r))]
            if len(warm) != want_w or len(meas) != want_r or len(use) != want_r:
                out.append("p=%s/%s: %d warm-up, %d measured, %d usable launches (the profile has %d, %d, %d)" % (
                    p, t, len(warm), len(meas), len(use), want_w, want_r, want_r))
    n_want = len(a.get("p") or []) * len(a.get("timings") or []) * (want_w + want_r)
    if len(rows) != n_want:
        out.append("%d raw launches, the profile has %d" % (len(rows), n_want))
    return out


def remote_judgement(out_root, d, meta):
    from . import remote_report
    args = meta.get("args") or {}
    if not args.get("loopback"):
        return False, "not a loopback run (args.loopback is not true): the smoke job judges its own loopback step only"
    if not meta.get("gpus"):
        return False, "no GPU recorded (meta.json gpus): the loopback run must have served from a GPU"
    peer_run = args.get("slow_route") == "peer"
    if peer_run and len(meta.get("gpus") or []) != 2:
        return False, "a peer-route loopback run must record TWO GPUs (meta.json gpus has %d)" % len(meta.get("gpus") or [])
    run_dir = os.path.join(out_root, d)
    try:
        res = remote_report.analyse_pair(run_dir, os.path.join(run_dir, "auditor"), "all", 1, None)
    except Exception as e:
        return False, "the pair could not be analysed (%s: %s)" % (type(e).__name__, e)
    v = res["verification"]
    ps = sorted({r["p"] for r in res["arrivals"]}, key=float)
    bad = []
    route = [x for x in res["problems"] if x.startswith(evidence.ROUTE_CHECK)]
    if route:
        bad.append("; ".join(route))
    if [x for x in res["problems"] if x not in route]:
        bad.append("join: " + "; ".join(x for x in res["problems"] if x not in route))
    if not v["all_verified"] or v["mismatches"] or not v["answers"]:
        bad.append("%d of %d answers verified against the reference, %d mismatch(es)" % (
            v["verified"], v["answers"], v["mismatches"]))
    if not any(float(x) == 0.0 for x in ps) or not any(float(x) > 0.0 for x in ps):
        bad.append("blocks served for p = %s: need p = 0 and some p > 0" % ", ".join(ps))
    sizes = {r["size"] for r in res["pings"]}
    if not {"size_16", "size_32"} <= sizes:
        bad.append("pings of both sizes (16 B and answer-sized 32 B) missing: %s" % ", ".join(sorted(sizes)))
    if any((r.get("arrival_median_ms") or 0) <= 0 for r in res["arrivals"]):
        bad.append("an arrival time is not positive")
    if bad:
        return False, "; ".join(bad)
    allp = next(r for r in res["pings"] if r["size"] == "all")
    return True, ("%s route, spin %s; " % ("peer" if peer_run else "host", "on" if args.get("spin") else "off")
                  + "loopback through 127.0.0.1 on the compute node: %d answers joined by nonce and all %d verified against "
                  "the reference (p = %s); ping round trip median %.1f us, max %.1f us (localhost's, not a network "
                  "delay); the auditor used %.2f%% of one core" % (
                      v["answers"], v["verified"], ", ".join(ps), allp["rtt_median_us"], allp["rtt_max_us"],
                      100 * ((res.get("auditor_cpu") or {}).get("cpu_share_of_one_core") or 0)))


def peer_judgement(meta, rows):
    try:
        return _peer_judgement(meta, rows)
    except Exception as e:
        return False, "the peer run's records could not be judged (%s: %s): its gate stays closed" % (
            type(e).__name__, e)


def _peer_judgement(meta, rows):
    from . import peerobs
    a = meta.get("args") or {}
    out = list(evidence.peer_route_problems(meta, rows))
    out.extend(evidence.count_problems(meta, rows))
    lacks = peer_profile_lacks(meta)
    if lacks:
        out.append("NOT the stock smoke profile (a reduced run is a diagnostic, it does not qualify the production peer "
                   "job): %s" % "; ".join(lacks[:6]))
    out.extend(peer_check_problems(meta))
    out.extend(peer_cell_problems(meta, rows))
    if len(meta.get("gpus") or []) != 2:
        out.append("%d GPU(s) recorded, the peer route needs 2" % len(meta.get("gpus") or []))
    thr = (meta.get("plan") or {}).get("thresholds") or {}
    if "0" not in thr.values() or not any(v != "0" for v in thr.values()):
        out.append("peer detect without both p = 0 and p > 0")
    for t in ("service", "response"):
        if t not in (a.get("timings") or []):
            out.append("peer detect without timing %s" % t)
    meas = evidence.data_rows(rows)
    zero = [r for r in meas if r.get("p") is not None and _is_zero(r.get("p"))]
    pos = [r for r in meas if r.get("p") is not None and not _is_zero(r.get("p"))]
    if any(_count(r) != 0 for r in zero):
        out.append("slow reads at p = 0")
    nos = sorted({r.get("p") for r in pos if not _count(r) or _count(r) <= 0})
    if nos:
        out.append("no slow read at p = %s (the peer route was not read)" % ", ".join(nos))
    serv = [r for r in rows if r.get("timing") == "service"]
    badh = [r for r in serv if r.get("hold_ok") != "1"]
    if not serv or len(badh) > HOLD_MAX_FAIL_FRACTION * len(serv):
        out.append("%d of %d device-service launches with hold_ok = 0" % (len(badh), len(serv)))
    smi = meta.get("smi_start") if isinstance(meta.get("smi_start"), dict) else {}
    gp = {g.get("device_index"): g for g in (meta.get("gpus") or []) if isinstance(g, dict)}
    cov_text = []
    for role, prefix, dev in (("measuring GPU", "", a.get("device", 0)), ("peer GPU", "peer_", a.get("peer_device"))):
        smax = None
        try:
            from . import report
            smax = report.fl(report.smi_fields((smi.get((gp.get(dev) or {}).get("uuid")) or {})).get("sm_max_mhz"))
        except Exception:
            smax = None
        cov = peerobs.coverage(rows, prefix, smax)
        cov_text.append("%s: %s" % (role, peerobs.coverage_text(cov)))
        if not cov["complete"]:
            out.append("%s: NVML endpoints incomplete (%d of %d endpoints expected lack a field: missing observations)"
                       % (role, cov["missing"], cov["endpoints_expected"]))
        if cov["adverse"]:
            out.append("%s: %d endpoint(s) with an adverse clock-event reason (%s)" % (
                role, cov["adverse"], "; ".join(cov["adverse_rows"][:3])))
    sr = meta.get("slow_route") if isinstance(meta.get("slow_route"), dict) else {}
    obs = peerobs.idle_observation(sr.get("peer_gpu_otherwise_idle"))
    if obs["state"] == "foreign_compute_application_listed":
        out.append("foreign compute application(s) on the peer GPU: %s" % obs["text"])
    return not out, "; ".join(out) or (
        "peer route (the stock smoke profile: 1 GiB, 256 chains x 8 rounds x fan-out 64, p in %s, %d reps + %d warm-up, "
        "both timings, %d raw launches): slow lines read from device %s's memory (peer region, no host mirror), peer "
        "access enabled before any launch; the reference check passed at every p and the answer is the same at every p; "
        "slow reads zero at p = 0 and non-zero at every p > 0; NVML endpoints before the booking decision: [%s]; %s" % (
            ",".join(sorted(thr)), a.get("reps"), a.get("warmup"), len(rows), a.get("peer_device"),
            " | ".join(cov_text), obs["text"]))


REGEN_SMOKE_PROFILE = {"slow_route": "regen-pad", "device": 0, "size": 1 << 30, "line_bytes": 64, "chains": 64,
                       "rounds": 8, "fanout": 64, "mode": "warp", "p": ["0", "0.01", "0.1"],
                       "timings": ["service", "response"], "reps": 5, "warmup": 1, "block": 256, "seed": 1,
                       "placement_seed": 7, "order_seed": 12345}


def regen_profile_lacks(meta):
    a = meta.get("args") or {}
    return ["%s %r (the stock smoke has %r)" % (k, a.get(k), v) for k, v in REGEN_SMOKE_PROFILE.items()
            if a.get(k) != v]


def regen_judgement(meta, rows):
    try:
        return _regen_judgement(meta, rows)
    except Exception as e:
        return False, "the regen run's records could not be judged (%s: %s): its gate stays closed" % (
            type(e).__name__, e)


def _regen_judgement(meta, rows):
    from . import peerobs
    a = meta.get("args") or {}
    out = list(evidence.regen_route_problems(meta, rows))
    out.extend(evidence.count_problems(meta, rows))
    lacks = regen_profile_lacks(meta)
    if lacks:
        out.append("NOT the stock smoke profile (a reduced run is a diagnostic, it does not qualify the production regen "
                   "job): %s" % "; ".join(lacks[:6]))
    out.extend(peer_check_problems(meta))
    out.extend(peer_cell_problems(meta, rows))
    thr = (meta.get("plan") or {}).get("thresholds") or {}
    if "0" not in thr.values() or not any(v != "0" for v in thr.values()):
        out.append("regen detect without both p = 0 and p > 0")
    for t in ("service", "response"):
        if t not in (a.get("timings") or []):
            out.append("regen detect without timing %s" % t)
    meas = evidence.data_rows(rows)
    zero = [r for r in meas if r.get("p") is not None and _is_zero(r.get("p"))]
    pos = [r for r in meas if r.get("p") is not None and not _is_zero(r.get("p"))]
    if any(_count(r) != 0 for r in zero):
        out.append("regenerated lines at p = 0")
    nos = sorted({r.get("p") for r in pos if not _count(r) or _count(r) <= 0})
    if nos:
        out.append("no line regenerated at p = %s (the hidden share was not rebuilt)" % ", ".join(nos))
    serv = [r for r in rows if r.get("timing") == "service"]
    badh = [r for r in serv if r.get("hold_ok") != "1"]
    if not serv or len(badh) > HOLD_MAX_FAIL_FRACTION * len(serv):
        out.append("%d of %d device-service launches with hold_ok = 0" % (len(badh), len(serv)))
    smi = meta.get("smi_start") if isinstance(meta.get("smi_start"), dict) else {}
    gp = {g.get("device_index"): g for g in (meta.get("gpus") or []) if isinstance(g, dict)}
    smax = None
    try:
        from . import report
        smax = report.fl(report.smi_fields((smi.get((gp.get(a.get("device", 0)) or {}).get("uuid")) or {})).get(
            "sm_max_mhz"))
    except Exception:
        smax = None
    cov = peerobs.coverage(rows, "", smax)
    if not cov["complete"]:
        out.append("measuring GPU: NVML endpoints incomplete (%d of %d endpoints expected lack a field: missing "
                   "observations)" % (cov["missing"], cov["endpoints_expected"]))
    if cov["adverse"]:
        out.append("measuring GPU: %d endpoint(s) with an adverse clock-event reason (%s)" % (
            cov["adverse"], "; ".join(cov["adverse_rows"][:3])))
    gen = ((meta.get("slow_route") or {}).get("generator") or {}) if isinstance(meta.get("slow_route"), dict) else {}
    return not out, "; ".join(out) or (
        "regen-pad route (the stock smoke profile: 1 GiB, 64 chains x 8 rounds x fan-out 64, p in %s, %d reps + %d "
        "warm-up, both timings, %d raw launches): the hidden lines rebuilt by the kernel from the key (%s, %s rounds), "
        "one GPU, no mirror; the reference check passed at every p and the answer is the same at every p; "
        "regenerations zero at p = 0 and non-zero at every p > 0; NVML endpoints before the booking decision: "
        "[measuring GPU: %s]" % (",".join(sorted(thr)), a.get("reps"), a.get("warmup"), len(rows), gen.get("name"),
                                  gen.get("rounds"), peerobs.coverage_text(cov)))


def _count(r):
    try:
        v = float(r.get("slow_reads_total"))
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _is_zero(p):
    try:
        return float(p) == 0.0
    except (TypeError, ValueError):
        return False


def evaluate(out_root, job, programs=PROGRAMS, hbm_peak=3.35e12, quiet=False):
    dirs = evidence.job_dirs(out_root, job)
    items = []
    full = sorted(programs) == sorted(PROGRAMS)

    def note(kind, what, result, detail, required=True):
        items.append({"kind": kind, "what": what, "result": result, "required": required,
                      "detail": detail})
        if not quiet:
            print("%-7s %-8s %-17s %s: %s" % (result, "required" if required else "optional", kind,
                                              what, detail))
    note.items = items

    def judge(kind, what, ok, detail, required=True):
        note(kind, what, "PASS" if ok else "FLAG", detail, required)

    metas = {}
    for d in dirs:
        meta, err = evidence.read_meta(os.path.join(out_root, d))
        if meta is None:
            judge("run", d, False, err)
            continue
        metas[d] = meta

    attempts, unattributed = {}, []
    for d, meta in metas.items():
        n, why = attempt_of(meta)
        if n is None:
            unattributed.append((d, why))
        else:
            attempts.setdefault(n, []).append(d)
    selected = max(attempts) if attempts else None
    sel = {d: metas[d] for d in attempts.get(selected, [])}
    earlier = sorted(d for n, ds in attempts.items() if n != selected for d in ds)
    attempt_rec = {"rule": ATTEMPT_RULE, "selected": selected,
                   "attempts": {str(n): sorted(ds) for n, ds in sorted(attempts.items())},
                   "unattributed": [{"dir": d, "why": w} for d, w in sorted(unattributed)],
                   "earlier_not_judged": earlier}
    if selected is None:
        note("attempt", "-", "MISSING", "no run directory of job %s can be attributed to an attempt" % job)
    else:
        hosts = sorted({str((m.get("host") or {}).get("hostname")) for m in sel.values()})
        amb = []
        if unattributed:
            amb.append("%d run director%s not attributable to an attempt (ambiguous): %s"
                       % (len(unattributed), "y" if len(unattributed) == 1 else "ies",
                          "; ".join("%s (%s)" % x for x in sorted(unattributed)[:5])))
        if len(hosts) != 1:
            amb.append("the judged attempt's directories name %d hosts (%s)" % (len(hosts), ", ".join(hosts)))
        judge("attempt", "attempt %d" % selected, not amb, "; ".join(amb) or (
            "attempt %d judged (the latest of attempts %s; SLURM_RESTART_COUNT, missing = 0): %d run directories; "
            "earlier attempts: %d directories, listed and hashed, not judged" % (
                selected, ", ".join(str(n) for n in sorted(attempts)), len(sel), len(earlier))))
        bad, bad_opt = [], {}
        for d in sorted(set(earlier) | {x for x in sel if evidence.program_of(metas[x]) in evidence.OPTIONAL_PROGRAMS}):
            fails = correctness_failures(os.path.join(out_root, d), metas[d])
            if fails:
                why = "%s (attempt %d): %s" % (d, attempt_of(metas[d])[0], "; ".join(fails))
                prog_d = evidence.program_of(metas[d])
                if prog_d in evidence.OPTIONAL_PROGRAMS:
                    bad_opt.setdefault(prog_d, []).append(why)
                else:
                    bad.append(why)
        n_req = sum(1 for d in earlier if evidence.program_of(metas[d]) not in evidence.OPTIONAL_PROGRAMS)
        judge("attempt", "earlier attempts", not bad,
              "a correctness check failed in an earlier attempt: %s" % "; ".join(bad[:5]) if bad else
              "no correctness failure recorded in %d director%s of earlier attempts (the optional programs' "
              "directories are judged per program: attempt/<program>)" % (n_req, "y" if n_req == 1 else "ies"))
        for prog in evidence.OPTIONAL_PROGRAMS:
            mine = [d for d in metas if evidence.program_of(metas[d]) == prog]
            if not mine:
                continue
            n_e = len(mine)
            _gating_note(note, prog)(
                "attempt/" + prog, "every attempt", "FLAG" if bad_opt.get(prog) else "PASS",
                "a correctness check of %s failed in a run of this job (vetoes %s's production jobs only): %s"
                % (prog, prog, "; ".join(bad_opt[prog][:5])) if bad_opt.get(prog) else
                "no correctness failure of %s recorded in its %d director%s of every attempt"
                % (prog, n_e, "y" if n_e == 1 else "ies"))
        for d in earlier:
            probs = evidence.run_problems(os.path.join(out_root, d))
            note("earlier/" + str(metas[d].get("program")), d, "NOTE",
                 "attempt %d, not judged: %s" % (attempt_of(metas[d])[0], "; ".join(probs) or "complete"),
                 required=False)

    by_prog = {}
    for d, meta in sel.items():
        by_prog.setdefault(evidence.program_of(meta), []).append((d, meta))

    def rows_of(d, name="results.csv"):
        rows, _ = evidence.read_rows(os.path.join(out_root, d, name))
        return rows

    for prog in programs:
        runs = by_prog.get(prog, [])
        if not runs:
            note("run/" + prog, prog, "MISSING", "no run directory of %s for job %s in attempt %s"
                 % (prog, job, selected))
            continue
        for d, _ in runs:
            probs = evidence.run_problems(os.path.join(out_root, d), prog)
            judge("run/" + prog, d, not probs, "; ".join(probs) or "complete")

    here = code_tree_sha256()
    digests = sorted({str(m.get("code_tree_sha256")) for m in metas.values()})
    judge("binding/code", "all runs", bool(metas) and digests == [here],
          "runs used %s; this code tree is %s" % (", ".join(digests) or "none", here))

    rec = {}
    for name in ("SLURM_JOB_ID", "SLURM_CLUSTER_NAME", "MCL_CONSTRAINT", "MCL_HOST_SIZE"):
        rec[name] = sorted({str(_env(m).get(name, "")) for m in metas.values()})
    env_bad = []
    if rec["SLURM_JOB_ID"] != [str(job)]:
        env_bad.append("job ids recorded %s" % rec["SLURM_JOB_ID"])
    for name in ("SLURM_CLUSTER_NAME", "MCL_CONSTRAINT", "MCL_HOST_SIZE"):
        if len(rec[name]) != 1 or not rec[name][0]:
            env_bad.append("%s recorded %s (need one value)" % (name, rec[name]))
    need = None
    if not env_bad:
        try:
            need = params.parse_size(rec["MCL_HOST_SIZE"][0])
        except Exception as e:
            env_bad.append("MCL_HOST_SIZE %r unreadable (%s)" % (rec["MCL_HOST_SIZE"][0], e))
    judge("binding/env", "all runs", bool(metas) and not env_bad,
          "; ".join(env_bad) or "job %s, cluster %s, constraint %s, host size %s" % (
              job, rec["SLURM_CLUSTER_NAME"][0], rec["MCL_CONSTRAINT"][0], rec["MCL_HOST_SIZE"][0]))

    for prog in programs:
        for d, meta in by_prog.get(prog, []):
            lacks = profile_lacks(prog, meta)
            if prog in ("chase", "detect", "latency", "throughput", "selfcheck"):
                judge("profile", d, not lacks, "; ".join(lacks) or "smoke profile")

    for d, meta in by_prog.get("selfcheck", []):
        got = set(meta.get("routes_checked") or [])
        miss = [r for r in SELFCHECK_ROUTES if r not in got]
        if miss:
            note("selfcheck/routes", d, "MISSING", "kernels not checked on: %s (peer needs 2 GPUs)" % ", ".join(miss))
        else:
            judge("selfcheck/routes", d, True, "hbm, host, peer checked")
        lacks = selfcheck_matrix_lacks(meta)
        judge("selfcheck/matrix", d, not lacks,
              "full matrix passed" if not lacks else "%d checks missing or failed, e.g. %s" % (
                  len(lacks), ", ".join("/".join(str(x) for x in w) for w in lacks[:4])))
        h = meta.get("hold")
        if not isinstance(h, dict) or not isinstance(h.get("service_launches"), int):
            note("hold/selfcheck", d, "MISSING", "no hold record")
        else:
            n, k = h["service_launches"], int(h.get("hold_failures", 0))
            judge("hold/selfcheck", d, n > k and k <= HOLD_MAX_FAIL_FRACTION * n,
                  "%d of %d device-service launches with hold_ok = 0" % (k, n))
        for key, rep in (meta.get("kernels") or {}).items():
            for mod, info in rep.items():
                for fn, at in info.get("attributes", {}).items():
                    if at.get("local_size_bytes"):
                        judge("kernel", "%s %s %s" % (key, mod, fn), False,
                              "local memory %s B per thread (register spill?)" % at["local_size_bytes"],
                              required=False)

    for prog, keys in (("chase", ("mode", "chains", "rounds", "fanout", "line_bytes")),
                       ("throughput", None), ("detect", ("p", "mode", "chains", "rounds", "fanout"))):
        for d, _ in by_prog.get(prog, []):
            rows = [r for r in rows_of(d) if r.get("route", "") != "cpu"]
            serv = [r for r in rows if r.get("timing") == "service"]
            bad = [r for r in serv if r.get("hold_ok") != "1"]
            if not serv:
                note("hold/" + prog, d, "MISSING", "no device-service launch")
            else:
                judge("hold/" + prog, d, len(serv) > len(bad) and len(bad) <= HOLD_MAX_FAIL_FRACTION * len(serv),
                      "%d of %d device-service launches with hold_ok = 0" % (len(bad), len(serv)))
            if keys is None:
                continue
            meas = evidence.data_rows(rows)
            groups = stats.group_rows(meas, keys)
            if not groups:
                note("timing/" + prog, d, "MISSING", "no measured rows")
                continue
            lacking = []
            for k, grp in sorted(groups.items()):
                vs = [r for r in grp if common.valid_service(r)]
                rs = [r for r in grp if common.is_response(r)]
                if not vs or not rs:
                    lacking.append("%s (valid service %d, response %d)" % ("/".join(k), len(vs), len(rs)))
            judge("timing/" + prog, d, not lacking,
                  "every configuration has both timings" if not lacking else "lacking: " + "; ".join(lacking))

    probed = None
    if "pinprobe" in programs:
        runs = by_prog.get("pinprobe", [])
        good = [(d, m) for d, m in runs if m.get("pinned_ok") is True and m.get("status") == "ok"
                and isinstance((m.get("region") or {}).get("bytes"), int)]
        if good:
            d, m = max(good, key=lambda x: x[1]["region"]["bytes"])
            probed = m["region"]["bytes"]
            judge("pinprobe", d, need is not None and probed >= need,
                  "pinned and mapped %d bytes; the campaign's recorded host size is %s bytes" % (probed, need))
        elif runs:
            fails = [f for _, m in runs for f in (m.get("host_alloc_failures") or [])]
            judge("pinprobe", runs[0][0], False, "pinned allocation failed: %s" % (fails[:1] or "see meta.json"))
        else:
            note("pinprobe", "-", "MISSING", "no pinprobe run")

    for d, _ in by_prog.get("latency", []):
        req, unchecked = evidence.latency_unchecked(os.path.join(out_root, d))
        if req is None:
            note("latency/refcheck", d, "MISSING", unchecked)
        elif not req:
            note("latency/refcheck", d, "MISSING", "no requested route/size recorded")
        else:
            judge("latency/refcheck", d, not unchecked,
                  "no passed reference check for: %s" % ", ".join(unchecked) if unchecked
                  else "a passed reference check for each of %s" % ", ".join(req))

    for d, _ in by_prog.get("latency", []):
        try:
            table, _ = latency.summaries(rows_of(d), rows_of(d, "launches.csv"))
        except ValueError as e:
            judge("latency/hbm", d, False, "the latency rows cannot be summarised: %s" % e)
            continue
        by = {}
        for r in table:
            if r.get("value") == "ns_net":
                by[(r.get("route"), r.get("size_bytes"))] = evidence.finite_pos(r.get("median"))
        sizes = sorted({s for _, s in by if s and str(s).isdigit()}, key=int)
        if not sizes:
            for route in ("hbm", "host", "peer"):
                note("latency/" + route, d, "MISSING", "no latency rows")
        for size in sizes:
            hs = params.fmt_size(int(size))
            h = by.get(("hbm", size))
            if h is None:
                note("latency/hbm", "%s %s" % (d, hs), "MISSING", "no finite hbm median")
            else:
                judge("latency/hbm", "%s %s" % (d, hs), 100 <= h <= 2000,
                      "median ns_net %.1f %s (expect 100..2000)" % (h, EST))
            for route in ("host", "peer"):
                med = by.get((route, size))
                if med is None:
                    note("latency/" + route, "%s %s" % (d, hs), "MISSING", "route %s: no finite median" % route)
                elif h is None:
                    note("latency/" + route, "%s %s" % (d, hs), "MISSING", "no hbm median to compare with")
                else:
                    judge("latency/" + route, "%s %s" % (d, hs), med > h,
                          "median ns_net %s %.1f vs hbm %.1f, %s" % (route, med, h, EST))

    for d, tmeta in by_prog.get("throughput", []):
        _, best = throughput.summaries(rows_of(d), tmeta.get("checks") or {})
        routes = {}
        for r in best:
            if evidence.finite_pos(r.get("best_observed_median_logical_lines_per_s")):
                routes[r.get("route")] = r
        miss = [r for r in ("hbm", "host", "peer", "cpu") if r not in routes]
        if miss:
            note("throughput/routes", d, "MISSING", "no finite rate for: %s" % ", ".join(miss))
        else:
            judge("throughput/routes", d, True, "hbm, host, peer, cpu measured")
        h = routes.get("hbm")
        bps = evidence.finite_pos(h.get("best_observed_median_logical_bytes_per_s")) if h else None
        if bps is None:
            note("throughput/hbm", d, "MISSING", "no finite HBM logical bytes/s")
        else:
            judge("throughput/hbm", d, bps < hbm_peak, "%.3e logical B/s (vendor peak %.3e)" % (bps, hbm_peak))

    switch = sorted({str(_env(m).get("MCL_SMOKE_BATCHED", "")) for m in sel.values()})
    batched_off = switch == ["0"]
    recorded_vals = [v for v in switch if v != ""]
    switch_bad = []
    if "0" in switch and len(switch) > 1:
        switch_bad.append("the runs of this attempt record different values (%s): the switch is contradictory"
                          % ", ".join(repr(v) for v in switch))
    if any(v not in ("0", "1") for v in recorded_vals):
        switch_bad.append("a recorded value is neither 0 nor 1 (%s)" % ", ".join(
            repr(v) for v in recorded_vals if v not in ("0", "1")))
    switch_closed = batched_off or bool(switch_bad)

    def closed_why():
        return ("the smoke switch MCL_SMOKE_BATCHED is %s, which has precedence over any positive batched item: this "
                "smoke job cannot gate the batched jobs open" % ("recorded as 0 (off)" if batched_off and not switch_bad
                                                                  else "; ".join(switch_bad)))

    for prog in evidence.BATCHED_PROGRAMS:
        if prog not in by_prog:
            continue
        gnote = _gating_note(note, prog)
        for d, bmeta in by_prog[prog]:
            probs = evidence.run_problems(os.path.join(out_root, d), prog)
            closed = switch_closed
            gnote("run/" + prog, d, "PASS" if not probs and not closed else "FLAG",
                  "; ".join(probs + ([closed_why()] if closed else [])) or "complete")
            ok_b, detail = batched_judgement(prog, bmeta, rows_of(d))
            gnote("batched/" + prog, d, "PASS" if ok_b and not closed else "FLAG",
                  detail if not closed else "%s; %s" % (closed_why(), detail))
            sp = evidence.pool_problems(bmeta)
            w = bmeta.get("workers") if isinstance(bmeta.get("workers"), dict) else {}
            gnote("scope/" + prog, d, "PASS" if not sp and not closed else "FLAG",
                  "; ".join(sp + ([closed_why()] if closed else [])) or "%s; pool %s workers, %s "
                  "pinned; the job requested %s CPUs (SLURM_CPUS_PER_TASK)" % (
                      (w.get("scope") or {}).get("scope"), (w.get("pool") or {}).get("workers"),
                      (w.get("pool") or {}).get("pinned") if w.get("pinned_per_worker") else "none (not Linux)",
                      _env(bmeta).get("SLURM_CPUS_PER_TASK") or "-"))

    pgate = _gating_note(note, evidence.PEER_PROGRAM)
    for d, pmeta in by_prog.get(evidence.PEER_PROGRAM, []):
        try:
            probs = evidence.run_problems(os.path.join(out_root, d), "detect")
        except Exception as e:
            probs = ["the run directory could not be read (%s: %s)" % (type(e).__name__, e)]
        pgate("run/" + evidence.PEER_PROGRAM, d, "PASS" if not probs else "FLAG", "; ".join(probs) or "complete")
        ok_p, detail = peer_judgement(pmeta, rows_of(d))
        pgate("peer/" + evidence.PEER_PROGRAM, d, "PASS" if ok_p else "FLAG", detail)
    rgate = _gating_note(note, evidence.REGEN_PROGRAM)
    for d, rmeta in by_prog.get(evidence.REGEN_PROGRAM, []):
        try:
            probs = evidence.run_problems(os.path.join(out_root, d), "detect")
        except Exception as e:
            probs = ["the run directory could not be read (%s: %s)" % (type(e).__name__, e)]
        rgate("run/" + evidence.REGEN_PROGRAM, d, "PASS" if not probs else "FLAG", "; ".join(probs) or "complete")
        ok_r, detail = regen_judgement(rmeta, rows_of(d))
        rgate("regen/" + evidence.REGEN_PROGRAM, d, "PASS" if ok_r else "FLAG", detail)

    for prog_r in (evidence.REMOTE_PROGRAM, evidence.REMOTE_PEER_PROGRAM):
        rgate = _gating_note(note, prog_r)
        for d, rmeta in by_prog.get(prog_r, []):
            try:
                probs = evidence.run_problems(os.path.join(out_root, d), evidence.REMOTE_PROGRAM)
            except Exception as e:
                probs = ["the run directory could not be read (%s: %s)" % (type(e).__name__, e)]
            rgate("run/" + prog_r, d, "PASS" if not probs else "FLAG", "; ".join(probs) or "complete")
            ok_r, detail_r = remote_judgement(out_root, d, rmeta)
            rgate("remote/" + prog_r, d, "PASS" if ok_r else "FLAG", detail_r)
        if by_prog.get(prog_r):
            modes = [evidence.job_modes(m)[0].get("spin") for _, m in by_prog[prog_r]]
            for mode, word in ((False, "off"), (True, "on")):
                ran = [d for (d, _), s in zip(by_prog[prog_r], modes) if s is mode]
                note("spin/" + prog_r, "spin " + word, "PASS" if ran else "MISSING",
                     ("a smoke run with spin %s exists (%s)" % (word, ", ".join(ran[:3]))) if ran else
                     "no smoke run of %s with spin %s: the step did not run or left no run directory, so production "
                     "with spin %s is NOT gated open by this smoke job" % (prog_r, word, word),
                     required=False)
                note.items[-1]["gates"] = ["%s:spin-%s" % (prog_r, word)]

    if batched_off:
        for prog in evidence.BATCHED_PROGRAMS:
            if prog in by_prog:
                note("optional/batched", prog, "FLAG", "MCL_SMOKE_BATCHED=0 is recorded but a %s run exists: the "
                     "record contradicts the directories; the items that gate %s are FLAG, not PASS" % (prog, prog),
                     required=False)
            else:
                _gating_note(note, prog)("run/" + prog, "-", "MISSING",
                                         "not run: the smoke job was submitted with MCL_SMOKE_BATCHED=0 (its two "
                                         "optional batched steps switched off); %s cannot be gated open by this "
                                         "smoke job" % prog)
        note("optional/batched", "smoke job", "NOTE",
             "the two optional batched steps (link, detect_batched) were NOT run: MCL_SMOKE_BATCHED=0", required=False)
    elif switch_bad:
        note("optional/batched", "smoke job", "FLAG", closed_why(), required=False)
    optional_steps = {
        "switch": "MCL_SMOKE_BATCHED (1 = run link and detect_batched, the default; 0 = skip both)",
        "recorded_values": switch,
        "batched_steps_run": any(p in by_prog for p in evidence.BATCHED_PROGRAMS),
        "batched_switched_off": batched_off,
        "switch_contradictory_or_invalid": switch_bad,
        "link_run": "link" in by_prog, "detect_batched_run": "detect_batched" in by_prog,
        "detect_peer_run": evidence.PEER_PROGRAM in by_prog,
        "remote_loopback_run": evidence.REMOTE_PROGRAM in by_prog,
    }
    if evidence.REMOTE_PEER_PROGRAM in by_prog:
        optional_steps["remote_peer_loopback_run"] = True
    if evidence.REGEN_PROGRAM in by_prog:
        optional_steps["detect_regen_run"] = True

    stops = job_stops(out_root, job, metas, selected)
    judge(evidence.STOP_KIND, "every run of the job", not stops,
          "; ".join(stops[:10]) if stops else
          "no job-wide stop recorded (no smoke-stop record, no run with shared_failure, a termination signal or no "
          "final record)")
    if not dirs:
        note("run", "any", "MISSING", "no run directory for job %s under %s" % (job, out_root))
    if full:
        present = {i["kind"] for i in items if i["required"]}
        for k in evidence.REQUIRED_KINDS:
            if k not in present:
                note(k, "-", "MISSING", "no evidence for this required item")
    failed = [i for i in items if i["required"] and i["result"] != "PASS"]
    fatal = bool(failed) or not full
    one = lambda name: rec[name][0] if len(rec[name]) == 1 and rec[name][0] else None
    binding = {
        "code_tree_sha256": here, "run_code_digests": digests,
        "cluster": one("SLURM_CLUSTER_NAME"), "constraint": one("MCL_CONSTRAINT"),
        "binding_source": "the runs' recorded job environment (meta.json host.env)",
        "host_size_bytes_planned": need, "pinned_bytes_probed": probed,
        "nodes": sorted({str((m.get("host") or {}).get("hostname")) for m in metas.values()}),
        "gpu_names": sorted({str(g.get("name")) for m in metas.values() for g in (m.get("gpus") or [])}),
        "attempt_judged": selected,
    }
    if not full:
        verdict = "DIAGNOSTIC ONLY (reduced --programs): never a smoke pass"
    else:
        verdict = "FAIL: production jobs must not run" if fatal else "PASS"
    return {"format": evidence.REPORT_FORMAT, "job": str(job), "runs": dirs, "full": full,
            "programs_required": list(programs), "items": items, "required_not_pass": len(failed),
            "fatal": fatal, "verdict": verdict, "binding": binding, "attempt": attempt_rec,
            "optional_steps": optional_steps,
            "files": evidence.raw_files(out_root, dirs),
            "made_on": socket.gethostname()}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mcl.smoke_report", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", default=os.environ.get("SLURM_JOB_ID", ""))
    p.add_argument("--out-root", default=params.DEFAULT_OUT_ROOT)
    p.add_argument("--hbm-peak", type=float, default=3.35e12)
    p.add_argument("--programs", type=params.str_list, default=list(PROGRAMS),
                   help="programs the job must contain (default: all of the smoke job). A reduced "
                        "list makes a DIAGNOSTIC report that never passes the gate.")
    a = p.parse_args(argv)
    if not a.job or not str(a.job).isdigit():
        raise SystemExit("--job <numeric id> is required outside Slurm")
    for prog in a.programs:
        if prog not in PROGRAMS:
            raise SystemExit("unknown program %r" % prog)
    stop = os.environ.get("MCL_SMOKE_STOP", "").strip()
    if stop:
        os.makedirs(a.out_root, exist_ok=True)
        n, _ = attempt_of({"host": {"env": {k: os.environ[k] for k in ("SLURM_RESTART_COUNT",) if k in os.environ}}})
        create_unique(a.out_root, "smoke-stop-j%s" % a.job, ".json", json.dumps(
            {"job": str(a.job), "attempt": n, "stop": stop, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "rule": STOP_RULE}, indent=2) + "\n")
    report = evaluate(a.out_root, a.job, a.programs, a.hbm_peak)
    os.makedirs(a.out_root, exist_ok=True)
    out = create_unique(a.out_root, "smoke-report-j%s" % a.job, ".json", json.dumps(report, indent=2) + "\n")
    print("smoke gate: %s (%d required item(s) not PASS; attempt %s judged of %s); written %s"
          % (report["verdict"], report["required_not_pass"], report["attempt"]["selected"],
             ", ".join(sorted(report["attempt"]["attempts"], key=int)) or "none", out))
    notpass = sorted({"%s %s" % (i.get("kind"), i.get("what")) for i in report["items"]
                      if isinstance(i, dict) and not i.get("required") and i.get("gates") and i.get("result") != "PASS"})
    if notpass and report["verdict"] == "PASS":
        print("smoke gate NOTE: the verdict is PASS but %d optional item(s) that gate a production job are not PASS (%s): "
              "THE AFFECTED ROUTE'S GATE (mcl.gate --programs ...) REFUSES PRODUCTION EVEN THOUGH THE GLOBAL VERDICT IS PASS"
              % (len(notpass), "; ".join(notpass[:6])))
    return 3 if report["fatal"] else 0


if __name__ == "__main__":
    sys.exit(main())
