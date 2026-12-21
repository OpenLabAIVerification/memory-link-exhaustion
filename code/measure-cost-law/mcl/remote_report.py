"""remote_report: the offline analysis of an outside-auditor session. Standard library only.

Input: the job side (a remote run directory) and the auditor side (the session directory pi/auditor.py wrote). The two
sides are joined by nonce; the answers can be recomputed with the reference (--verify); the response times are the
auditor's own intervals.

Example:  python -m mcl.remote_report --job-run RUN_DIR --auditor SESSION_DIR --out OUT_DIR --verify all
"""
import argparse
import csv
import json
import math
import os
import random
import sys

from . import spec, stats

DEADLINE_QS = (0.5, 0.9, 0.99, 0.999, 1.0)
PING_QS = (("min", 0.0), ("median", 0.5), ("p99", 0.99), ("p99_9", 0.999), ("max", 1.0))


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    with open(path) as f:
        return json.load(f)


def scan(out_root):
    jobs, auds, problems = {}, {}, []
    if not os.path.isdir(out_root):
        return [], []

    def note_dup(kind, sid, first, second):
        problems.append("%s session id %s is recorded by two directories (%s, %s): ambiguous, neither is paired"
                        % (kind, sid, os.path.basename(first), os.path.basename(second)))

    dup = set()
    for d in sorted(os.listdir(out_root)):
        full = os.path.join(out_root, d)
        mp = os.path.join(full, "meta.json")
        if not os.path.isfile(mp):
            continue
        try:
            m = read_json(mp)
            prog = m.get("program")
        except (OSError, ValueError, AttributeError) as e:
            problems.append("%s: meta.json cannot be read (%s): the run is not in any pair" % (d, type(e).__name__))
            continue
        if prog == "remote":
            sid = (m.get("session") or {}).get("auditor_session_id") if isinstance(m.get("session"), dict) else None
            if sid:
                if ("job", sid) in dup or sid in jobs:
                    if sid in jobs:
                        note_dup("the GPU job's", sid, jobs.pop(sid), full)
                    dup.add(("job", sid))
                else:
                    jobs[sid] = full
            else:
                problems.append("%s: a remote (GPU) run that recorded no auditor session id (status %r, session %r): no "
                                "auditor connected to it, or it failed before the HELLO" % (
                                    d, m.get("status"), (m.get("session") or {}).get("status")
                                    if isinstance(m.get("session"), dict) else None))
            inner = os.path.join(full, "auditor")
            if os.path.isfile(os.path.join(inner, "meta.json")):
                try:
                    isid = read_json(os.path.join(inner, "meta.json")).get("session")
                except (OSError, ValueError, AttributeError) as e:
                    problems.append("%s/auditor: meta.json cannot be read (%s)" % (d, type(e).__name__))
                    continue
                if isid in auds:
                    note_dup("the auditor's", isid, auds.pop(isid), inner)
                    dup.add(("aud", isid))
                elif ("aud", isid) not in dup:
                    auds[isid] = inner
        elif prog == "auditor":
            sid = m.get("session")
            if sid in auds or ("aud", sid) in dup:
                if sid in auds:
                    note_dup("the auditor's", sid, auds.pop(sid), full)
                dup.add(("aud", sid))
            elif not sid:
                problems.append("%s: an auditor run that recorded no session id (status %r)" % (d, m.get("status")))
            else:
                auds[sid] = full
    dup_ids = set(s for _, s in dup)
    for s in sorted(set(jobs) - set(auds) - dup_ids):
        problems.append("%s: its auditor session %s has no auditor directory in this root (the auditor's output is "
                        "missing)" % (os.path.basename(jobs[s]), s))
    for s in sorted(set(auds) - set(jobs) - dup_ids, key=str):
        problems.append("%s: auditor session %s has no GPU-job run in this root" % (os.path.basename(auds[s]), s))
    return [(jobs[s], auds[s]) for s in sorted(jobs) if s in auds], problems


def find_pairs(out_root):
    return scan(out_root)[0]


def join(job_rows, aud_rows):
    problems = []
    a_by = {r["nonce"]: r for r in aud_rows}
    if len(a_by) != len(aud_rows):
        problems.append("a nonce occurs twice on the auditor's side")
    j_by = {r["nonce"]: r for r in job_rows}
    if len(j_by) != len(job_rows):
        problems.append("a nonce occurs twice on the job's side")
    if set(a_by) != set(j_by):
        problems.append("the nonce sets differ: auditor %d, job %d, in common %d"
                        % (len(a_by), len(j_by), len(set(a_by) & set(j_by))))
    out = []
    for n, a in a_by.items():
        j = j_by.get(n)
        if j is None:
            continue
        if any(str(a[k]) != str(j[k]) for k in ("seq", "block", "p", "answer")):
            problems.append("seq, block, p or answer differ for nonce %s" % n)
            continue
        arrival = (int(a["t_recv_ns"]) - int(a["t_send_ns"])) / 1e6
        resid = (int(j["t_sent_ns"]) - int(j["t_recv_ns"])) / 1e6
        compute = (int(j["t_done_ns"]) - int(j["t_launch_ns"])) / 1e6
        out.append({"seq": int(a["seq"]), "block": int(a["block"]), "p": a["p"], "nonce": n, "answer": a["answer"],
                    "arrival_ms": arrival, "job_residence_ms": resid, "job_compute_ms": compute,
                    "gpu_span_ms": float(j["gpu_span_ms"]) if j.get("gpu_span_ms") not in ("", None) else None,
                    "network_stack_ms": arrival - resid, "t_send_ns": int(a["t_send_ns"])})
    out.sort(key=lambda r: r["seq"])
    return out, problems


def _verify_one(args):
    seed, M, W, chains, rounds, nu, nonce_hex, answer_hex = args
    ans, _ = spec.challenge(seed, M, W, int(nonce_hex, 16), chains, rounds, nu)
    return nonce_hex, ("%016x" % ans) == answer_hex


def choose_sample(joined, n, seed=1):
    if n >= len(joined):
        return list(joined)
    rng = random.Random(seed)
    by_block = {}
    for r in joined:
        by_block.setdefault(r["block"], []).append(r)
    for rs in by_block.values():
        rng.shuffle(rs)
    order = sorted(by_block)
    rng.shuffle(order)
    out = []
    i = 0
    while len(out) < n:
        for b in order:
            if i < len(by_block[b]) and len(out) < n:
                out.append(by_block[b][i])
        i += 1
    return out


def verify(joined, jmeta, how, workers=1):
    a = jmeta["args"]
    W = a["line_bytes"] // 8
    M = jmeta["plan"]["region"]["lines_M"]
    n = len(joined) if how == "all" else int(how)
    sample = choose_sample(joined, n)
    jobs = [(a["seed"], M, W, a["chains"], a["rounds"], a["fanout"], r["nonce"], r["answer"]) for r in sample]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        with multiprocessing.Pool(workers) as pool:
            res = pool.map(_verify_one, jobs)
    else:
        res = [_verify_one(j) for j in jobs]
    ok = {n_: good for n_, good in res}
    rows = [{"nonce": r["nonce"], "block": r["block"], "p": r["p"], "verified": "yes", "equal_to_reference": ok[r["nonce"]]}
            for r in sample]
    ver = {r["nonce"] for r in sample}
    for r in joined:
        if r["nonce"] not in ver:
            rows.append({"nonce": r["nonce"], "block": r["block"], "p": r["p"], "verified": "no (not sampled)",
                         "equal_to_reference": ""})
    summary = {"answers": len(joined), "verified": len(sample), "mismatches": sum(1 for v in ok.values() if not v),
               "all_verified": len(sample) == len(joined), "how": how}
    return rows, summary


def q_of(vals, q):
    return stats.quantile(sorted(vals), q) if vals else float("nan")


def ping_table(aud_pings, label_extra=None):
    rows = []
    by = {}
    for r in aud_pings:
        by.setdefault(int(r["size"]), []).append((int(r["t_send_ns"]), int(r["rtt_ns"]) / 1e3))
    for size in sorted(by):
        rows.append(_ping_row("size_%d" % size, by[size]))
    allp = [x for v in by.values() for x in v]
    if allp:
        rows.append(_ping_row("all", sorted(allp)))
    return rows


def _ping_row(label, pts):
    pts = sorted(pts)
    vals = [v for _, v in pts]
    row = {"size": label, "n": len(vals)}
    for name, q in PING_QS:
        row["rtt_%s_us" % name] = q_of(vals, q)
    k = max(5, len(vals) // 10)
    if len(vals) >= 20:
        row["drift_last_minus_first_tenth_median_us"] = q_of(vals[-k:], 0.5) - q_of(vals[:k], 0.5)
        t0 = pts[0][0]
        xs = [(t - t0) / 6e10 for t, _ in pts]
        mx, my = sum(xs) / len(xs), sum(vals) / len(vals)
        sxx = sum((x - mx) ** 2 for x in xs)
        row["drift_slope_us_per_minute"] = (sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / sxx) if sxx > 0 else 0.0
    else:
        row["drift_last_minus_first_tenth_median_us"] = ""
        row["drift_slope_us_per_minute"] = ""
    row["span_min_to_max_us"] = max(vals) - min(vals) if vals else ""
    return row


def arrival_table(joined, ver_map):
    rows = []
    for p in sorted({r["p"] for r in joined}, key=float):
        sel = [r for r in joined if r["p"] == p]
        row = {"p": p, "n": len(sel), "n_verified_equal": sum(1 for r in sel if ver_map.get(r["nonce"]) is True),
               "n_verified_unequal": sum(1 for r in sel if ver_map.get(r["nonce"]) is False)}
        for col, key in (("arrival", "arrival_ms"), ("job_residence", "job_residence_ms"), ("network_stack", "network_stack_ms"),
                         ("gpu_span", "gpu_span_ms")):
            vals = [r[key] for r in sel if r[key] is not None]
            row.update({"%s_%s_ms" % (col, nm): q_of(vals, q) for nm, q in
                        (("min", 0.0), ("median", 0.5), ("p99", 0.99), ("max", 1.0))})
        rows.append(row)
    return rows


def calibration_split(joined):
    blocks = sorted({r["block"] for r in joined if float(r["p"]) == 0.0}, key=lambda b: min(
        r["t_send_ns"] for r in joined if r["block"] == b))
    cal = set(blocks[0::2])
    held = set(blocks[1::2])
    return cal, held


def deadline_table(joined, pings_answer_us):
    cal_blocks, held_blocks = calibration_split(joined)
    base_cal = [r["arrival_ms"] for r in joined if float(r["p"]) == 0.0 and r["block"] in cal_blocks]
    base_held = [r["arrival_ms"] for r in joined if float(r["p"]) == 0.0 and r["block"] in held_blocks]
    rows = []
    if not base_cal or not base_held:
        return rows, {"calibration_n": len(base_cal), "held_out_n": len(base_held),
                      "note": "need at least two p = 0 blocks: no deadline test"}
    for q in DEADLINE_QS:
        D = q_of(base_cal, q)
        fa = sum(1 for v in base_held if v > D)
        row = {"deadline_rule": "q=%g of the calibration p=0 arrival times" % q, "deadline_ms": D,
               "calibration_n": len(base_cal), "false_alarm_held_out_p0": fa / float(len(base_held)),
               "false_alarms_held_out": "%d/%d" % (fa, len(base_held)),
               "held_out_n": len(base_held)}
        for p in sorted({r["p"] for r in joined if float(r["p"]) > 0.0}, key=float):
            vals = [r["arrival_ms"] for r in joined if r["p"] == p]
            caught = sum(1 for v in vals if v > D)
            row["catch_p=%s" % p] = caught / float(len(vals))
            row["catches_p=%s" % p] = "%d/%d" % (caught, len(vals))
        rows.append(row)
    return rows, {"calibration_n": len(base_cal), "held_out_n": len(base_held)}


def network_share(joined, aud_pings):
    base = [r for r in joined if float(r["p"]) == 0.0]
    out = []
    if not base:
        return out
    arr = [r["arrival_ms"] for r in base]
    res = [r["job_residence_ms"] for r in base]
    net = [r["network_stack_ms"] for r in base]

    def spread(v):
        return q_of(v, 0.99) - q_of(v, 0.5)
    ans_pings = [int(r["rtt_ns"]) / 1e6 for r in aud_pings if int(r["size"]) == max(int(x["size"]) for x in aud_pings)] \
        if aud_pings else []

    def var(v):
        m = sum(v) / len(v)
        return sum((x - m) ** 2 for x in v) / (len(v) - 1) if len(v) > 1 else 0.0

    def cov(a, b):
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) - 1) if len(a) > 1 else 0.0
    va, vr, vn = var(arr), var(res), var(net)
    row = {"n_p0_answers": len(base),
           "arrival_p99_minus_median_ms": spread(arr), "arrival_max_minus_min_ms": max(arr) - min(arr),
           "job_residence_p99_minus_median_ms": spread(res), "network_stack_p99_minus_median_ms": spread(net),
           "answer_sized_ping_p99_minus_median_ms": spread(ans_pings) if ans_pings else "",
           "ping_spread_over_arrival_spread": (spread(ans_pings) / spread(arr)) if ans_pings and spread(arr) > 0 else "",
           "var_arrival_ms2": va, "var_job_residence_ms2": vr, "var_network_stack_ms2": vn,
           "cov_job_residence_network_stack_ms2": cov(res, net),
           "network_stack_variance_share": (vn / va) if va > 0 else "",
           "job_residence_variance_share": (vr / va) if va > 0 else "",
           "note": "descriptions of one run; var(arrival) = var(job) + var(net) + 2 cov, the covariance term is shown"}
    return [row]


COMPARISON_NOTE = ("compares two numbers: the median arrival shift of this p against p = 0, and the answer-sized pings' "
                   "p99.9 - median. It is NOT a verdict on a deadline: whether a deadline separates this p from honest "
                   "answers is what remote_deadline.csv counts (catches and held-out false alarms at its thresholds)")


def ping_comparison(arr_rows, ping_rows):
    pr = next((r for r in ping_rows if r["size"] == "all"), None)
    ans = [r for r in ping_rows if r["size"].startswith("size_")]
    ref = ans[-1] if ans else pr
    base = next((r for r in arr_rows if float(r["p"]) == 0.0), None)
    out = []
    for r in arr_rows:
        if float(r["p"]) == 0.0 or base is None:
            continue
        shift = r["arrival_median_ms"] - base["arrival_median_ms"]
        net = (ref["rtt_p99_9_us"] - ref["rtt_median_us"]) / 1e3 if ref else float("nan")
        out.append({"p": r["p"], "median_shift_ms": shift, "ping_p99_9_minus_median_ms": net,
                    "shift_over_ping_spread": (shift / net) if net and net > 0 else "",
                    "median_shift_vs_ping_spread": "larger" if shift > net else "not larger",
                    "note": "median shift %s the ping spread: a comparison of two numbers, not a deadline verdict"
                            % ("exceeds" if shift > net else "does not exceed")})
    return out


def _n_rows(path):
    try:
        return len(read(path))
    except OSError:
        return None


def reference_count_problems(jmeta, jrows):
    mark = "ROUTE CHECK FAILED"
    a = jmeta.get("args") or {}
    key, place = spec.data_key(a["seed"]), spec.place_key(a["placement_seed"])
    bad = []
    for r in jrows:
        M, W, nonce = int(r["lines_M"]), int(r["line_bytes"]) // 8, int(r["nonce"], 16)
        ref = sum(spec.chain_final(key, M, W, nonce, i, int(r["rounds"]), int(r["fanout"]), pkey=place,
                                   thr=spec.threshold(r["p"]))[1] for i in range(int(r["chains"])))
        if int(r["slow_reads_total"]) != ref:
            bad.append("seq %s (p=%s): recorded %s, reference %d" % (r.get("seq"), r.get("p"), r["slow_reads_total"], ref))
    out = []
    if bad:
        out.append("%s: %d timed slow-read count(s) differ from the reference at the row's nonce, placement key, geometry "
                   "and threshold: %s" % (mark, len(bad), "; ".join(bad[:4])))
    return out


def evidence_problems(job_dir, aud_dir, jmeta, ameta, arows, jrows=None, reference=False):
    out = []
    try:
        from . import evidence as ev
        jrows = jrows if jrows is not None else read(os.path.join(job_dir, "results.csv"))
        out.extend(ev.pair_mode_problems(jmeta, ameta, jrows, job_dir))
        out.extend(ev.route_count_problems(jmeta, jrows))
        out.extend(ev.booked_share_problems(jmeta))
        if reference and jrows:
            out.extend(reference_count_problems(jmeta, jrows))
        sess = jmeta.get("session") or {}
        if not sess.get("auditor_session_id"):
            out.append("the job recorded no auditor session id: the pair's identity is not established")
        if jmeta.get("status") != "ok":
            out.append("the GPU job's run ended %r, not 'ok'" % (jmeta.get("status"),))
        if jmeta.get("checks_status") != "passed":
            out.append("the GPU job's correctness checks: %r, not 'passed'" % (jmeta.get("checks_status"),))
        ch = jmeta.get("checks")
        if not ch:
            out.append("no correctness check recorded (meta.json 'checks' is missing or empty)")
        elif isinstance(ch, dict):
            notok = sorted(k for k, v in ch.items() if (isinstance(v, dict) and v.get("ok") is False) or v is False)
            if notok:
                out.append("correctness check(s) not ok: %s" % ", ".join(notok))
            missing = sorted(set((jmeta.get("args") or {}).get("p") or []) - set(ch))
            if missing:
                out.append("no reference check for share(s) %s" % ", ".join(str(x) for x in missing))
        else:
            out.append("the GPU job's 'checks' record is not a table of per-share checks (%s)" % type(ch).__name__)
        if sess.get("status") != "ok":
            out.append("the GPU job's session ended %r (%s)" % (sess.get("status"), "; ".join(
                str(x) for x in (sess.get("problems") or [])[:3]) or "no reason recorded"))
        elif sess.get("problems"):
            out.append("the GPU job's session recorded problems: %s" % "; ".join(str(x) for x in sess["problems"][:3]))
        if sess.get("short_of_plan"):
            out.append("the GPU job answered fewer challenges than the auditor's plan for p = %s"
                       % ", ".join(str(x) for x in sess["short_of_plan"]))
        planned = sess.get("planned_per_p")
        if not isinstance(planned, dict) or not planned:
            out.append("no plan recorded by the GPU job (session.planned_per_p)")
        else:
            per = {}
            for r in arows:
                per[r["p"]] = per.get(r["p"], 0) + 1
            if per != dict((str(k), v) for k, v in planned.items()):
                out.append("answered challenges per share %s differ from the auditor's plan %s"
                           % (dict(sorted(per.items())), dict(sorted(planned.items()))))
        for fn, key in (("results.csv", "challenges"), ("pings.csv", "pings"), ("blocks.csv", "blocks")):
            n, want = _n_rows(os.path.join(job_dir, fn)), (sess.get("counts") or {}).get(key)
            if n != want:
                out.append("the GPU job's %s has %s rows, its session recorded %r %s" % (fn, n, want, key))
        if ameta.get("status") != "ok":
            out.append("the auditor's session ended %r (%s)" % (ameta.get("status"), "; ".join(
                str(x) for x in (ameta.get("problems") or [])[:3]) or "no reason recorded"))
        c = ameta.get("counts") or {}
        if (c.get("pings_sent") != c.get("pongs_received") or c.get("challenges_sent") != c.get("answers_received")
                or c.get("blocks_planned") != c.get("blocks_done")):
            out.append("the auditor did not complete its plan: %s" % json.dumps(c, sort_keys=True))
        for fn, key in (("pings.csv", "pongs_received"), ("challenges.csv", "answers_received"),
                        ("blocks.csv", "blocks_done")):
            n = _n_rows(os.path.join(aud_dir, fn))
            if n != c.get(key):
                out.append("the auditor's %s has %s rows, its session recorded %r %s" % (fn, n, c.get(key), key))
        if ameta.get("checks_ok") is not True:
            out.append("the auditor's own checks: %r, not passed" % (ameta.get("checks_status"),))
        if not (jmeta.get("args") or {}).get("loopback") and ameta.get("same_node_as_job") is not False:
            out.append("the auditor did not run on another node than the GPU job (same_node_as_job = %r): not an "
                       "external auditor" % (ameta.get("same_node_as_job"),))
    except Exception as e:
        out.append("the evidence checks could not be run (%s: %s)" % (type(e).__name__, e))
    return out


def mode_labels(jmeta, ameta, jrows=None, job_dir=None, expect=None):
    try:
        from . import evidence as ev
        labels, probs = ev.pair_modes(jmeta, ameta, jrows, job_dir)
        probs = list(probs)
        if expect:
            probs.extend(ev.expected_mode_problems(jmeta, ameta, expect))
    except Exception as e:
        return ({"slow_route": None, "peer_device": None, "spin_job": None, "spin_auditor": None},
                ["the pair's modes could not be decided (%s: %s)" % (type(e).__name__, e)], "modes NOT checked")
    if expect:
        booking = ("conformity to the booking CHECKED: route %s, spin %s%s, both sides" % (
            expect.get("route"), "on" if expect.get("spin") else "off",
            (", peer device %s" % expect["peer_device"]) if expect.get("peer_device") is not None
            and expect.get("route") == "peer" else ""))
    else:
        booking = ("PAIR CONSISTENCY only: the two sides agree with each other and with their own records. This does NOT "
                   "say the modes are the booked ones (a pair that is consistently off is a consistent pair); give "
                   "--expect-route and --expect-spin, or collect with the submission's manifest (slurm/collect.sh)")
    return labels, probs, booking


def analyse_pair(job_dir, aud_dir, how="24", workers=1, out=None, expect=None):
    jmeta = read_json(os.path.join(job_dir, "meta.json"))
    ameta = read_json(os.path.join(aud_dir, "meta.json"))
    problems = []
    if (jmeta.get("session") or {}).get("auditor_session_id") not in (None, ameta.get("session")):
        problems.append("the job's recorded auditor session id is not this auditor's")
    jrows = read(os.path.join(job_dir, "results.csv"))
    arows = read(os.path.join(aud_dir, "challenges.csv"))
    apings = read(os.path.join(aud_dir, "pings.csv"))
    joined, jp = join(jrows, arows)
    problems += jp
    problems += evidence_problems(job_dir, aud_dir, jmeta, ameta, arows, jrows,
                                  reference=(how == "all" and bool(jmeta["args"].get("loopback"))))
    labels, mode_extra, booking = mode_labels(jmeta, ameta, jrows, job_dir, expect)
    problems += [x for x in mode_extra if x not in problems]
    vrows, vsum = verify(joined, jmeta, how, workers) if joined and not jp else ([], {"answers": 0, "verified": 0,
                                                                                    "mismatches": 0, "all_verified": False,
                                                                                    "how": how})
    ver_map = {r["nonce"]: r["equal_to_reference"] for r in vrows if r["verified"] == "yes"}
    pt = ping_table(apings)
    at = arrival_table(joined, ver_map) if joined else []
    dt, dinfo = deadline_table(joined, None) if joined else ([], {})
    ns = network_share(joined, apings) if joined else []
    if vsum["mismatches"]:
        problems.append("%d verified answer(s) differ from the reference" % vsum["mismatches"])
    sep = ping_comparison(at, pt) if at else []
    res = {"job_run": job_dir, "auditor_dir": aud_dir, "problems": problems, "verification": vsum,
           "pings": pt, "arrivals": at, "deadline": dt, "deadline_info": dinfo, "network_share": ns, "ping_comparison": sep,
           "evidence": not problems,
           "geometry": {k: jmeta["args"].get(k) for k in ("line_bytes", "fanout", "chains", "rounds")},
           "session": ameta.get("session"), "loopback": bool(jmeta["args"].get("loopback")),
           "route": {k: labels[k] for k in ("slow_route", "peer_device", "spin_job", "spin_auditor")},
           "mode_check": booking,
           "auditor_host": (ameta.get("host") or {}).get("hostname"), "job_host": (jmeta.get("host") or {}).get("hostname"),
           "auditor_cpu": ameta.get("cpu"), "verification_rows": vrows,
           "machines": {"auditor": {"node": (ameta.get("host") or {}).get("node"),
                                    "cpu_model": (ameta.get("host") or {}).get("cpu_model"),
                                    "clocksource": ((ameta.get("host") or {}).get("clock") or {}).get("kernel_clocksource"),
                                    "same_node_as_job": ameta.get("same_node_as_job")},
                        "job": {"node": (jmeta.get("session") or {}).get("node"),
                                "cpu_model": (jmeta.get("session") or {}).get("cpu_model"),
                                "clocksource": ((jmeta.get("session") or {}).get("clock") or {}).get("kernel_clocksource"),
                                "port": (jmeta.get("session") or {}).get("port")}}}
    if out:
        write_tables(res, out)
    return res


def write_tables(res, out):
    os.makedirs(out, exist_ok=True)
    stats.write_csv(os.path.join(out, "remote_pings.csv"), res["pings"])
    stats.write_csv(os.path.join(out, "remote_arrivals.csv"), res["arrivals"])
    stats.write_csv(os.path.join(out, "remote_deadline.csv"), res["deadline"])
    stats.write_csv(os.path.join(out, "remote_network_share.csv"), res["network_share"])
    stats.write_csv(os.path.join(out, "remote_verification.csv"), res["verification_rows"])
    stats.write_csv(os.path.join(out, "remote_ping_comparison.csv"), res["ping_comparison"])
    if res["problems"]:
        with open(os.path.join(out, "remote_NOT_EVIDENCE.txt"), "w") as f:
            f.write("NOT EVIDENCE: the tables in this directory come from a pair that fails these checks:\n")
            f.write("".join("- %s\n" % x for x in res["problems"]))
    with open(os.path.join(out, "remote_report.md"), "w") as f:
        f.write(markdown(res))


def _md_table(rows, cols=None):
    if not rows:
        return "(no rows)\n"
    cols = cols or list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(("%.4g" % r[c]) if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def markdown(res):
    g = res["geometry"]
    v = res["verification"]
    s = []
    if res["problems"]:
        s.append("# NOT EVIDENCE\n\n**This pair fails the checks below. The tables are kept for diagnosis only; they are "
                 "not data to report.**\n\n" + "".join("- %s\n" % x for x in res["problems"]))
    s += ["# External-auditor session %s\n" % res["session"],
         "Job side: `%s` on %s; auditor side: `%s` on %s%s. Geometry: %s B lines, fan-out %s, %s chains, %s rounds.\n" % (
             os.path.basename(res["job_run"]), res["job_host"], os.path.basename(res["auditor_dir"]), res["auditor_host"],
             " (LOOPBACK: the auditor ran on the job's own node: the network delay measured here is localhost's, not a "
             "network's)" if res["loopback"] else "", g["line_bytes"], g["fanout"], g["chains"], g["rounds"])]
    rt = res.get("route") or {}
    lab = lambda v: "NOT RECORDED" if v is None else ("on" if v else "off")
    s.append("Slow lines: %s%s; spin: GPU job %s, auditor %s.\n" % (
        rt.get("slow_route") or "NOT RECORDED",
        (" (peer device %s)" % rt.get("peer_device")) if rt.get("peer_device") is not None else "",
        lab(rt.get("spin_job")), lab(rt.get("spin_auditor"))))
    s.append("Modes: %s.\n" % res.get("mode_check", "modes NOT checked"))
    m = res.get("machines") or {}
    for side in ("auditor", "job"):
        x = m.get(side) or {}
        s.append("%s: node %s, CPU %s, clock source %s%s.\n" % (
            "Auditor" if side == "auditor" else "GPU job", x.get("node") or "not recorded",
            x.get("cpu_model") or "not recorded", x.get("clocksource") or "not recorded",
            (", same node as the job: %s" % x.get("same_node_as_job")) if side == "auditor"
            else (", port %s" % x.get("port") if x.get("port") else "")))
    if res["problems"]:
        s.append("**PROBLEMS (the pair is not evidence): %s**\n" % "; ".join(res["problems"]))
    s.append("Answers joined by nonce: %d; verified against mcl/spec.py: %d (%s; %d mismatch(es)). %s\n" % (
        v["answers"], v["verified"], "all" if v["all_verified"] else "a sample: the others are NOT verified", v["mismatches"],
        "" if v["all_verified"] else "Unverified answers are labelled `no (not sampled)` in remote_verification.csv."))
    s.append("\n## Network delay: pings (round trip, microseconds)\n\n" + _md_table(res["pings"]))
    s.append("\n## Challenge arrival times per share p (milliseconds; auditor clock, end to end)\n\n" + _md_table(res["arrivals"]))
    s.append("\n## Deadline test (deadline at percentiles of the calibration p = 0 arrival times)\n\n"
             "Observed counts at the thresholds used (`false_alarms_held_out`, `catches_p=...`: k/n); no claim is made "
             "here that a deadline does or does not exist.\n\n" + _md_table(res["deadline"]))
    s.append("\n## The network's share of the spread (honest answers, p = 0)\n\n" + _md_table(res["network_share"]))
    s.append("\n## Median shift against the ping spread (a comparison of two numbers, NOT a deadline verdict)\n\n"
             "This table %s.\n\n" % COMPARISON_NOTE + _md_table(res["ping_comparison"]))
    c = res.get("auditor_cpu") or {}
    if c:
        s.append("\nThe auditor process used %.3f CPU seconds in %.1f s of wall time (%.2f%% of one core).\n" % (
            c.get("process_cpu_seconds", float("nan")), c.get("wall_seconds", float("nan")),
            100 * (c.get("cpu_share_of_one_core") or 0)))
    return "\n".join(s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mcl.remote_report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default="", help="find job/auditor pairs by session id under this directory")
    ap.add_argument("--job-run", default="")
    ap.add_argument("--auditor", default="", help="the auditor session directory (default: <job-run>/auditor)")
    ap.add_argument("--out", required=True, help="a NEW directory for the tables")
    ap.add_argument("--verify", default="24", help="all, or the number of answers to verify per pair (default 24)")
    ap.add_argument("--workers", type=int, default=1, help="processes for the verification")
    ap.add_argument("--expect-route", choices=("host", "peer"), default=None,
                    help="the route the booking asked for: each pair's actual modes must be it (with --expect-spin); "
                         "without it the report certifies PAIR CONSISTENCY, not conformity to a booking")
    ap.add_argument("--expect-spin", choices=("0", "1"), default=None, help="the spin the booking asked for (both sides)")
    ap.add_argument("--expect-peer-device", type=int, default=None, help="the peer GPU the booking named (peer route)")
    a = ap.parse_args(argv)
    if a.verify != "all" and not (a.verify.isdigit() and int(a.verify) >= 0):
        ap.error("--verify is all or a number")
    if (a.expect_route is None) != (a.expect_spin is None):
        ap.error("--expect-route and --expect-spin go together")
    expect = None if a.expect_route is None else {"route": a.expect_route, "spin": a.expect_spin == "1",
                                                  "peer_device": a.expect_peer_device}
    if os.path.exists(a.out):
        ap.error("--out exists: tables are written to a new directory only")
    pairs, coverage = [], []
    if a.job_run:
        pairs = [(a.job_run, a.auditor or os.path.join(a.job_run, "auditor"))]
    elif a.out_root:
        pairs, coverage = scan(a.out_root)
    if not pairs and not coverage:
        ap.error("no job/auditor pair found (give --job-run or --out-root)")
    os.makedirs(a.out)
    bad = 0
    if coverage:
        print("INCOMPLETE COVERAGE of %s: %d pair(s) found, %d problem(s) with the other records:" % (
            a.out_root, len(pairs), len(coverage)))
        for x in coverage:
            print("  - %s" % x)
        with open(os.path.join(a.out, "remote_INCOMPLETE_COVERAGE.txt"), "w") as f:
            f.write("INCOMPLETE COVERAGE: %d job/auditor pair(s) were analysed from %s (see the pair directories); these "
                    "remote/auditor records are in no pair, so the campaign is NOT complete:\n" % (len(pairs), a.out_root))
            f.write("".join("- %s\n" % x for x in coverage))
        bad += 1
    if not pairs:
        print("no job/auditor pair could be formed")
    for i, (jd, ad) in enumerate(pairs):
        sub = a.out if len(pairs) == 1 else os.path.join(a.out, "pair-%d" % (i + 1))
        res = analyse_pair(jd, ad, a.verify, a.workers, sub, expect)
        v = res["verification"]
        print("pair %d: %s + %s: %d joined, %d verified, %d mismatches, %s -> %s" % (
            i + 1, os.path.basename(jd), os.path.basename(ad), v["answers"], v["verified"], v["mismatches"],
            ("NOT EVIDENCE, problems: " + "; ".join(res["problems"])) if res["problems"] else "problems: none", sub))
        print("  modes: %s/%s, spin GPU %s auditor %s; %s" % (
            res["route"]["slow_route"], res["route"]["peer_device"], res["route"]["spin_job"], res["route"]["spin_auditor"],
            res["mode_check"]))
        if res["problems"] or v["mismatches"]:
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
