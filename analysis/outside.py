"""The outside-auditor runs: answers joined across the two machines, single answers, groups and delayed stretches.

A session is one shape in one run: the GPU side (remote-*/results.csv) and the outside auditor
(auditor-*/challenges.csv) record the same challenges, matched by nonce. Per answer:
  arrival   = auditor receive - auditor send   (the round trip on the auditor's clock)
  residence = server send - server receive     (the server's own time, on its clock)
  net       = arrival - residence              (the time spent outside the server)
  gpu span  = GPU events around the enqueued work, with no hold (server side)
The group rule splits each block of 100 answers into 100/k groups of k consecutive answers (in send order) and
compares group medians: a share is caught when every group median at that share exceeds the largest honest group
median of the session. A delayed answer has net above 3 ms; a stretch is at least 10 delayed answers with at most
5 other answers between two consecutive ones.

Usage: python3 analysis/outside.py OUT   writes groups.csv and stretches.csv for every outside-auditor run of data/.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import records  # noqa: E402

TIMINGS = ("arrival", "gpu_span", "residence")
DELAY_NS = 3_000_000
MIN_DELAYED = 10
GAP_OK = 5
BLOCK = 100
GROUP = 10


def runs(data=records.DATA):
    """The outside-auditor run folders of data/, in time order (their number in the folder name)."""
    out = [d for d in records.subdirs(data) if "-outside-auditor-" in os.path.basename(d)]
    return sorted(out, key=lambda d: int(os.path.basename(d).split("-outside-auditor-")[1].split("-")[0]))


def join(job_rows, aud_rows):
    """One dict per challenge, in seq order. Refuses (ValueError) unmatched nonces or disagreeing fields."""
    a_by = {r["nonce"]: r for r in aud_rows}
    j_by = {r["nonce"]: r for r in job_rows}
    if len(a_by) != len(aud_rows) or len(j_by) != len(job_rows) or set(a_by) != set(j_by):
        raise ValueError("the two sides do not record the same challenges")
    out = []
    for n, a in a_by.items():
        j = j_by[n]
        if any(a[k] != j[k] for k in ("seq", "block", "p", "answer")):
            raise ValueError("seq, block, p or answer differ for nonce %s" % n)
        a_send, a_recv = int(a["t_send_ns"]), int(a["t_recv_ns"])
        j_recv, j_sent = int(j["t_recv_ns"]), int(j["t_sent_ns"])
        out.append({"seq": int(a["seq"]), "block": int(a["block"]), "p": a["p"], "nonce": n,
                    "t_send_ns": a_send, "t_recv_ns": a_recv,
                    "arrival_ns": a_recv - a_send, "residence_ns": j_sent - j_recv,
                    "net_ns": (a_recv - a_send) - (j_sent - j_recv),
                    "in_raw_ns": j_recv - a_send, "out_raw_ns": a_recv - j_sent,
                    "gpu_span_ms": float(j["gpu_span_ms"])})
    out.sort(key=lambda r: r["seq"])
    return out


def sessions(folder):
    """The sessions of one run folder: dicts with shape, route, polling, session id, answers."""
    auds = {}
    for d in records.subdirs(folder, "auditor-"):
        auds[records.read_json(os.path.join(d, "meta.json"))["session"]] = d
    out = []
    for d in records.subdirs(folder, "remote-"):
        jm = records.read_json(os.path.join(d, "meta.json"))
        sid = jm["session"]["auditor_session_id"]
        ad = auds.pop(sid)
        args = jm["args"]
        ans = join(records.read_rows(os.path.join(d, "results.csv")),
                   records.read_rows(os.path.join(ad, "challenges.csv")))
        out.append({"run": os.path.basename(folder), "session": sid, "job_dir": d, "auditor_dir": ad,
                    "line_bytes": int(args["line_bytes"]), "fanout": int(args["fanout"]),
                    "route": "neighbour" if args.get("slow_route") == "peer" else "host",
                    "polling": bool(args.get("spin", False)), "answers": ans})
    if auds:
        raise ValueError("%s: auditor sessions without a GPU side: %s" % (folder, sorted(auds)))
    return out


def value_ms(r, timing):
    if timing == "arrival":
        return r["arrival_ns"] / 1e6
    if timing == "residence":
        return r["residence_ns"] / 1e6
    return r["gpu_span_ms"]


def by_share(answers, timing):
    out = {}
    for r in answers:
        out.setdefault(r["p"], []).append(value_ms(r, timing))
    return out


def shares(answers):
    return sorted({r["p"] for r in answers}, key=float)


def first_single(answers, timing):
    """The smallest tested share at which every single answer took longer than every honest answer, or None."""
    v = by_share(answers, timing)
    hmax = max(v["0"])
    for p in shares(answers):
        if float(p) > 0 and min(v[p]) > hmax:
            return p
    return None


def blocks(answers, timing):
    """The blocks of a session: block id, share, time of the first send, values in send order."""
    by = {}
    for r in answers:
        by.setdefault(r["block"], []).append(r)
    out = []
    for b, rs in sorted(by.items()):
        rs.sort(key=lambda r: r["seq"])
        if len({r["p"] for r in rs}) != 1 or len(rs) != BLOCK:
            raise ValueError("block %s is not 100 answers of one share" % b)
        out.append({"block": b, "p": rs[0]["p"], "t0": rs[0]["t_send_ns"], "values": [value_ms(r, timing) for r in rs]})
    return out


def group_medians(values, k):
    """The medians of the non-overlapping groups of k consecutive values, starting at the first."""
    if k < 1 or len(values) % k:
        raise ValueError("%d values do not split into groups of %d" % (len(values), k))
    return [records.quantile(sorted(values[i:i + k]), 0.5) for i in range(0, len(values), k)]


def evaluate(blks, k):
    """The group rule on one session and timing. Returns threshold (the largest honest group median), and per share
    p > 0: n groups, caught (groups strictly above the threshold), min and max group median; first_all_caught."""
    gm = {b["block"]: group_medians(b["values"], k) for b in blks}
    honest = [m for b in blks if float(b["p"]) == 0.0 for m in gm[b["block"]]]
    T = max(honest)
    per_p = {}
    for p in sorted({b["p"] for b in blks if float(b["p"]) > 0}, key=float):
        meds = [m for b in blks if b["p"] == p for m in gm[b["block"]]]
        per_p[p] = {"n": len(meds), "caught": sum(1 for m in meds if m > T), "min": min(meds), "max": max(meds)}
    first = next((p for p, r in per_p.items() if r["caught"] == r["n"]), None)
    return {"threshold": T, "honest_min": min(honest), "per_p": per_p, "first_all_caught": first}


def find_stretches(seqs, delayed, gap_ok=GAP_OK, min_delayed=MIN_DELAYED):
    """(first index, last index, delayed count) of each stretch: clusters of delayed answers in which two consecutive
    delayed answers are at most gap_ok other answers apart (a missing seq counts as another answer), with at least
    min_delayed delayed answers."""
    idx = [k for k, s in enumerate(delayed) if s]
    out, cur = [], []
    for k in idx:
        if cur and (seqs[k] - seqs[cur[-1]] - 1) > gap_ok:
            out.append(cur)
            cur = []
        cur.append(k)
    if cur:
        out.append(cur)
    return [(c[0], c[-1], len(c)) for c in out if len(c) >= min_delayed]


def exact_median(vals):
    """The median of integers as an exact fraction (two middle values averaged without rounding)."""
    from fractions import Fraction
    v = sorted(vals)
    n = len(v)
    return Fraction(v[n // 2]) if n % 2 else (Fraction(v[n // 2 - 1]) + Fraction(v[n // 2])) / 2


def stretches(sess):
    """The stretches of one session: start (ns after the session's first send), duration (first send to last receive),
    delayed count, the largest net time, the medians of the inbound and outbound deviations (each one-way difference
    minus its median over the session; a constant clock offset cancels)."""
    ans = sess["answers"]
    seqs = [r["seq"] for r in ans]
    slow = [r["net_ns"] > DELAY_NS for r in ans]
    mi = exact_median([r["in_raw_ns"] for r in ans])
    mo = exact_median([r["out_raw_ns"] for r in ans])
    t0 = ans[0]["t_send_ns"]
    out = []
    for i, j, n in find_stretches(seqs, slow):
        part = ans[i:j + 1]
        out.append({"run": sess["run"], "session": sess["session"], "start_seq": part[0]["seq"],
                    "end_seq": part[-1]["seq"], "start_ns": part[0]["t_send_ns"] - t0,
                    "duration_ns": part[-1]["t_recv_ns"] - part[0]["t_send_ns"], "n_answers": len(part),
                    "n_delayed": n, "max_net_ns": max(r["net_ns"] for r in part),
                    "honest_answers": sum(1 for r in part if float(r["p"]) == 0.0),
                    "median_in_dev_ns": exact_median([r["in_raw_ns"] for r in part]) - mi,
                    "median_out_dev_ns": exact_median([r["out_raw_ns"] for r in part]) - mo})
    return out


def exact(v, exp, nd):
    """The integer or fraction v divided by 10**exp, with nd decimals, rounded half to even with no floating-point
    step; a negative value keeps its sign when it rounds to zero."""
    from fractions import Fraction
    r = round(Fraction(v) * 10 ** nd / 10 ** exp)
    digits = str(abs(r)).zfill(nd + 1)
    s = digits[:-nd] + "." + digits[-nd:] if nd else digits
    return "-" + s if v < 0 else s


def direction_counts(sess, excess_ns=1_000_000):
    """Of the session's delayed answers: how many were late by more than excess_ns on the way in, on the way out."""
    ans = sess["answers"]
    mi = exact_median([r["in_raw_ns"] for r in ans])
    mo = exact_median([r["out_raw_ns"] for r in ans])
    d = [r for r in ans if r["net_ns"] > DELAY_NS]
    return {"delayed": len(d), "inbound": sum(1 for r in d if r["in_raw_ns"] - mi > excess_ns),
            "outbound": sum(1 for r in d if r["out_raw_ns"] - mo > excess_ns)}


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: python3 analysis/outside.py OUT")
    out = argv[1]
    os.makedirs(out, exist_ok=True)
    grows, srows = [], []
    for folder in runs():
        for s in sessions(folder):
            shape = "%d B x %d" % (s["line_bytes"], s["fanout"])
            for timing in ("arrival", "gpu_span"):
                for k in (1, GROUP):
                    ev = evaluate(blocks(s["answers"], timing), k)
                    for p, r in ev["per_p"].items():
                        grows.append({"run": s["run"], "shape": shape, "route": s["route"], "polling": s["polling"],
                                      "timing": timing, "k": k, "p": p, "threshold_ms": "%.12g" % ev["threshold"],
                                      "groups": r["n"], "caught": r["caught"], "min_ms": "%.12g" % r["min"],
                                      "max_ms": "%.12g" % r["max"]})
            for st in stretches(s):
                srows.append({"run": s["run"], "shape": shape, "start_seq": st["start_seq"], "end_seq": st["end_seq"],
                              "start_s": exact(st["start_ns"], 9, 3), "duration_s": exact(st["duration_ns"], 9, 3),
                              "answers": st["n_answers"], "delayed": st["n_delayed"],
                              "max_net_ms": exact(st["max_net_ns"], 6, 4),
                              "median_inbound_dev_ms": exact(st["median_in_dev_ns"], 6, 4),
                              "median_outbound_dev_ms": exact(st["median_out_dev_ns"], 6, 4)})
    for name, rows in (("groups.csv", grows), ("stretches.csv", srows)):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("wrote %d group rows and %d stretches to %s" % (len(grows), len(srows), out))


if __name__ == "__main__":
    main(sys.argv)
