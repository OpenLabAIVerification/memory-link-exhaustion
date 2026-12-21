#!/usr/bin/env python3
"""report.py: the network-delay report. Run directories in, tables out.

Python 3.6 or later, standard library only.

  report.py RUN_DIR [RUN_DIR ...]            a run directory has rtt.csv and meta.json
  report.py RUNS_DIR --out OUT_DIR           also write OUT_DIR/report.md and OUT_DIR/report.json

The summary is recomputed from the raw rtt.csv. Per run and payload: the percentiles of the round-trip time, and the
false-alarm rates of a deadline set at the honest p99 and p99.9, in sample and out of sample.
"""
import argparse
import os
import sys

import netlib as nl


def us(ns):
    return "%d.%03d" % (ns // 1000, ns % 1000) if ns is not None else "-"


def pct(k, n):
    return "%d/%d = %.3f %%" % (k, n, 100.0 * k / n) if n else "-"


def find_runs(paths):
    runs = []
    for p in paths:
        if os.path.exists(os.path.join(p, "rtt.csv")):
            runs.append(p)
        elif os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                q = os.path.join(p, name)
                if os.path.exists(os.path.join(q, "rtt.csv")):
                    runs.append(q)
        else:
            raise SystemExit("report: %s is not a run directory and not a directory of run directories" % p)
    return runs


def load_run(path):
    rows = nl.read_rtt_csv(os.path.join(path, "rtt.csv"))
    meta = nl.read_json(os.path.join(path, "meta.json")) if os.path.exists(os.path.join(path, "meta.json")) else {}
    echo = (nl.read_json(os.path.join(path, "echo-meta.json"))
            if os.path.exists(os.path.join(path, "echo-meta.json")) else None)
    window = meta.get("window", 1000)
    summary = nl.summarize(rows, window)
    stored_p = os.path.join(path, "summary.json")
    if os.path.exists(stored_p):
        stored = nl.read_json(stored_p)
        check = "identical" if stored == summary else "DIFFERS"
    else:
        check = "no summary.json"
    aud = meta.get("auditor_node") or "unknown"
    if echo is not None and "host" in echo:
        ech = nl.node_name(echo["host"])
    elif meta.get("direction", "a2e") == "e2a":
        ech = (meta.get("peer_addr") or "unknown").rsplit(":", 1)[0] or "unknown"
    else:
        ech = (meta.get("endpoint_host") or "unknown").split(".")[0]
    notes = []
    if meta.get("n_rows") is not None and meta["n_rows"] != len(rows):
        notes.append("meta says %s rows, rtt.csv has %d" % (meta["n_rows"], len(rows)))
    if echo is not None and meta.get("n_sent") is not None and echo.get("messages_echoed") != meta["n_sent"]:
        notes.append("auditor sent %s, echo logged %s" % (meta["n_sent"], echo.get("messages_echoed")))
    if meta.get("same_node_as_echo") or (aud != "unknown" and aud == ech):
        notes.append("auditor and echo on the SAME node")
    if meta.get("status") and meta["status"] != "complete":
        notes.append("status: %s" % meta["status"])
    if echo is None:
        notes.append("no echo-meta.json")
    return {
        "run": os.path.basename(os.path.normpath(path)), "path": path, "rows": rows, "meta": meta, "echo_meta": echo,
        "summary": summary, "stored_summary_check": check, "notes": notes,
        "pair": {"mode": meta.get("mode") or "", "auditor_node": aud, "echo_node": ech,
                 "proto": meta.get("proto", "tcp"), "direction": meta.get("direction", "a2e")},
    }


def deadline_for(run):
    good = sorted((r for r in run["rows"] if r["ok"] == 1 and r["rtt_ns"] is not None), key=lambda r: r["seq"])
    out = {}
    for s in sorted(set(r["size"] for r in good)):
        out[str(s)] = nl.deadline_numbers([r["rtt_ns"] for r in good if r["size"] == s])
    out["all"] = nl.deadline_numbers([r["rtt_ns"] for r in good])
    return out


def pair_key(p):
    return (p["mode"], p["auditor_node"], p["echo_node"], p["proto"], p["direction"])


def render(runs):
    groups = {}
    for r in runs:
        groups.setdefault(pair_key(r["pair"]), []).append(r)
    md = ["# net-delay report", "",
          "Round-trip times of the auditor's messages (time.monotonic_ns() of the auditor's node only: no clock "
          "is compared across nodes), in microseconds. Percentiles: nearest rank. Runs: %d." % len(runs), ""]
    js = {"percentile_method": nl.summarize([])["percentile_method"], "pairs": []}
    for key in sorted(groups):
        mode, aud, ech, proto, direction = key
        title = "%s: auditor on %s, echo on %s (%s, %s)" % (mode or "(no mode)", aud, ech, proto.upper(),
                                                           "auditor connects" if direction == "a2e" else "echo connects")
        md += ["## " + title, "",
               "| run | payload | n | min | p1 | median | p99 | p99.9 | max |", "|---|---|---|---|---|---|---|---|---|"]
        pair_js = {"mode": mode, "auditor_node": aud, "echo_node": ech, "proto": proto, "direction": direction,
                   "runs": []}
        dls = []
        for r in groups[key]:
            per = r["summary"]["rtt_ns"]
            for k in sorted(x for x in per if x != "all") + ["all"]:
                v = per[k]
                if v["n"] == 0:
                    md.append("| %s | %s | 0 | - | - | - | - | - | - |" % (r["run"], k if k == "all" else k + " B"))
                    continue
                md.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
                    r["run"], k if k == "all" else k + " B", v["n"], us(v["min"]), us(v["p1"]), us(v["median"]),
                    us(v["p99"]), us(v["p99.9"]), us(v["max"])))
            dl = deadline_for(r)
            dls.append((r, dl))
            pair_js["runs"].append({
                "run": r["run"], "path": r["path"], "summary": r["summary"], "deadline_test": dl,
                "stored_summary_check": r["stored_summary_check"], "notes": r["notes"],
                "n_lost": r["summary"]["n_lost"], "n_ok": r["summary"]["n_ok"], "n_bad": r["summary"]["n_bad"],
                "start_utc": r["meta"].get("start_utc"), "seed": r["meta"].get("seed")})
        md += ["", "Deadline test (tau at the honest p99 / p99.9 of the RTT; false alarm = RTT > tau; "
                   "Delta = p99.9 - min):", "",
               "| run | payload | Delta | tau p99 | in sample | first->second | second->first | tau p99.9 | in sample "
               "| first->second | second->first |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r, dl in dls:
            for k in sorted(x for x in dl if x != "all") + ["all"]:
                d = dl[k]
                if d["n"] == 0:
                    continue
                cells = [r["run"], k if k == "all" else k + " B", us(d["delta_ns"])]
                for name in ("p99", "p99.9"):
                    q = d[name]
                    f2s = q.get("first_to_second")
                    s2f = q.get("second_to_first")
                    cells += [us(q["tau_ns"]), pct(*q["in_sample"]),
                              pct(*f2s["false_alarms"]) if f2s else "-", pct(*s2f["false_alarms"]) if s2f else "-"]
                md.append("| " + " | ".join(cells) + " |")
        md.append("")
        for r in groups[key]:
            sm = r["summary"]
            md.append("- %s: stored summary %s; n_lost %d (echoes never received), n_bad %d (wrong echoes), n_ok %d%s" % (
                r["run"], r["stored_summary_check"], sm["n_lost"], sm["n_bad"], sm["n_ok"],
                "; " + "; ".join(r["notes"]) if r["notes"] else ""))
        md.append("")
        js["pairs"].append(pair_js)
    return "\n".join(md) + "\n", js


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="RUN_DIR")
    ap.add_argument("--out", metavar="OUT_DIR", help="write report.md and report.json here (refuses to overwrite)")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        runs = [load_run(p) for p in find_runs(a.paths)]
    except (ValueError, IOError, OSError) as e:
        sys.stderr.write("report: %s\n" % e)
        return 2
    if not runs:
        sys.stderr.write("report: no run directory (rtt.csv) found\n")
        return 2
    md, js = render(runs)
    sys.stdout.write(md)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for name in ("report.md", "report.json"):
            if os.path.exists(os.path.join(a.out, name)):
                sys.stderr.write("report: %s/%s exists; not overwritten\n" % (a.out, name))
                return 2
        with open(os.path.join(a.out, "report.md"), "w") as f:
            f.write(md)
        nl.write_json_atomic(os.path.join(a.out, "report.json"), js)
    return 1 if any(r["stored_summary_check"] == "DIFFERS" for r in runs) else 0


if __name__ == "__main__":
    sys.exit(main())
