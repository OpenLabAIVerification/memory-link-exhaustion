#!/usr/bin/env python3
"""Recompute the measured numbers of the paper (arXiv:2612.25954) from the records in data/.

Places: Table 2, Table 3, Section 6 and Appendix H. Each row gives the place, the quantity, the value printed in
the paper, the value computed from data/ at full precision, the computed value rounded as printed, and OK or
MISMATCH. reproduce/README.md says how each group of numbers is computed.

Usage, from the repository root (Python 3.9 or later, standard library only, no GPU, no network):
    python3 reproduce/paper_numbers.py                 # every row; exit status 0 if all are OK, 1 otherwise
    python3 reproduce/paper_numbers.py --only "Table 2"
    python3 reproduce/paper_numbers.py --csv rows.csv
"""
import argparse
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import launches as L  # noqa: E402
import link_stream as LS  # noqa: E402
import outside as O  # noqa: E402
import records as R  # noqa: E402

PLACES = ("Table 2", "Table 3", "Section 6", "Appendix H")


# ---------------------------------------------------------------------------------------------- formats

def dec(n):
    return lambda v: "{:,.{n}f}".format(v, n=n)


def pct(n):
    return lambda v: "{:.{n}f}%".format(v * 100, n=n)


def sci(n):
    def f(v):
        m, e = ("{:.{n}e}".format(v, n=n)).split("e")
        return "%se%d" % (m, int(e))
    return f


def share(p):
    return ("%g" % (float(p) * 100)) + "%"


def shares(ps):
    return ", ".join(share(p) for p in ps)


def integer(v):
    return "{:,d}".format(int(v))


def text(v):
    return str(v)


def yes(v):
    return "yes" if v else "no"


class Shown:
    """A computed value with the evidence to print in the 'computed' column."""

    def __init__(self, value, detail):
        self.value, self.detail = value, detail


def one(values):
    """The single value of a collection, or the sorted list if there is not exactly one."""
    s = set(values)
    return s.pop() if len(s) == 1 else sorted(s)


# ---------------------------------------------------------------------------------------------- records, loaded once

class Records:
    def __init__(self, data):
        self.data = data
        self._c = {}

    def get(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def folder(self, name):
        return os.path.join(self.data, name)

    def runs(self, name):
        """{(line bytes, fan-out, chains): (meta, rows)} of the run directories in a folder."""
        def load():
            out = {}
            for d in R.subdirs(self.folder(name)):
                meta, rows = L.load(d)
                a = meta["args"]
                out[(int(a["line_bytes"]), int(a["fanout"]), int(a["chains"]))] = (meta, rows)
            return out
        return self.get(("runs", name), load)

    def host(self, b, nu):
        return self.runs("2026-11-29-host-memory")[(b, nu, 1024)][1]

    def peer(self, b, nu):
        return self.runs("2026-12-01-neighbour-gpu")[(b, nu, 1024)][1]

    def regen(self, b, nu):
        return self.runs("2026-12-03-rebuild")[(b, nu, 1024)][1]

    def batched(self):
        return self.runs("2026-12-02-batched")

    def throughput(self):
        def load():
            out = {}
            for d in R.subdirs(self.folder("2026-11-29-throughput")):
                meta, rows = L.load(d)
                for route in sorted({r["route"] for r in rows}):
                    out[(route, int(meta["args"]["line_bytes"]))] = L.best_rate(meta, rows, route)
            return out
        return self.get("throughput", load)

    def host_rate(self, b):
        return self.throughput()[("host", b)][0]

    def latency(self):
        def load():
            d = R.subdirs(self.folder("2026-11-29-latency"))[0]
            return L.latency_medians(R.read_rows(os.path.join(d, "launches.csv")),
                                     R.read_rows(os.path.join(d, "results.csv")))
        return self.get("latency", load)

    def outside(self):
        def load():
            out = []
            for f in O.runs(self.data):
                ss = O.sessions(f)
                out.append({"folder": os.path.basename(f), "route": ss[0]["route"], "polling": ss[0]["polling"],
                            "sessions": {(s["line_bytes"], s["fanout"]): s for s in ss}})
            return out
        return self.get("outside", load)

    def outside_route(self, route):
        return [r for r in self.outside() if r["route"] == route]

    def link_stream(self):
        def load():
            lp, link = LS.run_dirs(self.data)
            return {"meta": R.read_json(os.path.join(lp, "meta.json")),
                    "rows": R.read_rows(os.path.join(lp, "results.csv")),
                    "stream": R.read_rows(os.path.join(lp, "stream.csv")),
                    "blocks": R.read_rows(os.path.join(lp, "blocks.csv")),
                    "link": R.read_rows(os.path.join(link, "results.csv"))}
        return self.get("link_stream", load)

    def processors(self):
        def load():
            best, metas = {}, []
            for d in R.subdirs(self.folder("2026-12-01-processors")):
                meta, rows = L.load(d)
                metas.append((meta, rows))
                best.update(L.processor_best(rows))
            return best, metas
        return self.get("processors", load)

    def chase(self):
        def load():
            best = {}
            for d in R.subdirs(self.folder("2026-11-29-response-time")):
                meta, rows = L.load(d)
                best.update(L.chase_best_response(rows, int(rows[0]["line_bytes"])))
            return best
        return self.get("chase", load)

    def cpu_ratios(self):
        def load():
            cpu, _ = self.processors()
            gpu = self.chase()
            return {k: cpu[k][0] * 1e3 / gpu[k][0] for k in cpu if k in gpu}
        return self.get("cpu_ratios", load)

    def sash(self):
        def load():
            f = self.folder("2026-12-03-sash-rebuild-benchmark")
            log = R.read_text(os.path.join(f, "regenbench.log"))
            m = re.search(r"arena ([\d.]+) GiB.*all resident: ([\d.]+) ms", log)
            rows = {}
            for ln in log.splitlines():
                mm = re.match(r"regenerate\s+([\d.]+)% of pages: butterfly\s+([\d.]+) ms \(\+\s+([\d.]+)\)", ln)
                if mm:
                    rows[float(mm.group(1)) / 100] = (float(mm.group(2)), float(mm.group(3)))
            env = dict(ln.split("=", 1) for ln in R.read_text(os.path.join(f, "job.env")).splitlines()
                       if "=" in ln and not ln.startswith("#"))
            gpu = [ln for ln in R.read_text(os.path.join(f, "gpu-before-after.txt")).splitlines() if ln.startswith("SMI=")]
            return {"arena_gib": float(m.group(1)), "resident": float(m.group(2)), "rows": rows, "env": env,
                    "smi": [ln.split(", ")[3] for ln in gpu]}
        return self.get("sash", load)


# ---------------------------------------------------------------------------------------------- the rows

ROWS = []


def row(place, quantity, printed, fmt, fn):
    ROWS.append({"place": place, "quantity": quantity, "printed": printed, "fmt": fmt, "fn": fn})


def ratio_medians(a, b):
    return R.median(a) / R.median(b)


def svc(rows, p):
    return L.cell(rows, p, "service")


def define_rows(d):  # noqa: C901 (one long list of rows, in the paper's order)

    # ------------------------------------------------------------------ helpers over the records
    def host_first(b, nu):
        return L.first_detected(d.host(b, nu), "service")

    def peer_first(b, nu):
        return L.first_detected(d.peer(b, nu), "service")

    def k_of(b, nu):
        return 1024 * 64 * nu

    def sep_ratio(b, nu):
        return d.host_rate(b) / (k_of(b, nu) / (R.median(svc(d.host(b, nu), "0")) / 1e3))

    def peer_ratio(b, nu):
        return d.throughput()[("peer", b)][0] / (k_of(b, nu) / (R.median(svc(d.peer(b, nu), "0")) / 1e3))

    def outside_main(route):
        return [r["sessions"][(64, 64)] for r in d.outside_route(route)]

    def arrival_ratio(s):
        v = O.by_share(s["answers"], "arrival")
        return R.median(v["0.01"]) / R.median(v["0"])

    def span_ratio(s):
        v = O.by_share(s["answers"], "gpu_span")
        return R.median(v["0.01"]) / R.median(v["0"])

    def group_gap(s):
        ev = O.evaluate(O.blocks(s["answers"], "arrival"), O.GROUP)
        return ev["per_p"]["0.01"]["min"] - ev["threshold"]

    def batched_rows(b, nu, chains=1024):
        return d.batched()[(b, nu, chains)][1]

    def batched_median(p, mode, b=64, nu=64):
        return R.median(L.cell(batched_rows(b, nu), p, "response", mode, batched=True))

    def stream_summary(nu, mode):
        ls = d.link_stream()
        return LS.summary(ls["rows"], nu, mode)

    def stream_first(nu):
        ls = d.link_stream()
        for mode in ("withhold:0.01", "withhold:0.1", "withhold:0.5", "withhold:1"):
            s = LS.summary(ls["rows"], nu, mode)
            if s["above_honest_max"] == s["n"]:
                return mode.split(":")[1]
        return None

    def regen_detected(b, nu):
        return L.detected_shares(d.regen(b, nu), "service")

    def tested(rows):
        return [p for p in L.shares(rows) if float(p) > 0]

    def peer_later():
        return d.outside_route("neighbour")

    def first_single(s, timing):
        return O.first_single(s["answers"], timing)

    def first_group(s, timing, k=O.GROUP):
        return O.evaluate(O.blocks(s["answers"], timing), k)["first_all_caught"]

    def detected_any(s, timing, k):
        """Shares at which the session was detected (single answers k = 1, or groups of k)."""
        if k == 1:
            v = O.by_share(s["answers"], timing)
            return [p for p in O.shares(s["answers"]) if float(p) > 0 and min(v[p]) > max(v["0"])]
        ev = O.evaluate(O.blocks(s["answers"], timing), k)
        return [p for p, r in ev["per_p"].items() if r["caught"] == r["n"]]

    def honest_block_medians(polling):
        out = []
        for r in d.outside():
            if r["polling"] != polling:
                continue
            for s in r["sessions"].values():
                out += [R.median(b["values"]) for b in O.blocks(s["answers"], "arrival") if float(b["p"]) == 0.0]
        return out

    def all_stretches():
        def load():
            out = {}
            for r in d.outside():
                out[r["folder"]] = [st for s in r["sessions"].values() for st in O.stretches(s)]
            return out
        return d.get("stretches", load)

    def earlier_runs():
        """The first five outside runs in time order."""
        return [r["folder"] for r in d.outside()[:5]]

    def later_runs():
        return [r["folder"] for r in d.outside()[5:]]

    def earlier_stretches():
        st = all_stretches()
        return [x for f in earlier_runs() for x in st[f]]

    def stretch_gaps(folders):
        """Gaps (s) between consecutive stretch starts within a session."""
        out = []
        st = all_stretches()
        for f in folders:
            by = {}
            for x in st[f]:
                by.setdefault(x["session"], []).append(x["start_ns"])
            for starts in by.values():
                out += [(b - a) / 1e9 for a, b in zip(starts, starts[1:])]
        return out

    def clocks():
        """(launches sampled, SM clocks seen, clock-event reasons seen) over every per-launch file with samples."""
        def load():
            mhz, reasons, n = set(), set(), 0
            for f in R.subdirs(d.data):
                for rd in R.subdirs(f):
                    for name in ("results.csv", "launches.csv"):
                        p = os.path.join(rd, name)
                        try:
                            rows = R.read_rows(p)
                        except FileNotFoundError:
                            continue
                        for r in rows:
                            if r.get("sm_mhz_before") not in (None, ""):
                                n += 1
                                mhz |= {r["sm_mhz_before"], r["sm_mhz_after"]}
                                reasons |= {r["clock_reasons_before"], r["clock_reasons_after"]}
            return n, mhz, reasons
        return d.get("clocks", load)

    # ================================================================== Table 2
    T = "Table 2"
    row(T, "caption: main challenge, line bytes", "64", integer, lambda: R.read_json(os.path.join(
        R.subdirs(d.folder("2026-11-29-host-memory"))[0], "meta.json"))["args"]["line_bytes"])
    row(T, "caption: main challenge, reads per round", "64", integer, lambda: R.read_json(os.path.join(
        R.subdirs(d.folder("2026-11-29-host-memory"))[0], "meta.json"))["args"]["fanout"])
    row(T, "caption: main challenge, chains", "1,024", integer, lambda: R.read_json(os.path.join(
        R.subdirs(d.folder("2026-11-29-host-memory"))[0], "meta.json"))["args"]["chains"])

    def smallest_tested_each():
        mins = set()
        mins.add(min(float(p) for p in tested(d.host(64, 64))))
        mins.add(min(float(p) for r in d.outside_route("host") for p in O.shares(r["sessions"][(64, 64)]["answers"])
                     if float(p) > 0))
        mins.add(min(float(p) for p in tested(batched_rows(64, 64))))
        mins.add(min(float(p) for p in tested(d.peer(64, 64))))
        mins.add(min(float(p) for p in tested(d.regen(64, 64))))
        mins.add(min(d.sash()["rows"]))
        if len(mins) != 1:
            return "differs: %s" % sorted(mins)
        return mins.pop()
    row(T, "caption: smallest share tested, every row that varies a share of lines (not the stream, not the processors)",
        "0.1%", pct(1), smallest_tested_each)
    row(T, "caption: slowdown share, rows that vary a share of lines", "1%", pct(0), lambda: 0.01 if all(
        "0.01" in L.shares(x) for x in (d.host(64, 64), batched_rows(64, 64), d.peer(64, 64), d.regen(64, 64)))
        and 0.01 in d.sash()["rows"] else None)
    row(T, "host memory, GPU: smallest share detected", "0.1%", share, lambda: host_first(64, 64))
    row(T, "host memory, GPU: slowdown at 1%", "8.2", dec(1),
        lambda: ratio_medians(svc(d.host(64, 64), "0.01"), svc(d.host(64, 64), "0")))
    row(T, "note a: runs of the first row", "1", integer, lambda: sum(
        1 for k in d.runs("2026-11-29-host-memory") if k == (64, 64, 1024)))
    row(T, "note a: later runs (host memory, another machine)", "5", integer, lambda: len(d.outside_route("host")))
    row(T, "note a: later runs detecting from 0.1% (GPU span, single answers)", "2", integer, lambda: sum(
        1 for s in outside_main("host") if first_single(s, "gpu_span") == "0.001"))
    row(T, "note a: later runs detecting from 0.3% (GPU span, single answers)", "3", integer, lambda: sum(
        1 for s in outside_main("host") if first_single(s, "gpu_span") == "0.003"))
    row(T, "note a: slowdown at 1% on GPU span, lowest of five runs", "5.2", dec(1),
        lambda: min(span_ratio(s) for s in outside_main("host")))
    row(T, "note a: slowdown at 1% on GPU span, highest of five runs", "7.8", dec(1),
        lambda: max(span_ratio(s) for s in outside_main("host")))

    def outside_firsts():
        return [first_single(s, "arrival") for s in outside_main("host")]
    row(T, "another machine: smallest share detected with single answers, in most runs", "1%", share,
        lambda: Shown(max(set(outside_firsts()), key=outside_firsts().count),
                      "first shares per run: %s" % ", ".join(share(p) if p else "none" for p in outside_firsts())))
    row(T, "note b: runs whose smallest detected share was 1%", "4", integer,
        lambda: outside_firsts().count("0.01"))
    row(T, "note b: of runs", "5", integer, lambda: len(outside_firsts()))
    row(T, "another machine: slowdown at 1%, lowest of five runs", "1.7", dec(1),
        lambda: min(arrival_ratio(s) for s in outside_main("host")))
    row(T, "another machine: slowdown at 1%, highest of five runs", "2.9", dec(1),
        lambda: max(arrival_ratio(s) for s in outside_main("host")))
    row(T, "another machine: runs", "5", integer, lambda: len(outside_main("host")))
    row(T, "batched: smallest share detected (batched vs batched with nothing offloaded)", "0.1%", share,
        lambda: L.first_detected(batched_rows(64, 64), "response", "batched", batched=True))
    row(T, "batched: slowdown at 1% (against the honest program)", "10", dec(0),
        lambda: batched_median("0.01", "batched") / batched_median("0", "honest"))
    for p, word in (("0.01", "slower"), ("0.03", "faster"), ("0.1", "faster")):
        row(T, "note c: batched at %s against the plain read" % share(p), word, text,
            lambda p=p: "slower" if batched_median(p, "batched") > batched_median(p, "gpuload_cycle") else "faster")
    row(T, "neighbouring GPU: smallest share detected (first run)", "1%", share, lambda: peer_first(64, 64))
    row(T, "neighbouring GPU: slowdown at 1%", "1.06", dec(2),
        lambda: ratio_medians(svc(d.peer(64, 64), "0.01"), svc(d.peer(64, 64), "0")))
    row(T, "note d: later runs detecting 1% on the main shape (single answers, GPU span or outside clock)", "0",
        integer, lambda: sum(1 for r in peer_later() for t in ("gpu_span", "arrival")
                             if "0.01" in detected_any(r["sessions"][(64, 64)], t, 1)))
    row(T, "stream: smallest share detected (every answer above the slowest honest answer)", "10%", share,
        lambda: stream_first(64))
    row(T, "stream: slowdown at 1% (all answers)", "1.01", dec(2),
        lambda: stream_summary(64, "withhold:0.01")["median"] / stream_summary(64, "withhold:0.01")["honest_median"])
    row(T, "note e: tested shares", "1, 10, 50, 100%", lambda v: v, lambda: shares(sorted(
        {m.split(":")[1] for m in d.link_stream()["meta"]["args"]["modes"] if m.startswith("withhold:")
         and float(m.split(":")[1]) > 0}, key=float)).replace("%,", ","))
    row(T, "note e: answers at 1% that read a skipped chunk", "40", integer,
        lambda: stream_summary(64, "withhold:0.01")["n_withheld_in_view"])
    row(T, "note e: of answers", "100", integer, lambda: stream_summary(64, "withhold:0.01")["n"])
    row(T, "note e: slowdown of those answers", "1.2", dec(1),
        lambda: stream_summary(64, "withhold:0.01")["median_withheld_in_view"]
        / stream_summary(64, "withhold:0.01")["honest_median"])
    row(T, "processors: whole answer from host memory over a separate GPU run, main challenge", "19", dec(0),
        lambda: d.cpu_ratios()[(64, 64, 1024)])
    row(T, "note f: lowest ratio over the settings", "9", dec(0), lambda: min(d.cpu_ratios().values()))
    row(T, "note f: highest ratio over the settings", "24", dec(0), lambda: max(d.cpu_ratios().values()))
    row(T, "note f: settings", "27", integer, lambda: len(d.cpu_ratios()))
    row(T, "cheap formula: lowest share detected", "3%", share, lambda: regen_detected(64, 64)[0])
    row(T, "cheap formula: highest share detected", "30%", share, lambda: regen_detected(64, 64)[-1])
    row(T, "cheap formula: shares detected form one range and stop below the largest tested", "yes", yes,
        lambda: (tested(d.regen(64, 64)).index(regen_detected(64, 64)[-1])
                 - tested(d.regen(64, 64)).index(regen_detected(64, 64)[0]) + 1 == len(regen_detected(64, 64))
                 and regen_detected(64, 64)[-1] != tested(d.regen(64, 64))[-1]))
    row(T, "cheap formula: slowdown at 1%", "1.03", dec(2),
        lambda: ratio_medians(svc(d.regen(64, 64), "0.01"), svc(d.regen(64, 64), "0")))
    row(T, "SASH's benchmark: slowdown at 1%", "5.1", dec(1),
        lambda: d.sash()["rows"][0.01][0] / d.sash()["resident"])

    # ================================================================== Table 3
    T = "Table 3"
    shapes = ((64, 64), (64, 8), (128, 8), (128, 64))
    for b, nu in shapes:
        printed = {(64, 64): ("0.1%", "0.16%"), (64, 8): ("0.3%", "0.61%"), (128, 8): ("1%", "0.75%"),
                   (128, 64): ("0.3%", "0.30%")}[(b, nu)]
        row(T, "b = %d, nu = %d: first p detected" % (b, nu), printed[0], share, lambda b=b, nu=nu: host_first(b, nu))
        row(T, "b = %d, nu = %d: rho/rho_H" % (b, nu), printed[1], pct(2), lambda b=b, nu=nu: sep_ratio(b, nu))
    row(T, "caption: runs per shape", "1", integer, lambda: max(
        sum(1 for k in d.runs("2026-11-29-host-memory") if k[:2] == s) for s in shapes))
    row(T, "caption: tested shares", "0.1, 0.3, 1, 3, 10%", lambda v: v, lambda: shares(
        sorted({p for s in shapes for p in tested(d.host(*s))}, key=float)).replace("%,", ","))

    # ================================================================== Section 6
    T = "Section 6"
    row(T, "chains c", "1,024", integer, lambda: sorted({k[2] for k in d.runs("2026-11-29-host-memory")})[0]
        if len({k[2] for k in d.runs("2026-11-29-host-memory")}) == 1 else None)
    row(T, "rounds", "64", integer, lambda: sorted({m["args"]["rounds"] for m, _ in
                                                    d.runs("2026-11-29-host-memory").values()})[0])
    row(T, "reads per round", "8, 64", lambda v: v, lambda: ", ".join(str(x) for x in sorted(
        {k[1] for k in d.runs("2026-11-29-host-memory")})))
    row(T, "line bytes", "64, 128", lambda v: v, lambda: ", ".join(str(x) for x in sorted(
        {k[0] for k in d.runs("2026-11-29-host-memory")})))
    row(T, "shapes", "4", integer, lambda: len(d.runs("2026-11-29-host-memory")))
    row(T, "honest answers per shape (GPU)", "100", integer, lambda: max(
        len(svc(d.host(*s), "0")) for s in shapes) if len({len(svc(d.host(*s), "0")) for s in shapes}) == 1 else None)
    row(T, "answers per share and shape (GPU)", "100", integer, lambda: (lambda ns: ns.pop() if len(ns) == 1 else None)(
        {len(svc(d.host(*s), p)) for s in shapes for p in tested(d.host(*s))}))
    # Routes
    row(T, "single read, GPU memory (64 B, 60 GiB), median ns", "381", dec(0),
        lambda: d.latency()[("hbm", 60 << 30)][0])
    row(T, "single read, host memory, lowest median over 1-60 GiB, ns", "1,676", dec(0),
        lambda: min(v[0] for k, v in d.latency().items() if k[0] == "host"))
    row(T, "single read, host memory, highest median over 1-60 GiB, ns", "2,136", dec(0),
        lambda: max(v[0] for k, v in d.latency().items() if k[0] == "host"))
    row(T, "host-memory region sizes, smallest GiB", "1", integer,
        lambda: min(k[1] for k in d.latency() if k[0] == "host") >> 30)
    row(T, "host-memory region sizes, largest GiB", "60", integer,
        lambda: max(k[1] for k in d.latency() if k[0] == "host") >> 30)
    row(T, "best rate, GPU memory, 64 B (line visits/s)", "2.2e10", sci(1), lambda: d.throughput()[("hbm", 64)][0])
    row(T, "best rate, host memory read by the GPU, 64 B", "3.1e7", sci(1), lambda: d.throughput()[("host", 64)][0])
    row(T, "best rate, processor threads, 64 B", "4.8e8", sci(1), lambda: d.throughput()[("cpu", 64)][0])

    def cpu_threads(folder):
        rows = [r for dd in R.subdirs(d.folder(folder)) for r in L.load(dd)[1] if r["route"] == "cpu"]
        th = {r["threads"] for r in rows}
        return int(th.pop()) if len(th) == 1 else None
    row(T, "processor threads in that sweep", "32", integer, lambda: cpu_threads("2026-11-29-throughput"))

    def later_cpu():
        dd = R.subdirs(d.folder("2026-12-01-processor-throughput"))[0]
        meta, rows = L.load(dd)
        return L.best_rate(meta, rows, "cpu")
    row(T, "best rate, processor threads, later sweep", "8.1e8", sci(1), lambda: later_cpu()[0])
    row(T, "processor threads in the later sweep", "208", integer, lambda: cpu_threads("2026-12-01-processor-throughput"))
    # Offloading to host memory
    row(T, "shapes on which 1% was detected", "4", integer, lambda: sum(
        1 for s in shapes if "0.01" in L.detected_shares(d.host(*s), "service")))
    row(T, "shape ratio, lowest", "0.16%", pct(2), lambda: min(sep_ratio(*s) for s in shapes))
    row(T, "shape ratio, highest", "0.75%", pct(2), lambda: max(sep_ratio(*s) for s in shapes))
    row(T, "main challenge: smallest share detected", "0.1%", share, lambda: host_first(64, 64))
    row(T, "main challenge: honest median, ms", "0.218", dec(3), lambda: R.median(svc(d.host(64, 64), "0")))
    row(T, "main challenge: median at 1%, ms", "1.78", dec(2), lambda: R.median(svc(d.host(64, 64), "0.01")))
    row(T, "main challenge: ratio", "8.2", dec(1),
        lambda: ratio_medians(svc(d.host(64, 64), "0.01"), svc(d.host(64, 64), "0")))
    # Processors
    row(T, "processor program: threads", "208", integer, lambda: (lambda th: th.pop() if len(th) == 1 else None)(
        {int(r["threads"]) for _, rows in d.processors()[1] for r in rows}))
    row(T, "processor program: logical processors allowed", "208", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)({m["cpu_placement"]["allowed_cpu_count"] for m, _ in d.processors()[1]}))
    row(T, "server's logical processors", "224", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)({m["cpu_placement"]["node_online_cpu_count"] for m, _ in d.processors()[1]}))
    row(T, "matched shapes", "27", integer, lambda: len(d.cpu_ratios()))
    row(T, "ratio, lowest", "9.1", dec(1), lambda: min(d.cpu_ratios().values()))
    row(T, "ratio, highest", "24.4", dec(1), lambda: max(d.cpu_ratios().values()))
    row(T, "matched shapes at which the program was slower", "27", integer,
        lambda: sum(1 for v in d.cpu_ratios().values() if v > 1))
    # Batched fetches
    row(T, "gather rate, 64-byte lines per second", "5.1e8", sci(1), lambda: L.gather_best(
        L.load(R.subdirs(d.folder("2026-12-02-gather"))[0])[1], 64)[0])

    def batched_all_detected():
        n, ok = 0, 0
        for (b, nu, c), (meta, rows) in d.batched().items():
            hon = L.cell(rows, "0", "response", "batched", batched=True)
            for p in tested(rows):
                v = L.cell(rows, p, "response", "batched", batched=True)
                if v:
                    n += 1
                    ok += R.separated(v, hon)
        return ok, n
    row(T, "batched: settings (shape and share) detected", "30", integer, lambda: batched_all_detected()[0])
    row(T, "batched: settings tested", "30", integer, lambda: batched_all_detected()[1])
    row(T, "batched: lowest tested share", "0.1%", share, lambda: min(
        (p for _, rows in d.batched().values() for p in tested(rows)), key=float))
    row(T, "batched: highest tested share", "10%", share, lambda: max(
        (p for _, rows in d.batched().values() for p in tested(rows)), key=float))

    def batched_n(large):
        ns = {len(L.cell(rows, p, "response", "batched", batched=True))
              for (b, nu, c), (_, rows) in d.batched().items() if (c > 1024) == large for p in L.shares(rows)}
        return ns.pop() if len(ns) == 1 else None
    row(T, "batched: answers per setting", "100", integer, lambda: batched_n(False))
    row(T, "batched: answers per setting, larger challenge", "20", integer, lambda: batched_n(True))
    row(T, "batched: chains of the larger challenge", "131,072", integer, lambda: max(k[2] for k in d.batched()))
    # Rebuilding
    row(T, "rebuilding: answers per share", "100", integer, lambda: (lambda ns: ns.pop() if len(ns) == 1 else None)(
        {len(svc(d.regen(*s), p)) for s in shapes for p in L.shares(d.regen(*s))}))
    row(T, "rebuilding, b = 128, nu = 64: shares detected", "0", integer, lambda: len(regen_detected(128, 64)))

    def regen_faster_from(b, nu):
        rows = d.regen(b, nu)
        h = R.median(svc(rows, "0"))
        faster = [p for p in tested(rows) if R.median(svc(rows, p)) < h]
        ok = faster and all(float(p) >= float(faster[0]) for p in faster) and \
            faster == [p for p in tested(rows) if float(p) >= float(faster[0])]
        return faster[0] if ok else None
    row(T, "rebuilding, b = 128, nu = 64: median faster than honest from", "3%", share,
        lambda: regen_faster_from(128, 64))
    row(T, "rebuilding, b = 128, nu = 64: median at 10%, ms", "0.377", dec(3), lambda: R.median(svc(d.regen(128, 64), "0.1")))
    row(T, "rebuilding, b = 128, nu = 64: honest median, ms", "0.415", dec(3), lambda: R.median(svc(d.regen(128, 64), "0")))
    row(T, "rebuilding, b = 64, nu = 64: lowest share detected", "3%", share, lambda: regen_detected(64, 64)[0])
    row(T, "rebuilding, b = 64, nu = 64: highest share detected", "30%", share, lambda: regen_detected(64, 64)[-1])
    row(T, "rebuilding, b = 64, nu = 64: tested shares not detected above 30%", "50%, 90%", lambda v: v,
        lambda: shares([p for p in tested(d.regen(64, 64)) if float(p) > 0.3 and p not in regen_detected(64, 64)]))
    row(T, "rebuilding, b = 64, nu = 64: median at 50%, ms", "0.210", dec(3), lambda: R.median(svc(d.regen(64, 64), "0.5")))
    row(T, "rebuilding, b = 64, nu = 64: honest median, ms", "0.219", dec(3), lambda: R.median(svc(d.regen(64, 64), "0")))

    def detected_from_except(b, nu):
        t, dd = tested(d.regen(b, nu)), regen_detected(b, nu)
        first = dd[0]
        missing = [p for p in t if float(p) >= float(first) and p not in dd]
        return first, missing
    row(T, "rebuilding, b = 64, nu = 8: detected from", "10%", share, lambda: detected_from_except(64, 8)[0])
    row(T, "rebuilding, b = 64, nu = 8: not detected above that", "90%", lambda v: v,
        lambda: shares(detected_from_except(64, 8)[1]))
    row(T, "rebuilding, b = 128, nu = 8: detected from", "3%", share, lambda: detected_from_except(128, 8)[0])
    row(T, "rebuilding, b = 128, nu = 8: not detected above that", "none", lambda v: v,
        lambda: shares(detected_from_except(128, 8)[1]) or "none")
    row(T, "SASH's benchmark: runs (benchmark logs)", "1", integer, lambda: sum(
        1 for f in os.listdir(d.folder("2026-12-03-sash-rebuild-benchmark")) if f.startswith("regenbench")))
    row(T, "SASH's benchmark: arena GiB", "8", dec(0), lambda: d.sash()["arena_gib"])
    row(T, "SASH's benchmark: page probability", "0.1%", pct(1), lambda: 0.001 if 0.001 in d.sash()["rows"] else None)
    row(T, "SASH's benchmark: added at 0.1%, ms", "17.0", dec(1), lambda: d.sash()["rows"][0.001][0] - d.sash()["resident"])
    row(T, "SASH's benchmark: added at 1%, ms", "25.1", dec(1), lambda: d.sash()["rows"][0.01][0] - d.sash()["resident"])
    row(T, "SASH's benchmark: everything stored, ms", "6.15", dec(2), lambda: d.sash()["resident"])
    # From another machine
    row(T, "outside runs with host memory", "5", integer, lambda: len(d.outside_route("host")))

    def blocks_per_share():
        n = set()
        for r in d.outside():
            for s in r["sessions"].values():
                bl = O.blocks(s["answers"], "arrival")
                for p in O.shares(s["answers"]):
                    n.add((sum(1 for b in bl if b["p"] == p), len(bl[0]["values"])))
        return n.pop() if len(n) == 1 else None
    row(T, "blocks per share and session", "4", integer, lambda: blocks_per_share()[0])
    row(T, "answers per block", "100", integer, lambda: blocks_per_share()[1])
    row(T, "main challenge: runs detecting 1% with single answers", "4", integer, lambda: sum(
        1 for s in outside_main("host") if "0.01" in detected_any(s, "arrival", 1)))
    row(T, "main challenge: of runs", "5", integer, lambda: len(outside_main("host")))
    row(T, "main challenge: runs detecting 1% with medians of 10", "5", integer, lambda: sum(
        1 for s in outside_main("host") if "0.01" in detected_any(s, "arrival", O.GROUP)))
    row(T, "group gap at 1%, smallest, ms", "1.0", dec(1), lambda: min(group_gap(s) for s in outside_main("host")))
    row(T, "group gap at 1%, largest, ms", "1.4", dec(1), lambda: max(group_gap(s) for s in outside_main("host")))
    row(T, "answers per group", "10", integer, lambda: O.GROUP)
    row(T, "honest blocks per session", "4", integer, lambda: (lambda s: s.pop() if len(s) == 1 else None)(
        {sum(1 for b in O.blocks(s["answers"], "arrival") if float(b["p"]) == 0.0)
         for r in d.outside() for s in r["sessions"].values()}))

    def disturbed():
        """Per host run, the main session's delayed answers (net above 3 ms) sent before its first honest block; a run
        has a disturbed period missed by the honest blocks when there are at least 10 of them. Returns
        [(seconds from the session's first send to the last of them, their number, all delayed answers of the run,
        run folder)]."""
        found = []
        for r in d.outside_route("host"):
            ans = r["sessions"][(64, 64)]["answers"]
            t0 = ans[0]["t_send_ns"]
            first_honest = min(a["t_send_ns"] for a in ans if float(a["p"]) == 0.0)
            early = [a for a in ans if a["net_ns"] > O.DELAY_NS and a["t_send_ns"] < first_honest]
            if len(early) >= O.MIN_DELAYED:
                n_run = sum(1 for s in r["sessions"].values() for a in s["answers"] if a["net_ns"] > O.DELAY_NS)
                found.append(((max(a["t_send_ns"] for a in early) - t0) / 1e9, len(early), n_run, r["folder"]))
        return found
    row(T, "runs whose honest blocks missed a disturbed period of the main session", "1", integer,
        lambda: Shown(len(disturbed()), "; ".join("%s: %d delayed answers before the first honest block (%d in the "
                                                    "run), the last %.3f s after the first send" % (x[3], x[1], x[2], x[0])
                                                    for x in disturbed())))
    row(T, "length of that disturbed period, s", "20", dec(0), lambda: disturbed()[0][0])
    row(T, "outside runs, all", "11", integer, lambda: len(d.outside()))
    row(T, "outside runs with the neighbouring GPU", "6", integer, lambda: len(d.outside_route("neighbour")))
    row(T, "runs with repeated stretches", "4", integer, lambda: sum(1 for v in all_stretches().values() if len(v) >= 2))
    row(T, "longest stretch is seconds long (max duration, s)", "yes", yes, lambda: max(
        x["duration_ns"] for v in all_stretches().values() for x in v) >= 1e9)
    row(T, "single answers late by up to (largest net time), ms", "245", dec(0), lambda: max(
        a["net_ns"] for r in d.outside() for s in r["sessions"].values() for a in s["answers"]) / 1e6)

    def slow_honest_sessions():
        n, any_sep = 0, 0
        for r in d.outside():
            for s in r["sessions"].values():
                v = O.by_share(s["answers"], "arrival")
                if max(v["0"]) > 5.0:
                    n += 1
                    any_sep += any(min(v[p]) > max(v["0"]) for p in v if float(p) > 0)
        return n, any_sep
    row(T, "sessions whose slowest honest answer exceeded 5 ms", "17", integer, lambda: slow_honest_sessions()[0])
    row(T, "of those, sessions with a share whose every answer was above it", "0", integer,
        lambda: slow_honest_sessions()[1])
    # The link stream
    row(T, "stream: pool GiB", "60", dec(0), lambda: d.link_stream()["meta"]["args"]["pool_size"] / 2 ** 30)
    row(T, "stream: chunk MiB", "32", dec(0), lambda: d.link_stream()["meta"]["plan"]["ring"]["window_bytes"] / 2 ** 20)
    row(T, "stream: honest rate, GB/s", "55.3", dec(1), lambda: LS.delivered_rate(
        d.link_stream()["stream"], d.link_stream()["blocks"], "honest") / 1e9)
    row(T, "best bulk rate on this link, GB/s", "55.6", dec(1), lambda: LS.bulk_rate(d.link_stream()["link"])[0] / 1e9)
    row(T, "honest median rise with the stream, 64 reads", "9%", pct(0),
        lambda: stream_summary(64, "honest")["median"] / stream_summary(64, "nostream")["median"] - 1)
    row(T, "honest median rise with the stream, 8 reads", "11%", pct(0),
        lambda: stream_summary(8, "honest")["median"] / stream_summary(8, "nostream")["median"] - 1)
    row(T, "main challenge, 10% skipped: answers above every honest answer", "100", integer,
        lambda: stream_summary(64, "withhold:0.1")["above_honest_max"])
    row(T, "main challenge, 10% skipped: of answers", "100", integer, lambda: stream_summary(64, "withhold:0.1")["n"])
    row(T, "main challenge, 1% skipped: answers with a skipped chunk readable, above every honest answer", "40",
        integer, lambda: stream_summary(64, "withhold:0.01")["above_honest_max_withheld_in_view"])
    row(T, "main challenge, 1% skipped: answers with a skipped chunk readable", "40", integer,
        lambda: stream_summary(64, "withhold:0.01")["n_withheld_in_view"])
    row(T, "main challenge, 1% skipped: other answers above every honest answer", "0", integer,
        lambda: stream_summary(64, "withhold:0.01")["above_honest_max_nothing_in_view"])
    row(T, "8 reads, 10% skipped: answers above every honest answer", "98", integer,
        lambda: stream_summary(8, "withhold:0.1")["above_honest_max"])
    row(T, "8 reads, 10% skipped: of answers", "100", integer, lambda: stream_summary(8, "withhold:0.1")["n"])
    # A neighbouring GPU
    row(T, "neighbour: single read (64 B, 60 GiB), median ns", "1,040", dec(0),
        lambda: d.latency()[("peer", 60 << 30)][0])
    row(T, "neighbour: best rate, 64 B (line visits/s)", "4.2e9", sci(1), lambda: d.throughput()[("peer", 64)][0])
    row(T, "neighbour, first run: lowest first share on three shapes", "1%", share,
        lambda: min((peer_first(*s) for s in shapes[:3]), key=float))
    row(T, "neighbour, first run: highest first share on three shapes", "3%", share,
        lambda: max((peer_first(*s) for s in shapes[:3]), key=float))
    row(T, "neighbour, first run: first share on the largest shape", "20%", share, lambda: peer_first(128, 64))

    def peer_single_outside():
        hits = []
        for r in d.outside_route("neighbour"):
            for (b, nu), s in r["sessions"].items():
                for p in detected_any(s, "arrival", 1):
                    hits.append((r["folder"], b, nu, p))
        return hits
    row(T, "neighbour, another machine: shares detected with single answers", "90%", lambda v: v,
        lambda: shares(sorted({h[3] for h in peer_single_outside()}, key=float)))
    row(T, "neighbour, another machine: shapes with a single-answer detection", "1", integer,
        lambda: len({(h[1], h[2]) for h in peer_single_outside()}))
    row(T, "neighbour, another machine: detected in every run", "no", yes,
        lambda: len({h[0] for h in peer_single_outside()}) == len(d.outside_route("neighbour")))

    # ================================================================== Appendix H
    T = "Appendix H"
    row(T, "logical processors of the server", "224", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)({m["cpu_placement"]["node_online_cpu_count"] for m, _ in d.processors()[1]}
                                                    | {int(d.sash()["env"]["NODE_CPUTOT"])}))
    row(T, "of them available to our jobs", "208", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)({m["cpu_placement"]["allowed_cpu_count"] for m, _ in d.processors()[1]}
                                                    | {int(d.sash()["env"]["NODE_CPUS_SCHEDULABLE"])}))

    def cotenant():
        jobs = []
        for ln in R.read_text(os.path.join(d.folder("2026-11-29-host-memory"), "cotenancy.txt")).splitlines():
            if re.match(r"^\d+\s", ln):
                f = ln.split()
                jobs.append((f[0], f[1], f[-1]))
        other = [j for j in jobs if j[1] != "our-user"]
        cpus = [int(re.search(r"cpu=(\d+)", j[2]).group(1)) for j in other]
        gpus = [("gres/gpu" in j[2]) for j in other]
        return len(other), cpus, gpus
    row(T, "runs of 29 November: other jobs on the server", "1", integer, lambda: cotenant()[0])
    row(T, "runs of 29 November: that job's processors", "2", integer, lambda: cotenant()[1][0])
    row(T, "runs of 29 November: that job's GPUs", "0", integer, lambda: sum(cotenant()[2]))
    row(T, "SASH's benchmark: processors", "16", integer, lambda: int(d.sash()["env"]["JOB_NUMCPUS"]))
    row(T, "SASH's benchmark: other jobs at its start", "1", integer, lambda: int(d.sash()["env"]["OTHER_JOBS_START"]))
    row(T, "SM clock at every sampled launch, MHz", "1,980", integer, lambda: (
        lambda s: int(s.pop()) if len(s) == 1 else sorted(s))(set(clocks()[1])))
    row(T, "clock-event reasons at the sampled launches", "none", lambda v: v, lambda: (
        "none" if clocks()[2] == {"0x0"} else ", ".join(sorted(clocks()[2]))))
    row(T, "SASH's benchmark: SM clock before, MHz", "345", lambda v: v, lambda: d.sash()["smi"][0].replace(" MHz", ""))
    row(T, "SASH's benchmark: SM clock after, MHz", "1,980", lambda v: "{:,d}".format(int(v)),
        lambda: d.sash()["smi"][1].replace(" MHz", ""))
    def answering_gpu(meta):
        return [g["uuid"] for g in meta["gpus"] if g["device_index"] == meta["args"]["device"]][0]

    def answering_gpus(folders):
        return sorted({answering_gpu(m) for f in folders for m, _ in d.runs(f).values()})
    row(T, "host tests of Table 3 and the first neighbour tests used the same GPU", "yes", yes, lambda: Shown(
        len(answering_gpus(("2026-11-29-host-memory", "2026-12-01-neighbour-gpu"))) == 1,
        "answering GPU: %s" % ", ".join(answering_gpus(("2026-11-29-host-memory", "2026-12-01-neighbour-gpu")))))

    def all_answering():
        out = set()
        for f in R.subdirs(d.data):
            for rd in R.subdirs(f, "detect"):
                out.add(answering_gpu(R.read_json(os.path.join(rd, "meta.json"))))
            for rd in R.subdirs(f, "remote-"):
                out.add(answering_gpu(R.read_json(os.path.join(rd, "meta.json"))))
            for rd in R.subdirs(f, "linkpool-"):
                out.add(answering_gpu(R.read_json(os.path.join(rd, "meta.json"))))
        return sorted(out)
    row(T, "GPU tests answered on more than one card", "yes", yes, lambda: Shown(
        len(all_answering()) > 1, "answering GPUs: %s" % ", ".join(all_answering())))
    def gpu_names():
        out = set()
        for f in R.subdirs(d.data):
            for rd in R.subdirs(f):
                p = os.path.join(rd, "meta.json")
                if os.path.exists(p):
                    out |= {g["name"] for g in R.read_json(p).get("gpus", [])}
        return sorted(out)
    def gb_of(name):
        m = re.search(r" (\d+)GB ", name)
        return int(m.group(1)) if m else name
    row(T, "GPU memory of every GPU in the records, GB (device name)", "80", integer, lambda: Shown(
        one(gb_of(n) for n in gpu_names()), "device names: %s" % ", ".join(gpu_names())))
    row(T, "processor sockets", "2", integer, lambda: one(len(m["cpu_placement"]["sockets"]) for m, _ in d.processors()[1]))
    # Routing
    row(T, "state, GiB", "60", dec(0), lambda: (lambda s: s.pop() if len(s) == 1 else None)(
        {m["args"]["size"] / 2 ** 30 for f in ("2026-11-29-host-memory", "2026-12-01-neighbour-gpu")
         for m, _ in d.runs(f).values()}))

    def routed_share_gap():
        gaps = []
        for f in ("2026-11-29-host-memory", "2026-12-01-neighbour-gpu"):
            for _, rows in d.runs(f).values():
                for timing in ("service", "response"):
                    for p in tested(rows):
                        v = [float(r["slow_frac_reads"]) for r in rows
                             if r["p"] == p and r["timing"] == timing and L.counts(r)]
                        gaps.append(abs(sum(v) / len(v) - float(p)))
        return max(gaps)
    row(T, "mean share of reads routed to the copy, per setting: within percentage points of p", "0.02",
        lambda v: "0.02" if v * 100 <= 0.02 else "%.4f" % (v * 100), lambda: Shown(
            routed_share_gap(), "largest |mean - p| = %.5f percentage points" % (routed_share_gap() * 100)))

    def answers_equal(folder):
        rows = R.read_rows(os.path.join(d.folder(folder), "answers.csv"))
        return sum(1 for r in rows if r["answer_equal"] == "1" and r["slow_counts_equal"] == "1"), len(rows)
    row(T, "replayed challenges with equal answers and counts, host memory", "48", integer,
        lambda: answers_equal("2026-11-29-host-memory")[0])
    row(T, "replayed challenges, host memory", "48", integer, lambda: answers_equal("2026-11-29-host-memory")[1])
    row(T, "replayed challenges with equal answers and counts, neighbouring GPU", "80", integer,
        lambda: answers_equal("2026-12-01-neighbour-gpu")[0])
    row(T, "replayed challenges, neighbouring GPU", "80", integer, lambda: answers_equal("2026-12-01-neighbour-gpu")[1])
    # Clocks and statistics
    row(T, "Table 3 runs: launches discarded (host not ready in time)", "0", integer, lambda: sum(
        1 for s in shapes for r in d.host(*s) if r["warmup"] == "0" and r["timing"] == "service" and r["hold_ok"] != "1"))
    row(T, "single-read estimates per setting", "100,000", integer, lambda: (lambda s: s.pop() if len(s) == 1 else None)(
        {v[1] for v in d.latency().values()}))

    def latency_launches():
        dd = R.subdirs(d.folder("2026-11-29-latency"))[0]
        ln = R.read_rows(os.path.join(dd, "launches.csv"))
        per = {}
        for r in ln:
            per.setdefault((r["route"], r["size_bytes"]), []).append(int(r["n_reads"]))
        return {len(v) for v in per.values()}, {x for v in per.values() for x in v}
    row(T, "launches per setting", "5", integer, lambda: (lambda s: s.pop() if len(s) == 1 else None)(latency_launches()[0]))
    row(T, "dependent reads per launch", "20,000", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)(latency_launches()[1]))
    row(T, "region of the own-memory and neighbour single-read values, GiB", "60", integer,
        lambda: max(k[1] for k in d.latency() if k[0] == "peer") >> 30)
    row(T, "launches per configuration in the throughput sweep", "3", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)({d.throughput()[k][2] for k in d.throughput()}))
    row(T, "threads of the processor route in the throughput sweep", "32", integer,
        lambda: cpu_threads("2026-11-29-throughput"))
    row(T, "later processor sweep: threads", "208", integer, lambda: cpu_threads("2026-12-01-processor-throughput"))
    row(T, "later processor sweep: logical processors allowed", "208", integer, lambda: R.read_json(os.path.join(
        R.subdirs(d.folder("2026-12-01-processor-throughput"))[0], "meta.json"))["cpu_placement"]["allowed_cpu_count"])
    row(T, "later processor sweep: rate, 64 B", "8.1e8", sci(1), lambda: later_cpu()[0])
    row(T, "later processor sweep: launches per configuration", "3", integer, lambda: later_cpu()[2])
    # Processors
    row(T, "processor program: threads", "208", integer, lambda: (lambda th: th.pop() if len(th) == 1 else None)(
        {int(r["threads"]) for _, rows in d.processors()[1] for r in rows}))
    row(T, "processor program: logical processors allowed", "208", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)({m["cpu_placement"]["allowed_cpu_count"] for m, _ in d.processors()[1]}))
    row(T, "processor shapes", "27", integer, lambda: len(d.processors()[0]))
    row(T, "processor line sizes", "64, 128, 256", lambda v: v, lambda: ", ".join(
        str(x) for x in sorted({k[0] for k in d.processors()[0]})))
    row(T, "processor reads per round", "1, 8, 64", lambda v: v, lambda: ", ".join(
        str(x) for x in sorted({k[1] for k in d.processors()[0]})))
    row(T, "processor chains, fewest", "1,024", integer, lambda: min(k[2] for k in d.processors()[0]))
    row(T, "processor chains, most", "131,072", integer, lambda: max(k[2] for k in d.processors()[0]))
    row(T, "processor launches per setting", "10", integer, lambda: (lambda s: s.pop() if len(s) == 1 else None)(
        {v[1] for v in d.processors()[0].values()}))
    # Batched fetches
    row(T, "batched: pinned gather threads", "103", integer, lambda: R.read_json(os.path.join(
        R.subdirs(d.folder("2026-12-02-gather"))[0], "meta.json"))["preflight"]["pinned"])
    row(T, "gather rate: deliveries per configuration", "10", integer, lambda: L.gather_best(
        L.load(R.subdirs(d.folder("2026-12-02-gather"))[0])[1], 64)[2])
    row(T, "batched responses per setting", "100", integer, lambda: batched_n(False))
    row(T, "batched responses per setting at 131,072 chains", "20", integer, lambda: batched_n(True))
    # Outside auditor
    row(T, "blocks per share and session", "4", integer, lambda: blocks_per_share()[0])
    row(T, "challenges per block", "100", integer, lambda: blocks_per_share()[1])
    row(T, "mean random wait before each challenge, ms", "50", dec(0), lambda: (lambda s: s.pop() if len(s) == 1 else None)(
        {R.read_json(os.path.join(s["auditor_dir"], "meta.json"))["args"]["gap_ms"]
         for r in d.outside() for s in r["sessions"].values()}))
    row(T, "neighbour runs with polling on", "3", integer, lambda: sum(1 for r in d.outside_route("neighbour") if r["polling"]))
    row(T, "host runs with polling on", "2", integer, lambda: sum(1 for r in d.outside_route("host") if r["polling"]))
    row(T, "polling off: honest block medians", "96", integer, lambda: len(honest_block_medians(False)))
    row(T, "polling off: all but the largest", "95", integer, lambda: len(honest_block_medians(False)) - 1)
    row(T, "polling off: lowest of those 95, ms", "1.1", dec(1), lambda: min(honest_block_medians(False)))
    row(T, "polling off: highest of those 95, ms", "2.3", dec(1), lambda: sorted(honest_block_medians(False))[-2])
    row(T, "polling off: the largest, ms", "4.61", dec(2), lambda: max(honest_block_medians(False)))
    row(T, "polling on: honest block medians", "80", integer, lambda: len(honest_block_medians(True)))
    row(T, "polling on: lowest, ms", "0.47", dec(2), lambda: min(honest_block_medians(True)))
    row(T, "polling on: highest, ms", "1.05", dec(2), lambda: max(honest_block_medians(True)))

    def polling_compare(timing):
        """Per route and shape: (label, ranks lower or equal, tie of non-detections). A ranking of the first
        single-answer thresholds: every run with polling on is compared with every run with polling off, and the
        pair ranks lower or equal when the first share of every on run is at or below that of every off run. A run
        with no detection ranks above every tested share and ties with another run with no detection. A pair whose
        lower-or-equal ranking holds only through such a tie is marked: every off run and the highest on run have no
        detection."""
        out = []
        for route in ("host", "neighbour"):
            rr = d.outside_route(route)
            for shape in sorted(rr[0]["sessions"]):
                def f(r):
                    p = first_single(r["sessions"][shape], timing)
                    return float(p) if p else 2.0
                on = [f(r) for r in rr if r["polling"]]
                off = [f(r) for r in rr if not r["polling"]]
                out.append(("%s %d B x %d" % (route, shape[0], shape[1]), max(on) <= min(off),
                            max(on) == min(off) == 2.0))
        return out

    def polling_detail(timing):
        c = polling_compare(timing)
        return ("%d of %d route-shape pairs rank lower or equal (every on run against every off run), %d of them "
                "only as a tie of no detection (every off run and the highest on run without one: %s); "
                "not lower or equal: %s" % (
                    sum(x[1] for x in c), len(c), sum(x[2] for x in c), ", ".join(x[0] for x in c if x[2]) or "none",
                    ", ".join(x[0] for x in c if not x[1]) or "none"))
    row(T, "auditor's clock: first single-answer share, polling on ranks at or below polling off in every shape "
        "(no detection ranks above every share and ties with itself)", "no", yes,
        lambda: Shown(all(x[1] for x in polling_compare("arrival")), polling_detail("arrival")))
    row(T, "GPU span: first single-answer share, polling on ranks at or below polling off in every shape "
        "(no detection ranks above every share and ties with itself)", "yes", yes,
        lambda: Shown(all(x[1] for x in polling_compare("gpu_span")), polling_detail("gpu_span")))
    row(T, "groups per block", "10", integer, lambda: len(O.group_medians(list(range(blocks_per_share()[1])), O.GROUP)))
    row(T, "delayed answer: net time above, ms", "3", dec(0), lambda: O.DELAY_NS / 1e6)
    row(T, "stretch: at least delayed answers", "10", integer, lambda: O.MIN_DELAYED)
    row(T, "stretch: at most other answers between", "5", integer, lambda: O.GAP_OK)
    row(T, "earlier runs: stretches", "63", integer, lambda: len(earlier_stretches()))
    row(T, "earlier runs: median stretch length, s (about)", "2", dec(0),
        lambda: R.median([x["duration_ns"] / 1e9 for x in earlier_stretches()]))

    def usual_gap():
        g = stretch_gaps(earlier_runs())
        core = [x for x in g if 30.5 <= x <= 31.0]
        return len(core), len(g), sum(core) / len(core)
    row(T, "earlier runs: gaps between stretch starts in 30.5-31.0 s are most gaps", "yes", yes,
        lambda: Shown(usual_gap()[0] > usual_gap()[1] / 2, "%d of %d gaps" % usual_gap()[:2]))
    row(T, "earlier runs: mean of those gaps, s (about)", "30.7", dec(1), lambda: usual_gap()[2])

    def directions(folders):
        n_in, n_out = 0, 0
        for r in d.outside():
            if r["folder"] in folders:
                for s in r["sessions"].values():
                    c = O.direction_counts(s)
                    n_in += c["inbound"]
                    n_out += c["outbound"]
        return n_in, n_out
    def inbound_stretches():
        st = earlier_stretches()
        return sum(1 for x in st if x["median_in_dev_ns"] > x["median_out_dev_ns"]), len(st)
    row(T, "earlier runs: delays mostly on the way to the server", "yes", yes, lambda: Shown(
        inbound_stretches()[0] > inbound_stretches()[1] / 2,
        "stretches whose median inbound deviation exceeds the outbound one: %d of %d; delayed answers more than 1 ms "
        "late on the way in: %d, on the way out: %d" % (inbound_stretches() + directions(earlier_runs()))))
    row(T, "later run with the most stretches: stretches", "44", integer, lambda: max(
        len(all_stretches()[f]) for f in later_runs()))
    row(T, "that run: gaps between stretch starts in 30.5-31.0 s are most gaps", "no", yes, lambda: (
        lambda g: Shown(sum(1 for x in g if 30.5 <= x <= 31.0) > len(g) / 2, "%d of %d gaps" % (
            sum(1 for x in g if 30.5 <= x <= 31.0), len(g))))(
        stretch_gaps([max(later_runs(), key=lambda f: len(all_stretches()[f]))])))
    row(T, "later runs with exactly one stretch", "2", integer, lambda: sum(
        1 for f in later_runs() if len(all_stretches()[f]) == 1))

    def verified():
        per = set()
        bad = 0
        for r in d.outside():
            for s in r["sessions"].values():
                v = R.read_rows(os.path.join(s["job_dir"], "remote_verification.csv"))
                ver = [x for x in v if x["verified"] == "yes"]
                bad += sum(1 for x in ver if x["equal_to_reference"] != "True")
                per.add(len(ver))
        return per.pop() if len(per) == 1 else sorted(per), bad
    row(T, "answers recomputed from the reference per session", "24", integer, lambda: verified()[0])
    row(T, "of them unequal to the reference", "0", integer, lambda: verified()[1])
    # The neighbouring GPU
    for (b, nu), pr in zip(shapes, ("1%", "3%", "3%", "20%")):
        row(T, "neighbour, first run, b = %d, nu = %d: first detected" % (b, nu), pr, share,
            lambda b=b, nu=nu: peer_first(b, nu))
    for (b, nu), pr in zip(shapes, ("22%", "83%", "50%", "20%")):
        row(T, "neighbour, first run, b = %d, nu = %d: rho/rho_H" % (b, nu), pr, pct(0),
            lambda b=b, nu=nu: peer_ratio(b, nu))
    row(T, "neighbour, first run: tested shares above 10%", "20, 30, 50, 90%", lambda v: v, lambda: shares(
        sorted({p for s in shapes for p in tested(d.peer(*s)) if float(p) > 0.1}, key=float)).replace("%,", ","))
    row(T, "neighbour, another machine: runs", "6", integer, lambda: len(d.outside_route("neighbour")))

    def peer_outside(k):
        return sorted({(r["folder"], b, nu, p) for r in d.outside_route("neighbour")
                       for (b, nu), s in r["sessions"].items() for p in detected_any(s, "arrival", k)})
    row(T, "neighbour, another machine: lowest share detected (single answers or groups of 10)", "50%", share,
        lambda: min((h[3] for k in (1, O.GROUP) for h in peer_outside(k)), key=float))
    row(T, "neighbour, another machine: highest share detected", "90%", share,
        lambda: max((h[3] for k in (1, O.GROUP) for h in peer_outside(k)), key=float))
    row(T, "neighbour, another machine: 50% detected with single answers", "no", yes,
        lambda: any(h[3] == "0.5" for h in peer_outside(1)))
    row(T, "neighbour, another machine: 50% detected with groups of 10", "yes", yes,
        lambda: any(h[3] == "0.5" for h in peer_outside(10)))
    row(T, "neighbour, another machine: shapes with a detection", "2", integer,
        lambda: len({(h[1], h[2]) for k in (1, O.GROUP) for h in peer_outside(k)}))
    row(T, "neighbour, another machine: detected in every run", "no", yes, lambda: len(
        {h[0] for k in (1, O.GROUP) for h in peer_outside(k)}) == len(d.outside_route("neighbour")))
    row(T, "neighbour, another machine: detections with 8 reads per round", "0", integer,
        lambda: sum(1 for k in (1, O.GROUP) for h in peer_outside(k) if h[2] == 8))

    def peer_span(b, nu):
        """{polling: [first single-answer share on the GPU span per run]}"""
        out = {True: [], False: []}
        for r in d.outside_route("neighbour"):
            out[r["polling"]].append(first_single(r["sessions"][(b, nu)], "gpu_span"))
        return out
    row(T, "GPU span, b = 64, nu = 64, polling on: first share", "3%", lambda v: v, lambda: (
        lambda s: share(s.pop()) if len(s) == 1 else str(sorted(s)))(set(peer_span(64, 64)[True])))
    row(T, "GPU span, b = 64, nu = 64, polling off: first share", "50%", lambda v: v, lambda: (
        lambda s: share(s.pop()) if len(s) == 1 else str(sorted(s)))(set(peer_span(64, 64)[False])))

    def span_range(b, nu):
        v = peer_span(b, nu)[True] + peer_span(b, nu)[False]
        got = sorted({p for p in v if p}, key=float)
        return got, sum(1 for p in v if p is None)
    row(T, "GPU span, b = 128, nu = 8: lowest first share", "10%", share, lambda: span_range(128, 8)[0][0])
    row(T, "GPU span, b = 128, nu = 8: highest first share", "30%", share, lambda: span_range(128, 8)[0][-1])
    row(T, "GPU span, b = 128, nu = 8: runs never detected", "yes", yes, lambda: span_range(128, 8)[1] > 0)
    row(T, "GPU span, b = 64, nu = 8: runs detected", "0", integer,
        lambda: sum(1 for p in peer_span(64, 8)[True] + peer_span(64, 8)[False] if p))
    row(T, "first run: the three shapes with fewer bytes per round detected below the largest", "yes", yes,
        lambda: all(float(peer_first(*s)) < float(peer_first(128, 64)) for s in shapes[:3]))

    def order_back():
        n = 0
        for r in d.outside_route("neighbour"):
            f = {s: first_single(r["sessions"][s], "gpu_span") for s in shapes}
            big = float(f[(128, 64)]) if f[(128, 64)] else 2.0
            if all(f[s] and float(f[s]) < big for s in shapes[:3]):
                n += 1
        return n
    row(T, "later sessions (GPU span) in which that order came back", "0", integer, order_back)
    # Link stream
    row(T, "link-stream runs", "1", integer, lambda: len(R.subdirs(d.folder("2026-12-04-link-stream"), "linkpool-")))

    def stream_blocks():
        rows = [r for r in d.link_stream()["rows"] if r["warmup"] == "0"]
        per = {}
        for r in rows:
            per.setdefault((r["fanout"], r["mode"]), {}).setdefault(r["block"], 0)
            per[(r["fanout"], r["mode"])][r["block"]] += 1
        nb = {len(v) for v in per.values()}
        nper = {x for v in per.values() for x in v.values()}
        tot = {sum(v.values()) for v in per.values()}
        return nb, nper, tot
    row(T, "stream: answers per setting and shape", "100", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)(stream_blocks()[2]))
    row(T, "stream: blocks per setting and shape", "4", integer, lambda: (
        lambda s: s.pop() if len(s) == 1 else None)(stream_blocks()[0]))
    row(T, "stream: answers per block", "25", integer, lambda: (lambda s: s.pop() if len(s) == 1 else None)(stream_blocks()[1]))
    row(T, "stream: share of each round's reads in the ring", "1/4", lambda v: v, lambda: (
        lambda x: "1/4" if float(x) == 0.25 else str(x))(d.link_stream()["meta"]["args"]["buf_share"]))
    row(T, "stream: readable chunks (newest complete)", "64", integer, lambda: (
        lambda s: int(s.pop()) if len(s) == 1 else None)({r["n_read"] for r in d.link_stream()["rows"] if r["warmup"] == "0"
                                                          and r["mode"] != "nostream"}))
    row(T, "stream: ring chunks", "128", integer, lambda: d.link_stream()["meta"]["args"]["ring_windows"])
    # Slowdowns in Table 2
    row(T, "slowdowns: host memory, GPU: median at 1%, ms", "1.780", dec(3), lambda: R.median(svc(d.host(64, 64), "0.01")))
    row(T, "slowdowns: host memory, GPU: honest median, ms", "0.218", dec(3), lambda: R.median(svc(d.host(64, 64), "0")))
    printed_out = (("3.47", "2.06"), ("2.34", "0.80"), ("3.58", "2.05"), ("2.21", "0.77"), ("3.22", "1.70"))
    for i, (a, b0) in enumerate(printed_out):
        row(T, "slowdowns: another machine, run %d of 5: median at 1%%, ms" % (i + 1), a, dec(2), lambda i=i: R.median(
            O.by_share(outside_main("host")[i]["answers"], "arrival")["0.01"]))
        row(T, "slowdowns: another machine, run %d of 5: honest median, ms" % (i + 1), b0, dec(2), lambda i=i: R.median(
            O.by_share(outside_main("host")[i]["answers"], "arrival")["0"]))
    row(T, "slowdowns: GPU span of the same runs: ratio, lowest", "5.2", dec(1), lambda: min(span_ratio(s) for s in outside_main("host")))
    row(T, "slowdowns: GPU span of the same runs: ratio, highest", "7.8", dec(1), lambda: max(span_ratio(s) for s in outside_main("host")))
    row(T, "slowdowns: batched at 1%, ms", "2.59", dec(2), lambda: batched_median("0.01", "batched"))
    row(T, "slowdowns: honest program, ms", "0.253", dec(3), lambda: batched_median("0", "honest"))
    row(T, "slowdowns: plain read at 1%, ms (about)", "1.8", dec(1), lambda: batched_median("0.01", "gpuload_cycle"))
    row(T, "slowdowns: batched at 3%, ms", "3.12", dec(2), lambda: batched_median("0.03", "batched"))
    row(T, "slowdowns: plain read at 3%, ms (about)", "4.9", dec(1), lambda: batched_median("0.03", "gpuload_cycle"))
    row(T, "slowdowns: batched at 10%, ms", "3.74", dec(2), lambda: batched_median("0.1", "batched"))
    row(T, "slowdowns: plain read at 10%, ms (about)", "15.9", dec(1), lambda: batched_median("0.1", "gpuload_cycle"))
    row(T, "slowdowns: neighbouring GPU at 1%, ms", "0.234", dec(3), lambda: R.median(svc(d.peer(64, 64), "0.01")))
    row(T, "slowdowns: neighbouring GPU honest, ms", "0.222", dec(3), lambda: R.median(svc(d.peer(64, 64), "0")))
    def skipped_share(mode):
        s = [int(r["skipped"]) for r in d.link_stream()["stream"] if r["mode"] == mode]
        return Shown(sum(s) / len(s), "%d of %d chunks copied or skipped in mode %s" % (sum(s), len(s), mode))
    row(T, "slowdowns: stream, 1% skipped: share of chunks skipped", "1%", pct(0),
        lambda: skipped_share("withhold:0.01"))
    row(T, "slowdowns: stream, 1% skipped: median of all answers, ms", "0.259", dec(3), lambda: stream_summary(64, "withhold:0.01")["median"])
    row(T, "slowdowns: stream: honest median, ms", "0.256", dec(3), lambda: stream_summary(64, "withhold:0.01")["honest_median"])
    row(T, "slowdowns: stream, 1% skipped: answers that read a skipped chunk", "40", integer,
        lambda: stream_summary(64, "withhold:0.01")["n_withheld_in_view"])
    row(T, "slowdowns: stream, 1% skipped: their median, ms", "0.316", dec(3),
        lambda: stream_summary(64, "withhold:0.01")["median_withheld_in_view"])
    row(T, "slowdowns: processors' best median, main challenge, ms", "4.40", dec(2), lambda: d.processors()[0][(64, 64, 1024)][0] * 1e3)
    row(T, "slowdowns: GPU's best warm response median, main challenge, ms", "0.233", dec(3), lambda: d.chase()[(64, 64, 1024)][0])
    row(T, "slowdowns: cheap formula at 1%, ms", "0.2256", dec(4), lambda: R.median(svc(d.regen(64, 64), "0.01")))
    row(T, "slowdowns: cheap formula honest, ms", "0.2190", dec(4), lambda: R.median(svc(d.regen(64, 64), "0")))
    row(T, "slowdowns: SASH's benchmark at 1%, ms", "31.2", dec(1), lambda: d.sash()["rows"][0.01][0])
    row(T, "slowdowns: SASH's benchmark, everything stored, ms", "6.15", dec(2), lambda: d.sash()["resident"])


# ---------------------------------------------------------------------------------------------- run

def normal(s):
    return str(s).replace(",", "").replace(" ", "")


def evaluate(r):
    try:
        v = r["fn"]()
        detail = None
        if isinstance(v, Shown):
            v, detail = v.value, v.detail
        shown = r["fmt"](v) if v is not None and not isinstance(v, list) else "None"
        computed = detail if detail is not None else (repr(v) if isinstance(v, float) else str(v))
    except Exception as e:  # a row that cannot be computed is a mismatch, with the reason
        computed, shown = "error: %s: %s" % (type(e).__name__, e), "error"
    ok = shown != "error" and normal(shown) == normal(r["printed"])
    return {"place": r["place"], "quantity": r["quantity"], "printed": r["printed"],
            "computed": computed, "rounded": shown, "status": "OK" if ok else "MISMATCH"}





def main(argv=None):

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", help="restrict to one place: %s" % ", ".join(PLACES))
    ap.add_argument("--csv", help="also write the rows to this CSV file")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.only and a.only not in PLACES:
        ap.error("--only must be one of: %s" % ", ".join(PLACES))
    data = Records(a.data)
    del ROWS[:]
    define_rows(data)
    out = [evaluate(r) for r in ROWS if not a.only or r["place"] == a.only]
    w = {k: max(len(k), max(len(o[k]) for o in out)) for k in ("place", "printed", "rounded", "status")}
    for o in out:
        print("%-*s  %-*s  %-*s  %-*s  %s  [%s]" % (w["place"], o["place"], w["status"], o["status"], w["printed"],
                                                    o["printed"], w["rounded"], o["rounded"], o["quantity"], o["computed"]))
    bad = sum(1 for o in out if o["status"] != "OK")
    print("%d rows, %d OK, %d MISMATCH" % (len(out), len(out) - bad, bad))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["place", "quantity", "printed", "computed", "rounded", "status"])
            wr.writeheader()
            wr.writerows(out)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
