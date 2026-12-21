"""Per-launch records of the runs on the GPU server: which launches count, and the statistics derived from them.

- Offloading, neighbouring GPU and rebuilding (detect runs): a launch counts when it is not a warm-up and its time is
  usable on its clock (service: GPU events with the hold in place; response: the host's time).
- Batched fetches: as above, and the answer must equal the GPU reference (answer_ok = 1).
- Throughput sweeps: a measured launch whose configuration passed its check (meta.json checks), with a usable service
  time (GPU routes) or processor time (processor route). A configuration's rate is the median over its launches; the
  route's best observed rate is the largest such median.
- Processor route: a measured launch with usable times; best median time over the groups of a shape.
- Single-read latency: every timed read of the setting (ns_net: cycles minus the timer's cost, converted with the
  launch's mean time per cycle).
- Gather test: verified deliveries; a configuration's rate is the median over its deliveries, timed by the host.

Usage: python3 analysis/launches.py OUT   writes detect.csv (median and extremes per run, share and clock).
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import records  # noqa: E402


def folder(name, data=records.DATA):
    return os.path.join(data, name)


def load(run_dir):
    """(meta, rows) of one run directory."""
    return records.read_json(os.path.join(run_dir, "meta.json")), records.read_rows(os.path.join(run_dir, "results.csv"))


def counts(row, batched=False):
    if row.get("warmup") != "0":
        return False
    if batched and row.get("answer_ok") != "1":
        return False
    return records.valid_service(row) or records.valid_response(row)


def cell(rows, p, timing, mode=None, batched=False):
    """The times (ms) of the counted launches at share p (text, as recorded) on one clock."""
    return [records.time_ms(r) for r in rows
            if r["p"] == p and r["timing"] == timing and counts(r, batched) and (mode is None or r["mode"] == mode)]


def shares(rows):
    return sorted({r["p"] for r in rows}, key=float)


def first_detected(rows, timing, mode=None, batched=False, honest_mode=None):
    """The smallest tested share p > 0 whose fastest answer took longer than the slowest honest answer (p = 0 of
    honest_mode, default the same mode), or None."""
    hon = cell(rows, "0", timing, honest_mode or mode, batched)
    for p in shares(rows):
        if float(p) > 0:
            v = cell(rows, p, timing, mode, batched)
            if v and records.separated(v, hon):
                return p
    return None


def detected_shares(rows, timing, mode=None, batched=False):
    hon = cell(rows, "0", timing, mode, batched)
    return [p for p in shares(rows) if float(p) > 0 and records.separated(cell(rows, p, timing, mode, batched), hon)]


# ---------------------------------------------------------------------------------------------- throughput sweeps

def _int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def config_passed(r, checks):
    route, size = r.get("route"), _int(r.get("size_bytes"))
    cfg = (_int(r.get("chains")), _int(r.get("rounds")), _int(r.get("fanout")))
    if route == "cpu":
        c = checks.get("cpu/%d" % size) or {}
        return any(x.get("ok") is True and [_int(v) for v in x.get("config", [])] == [cfg[0], cfg[1], cfg[2],
                                                                                     _int(r.get("group"))]
                   for x in c.get("configs", []))
    c = checks.get("%s/%d/c=%d" % (route, size, cfg[0])) or {}
    return c.get("ok") is True and (_int(c.get("chains")), _int(c.get("rounds")), _int(c.get("fanout"))) == cfg


def eligible(r, checks):
    if r.get("warmup") != "0" or r.get("config_check") != "passed" or not records.finite_pos(r.get("logical_lines_per_s")):
        return False
    if r.get("route") == "cpu":
        if not records.finite_pos(r.get("cpu_seconds")):
            return False
    elif not records.valid_service(r):
        return False
    return config_passed(r, checks)


CONFIG_KEYS = ("route", "size_bytes", "line_bytes", "offered_parallelism", "chains", "group", "fanout", "rounds",
               "rate_interval")


def config_medians(meta, rows):
    """{configuration key: (median lines per second, n)} over the eligible launches."""
    checks = meta.get("checks") or {}
    by = {}
    for r in rows:
        if eligible(r, checks):
            by.setdefault(tuple(r[k] for k in CONFIG_KEYS), []).append(float(r["logical_lines_per_s"]))
    return {k: (records.median(v), len(v)) for k, v in by.items()}


def best_rate(meta, rows, route):
    """(best median lines per second, its configuration, n) of one route in one sweep run."""
    m = [(v[0], k, v[1]) for k, v in config_medians(meta, rows).items() if k[0] == route]
    return max(m, key=lambda t: t[0])


# ---------------------------------------------------------------------------------------------- processors, chase

def processor_best(rows):
    """{(line bytes, fan-out, chains): best median seconds over the groups} of a processor-route run."""
    by = {}
    for r in rows:
        if r["warmup"] == "0" and records.finite_pos(r["seconds"]) and records.finite_pos(r["host_response_ms"]):
            by.setdefault((int(r["line_bytes"]), int(r["fanout"]), int(r["chains"]), r["group"]), []).append(
                float(r["seconds"]))
    best = {}
    for (b, nu, c, g), v in by.items():
        m = records.median(v)
        if (b, nu, c) not in best or m < best[(b, nu, c)][0]:
            best[(b, nu, c)] = (m, len(v), g)
    return best


def chase_best_response(rows, line_bytes):
    """{(line bytes, fan-out, chains): best median warm response time in ms over the kernel modes}."""
    by = {}
    for r in rows:
        if r["warmup"] == "0" and records.valid_response(r):
            by.setdefault((line_bytes, int(r["fanout"]), int(r["chains"]), r["mode"]), []).append(
                float(r["host_response_ms"]))
    best = {}
    for (b, nu, c, mode), v in by.items():
        m = records.median(v)
        if (b, nu, c) not in best or m < best[(b, nu, c)][0]:
            best[(b, nu, c)] = (m, len(v), mode)
    return best


# ---------------------------------------------------------------------------------------------- latency, gather

def latency_medians(launch_rows, read_rows):
    """{(route, region bytes): (median ns_net, n reads)} over every timed read of launches whose timer is usable."""
    ok = {r["launch"] for r in launch_rows if r["timer_ok"] == "1"}
    by = {}
    for r in read_rows:
        if r["launch"] in ok:
            by.setdefault((r["route"], int(r["size_bytes"])), []).append(float(r["ns_net"]))
    return {k: (records.median(v), len(v)) for k, v in by.items()}


def gather_best(rows, line_bytes):
    """(best median lines per second, configuration, n) over the verified gather deliveries of one line size."""
    by = {}
    for r in rows:
        if (r["kind"] == "gather" and r["warmup"] == "0" and r["verified"] == "1" and r["line_bytes"] == str(line_bytes)
                and records.finite_pos(r["host_ns"])):
            k = (r["lines"], r["threads_requested"], r["chunk_bytes"], r["streams"])
            by.setdefault(k, []).append(int(r["lines"]) * 1e9 / int(r["host_ns"]))
    return max(((records.median(v), k, len(v)) for k, v in by.items()), key=lambda t: t[0])


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: python3 analysis/launches.py OUT")
    os.makedirs(argv[1], exist_ok=True)
    out = []
    for name in ("2026-11-29-host-memory", "2026-12-01-neighbour-gpu", "2026-12-03-rebuild", "2026-12-02-batched"):
        for d in records.subdirs(folder(name)):
            meta, rows = load(d)
            batched = name.endswith("batched")
            modes = sorted({r["mode"] for r in rows}) if batched else [None]
            for mode in modes:
                for timing in ("service", "response"):
                    for p in shares(rows):
                        v = cell(rows, p, timing, mode, batched)
                        if not v:
                            continue
                        out.append({"folder": name, "run": os.path.basename(d), "mode": mode or rows[0]["mode"],
                                    "line_bytes": meta["args"]["line_bytes"], "fanout": meta["args"]["fanout"],
                                    "chains": meta["args"]["chains"], "p": p, "timing": timing, "n": len(v),
                                    "min_ms": "%.12g" % min(v), "median_ms": "%.12g" % records.median(v),
                                    "max_ms": "%.12g" % max(v)})
    with open(os.path.join(argv[1], "detect.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote %d rows" % len(out))


if __name__ == "__main__":
    main(sys.argv)
