"""twoday: the comparison of two sets of production runs, from the tables of one mcl.report run.

    python -m mcl.twoday RESULTS_DIR OUT_DIR [--day1 BUNDLE] [--day2 BUNDLE]

RESULTS_DIR holds the tables mcl.report wrote over the runs of both sets, with a bundle column for each. Nothing is
read from the raw runs. Written to OUT_DIR: twoday.csv (one row per configuration: each set's median, its n, and the
ratio of the two medians), twoday_summary.csv, twoday_cpu.csv (the processor route, kept apart) and
twoday_context.csv (what differs between the two sets).
"""
import argparse
import csv
import os
import sys

from mcl import report

SPECS = (
    ("latency", "latency.csv", ("line_bytes", "route", "size_bytes"), "median_ns_net", "n", "ns (net)",
     "ESTIMATE, not a validated per-read time (the table's `basis`)"),
    ("throughput", "throughput.csv", ("line_bytes", "route", "size_bytes", "offered_parallelism", "chains", "group",
                                      "threads", "fanout", "rounds"), "median_lines_per_s", "n", "lines/s", ""),
    ("detect", "detect.csv", ("line_bytes", "fanout", "mode", "chains", "rounds", "k_lines", "lines_M", "p",
                               "timing"),
     "median_ms", "n", "ms", ""),
    ("chase", "chase.csv", ("mode", "chains", "rounds", "fanout", "line_bytes", "k_lines", "timing"),
     "median_ms", "n", "ms", ""),
)

FIELDS = ("table", "line_bytes", "route", "config", "metric", "unit", "day1_n", "day1_median", "day2_n", "day2_median",
          "ratio_day2_over_day1", "match", "note")
CPU_FIELDS = ("kind", "line_bytes", "chains_per_worker", "day1_workers", "day1_chains", "day1_rounds", "day1_n",
              "day1_median_lines_per_s", "day2_workers", "day2_chains", "day2_rounds", "day2_n", "day2_median_lines_per_s",
              "ratio_day2_over_day1", "ratio_per_worker", "match", "note")
SUMMARY_FIELDS = ("table", "route", "configurations_in_both", "ratios_defined", "ratio_min", "ratio_median", "ratio_max",
                  "ratios_below_1", "ratios_above_1")
CONTEXT_FIELDS = ("item", "day1", "day2", "same")


def read_table(results_dir, name):
    with open(os.path.join(results_dir, name), newline="") as f:
        return list(csv.DictReader(f))


def _sortkey(v):
    out = []
    for x in v:
        try:
            out.append((0, float(x), ""))
        except ValueError:
            out.append((1, 0.0, x))
    return tuple(out)


def _ratio(a, b):
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return None
    if fa == 0:
        return None
    return fb / fa


def _per_day(rows, bundle, keys, metric, nfield):
    out = {}
    for r in rows:
        if r["bundle"] != bundle:
            continue
        k = tuple(r[c] for c in keys)
        v = (r[metric], r[nfield])
        if k in out and out[k] != v:
            raise ValueError("bundle %s: configuration %s appears twice with different %s/%s: %s and %s"
                             % (bundle, k, metric, nfield, out[k], v))
        out[k] = v
    return out


def comparison_rows(results_dir, day1, day2):
    out = []
    for table, fn, keys, metric, nfield, unit, note in SPECS:
        rows = read_table(results_dir, fn)
        if table == "throughput":
            rows = [r for r in rows if r["route"] != "cpu"]
        d1 = _per_day(rows, day1, keys, metric, nfield)
        d2 = _per_day(rows, day2, keys, metric, nfield)
        for k in sorted(set(d1) | set(d2), key=_sortkey):
            kv = dict(zip(keys, k))
            a, b = d1.get(k), d2.get(k)
            out.append({
                "table": table,
                "line_bytes": kv.get("line_bytes", ""),
                "route": kv.get("route", ""),
                "config": "; ".join("%s=%s" % (c, kv[c]) for c in keys if c not in ("line_bytes", "route")),
                "metric": metric, "unit": unit,
                "day1_n": a[1] if a else "", "day1_median": a[0] if a else "",
                "day2_n": b[1] if b else "", "day2_median": b[0] if b else "",
                "ratio_day2_over_day1": _ratio(a[0], b[0]) if a and b else None,
                "match": "both" if a and b else ("day1 only" if a else "day2 only"),
                "note": note,
            })
    return out


def cpu_rows(results_dir, day1, day2):
    rows = [r for r in read_table(results_dir, "throughput.csv") if r["route"] == "cpu"]
    by = {}
    for day, bundle in ((1, day1), (2, day2)):
        for r in rows:
            if r["bundle"] != bundle:
                continue
            k = (r["line_bytes"], r["group"])
            if k in by.get(day, {}):
                raise ValueError("bundle %s: two CPU-route rows for line %s, %s chains per worker" % ((bundle,) + k))
            by.setdefault(day, {})[k] = r
    d1, d2 = by.get(1, {}), by.get(2, {})
    out = []

    def side(prefix, r):
        if r is None:
            return {prefix + c: "" for c in ("workers", "chains", "rounds", "n", "median_lines_per_s")}
        return {prefix + "workers": r["threads"], prefix + "chains": r["chains"], prefix + "rounds": r["rounds"],
                prefix + "n": r["n"], prefix + "median_lines_per_s": r["median_lines_per_s"]}

    def note_for(a, b):
        if a is None or b is None:
            return "only one day has this configuration"
        bits = []
        for what, ca in (("workers", "threads"), ("chains", "chains"), ("rounds", "rounds")):
            if a[ca] != b[ca]:
                bits.append("%s differ (%s vs %s)" % (what, a[ca], b[ca]))
        return "not like-for-like: " + "; ".join(bits) if bits else "same workers, chains and rounds"

    for k in sorted(set(d1) | set(d2), key=_sortkey):
        a, b = d1.get(k), d2.get(k)
        row = {"kind": "group", "line_bytes": k[0], "chains_per_worker": k[1]}
        row.update(side("day1_", a))
        row.update(side("day2_", b))
        ratio = _ratio(a["median_lines_per_s"], b["median_lines_per_s"]) if a and b else None
        row["ratio_day2_over_day1"] = ratio
        row["ratio_per_worker"] = (ratio * float(a["threads"]) / float(b["threads"])) if ratio is not None else None
        row["match"] = "both" if a and b else ("day1 only" if a else "day2 only")
        row["note"] = note_for(a, b)
        out.append(row)
    for lb in sorted({k[0] for k in set(d1) | set(d2)}, key=lambda x: float(x)):
        best = []
        for d in (d1, d2):
            c = [(float(r["median_lines_per_s"]), r) for k, r in d.items() if k[0] == lb]
            best.append(max(c, key=lambda t: (t[0], -float(t[1]["group"])))[1] if c else None)
        a, b = best
        row = {"kind": "best", "line_bytes": lb,
               "chains_per_worker": "%s vs %s" % (a["group"] if a else "-", b["group"] if b else "-")}
        row.update(side("day1_", a))
        row.update(side("day2_", b))
        ratio = _ratio(a["median_lines_per_s"], b["median_lines_per_s"]) if a and b else None
        row["ratio_day2_over_day1"] = ratio
        row["ratio_per_worker"] = (ratio * float(a["threads"]) / float(b["threads"])) if ratio is not None else None
        row["match"] = "both" if a and b else ("day1 only" if a else "day2 only")
        row["note"] = ("largest median over the line size's configurations of the day (a best observed median, not an "
                       "upper bound); chains per worker of the best: " + row["chains_per_worker"] + "; "
                       + note_for(a, b))
        out.append(row)
    return out


def context_rows(results_dir, day1, day2):
    runs = read_table(results_dir, "runs.csv")
    env = read_table(results_dir, "environment.csv")

    def facts(bundle):
        tab = {r["run_id"]: r for r in runs if r["bundle"] == bundle and r["tabulated"] == "yes"}
        e = [r for r in env if r["bundle"] == bundle and r["run_id"] in tab]

        def uniq(rows, col):
            return "|".join(sorted({r.get(col, "") for r in rows if r.get(col, "") != ""}))

        cpu = [r for r in e if r["program"] == "throughput" and r["gpu_role"].startswith("none")]
        gpu = [r for r in e if r["gpu_role"] == "measuring" and r["program"] in ("latency", "throughput", "detect")]
        progs = {}
        for r in tab.values():
            progs[r["program"]] = progs.get(r["program"], 0) + 1
        return [
            ("bundle", bundle),
            ("production runs (tabulated)", ", ".join("%s %d" % (p, progs[p]) for p in sorted(progs))),
            ("jobs", "|".join(sorted({r["job"] for r in tab.values()}))),
            ("first run start", min([r["start_time"] for r in e if r["start_time"]] or [""])),
            ("last run end", max([r["end_time"] for r in e if r["end_time"]] or [""])),
            ("host", uniq(e, "host")),
            ("git commit", uniq(e, "git_commit")),
            ("code tree sha256", uniq(e, "code_tree_sha256")),
            ("measuring GPU (uuid)", uniq([r for r in e if r["gpu_role"] == "measuring"], "gpu_uuid")),
            ("peer GPU (uuid)", uniq([r for r in e if r["gpu_role"] == "peer"], "gpu_uuid")),
            ("CPU-route runs: logical CPUs in the mask (cpu_count)", uniq(cpu, "cpu_count")),
            ("CPU-route runs: cpu_placement_coverage", uniq(cpu, "cpu_placement_coverage")),
            ("CPU-route runs: cpu_mask", uniq(cpu, "cpu_mask")),
            ("GPU-route runs (latency, throughput, detect): CPU mask in force at the measurement (cpu_mask)",
             uniq(gpu, "cpu_mask")),
            ("GPU-route runs: logical CPUs in force at the measurement (cpu_count)", uniq(gpu, "cpu_count")),
            ("GPU-route runs: CPU mask allocated to the job before the bind (cpu_mask_before_bind)",
             uniq([dict(r, cpu_mask_before_bind=r.get("cpu_mask_before_bind", r["cpu_mask"])) for r in gpu],
                  "cpu_mask_before_bind")),
            ("GPU-route runs: memory policy at the measurement (mempolicy)", uniq(gpu, "mempolicy")),
            ("GPU-route runs: host memory bound near the GPU (numa_bound)", uniq(gpu, "numa_bound")),
        ]

    f1, f2 = facts(day1), facts(day2)
    return [{"item": a[0], "day1": a[1], "day2": b[1], "same": "yes" if a[1] == b[1] else "no"}
            for a, b in zip(f1, f2)]


def summary_rows(rows):
    groups = {}
    for r in rows:
        if r["match"] == "both":
            groups.setdefault((r["table"], r["route"]), []).append(r["ratio_day2_over_day1"])
    order = [s[0] for s in SPECS]
    out = []
    for (t, route), allv in sorted(groups.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1])):
        v = sorted(x for x in allv if x is not None)
        n = len(v)
        med = (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2) if n else None
        out.append({"table": t, "route": route, "configurations_in_both": len(allv), "ratios_defined": n,
                    "ratio_min": v[0] if n else None, "ratio_median": med, "ratio_max": v[-1] if n else None,
                    "ratios_below_1": sum(1 for x in v if x < 1), "ratios_above_1": sum(1 for x in v if x > 1)})
    return out


def build(results_dir, out_dir, day1, day2):
    os.makedirs(out_dir, exist_ok=True)
    rows = comparison_rows(results_dir, day1, day2)
    if not any(r["match"] == "both" for r in rows):
        raise ValueError("no configuration is in both %s and %s" % (day1, day2))
    report.write_table(os.path.join(out_dir, "twoday.csv"), FIELDS, rows)
    report.write_table(os.path.join(out_dir, "twoday_summary.csv"), SUMMARY_FIELDS, summary_rows(rows))
    report.write_table(os.path.join(out_dir, "twoday_cpu.csv"), CPU_FIELDS, cpu_rows(results_dir, day1, day2))
    report.write_table(os.path.join(out_dir, "twoday_context.csv"), CONTEXT_FIELDS, context_rows(results_dir, day1, day2))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mcl.twoday", description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("out_dir")
    p.add_argument("--day1", default="20261129-j7825", help="the bundle (runs directory name) of the first day")
    p.add_argument("--day2", default="20261201-j7865-j7869", help="the bundle of the second day")
    a = p.parse_args(argv)
    rows = build(a.results_dir, a.out_dir, a.day1, a.day2)
    n = {m: sum(1 for r in rows if r["match"] == m) for m in ("both", "day1 only", "day2 only")}
    print("twoday: %d rows (%s) in %s" % (len(rows), ", ".join("%s %d" % (m, v) for m, v in n.items()), a.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
