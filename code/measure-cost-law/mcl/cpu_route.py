"""cpu_route: the challenge of chase, answered by the processors from host memory.

Runs the C program cpu/mcl_cpu.c (built on the node by mcl/cpu.py) with every CPU the job may use, over the same
region size, line size, seed and challenge parameters as chase. The chain-interleave group of each thread is swept
(--groups). The answers are checked against chase's through the check nonce (meta.json checks).

Example:  python -m mcl.cpu_route --size 60GiB --chains 1024,16384 --rounds 64 --fanout 1,8,64
"""
import argparse
import itertools
import math
import os
import sys

from . import common, params, spec, stats
from .runlog import CsvLog, RunContext, dry_run

FIELDS = ("launch", "config_idx", "rep", "warmup", "chains", "rounds", "fanout", "group",
          "threads", "prefetch", "line_bytes", "lines_M", "k_lines", "nonce_index", "nonce",
          "seconds", "host_response_ms", "lines_per_s", "answer")


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.cpu_route", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p, gpu=False)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("60GiB"))
    p.add_argument("--chains", type=params.chains_list_t, default=[1024, 16384, 131072])
    p.add_argument("--rounds", type=params.rounds_list_t, default=[64])
    p.add_argument("--fanout", type=params.fanout_list_t, default=[1, 8, 64])
    p.add_argument("--groups", type=params.groups_t, default=[1, 8, 32],
                   help="chains interleaved per thread (swept)")
    p.add_argument("--threads", type=params.threads_t, default=0, help="0 = all CPUs this job may use")
    p.add_argument("--prefetch", type=int, choices=(0, 1), default=1)
    p.add_argument("--reps", type=params.reps_t, default=10, help=">= 1")
    p.add_argument("--warmup", type=params.warmup_t, default=1, help=">= 0")
    p.add_argument("--numactl", default="",
                   help="optional prefix, e.g. 'numactl --interleave=all' (recorded as given; the "
                        "worker process's CPU mask and memory policy after it are NOT observed, so the rows' scope "
                        "then says 'parent-only observation')")
    return p


def cfg_label(c, l, nu, g):
    return "chains=%d/rounds=%d/fanout=%d/group=%d" % (c, l, nu, g)


def _pos(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


def valid_row(r):
    return r.get("warmup") == "0" and _pos(r.get("seconds")) and _pos(r.get("host_response_ms"))


def main(argv=None):
    a = build_parser().parse_args(argv)
    W = a.line_bytes // 8
    M = params.lines_in(a.size, a.line_bytes)
    configs = [(c, l, nu, g) for c, l, nu, g in itertools.product(a.chains, a.rounds, a.fanout, a.groups)]
    params.check_cpu_plan(configs)
    for c, l, nu, g in configs:
        spec.validate(M, W, c, l, nu)
    n_launch = len(configs) * (a.reps + a.warmup)
    params.check_launches(n_launch)
    try:
        threads = a.threads or len(os.sched_getaffinity(0))
    except AttributeError:
        threads = a.threads or os.cpu_count()
    plan = {"region": {"bytes_requested": a.size, "lines_M": M, "line_bytes": a.line_bytes,
                       "bytes_used": M * a.line_bytes, "route": "cpu (host DRAM, mmap, not pinned)"},
            "configs": [{"chains": c, "rounds": l, "fanout": nu, "group": g, "k_lines": c * l * nu,
                         "scratch_bytes_per_worker": params.cpu_scratch_bytes(g, nu)}
                        for c, l, nu, g in configs],
            "threads": threads, "prefetch": a.prefetch, "reps": a.reps, "warmup": a.warmup,
            "launches": n_launch, "seed": a.seed, "numactl": a.numactl,
            "order": "configurations in the order given, repetition by repetition (not shuffled)"}
    if a.dry_run:
        dry_run("cpu_route", plan)
        return 0
    campaign = common.campaign_check(a.out_root, "cpu_route", 0)

    from . import cpu
    with RunContext("cpu_route", a, a.out_root, a.run_tag) as run:
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        exe, rec = cpu.build()
        run.meta["cpu_build"] = rec
        from .runlog import run_cmd
        run.meta["lscpu"] = run_cmd(["lscpu"])
        run.meta["numactl_hardware"] = run_cmd(["numactl", "--hardware"])
        run.meta["cpu_placement"] = cpu.placement(threads, a.numactl)
        print("cpu placement: %s (%s)" % (run.meta["cpu_placement"]["coverage"],
                                          run.meta["cpu_placement"]["coverage_reason"]))
        run.write_meta()
        log = CsvLog(run.path("results.csv"), FIELDS)
        nb = run.nonce_index(0)
        run.nonce_index(n_launch - 1)
        measured = {}

        def on_row(r):
            k = int(r["chains"]) * int(r["rounds"]) * int(r["fanout"])
            secs = float(r["seconds"])
            row = dict({f: r[f] for f in r if f != "host_seconds"},
                       launch=int(r["nonce_index"]) - nb, line_bytes=a.line_bytes, lines_M=M,
                       k_lines=k, host_response_ms="%.6f" % (float(r["host_seconds"]) * 1e3),
                       lines_per_s="%.6e" % (k / secs) if secs > 0 and math.isfinite(secs) else "")
            log.row(row)
            if valid_row({f: str(v) for f, v in row.items()}):
                lab = cfg_label(int(r["chains"]), int(r["rounds"]), int(r["fanout"]), int(r["group"]))
                measured[lab] = measured.get(lab, 0) + 1

        out = cpu.run(exe, M, W, a.seed, configs, threads=threads, prefetch=a.prefetch, reps=a.reps,
                      warmup=a.warmup, nonce_base=nb, check=True, dump_finals=True, on_row=on_row,
                      numactl=a.numactl.split() if a.numactl else None)
        log.close()
        ok, recs = cpu.verify(out, configs, M, W, a.seed)
        run.meta["cpu_meta"] = out["meta"]
        run.meta["cpu_cmd"] = out["cmd"]
        run.meta["cpu_stderr"] = out["stderr"]
        run.meta["checks"] = {"ok": ok, "configs": recs}
        common.finish_checks(run, ok)
        common.finish_coverage(run, [cfg_label(*cf) for cf in configs], measured, sum(measured.values()))
        common.finish_support(run, "cpu_route", measured)
        for r in recs:
            print("check %s: %s answer=%s" % (r["config"], "ok" if r["ok"] else "FAILED", r["answer_cpu"]))
        rc = common.exit_code(run)
    return rc


def write_summary(run_dir):
    rows = stats.read_csv(run_dir + "/results.csv")
    keys = ("chains", "rounds", "fanout", "group", "threads", "line_bytes")
    meas = valid_row

    def extra(grp, vals):
        d = stats.describe(vals)
        k = float(grp[0]["k_lines"])
        return {"k_lines": int(k), "rho_cpu_lines_per_s_at_median": (k / d["median"]) if d.get("median") else ""}
    def extra_response(grp, vals):
        d = stats.describe(vals)
        k = float(grp[0]["k_lines"])
        return {"k_lines": int(k), "lines_per_s_at_median": (1000.0 * k / d["median"]) if d.get("median") else ""}
    t = stats.summary_table(rows, keys, "seconds", pred=meas, extra=extra)
    t += stats.summary_table(rows, keys, "host_response_ms", pred=meas, extra=extra_response)
    scope = placement_scope(run_dir)
    for r in t:
        r["scope"] = scope
    stats.write_csv(run_dir + "/summary.csv", t)
    return t


def placement_scope(run_dir):
    import json
    try:
        with open(os.path.join(run_dir, "meta.json")) as f:
            rec = json.load(f).get("cpu_placement")
    except (OSError, ValueError, AttributeError):
        rec = None
    if isinstance(rec, dict) and rec.get("scope"):
        return rec["scope"]
    return "observed allocation not recorded (older run): not an all-core ceiling"


if __name__ == "__main__":
    sys.exit(main())
