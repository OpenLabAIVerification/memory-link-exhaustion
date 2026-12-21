"""throughput: the rate of logical random-line reads per route, over a sweep of offered parallelism.

GPU routes (hbm, host, peer): the chase kernel in thread mode, c chains with fan-out nu; offered_parallelism = c * nu
is the number of independent reads the workload offers per round, not a measured number of reads in flight. Route cpu:
the processor program with every CPU of the job. Each GPU configuration is checked against the reference before it
is timed, and a rate counts only in a row whose configuration passed its check.

Example:  python -m mcl.throughput --routes hbm,host,peer,cpu --sizes 60GiB
"""
import argparse
import json
import math
import os
import random
import sys

from . import common, numa, params, spec, stats
from .runlog import CsvLog, RunContext, dry_run

FIELDS = (("launch", "route", "size_bytes", "lines_M", "line_bytes", "offered_parallelism",
           "chains", "rounds", "fanout", "group", "threads", "rep", "warmup", "order_pos",
           "nonce_index", "nonce", "rate_interval") + common.TIMING_COLS
          + ("cpu_seconds", "logical_lines", "logical_lines_per_s", "logical_bytes_per_s",
             "answer", "t_unix_ns", "rate_basis", "config_check") + common.CLOCK_COLS)

RATE_BASIS = "nominal: chains*rounds*fanout lines / interval; valid only if config_check passed"
DIAG_FILE = "results_failed_check.csv"
GPU_INTERVAL = "gpu chase kernel (CUDA events, chain_ms, device-service launch)"
CPU_INTERVAL = "cpu complete answer (cpu_seconds)"


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.throughput", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    params.add_numa(p)
    p.add_argument("--routes", type=params.str_list, default=["hbm", "host", "peer", "cpu"])
    p.add_argument("--sizes", type=params.size_list, default=params.size_list("60GiB"))
    p.add_argument("--concurrency", type=params.chains_list_t,
                   default=[1, 32, 256, 1024, 4096, 16384, 65536, 262144, 1048576],
                   help="GPU logical threads (chains); offered parallelism = this x fan-out")
    p.add_argument("--fanout", type=params.fanout_t, default=1)
    p.add_argument("--target-reads", type=params.int_range(1, 1 << 40), default=1 << 24)
    p.add_argument("--min-rounds", type=params.int_range(1, params.MAX_ROUNDS), default=8)
    p.add_argument("--max-rounds", type=params.int_range(1, params.MAX_ROUNDS), default=1 << 16)
    p.add_argument("--reps", type=params.reps_t, default=3)
    p.add_argument("--warmup", type=params.warmup_t, default=1)
    p.add_argument("--block", type=params.block_t, default=256)
    p.add_argument("--peer-device", type=params.int_range(0, 63), default=1)
    p.add_argument("--order-seed", type=int, default=12345)
    p.add_argument("--cpu-groups", type=params.groups_t, default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--cpu-threads", type=params.threads_t, default=0, help="0 = all CPUs this job may use")
    p.add_argument("--cpu-prefetch", type=int, choices=(0, 1), default=1)
    p.add_argument("--cpu-target-reads", type=params.int_range(1, 1 << 40), default=1 << 24)
    return p


def rounds_for(target, c, nu, lo, hi):
    return int(max(lo, min(hi, math.ceil(target / float(c * nu)))))


def cpu_threads(requested):
    if requested:
        return requested
    cpus = numa.allowed_cpus()
    return len(cpus) if cpus else (os.cpu_count() or 1)


CPU_UNBOUND = ("a throughput run with the cpu route is not bound: its CPU route (threads, chains, rounds, the C "
               "program's CPU mask and memory policy) is measured from the job's original placement, and so is its "
               "host route; run the host route without the cpu route to bind it")
CPU_PLACEMENT = ("the job's original placement: the C program inherits this process's CPU mask and memory policy, "
                 "which were never changed")


def label(route, size, conf):
    return "%s/%s/%s" % (route, params.fmt_size(size), conf)


def main(argv=None):
    a = build_parser().parse_args(argv)
    params.check_block(a.block)
    if a.min_rounds > a.max_rounds:
        raise SystemExit("--min-rounds must not exceed --max-rounds")
    W = a.line_bytes // 8
    for r in a.routes:
        if r not in ("hbm", "host", "peer", "cpu"):
            raise SystemExit("unknown route %r" % r)
    gpu_routes = [r for r in a.routes if r != "cpu"]
    T = cpu_threads(a.cpu_threads)
    gpu_cfgs = [{"chains": c, "rounds": rounds_for(a.target_reads, c, a.fanout, a.min_rounds, a.max_rounds)}
                for c in a.concurrency]
    cpu_cfgs = [{"group": G, "chains": T * G,
                 "rounds": rounds_for(a.cpu_target_reads, T * G, a.fanout, a.min_rounds, a.max_rounds)}
                for G in a.cpu_groups]
    if "cpu" in a.routes:
        params.check_cpu_plan([(cf["chains"], cf["rounds"], a.fanout, cf["group"]) for cf in cpu_cfgs])
        for cf in cpu_cfgs:
            if cf["chains"] > params.MAX_CHAINS:
                raise SystemExit("CPU group %d x %d threads = %d chains > %d" % (
                    cf["group"], T, cf["chains"], params.MAX_CHAINS))
    for s in a.sizes:
        M = params.lines_in(s, a.line_bytes)
        for cf in gpu_cfgs + (cpu_cfgs if "cpu" in a.routes else []):
            try:
                spec.validate(M, W, cf["chains"], cf["rounds"], a.fanout)
            except ValueError as e:
                raise SystemExit(str(e))
    n_launch = len(a.sizes) * (a.warmup + a.reps) * (len(gpu_routes) * len(gpu_cfgs)
                                                     + (len(cpu_cfgs) if "cpu" in a.routes else 0))
    params.check_launches(n_launch)
    pinned = max(params.lines_in(s, a.line_bytes) * a.line_bytes for s in a.sizes) if "host" in a.routes else 0
    requested = [label(r, s, "c=%d" % cf["chains"]) for s in a.sizes for r in gpu_routes for cf in gpu_cfgs]
    if "cpu" in a.routes:
        requested += [label("cpu", s, "G=%d" % cf["group"]) for s in a.sizes for cf in cpu_cfgs]
    plan = {"routes": a.routes, "sizes": [params.fmt_size(s) for s in a.sizes],
            "line_bytes": a.line_bytes, "fanout": a.fanout, "gpu_configs": gpu_cfgs,
            "cpu_threads": T, "cpu_configs": cpu_cfgs, "cpu_prefetch": a.cpu_prefetch,
            "reps": a.reps, "warmup": a.warmup, "seed": a.seed, "launches": n_launch,
            "host_pinned_bytes_max": pinned, "requested": requested}
    if a.dry_run:
        dry_run("throughput", plan)
        return 0
    numa_plan = numa.maybe_bind(a, "mcl.throughput", argv, uses_host="host" in a.routes,
                                unbound_reason=CPU_UNBOUND if ("cpu" in a.routes and "host" in a.routes) else None)
    campaign = common.campaign_check(a.out_root, "throughput", pinned)

    with RunContext("throughput", a, a.out_root, a.run_tag) as run:
        numa.record(run, numa_plan)
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        if "cpu" in a.routes:
            run.meta["cpu_route_placement"] = CPU_PLACEMENT
        log = CsvLog(run.path("results.csv"), FIELDS)
        diag = [None]

        def diag_log():
            if diag[0] is None:
                diag[0] = CsvLog(run.path(DIAG_FILE), FIELDS)
            return diag[0]
        checks, ok = {}, True
        launch = 0
        measured = {}
        run.meta["skipped"] = []
        run.meta["dropped_configs"] = []
        failed_cfgs = set()
        dkey = spec.data_key(a.seed)
        if gpu_routes:
            from . import gpu as G
            cp, np = G.cupy()
            g = G.Gpu(a.device)
            gpus = [g]
            peer, peer_reason = None, None
            if "peer" in gpu_routes:
                n = cp.cuda.runtime.getDeviceCount()
                if n <= a.peer_device or a.peer_device == a.device:
                    peer_reason = "peer device %d not visible (%d devices)" % (a.peer_device, n)
                else:
                    peer = G.Gpu(a.peer_device)
                    gpus.append(peer)
            nv = G.record_gpu_start(run, gpus, a)
            chasers = {cf["chains"]: G.Chaser(g, W, "thread", cf["chains"], block=a.block) for cf in gpu_cfgs}
            checker = G.Chaser(g, W, "thread", 64, block=a.block)
            rng = random.Random(a.order_seed)
            run.meta["regions"] = []
            for size in a.sizes:
                M = params.lines_in(size, a.line_bytes)
                regions = {}
                for route in gpu_routes:
                    if route == "peer" and peer is None:
                        run.meta["skipped"].append({"route": route, "size": size, "reason": peer_reason})
                        print("NOT MEASURED %s %s: %s" % (route, params.fmt_size(size), peer_reason))
                        continue
                    try:
                        regions[route] = G.Region(g, route, M, W, dkey, peer=peer)
                    except G.PeerUnavailable as e:
                        run.meta["skipped"].append({"route": route, "size": size, "reason": str(e)})
                        print("NOT MEASURED %s %s: %s" % (route, params.fmt_size(size), e))
                        continue
                    run.meta["regions"].append(dict(regions[route].info, size_bytes=size))
                    res, _ = G.check_chains(checker, regions[route].ptr, M, W, a.seed, 8, a.fanout)
                    checks["%s/%d" % (route, size)] = res
                    ok = ok and res["ok"]
                    print("check %s %s: %s" % (route, params.fmt_size(size), "ok" if res["ok"] else "FAILED"))
                    for i, cf in enumerate(gpu_cfgs):
                        cres, _ = G.check_chains(chasers[cf["chains"]], regions[route].ptr, M, W, a.seed,
                                                 cf["rounds"], a.fanout, rng=random.Random(a.seed + i))
                        key = "%s/%d/c=%d" % (route, size, cf["chains"])
                        checks[key] = dict(cres, chains=cf["chains"], rounds=cf["rounds"], fanout=a.fanout)
                        ok = ok and cres["ok"]
                        if not cres["ok"]:
                            failed_cfgs.add((size, route, cf["chains"]))
                            run.meta["dropped_configs"].append({"route": route, "size": size, "chains": cf["chains"],
                                                                "rounds": cf["rounds"], "fanout": a.fanout,
                                                                "reason": "its own correctness check failed"})
                        print("check %s %s c=%d l=%d nu=%d: %s" % (route, params.fmt_size(size), cf["chains"],
                                                                   cf["rounds"], a.fanout,
                                                                   "ok" if cres["ok"] else "FAILED (not timed)"))
                run.write_meta()
                for rep in range(a.warmup + a.reps):
                    jobs = [(route, cf) for route in sorted(regions) for cf in gpu_cfgs
                            if (size, route, cf["chains"]) not in failed_cfgs]
                    rng.shuffle(jobs)
                    for pos, (route, cf) in enumerate(jobs):
                        c, l = cf["chains"], cf["rounds"]
                        ni = run.nonce_index(launch)
                        nonce_v = spec.nonce(a.seed, ni)
                        row = {"launch": launch, "route": route, "size_bytes": size, "lines_M": M,
                               "line_bytes": a.line_bytes, "offered_parallelism": c * a.fanout,
                               "chains": c, "rounds": l, "fanout": a.fanout,
                               "rep": rep - a.warmup if rep >= a.warmup else rep,
                               "warmup": int(rep < a.warmup), "order_pos": pos, "nonce_index": ni,
                               "nonce": "%016x" % nonce_v, "rate_interval": GPU_INTERVAL,
                               "t_unix_ns": common.unix_ns()}
                        row.update(common.clocks(nv, g, "before"))
                        r = chasers[c].run(regions[route].ptr, M, nonce_v, l, a.fanout, timing="service")
                        row.update(common.clocks(nv, g, "after"))
                        lines = c * l * a.fanout
                        ms = r["chain_ms"]
                        lps = lines / (ms / 1e3) if ms > 0 else float("nan")
                        row.update(common.timing_fields(r))
                        row.update({"logical_lines": lines, "logical_lines_per_s": "%.6e" % lps,
                                    "logical_bytes_per_s": "%.6e" % (lps * a.line_bytes),
                                    "answer": "%016x" % r["answer"], "rate_basis": RATE_BASIS,
                                    "config_check": "passed"})
                        log.row(row)
                        if eligible({k: str(v) for k, v in row.items()}, checks):
                            lab = label(route, size, "c=%d" % c)
                            measured[lab] = measured.get(lab, 0) + 1
                        launch += 1
                    print("size %s rep %d/%d done" % (params.fmt_size(size), rep + 1, a.warmup + a.reps))
                for reg in regions.values():
                    reg.free()

        if "cpu" in a.routes:
            from . import cpu
            exe, rec = cpu.build()
            run.meta["cpu_build"] = rec
            run.meta["cpu_placement"] = cpu.placement(T)
            print("cpu placement: %s (%s)" % (run.meta["cpu_placement"]["coverage"],
                                              run.meta["cpu_placement"]["coverage_reason"]))
            run.meta["cpu_runs"] = []
            for size in a.sizes:
                M = params.lines_in(size, a.line_bytes)
                configs = [(cf["chains"], cf["rounds"], a.fanout, cf["group"]) for cf in cpu_cfgs]
                base_launch = launch
                n_cpu = len(configs) * (a.reps + a.warmup)
                run.nonce_index(base_launch + n_cpu - 1)
                nb = run.nonce_index(base_launch)

                held = []

                def on_row(r, size=size, M=M, base_launch=base_launch, nb=nb):
                    secs = float(r["seconds"])
                    lines = int(r["chains"]) * int(r["rounds"]) * int(r["fanout"])
                    lps = lines / secs if secs > 0 else float("nan")
                    held.append((int(r["config_idx"]), {
                        "launch": base_launch + int(r["nonce_index"]) - nb, "route": "cpu",
                        "size_bytes": size,
                        "lines_M": M, "line_bytes": a.line_bytes,
                        "offered_parallelism": int(r["threads"]) * int(r["group"]) * int(r["fanout"]),
                        "chains": r["chains"], "rounds": r["rounds"], "fanout": r["fanout"],
                        "group": r["group"], "threads": r["threads"], "rep": r["rep"],
                        "warmup": r["warmup"], "nonce_index": r["nonce_index"], "nonce": r["nonce"],
                        "rate_interval": CPU_INTERVAL, "cpu_seconds": r["seconds"],
                        "host_response_ms": "%.6f" % (float(r["host_seconds"]) * 1e3),
                        "logical_lines": lines, "logical_lines_per_s": "%.6e" % lps,
                        "logical_bytes_per_s": "%.6e" % (lps * a.line_bytes), "answer": r["answer"],
                        "rate_basis": RATE_BASIS, "t_unix_ns": common.unix_ns()}))
                try:
                    out = cpu.run(exe, M, W, a.seed, configs, threads=T, prefetch=a.cpu_prefetch,
                                  reps=a.reps, warmup=a.warmup, nonce_base=nb,
                                  check=True, dump_finals=True, on_row=on_row)
                except BaseException:
                    for _, row in held:
                        diag_log().row(dict(row, config_check="unverified (the CPU program failed or was stopped)"))
                    raise
                launch = base_launch + n_cpu
                good, recs = cpu.verify(out, configs, M, W, a.seed)
                checks["cpu/%d" % size] = {"ok": good, "configs": recs}
                ok = ok and good
                for k, cf in enumerate(configs):
                    if not recs[k]["ok"]:
                        run.meta["dropped_configs"].append({
                            "route": "cpu", "size": size, "chains": cf[0], "rounds": cf[1], "fanout": cf[2],
                            "group": cf[3], "reason": "its own correctness check failed (cpu.verify); its rows are "
                                                      "in results_failed_check.csv and are never counted"})
                for k, row in held:
                    if recs[k]["ok"]:
                        row["config_check"] = "passed"
                        log.row(row)
                        if eligible({x: str(v) for x, v in row.items()}, checks):
                            lab = label("cpu", size, "G=%s" % row["group"])
                            measured[lab] = measured.get(lab, 0) + 1
                    else:
                        diag_log().row(dict(row, config_check="failed"))
                run.meta["cpu_runs"].append({"size": size, "cmd": out["cmd"], "meta": out["meta"],
                                             "stderr": out["stderr"]})
                print("cpu %s: done, check %s" % (params.fmt_size(size), "ok" if good else "FAILED"))
        log.close()
        if diag[0] is not None:
            diag[0].close()
        run.meta["checks"] = checks
        common.finish_checks(run, ok, ran=bool(checks))
        common.finish_coverage(run, requested, measured, sum(measured.values()))
        common.finish_support(run, "throughput", measured)
        rc = common.exit_code(run)
    return rc


def _int(x):
    try:
        return int(str(x))
    except (TypeError, ValueError):
        return None


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def config_passed(r, checks):
    if not isinstance(checks, dict):
        return False
    route, size = r.get("route"), _int(r.get("size_bytes"))
    cfg = (_int(r.get("chains")), _int(r.get("rounds")), _int(r.get("fanout")))
    if size is None or None in cfg:
        return False
    if route == "cpu":
        grp = _int(r.get("group"))
        c = checks.get("cpu/%d" % size)
        recs = c.get("configs") if isinstance(c, dict) else None
        return any(isinstance(x, dict) and x.get("ok") is True and isinstance(x.get("config"), list)
                   and [_int(v) for v in x["config"]] == [cfg[0], cfg[1], cfg[2], grp] for x in (recs or []))
    c = checks.get("%s/%d/c=%d" % (route, size, cfg[0]))
    return (isinstance(c, dict) and c.get("ok") is True
            and (_int(c.get("chains")), _int(c.get("rounds")), _int(c.get("fanout"))) == cfg)


def eligible(r, checks):
    if str(r.get("warmup")) != "0" or str(r.get("config_check")) != "passed":
        return False
    if not common.finite_pos(r.get("logical_lines_per_s")):
        return False
    if r.get("route") != "cpu":
        if not common.valid_service(common.str_row(r)):
            return False
    elif not common.finite_pos(r.get("cpu_seconds")):
        return False
    return config_passed(r, checks)


def usable(r, checks):
    return eligible(r, checks)


def read_checks(run_dir):
    try:
        with open(os.path.join(run_dir, "meta.json")) as f:
            c = json.load(f).get("checks")
    except (OSError, ValueError, AttributeError):
        return {}
    return c if isinstance(c, dict) else {}


def write_summary(run_dir, checks=None):
    t, best = summaries(stats.read_csv(run_dir + "/results.csv"),
                        read_checks(run_dir) if checks is None else checks)
    from . import cpu_route
    scope = cpu_route.placement_scope(run_dir)
    for r in t + best:
        if r.get("route") == "cpu":
            r["scope"] = scope
    stats.write_csv(run_dir + "/summary.csv", t)
    stats.write_csv(run_dir + "/best_observed.csv", best)
    return t


def summaries(rows, checks):
    keys = ("route", "size_bytes", "line_bytes", "offered_parallelism", "chains", "group", "fanout",
            "rounds", "rate_interval")
    fails, unusable = {}, {}
    for r in rows:
        if r["warmup"] == "0" and r["route"] != "cpu" and r.get("hold_ok") != "1":
            k = tuple(r[x] for x in keys)
            fails[k] = fails.get(k, 0) + 1
        elif r["warmup"] == "0" and r.get("config_check") == "passed" and not eligible(r, checks):
            k = tuple(r[x] for x in keys)
            unusable[k] = unusable.get(k, 0) + 1

    def extra(grp, vals):
        d = stats.describe(vals)
        key = tuple(grp[0][x] for x in keys)
        return {"logical_lines_per_s_max": d.get("max"), "logical_bytes_per_s_median":
                (d["median"] * float(grp[0]["line_bytes"])) if d.get("n") else "",
                "n_hold_failures_excluded": fails.get(key, 0), "n_unusable_excluded": unusable.get(key, 0)}
    t = stats.summary_table(rows, keys, "logical_lines_per_s", pred=lambda r: usable(r, checks), extra=extra)
    best = {}
    for r in t:
        k = (r["route"], r["size_bytes"])
        if r.get("median") is not None and (k not in best or r["median"] > best[k]["median"]):
            best[k] = r
    return t, [
        {"route": k[0], "size_bytes": k[1],
         "best_observed_median_logical_lines_per_s": v["median"],
         "best_observed_median_logical_bytes_per_s": v["logical_bytes_per_s_median"],
         "at_offered_parallelism": v["offered_parallelism"], "at_group": v["group"],
         "rate_interval": v["rate_interval"],
         "note": "fastest observed rate of this workload; not an upper bound on the route"}
        for k, v in sorted(best.items())]


if __name__ == "__main__":
    sys.exit(main())
