"""latency: the latency of single dependent reads by one GPU thread, per memory route.

One thread follows one chain with fan-out 1: each line's address is the hash of the previous line. For every read the
kernel records the cycles from just before the line's loads are issued until all its words have arrived, and the
timers at the start and end of the timed reads give the nanoseconds per cycle of the launch. Routes: hbm (GPU
memory), host (pinned host memory), peer (another GPU's memory).

Example:  python -m mcl.latency --routes hbm,host,peer --sizes 1GiB,8GiB,60GiB
"""
import argparse
import math
import random
import sys

from . import common, numa, params, spec, stats
from .runlog import CsvLog, RunContext, dry_run

READ_FIELDS = ("launch", "route", "size_bytes", "rep", "read_idx", "cycles", "overhead_cycles",
               "ns", "ns_net")
LAUNCH_FIELDS = ("launch", "route", "size_bytes", "lines_M", "line_bytes", "rep", "order_pos",
                 "nonce_index", "nonce", "n_warm", "n_reads", "final", "ref_checked", "ref_ok",
                 "clk_cycles", "gt_ns", "ns_per_cycle", "mean_ns_per_step", "overhead_cycles",
                 "timer_ok", "timer_reject_reason", "t_unix_ns") + common.CLOCK_COLS

BASIS = {
    "cycles": "measured: SM cycles per read (clock64 bracket; machine-code order not inspected)",
    "ns": "ESTIMATE, not a validated per-read ns: cycles x the launch-average ns/cycle "
          "(globaltimer delta / clock64 delta of the whole timed loop)",
    "ns_net": "ESTIMATE, not a validated per-read ns: (cycles - timer overhead) x the launch-average ns/cycle "
              "(globaltimer delta / clock64 delta of the whole timed loop)",
}
READ_COLUMNS = {
    "launch": "the launch (launches.csv row) the read belongs to",
    "route": "memory route of the read (its launch's)", "size_bytes": "region size (its launch's)",
    "rep": "repetition (its launch's)", "read_idx": "index of the timed read in its launch, 0 .. n_reads-1",
    "cycles": BASIS["cycles"],
    "overhead_cycles": "measured: the launch's timer overhead, the minimum cycles of an empty bracket (256 tries)",
    "ns": BASIS["ns"] + "; empty when the launch is rejected",
    "ns_net": BASIS["ns_net"] + "; empty when the launch is rejected; may be < 0 (the overhead is a minimum)",
}
TSLOW_BASIS = ("ESTIMATE, not validated per-read ns: the route's ns_net statistic minus HBM's (median, p99) at the same "
               "size; ns_net = (cycles - the launch's timer overhead cycles) x the launch's globaltimer delta / clock64 "
               "delta (a launch-average ns per cycle over the whole timed loop); the per-read cycles are in "
               "summary.csv (value cycles)")


def _count(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    s = str(x if x is not None else "").strip()
    if s.lstrip("-").isdigit():
        return int(s)
    return None


def launch_problem(lr, cycles=None):
    dclk, dgt, ovh = _count(lr.get("clk_cycles")), _count(lr.get("gt_ns")), _count(lr.get("overhead_cycles"))
    probs = []
    if dclk is None or dclk <= 0:
        probs.append("clock64 delta %r is not > 0" % (lr.get("clk_cycles"),))
    if dgt is None or dgt <= 0:
        probs.append("globaltimer delta %r is not > 0" % (lr.get("gt_ns"),))
    if ovh is None or ovh < 0:
        probs.append("timer overhead %r is not an integer >= 0" % (lr.get("overhead_cycles"),))
    if cycles and dclk is not None and dclk > 0:
        top = max(cycles)
        if top > dclk:
            probs.append("a read of %d cycles exceeds the launch's whole timed loop of %d cycles (clock64 delta): "
                         "the timer record contradicts itself" % (top, dclk))
        elif sum(cycles) > dclk:
            probs.append("the launch's reads add up to %d cycles, more than its whole timed loop of %d cycles "
                         "(clock64 delta): the timer record contradicts itself" % (sum(cycles), dclk))
    return "; ".join(probs) or None


def usable_launches(launches):
    rows = launches.values() if isinstance(launches, dict) else (launches or [])
    return {str(r.get("launch")): r for r in rows if launch_problem(r) is None}


_NS_TOLERANCE = 0.005 + 1e-6


def _float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_check(launches, rows):
    lrows = list(launches.values()) if isinstance(launches, dict) else list(launches or [])
    by_id, dup = {}, set()
    for lr in lrows:
        k = str(lr.get("launch"))
        if k in by_id:
            dup.add(k)
        by_id[k] = lr
    reads = {}
    orphans = []
    for i, r in enumerate(rows):
        k = str(r.get("launch"))
        if k not in by_id:
            if k not in orphans:
                orphans.append(k)
            continue
        reads.setdefault(k, []).append((i, r))
    rejected = {}
    for k, lr in by_id.items():
        mine = reads.get(k, [])
        cyc = [c for c in (_count(r.get("cycles")) for _, r in mine) if c is not None and c >= 0]
        why = launch_problem(lr, cyc)
        if k in dup:
            why = "; ".join(x for x in (why, "launch id %s appears more than once in launches.csv" % k) if x)
        n = _count(lr.get("n_reads"))
        if n is None or n <= 0 or len(mine) != n:
            why = "; ".join(x for x in (why, "%d read rows in results.csv, n_reads %r" % (len(mine), lr.get("n_reads")))
                            if x)
        if why:
            rejected[k] = why
    valid, invalid, counts = [], [], {}
    for k, mine in reads.items():
        if k in rejected:
            continue
        lr = by_id[k]
        dclk, dgt, ovh, n = (_count(lr.get("clk_cycles")), _count(lr.get("gt_ns")), _count(lr.get("overhead_cycles")),
                             _count(lr.get("n_reads")))
        npc = dgt / float(dclk)
        seen = set()
        for i, r in mine:
            why = []
            for f in ("route", "size_bytes", "rep"):
                if str(r.get(f, "")).strip() != str(lr.get(f, "")).strip():
                    why.append("%s %r is not its launch's %r" % (f, r.get(f), lr.get(f)))
            if _count(r.get("overhead_cycles")) != ovh:
                why.append("overhead_cycles %r is not its launch's %r" % (r.get("overhead_cycles"), ovh))
            idx = _count(r.get("read_idx"))
            if idx is None or not 0 <= idx < n:
                why.append("read_idx %r is not in [0, %d)" % (r.get("read_idx"), n))
            elif idx in seen:
                why.append("read_idx %d appears twice in launch %s" % (idx, k))
            else:
                seen.add(idx)
            cy = _count(r.get("cycles"))
            if cy is None or cy <= 0:
                why.append("cycles %r is not an integer > 0 (the raw read interval t1 - t0)" % (r.get("cycles"),))
            else:
                for f, want in (("ns", cy * npc), ("ns_net", (cy - ovh) * npc)):
                    got = _float(r.get(f))
                    if got is None:
                        why.append("%s %r is missing or not finite" % (f, r.get(f)))
                    elif abs(got - want) > _NS_TOLERANCE + 1e-12 * abs(want):
                        why.append("%s %r is not the value recomputed from cycles, overhead and the launch's deltas "
                                   "(%.2f)" % (f, r.get(f), want))
            if why:
                invalid.append((i + 1, k, "; ".join(why)))
            else:
                valid.append((i, r))
                lab = "%s/%s" % (lr.get("route"), _fmt_size(lr.get("size_bytes")))
                counts[lab] = counts.get(lab, 0) + 1
    valid.sort(key=lambda x: x[0])
    invalid.sort()
    return {"valid": [r for _, r in valid], "counts": counts, "rejected": rejected, "invalid": invalid,
            "orphans": orphans}


def _fmt_size(s):
    try:
        return params.fmt_size(int(s))
    except (TypeError, ValueError):
        return str(s)


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.latency", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    params.add_numa(p)
    p.add_argument("--routes", type=params.str_list, default=["hbm", "host", "peer"])
    p.add_argument("--sizes", type=params.size_list, default=params.size_list("1GiB,8GiB,60GiB"),
                   help="region sizes (each route gets a region of this size)")
    p.add_argument("--reads", type=params.int_range(1, params.MAX_READS), default=20000,
                   help="timed dependent reads per launch (>= 1)")
    p.add_argument("--warm-reads", type=params.int_range(0, params.MAX_WARM_READS), default=1000,
                   help="untimed reads before them (>= 0)")
    p.add_argument("--clip-to", type=params.parse_size, default=None,
                   help="drop the sizes larger than this (latency.sbatch: the campaign's host size)")
    p.add_argument("--reps", type=params.reps_t, default=5, help="launches per route and size (>= 1)")
    p.add_argument("--peer-device", type=params.int_range(0, 63), default=1)
    p.add_argument("--order-seed", type=int, default=12345)
    p.add_argument("--ref-check", choices=("first", "all", "none"), default="first",
                   help="check the chain's final value against the Python reference "
                        "(first launch of every route/size, every launch, or none)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    W = a.line_bytes // 8
    dropped = []
    if a.clip_to is not None:
        dropped = [s for s in a.sizes if s > a.clip_to]
        a.sizes = [s for s in a.sizes if s <= a.clip_to]
        if not a.sizes:
            raise SystemExit("no size left after --clip-to %d" % a.clip_to)
    for r in a.routes:
        if r not in ("hbm", "host", "peer"):
            raise SystemExit("unknown route %r" % r)
    if a.reads + a.warm_reads >= 2**32:
        raise SystemExit("--reads + --warm-reads must be < 2^32")
    n_launch = len(a.routes) * len(a.sizes) * a.reps
    params.check_launches(n_launch)
    pinned = max(params.lines_in(s, a.line_bytes) * a.line_bytes for s in a.sizes) if "host" in a.routes else 0
    requested = ["%s/%s" % (r, params.fmt_size(s)) for s in a.sizes for r in a.routes]
    plan = {"routes": a.routes, "requested": requested, "sizes_dropped_by_clip_to": dropped,
            "sizes": [{"bytes": s, "human": params.fmt_size(s), "lines_M": params.lines_in(s, a.line_bytes)}
                      for s in a.sizes],
            "line_bytes": a.line_bytes, "reads": a.reads, "warm_reads": a.warm_reads,
            "reps": a.reps, "seed": a.seed, "device": a.device, "peer_device": a.peer_device,
            "launches": n_launch,
            "rows_expected": len(a.routes) * len(a.sizes) * a.reps * a.reads,
            "host_pinned_bytes_max": pinned}
    if a.dry_run:
        dry_run("latency", plan)
        return 0
    numa_plan = numa.maybe_bind(a, "mcl.latency", argv, uses_host="host" in a.routes)
    campaign = common.campaign_check(a.out_root, "latency", pinned)

    from . import gpu as G
    with RunContext("latency", a, a.out_root, a.run_tag) as run:
        numa.record(run, numa_plan)
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        run.meta["columns"] = {"results.csv": dict(READ_COLUMNS)}
        measured = {}
        cp, np = G.cupy()
        g = G.Gpu(a.device)
        gpus = [g]
        peer, peer_reason = None, None
        if "peer" in a.routes:
            n = cp.cuda.runtime.getDeviceCount()
            if n <= a.peer_device or a.peer_device == a.device:
                peer_reason = "peer device %d not visible (%d devices)" % (a.peer_device, n)
            else:
                peer = G.Gpu(a.peer_device)
                gpus.append(peer)
        nv = G.record_gpu_start(run, gpus, a)
        run.meta["peer_unavailable"] = peer_reason
        dkey = spec.data_key(a.seed)
        fns = g.functions(W, False)
        reads_log = CsvLog(run.path("results.csv"), READ_FIELDS)
        launch_log = CsvLog(run.path("launches.csv"), LAUNCH_FIELDS)
        cyc_dev = g.zeros(a.reads, cp.uint64)
        info_dev = g.zeros(6, cp.uint64)
        rng = random.Random(a.order_seed)
        run.meta["regions"] = []
        run.meta["skipped"] = []
        ok_all = True
        n_ref = 0
        rejected = []
        launch = 0
        for size in a.sizes:
            M = params.lines_in(size, a.line_bytes)
            regions = {}
            for route in a.routes:
                if route == "peer" and peer is None:
                    run.meta["skipped"].append({"route": route, "size": size, "reason": peer_reason})
                    print("NOT MEASURED %s %s: %s" % (route, params.fmt_size(size), peer_reason))
                    continue
                try:
                    regions[route] = G.Region(g, route, M, W, dkey, peer=peer)
                    run.meta["regions"].append(dict(regions[route].info, size_bytes=size))
                except G.PeerUnavailable as e:
                    run.meta["skipped"].append({"route": route, "size": size, "reason": str(e)})
                    print("NOT MEASURED %s %s: %s" % (route, params.fmt_size(size), e))
            run.write_meta()
            checked = set()
            for rep in range(a.reps):
                order = sorted(regions)
                rng.shuffle(order)
                for pos, route in enumerate(order):
                    reg = regions[route]
                    ni = run.nonce_index(launch)
                    nonce_v = spec.nonce(a.seed, ni)
                    lrow = {"launch": launch, "route": route, "size_bytes": size, "lines_M": M,
                            "line_bytes": a.line_bytes, "rep": rep, "order_pos": pos,
                            "nonce_index": ni, "nonce": "%016x" % nonce_v,
                            "n_warm": a.warm_reads, "n_reads": a.reads, "t_unix_ns": common.unix_ns()}
                    lrow.update(common.clocks(nv, g, "before"))
                    with g.device, g.stream:
                        fns["mcl_latency"]((1,), (32,), (np.uint64(reg.ptr), np.uint64(M), np.uint64(nonce_v),
                                                         np.uint32(a.warm_reads), np.uint32(a.reads),
                                                         cyc_dev, info_dev))
                        g.stream.synchronize()
                        cycles = cyc_dev.get(stream=g.stream)
                        info = [int(x) for x in info_dev.get(stream=g.stream)]
                    lrow.update(common.clocks(nv, g, "after"))
                    final, clk0, clk1, gt0, gt1, ovh = info
                    dclk, dgt = clk1 - clk0, gt1 - gt0
                    why = launch_problem({"clk_cycles": dclk, "gt_ns": dgt, "overhead_cycles": ovh},
                                         [int(cy) for cy in cycles])
                    npc = dgt / float(dclk) if why is None else None
                    do_ref = a.ref_check == "all" or (a.ref_check == "first" and route not in checked)
                    ref_ok = ""
                    if do_ref:
                        ref_v, _ = spec.chain_final(dkey, M, W, nonce_v, 0, a.warm_reads + a.reads, 1)
                        ref_ok = int(ref_v == final)
                        ok_all = ok_all and bool(ref_ok)
                        n_ref += 1
                        checked.add(route)
                        print("ref check %s %s: %s" % (route, params.fmt_size(size), "ok" if ref_ok else "FAILED"))
                    lrow.update({"final": "%016x" % final, "ref_checked": int(do_ref), "ref_ok": ref_ok,
                                 "clk_cycles": dclk, "gt_ns": dgt,
                                 "ns_per_cycle": "%.6f" % npc if why is None else "",
                                 "mean_ns_per_step": "%.3f" % (dgt / float(a.reads)) if why is None else "",
                                 "overhead_cycles": ovh, "timer_ok": int(why is None),
                                 "timer_reject_reason": why or ""})
                    launch_log.row(lrow)
                    rrows = [{"launch": launch, "route": route, "size_bytes": size, "rep": rep,
                              "read_idx": i, "cycles": int(cy), "overhead_cycles": ovh,
                              "ns": "%.2f" % (int(cy) * npc) if why is None else "",
                              "ns_net": "%.2f" % ((int(cy) - ovh) * npc) if why is None else ""}
                             for i, cy in enumerate(cycles)]
                    reads_log.rows(rrows)
                    lab = "%s/%s" % (route, params.fmt_size(size))
                    chk = read_check([common.str_row(lrow)], [common.str_row(x) for x in rrows])
                    if chk["counts"].get(lab):
                        measured[lab] = measured.get(lab, 0) + chk["counts"][lab]
                    lost = len(rrows) - chk["counts"].get(lab, 0)
                    if why is None and lost:
                        why = chk["rejected"].get(str(launch)) or "; ".join(sorted({w for _, _, w in chk["invalid"]}))
                        why = "%d of %d reads not usable: %s" % (lost, len(rrows), why[:500])
                    if why is not None:
                        rejected.append({"launch": launch, "label": lab, "reads": len(cycles), "reason": why})
                        print("TIMER RECORD REJECTED %s rep %d (launch %d): %s; its %d reads count for nothing"
                              % (lab, rep, launch, why, lost), file=sys.stderr)
                    else:
                        print("%s %s rep %d: mean step %.1f ns, ns/cycle %.4f" %
                              (route, params.fmt_size(size), rep, dgt / float(a.reads), npc))
                    launch += 1
            for reg in regions.values():
                reg.free()
        reads_log.close()
        launch_log.close()
        run.meta["checks"] = {"ref_ok_all": ok_all if n_ref else None, "ref_checks_run": n_ref}
        common.finish_checks(run, ok_all, ran=n_ref > 0)
        common.finish_coverage(run, requested, measured, sum(measured.values()))
        finish_rejected(run, rejected)
        common.finish_support(run, "latency", measured)
        rc = common.exit_code(run)
    return rc


def finish_rejected(run, rejected):
    by = {}
    for r in rejected:
        by[r["label"]] = by.get(r["label"], 0) + 1
    run.meta["timer_rejected"] = {"launches": len(rejected), "by_label": by, "detail": rejected[:50],
                                  "rule": "clock64 and globaltimer deltas integers > 0, timer overhead >= 0, no read "
                                          "(and not all reads together) longer than the timed loop's clock64 delta "
                                          "(latency.launch_problem); every read row as latency.read_check accepts it"}
    if rejected and run.meta.get("status_override") != "check_failed":
        run.meta["status_override"] = "incomplete"
        print("INCOMPLETE: %d launch(es) with an unusable timer record (%s): their reads are not evidence"
              % (len(rejected), ", ".join("%s x%d" % kv for kv in sorted(by.items()))), file=sys.stderr)


def read_launches(run_dir):
    return stats.read_csv(run_dir + "/launches.csv")


def write_summary(run_dir):
    t, ts = summaries(stats.read_csv(run_dir + "/results.csv"), read_launches(run_dir))
    stats.write_csv(run_dir + "/summary.csv", t)
    stats.write_csv(run_dir + "/tslow.csv", ts)
    return t, ts


def summaries(rows, launches):
    rows = read_check(launches, rows)["valid"]
    keys = ("route", "size_bytes")
    t = stats.summary_table(rows, keys, "ns_net") + stats.summary_table(rows, keys, "ns") \
        + stats.summary_table(rows, keys, "cycles")
    for r in t:
        r["basis"] = BASIS[r["value"]]
    by = {(r["route"], r["size_bytes"]): r for r in t if r["value"] == "ns_net"}
    ts = []
    for (route, size), r in sorted(by.items()):
        h = by.get(("hbm", size))
        if route == "hbm" or h is None:
            continue
        ts.append({"route": route, "size_bytes": size, "value": "ns_net",
                   "t_slow_median_ns": r["median"] - h["median"],
                   "t_slow_p99_ns": r["p99"] - h["p99"],
                   "route_median_ns": r["median"], "hbm_median_ns": h["median"],
                   "basis": TSLOW_BASIS})
    return t, ts


if __name__ == "__main__":
    sys.exit(main())
