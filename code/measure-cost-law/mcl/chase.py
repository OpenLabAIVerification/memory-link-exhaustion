"""chase: the honest challenge on one GPU, with the region in GPU memory.

The challenge (mcl/spec.py) runs c chains of l rounds with fan-out nu over the region's lines. For every
configuration of --chains, --rounds, --fanout and --modes and every timing of --timings, the program times --reps
challenges with fresh nonces after --warmup launches, in a shuffled order (--order-seed). Each configuration is
checked against the Python reference first (--check-cpu: also against the processor program).

Timings: service (device_service_ms: CUDA events from the start of the chase to the answer in host memory) and
response (host_response_ms: host clock from the nonce to the answer, in a warm process).

Example:  python -m mcl.chase --size 60GiB --chains 1024,16384 --rounds 64 --fanout 1,8,64
"""
import argparse
import itertools
import random
import sys
import time

from . import common, params, spec, stats
from .runlog import RunContext, dry_run

KEYS = ("mode", "chains", "rounds", "fanout", "line_bytes")
FIELDS = (("launch", "rep", "warmup", "order_pos", "mode", "chains", "rounds", "fanout",
           "line_bytes", "lines_M", "k_lines", "nonce_index", "nonce") + common.TIMING_COLS
          + ("answer", "t_unix_ns") + common.CLOCK_COLS)


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.chase", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="region size C in HBM (default 60GiB; GB = 10^9, GiB = 2^30)")
    p.add_argument("--chains", type=params.chains_list_t, default=[1024, 16384, 131072])
    p.add_argument("--rounds", type=params.rounds_list_t, default=[64])
    p.add_argument("--fanout", type=params.fanout_list_t, default=[1, 8, 64])
    p.add_argument("--modes", type=params.str_list, default=["warp", "thread"],
                   help="thread: one thread per chain; warp: one warp (32 lanes) per chain")
    p.add_argument("--timings", type=params.timings_list, default=["service", "response"],
                   help="service (device-service time), response (host nonce-to-answer); default both")
    p.add_argument("--reps", type=params.reps_t, default=50, help="timed repetitions R per configuration and timing (>= 1)")
    p.add_argument("--warmup", type=params.warmup_t, default=3, help="warm-up launches per configuration and timing (>= 0)")
    p.add_argument("--block", type=params.block_t, default=256, help="threads per block (multiple of 32)")
    p.add_argument("--order-seed", type=int, default=12345)
    p.add_argument("--no-check", action="store_true", help="skip the correctness checks")
    p.add_argument("--check-cpu", action="store_true",
                   help="also compare with the C CPU route (allocates the region in host RAM)")
    return p


def configs_of(a):
    out = []
    for mode, c, l, nu in itertools.product(a.modes, a.chains, a.rounds, a.fanout):
        if mode not in ("thread", "warp"):
            raise SystemExit("unknown mode %r" % mode)
        out.append({"mode": mode, "chains": c, "rounds": l, "fanout": nu})
    return out


def label(cf, timing, line_bytes):
    return "%s/c=%d/l=%d/nu=%d/b=%d/%s" % (cf["mode"], cf["chains"], cf["rounds"], cf["fanout"],
                                         line_bytes, timing)


def main(argv=None):
    a = build_parser().parse_args(argv)
    params.check_block(a.block)
    W = a.line_bytes // 8
    M = params.lines_in(a.size, a.line_bytes)
    cfgs = configs_of(a)
    for cf in cfgs:
        spec.validate(M, W, cf["chains"], cf["rounds"], cf["fanout"])
    cpu_uniq = sorted({(cf["chains"], cf["rounds"], cf["fanout"]) for cf in cfgs})
    if a.check_cpu:
        params.check_cpu_plan([(c, l, nu, 8) for c, l, nu in cpu_uniq])
    n_launch = len(cfgs) * len(a.timings) * (a.reps + a.warmup)
    params.check_launches(n_launch)
    plan = {
        "region": {"bytes_requested": a.size, "lines_M": M, "line_bytes": a.line_bytes,
                   "bytes_used": M * a.line_bytes, "route": "hbm"},
        "configs": [dict(cf, k_lines=cf["chains"] * cf["rounds"] * cf["fanout"]) for cf in cfgs],
        "timings": a.timings, "reps": a.reps, "warmup": a.warmup, "seed": a.seed,
        "order_seed": a.order_seed, "launches": n_launch, "host_pinned_bytes_max": 0,
        "nonces": "nonce(seed, index), index = this run's reserved range base + launch "
                  "(meta.json nonce_range); checks use index 2^64-1",
    }
    if a.dry_run:
        dry_run("chase", plan)
        return 0
    campaign = common.campaign_check(a.out_root, "chase", 0)

    from . import gpu as G
    with RunContext("chase", a, a.out_root, a.run_tag) as run:
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        g = G.Gpu(a.device)
        nv = G.record_gpu_start(run, [g], a)
        dkey = spec.data_key(a.seed)
        region = G.Region(g, "hbm", M, W, dkey)
        run.meta["region"] = region.info
        chasers = {}
        for cf in cfgs:
            key = (cf["mode"], cf["chains"])
            if key not in chasers:
                chasers[key] = G.Chaser(g, W, cf["mode"], cf["chains"], block=a.block)

        checks, ok = {}, True
        if not a.no_check:
            for idx, cf in enumerate(cfgs):
                res, _ = G.check_chains(chasers[(cf["mode"], cf["chains"])], region.ptr, M, W,
                                        a.seed, cf["rounds"], cf["fanout"],
                                        rng=random.Random(a.seed + idx))
                checks[str(idx)] = dict(cf, **res)
                ok = ok and res["ok"]
                print("check %s: %s answer=%s" % (cf, "ok" if res["ok"] else "FAILED", res["answer_gpu"]))
            if a.check_cpu:
                from . import cpu
                exe, rec = cpu.build()
                run.meta["cpu_build"] = rec
                r = cpu.run(exe, M, W, a.seed, [(c, l, nu, 8) for c, l, nu in cpu_uniq], reps=0,
                            check=True)
                cpu_ans = {u: r["checks"][i] for i, u in enumerate(cpu_uniq)}
                for idx, cf in enumerate(cfgs):
                    want = cpu_ans[(cf["chains"], cf["rounds"], cf["fanout"])]
                    got = checks[str(idx)]["answer_gpu"]
                    checks[str(idx)]["answer_cpu"] = want
                    checks[str(idx)]["cpu_agrees"] = want == got
                    ok = ok and want == got
                    print("cpu check %s: gpu=%s cpu=%s %s" % (cf, got, want, "ok" if want == got else "MISMATCH"))
        run.meta["checks"] = checks
        run.meta["checks_level"] = ("none" if a.no_check else
                                    "python_reference+cpu_route" if a.check_cpu else "python_reference")
        common.finish_checks(run, ok, ran=not a.no_check)
        run.write_meta()

        from .runlog import CsvLog
        log = CsvLog(run.path("results.csv"), FIELDS)
        rng = random.Random(a.order_seed)
        launch = 0
        measured = {}
        for rep in range(a.warmup + a.reps):
            order = [(i, t) for i in range(len(cfgs)) for t in a.timings]
            rng.shuffle(order)
            for pos, (idx, timing) in enumerate(order):
                cf = cfgs[idx]
                ch = chasers[(cf["mode"], cf["chains"])]
                ni = run.nonce_index(launch)
                k = cf["chains"] * cf["rounds"] * cf["fanout"]
                row = {"launch": launch, "rep": rep - a.warmup if rep >= a.warmup else rep,
                       "warmup": int(rep < a.warmup), "order_pos": pos, "mode": cf["mode"],
                       "chains": cf["chains"], "rounds": cf["rounds"], "fanout": cf["fanout"],
                       "line_bytes": a.line_bytes, "lines_M": M, "k_lines": k,
                       "nonce_index": ni, "t_unix_ns": common.unix_ns()}
                row.update(common.clocks(nv, g, "before"))
                nonce_v = spec.nonce(a.seed, ni)
                t_nonce = time.perf_counter_ns()
                r = ch.run(region.ptr, M, nonce_v, cf["rounds"], cf["fanout"], timing=timing,
                           t_nonce_ns=t_nonce)
                row.update(common.clocks(nv, g, "after"))
                row["nonce"] = "%016x" % nonce_v
                row.update(common.timing_fields(r))
                row["answer"] = "%016x" % r["answer"]
                log.row(row)
                srow = common.str_row(row)
                if rep >= a.warmup and (common.valid_service(srow) or common.is_response(srow)):
                    lab = label(cf, timing, a.line_bytes)
                    measured[lab] = measured.get(lab, 0) + 1
                launch += 1
            if rep == a.warmup - 1 or rep == a.warmup + a.reps - 1 or (rep - a.warmup) % 10 == 9:
                print("rep %d/%d done" % (rep + 1, a.warmup + a.reps))
        log.close()
        region.free()
        common.finish_coverage(run, [label(cf, t, a.line_bytes) for cf in cfgs for t in a.timings],
                               measured, sum(measured.values()))
        common.finish_support(run, "chase", measured)
        rc = common.exit_code(run)
    return rc


def hold_failures(rows, keys, pred=None):
    out = {}
    for r in rows:
        if (pred(r) if pred else (r.get("timing") == "service" and r.get("hold_ok") != "1")):
            k = tuple(r[x] for x in keys)
            out[k] = out.get(k, 0) + 1
    return out


def write_summary(run_dir):
    rows = stats.read_csv(run_dir + "/results.csv")
    meas = [r for r in rows if r["warmup"] == "0"]
    fails = hold_failures(meas, KEYS)
    unusable = hold_failures(meas, KEYS, common.unusable_service)
    bad_resp = hold_failures(meas, KEYS, lambda r: r.get("timing") == "response" and not common.is_response(r))

    def extra_rate(name):
        def extra(grp, vals):
            k = float(grp[0]["k_lines"])
            rounds = float(grp[0]["rounds"])
            d = stats.describe(vals)
            out = {"k_lines": int(k)}
            key = tuple(grp[0][x] for x in KEYS)
            if name == "device_service_ms":
                out["n_hold_failures_excluded"] = fails.get(key, 0)
                out["n_unusable_times_excluded"] = unusable.get(key, 0)
            else:
                out["n_unusable_times_excluded"] = bad_resp.get(key, 0)
            if d.get("median"):
                out["lines_per_s_at_median"] = k / (d["median"] / 1e3)
                out["mean_ns_per_round_at_median"] = d["median"] * 1e6 / rounds
                out["challenge_spread_p99_minus_p1_ms"] = d["p99"] - d["p1"]
                out["per_round_spread"] = "not measured"
            return out
        return extra

    t = stats.summary_table(meas, KEYS, "device_service_ms", pred=common.valid_service,
                            extra=extra_rate("device_service_ms"))
    t += stats.summary_table(meas, KEYS, "host_response_ms", pred=common.is_response,
                             extra=extra_rate("host_response_ms"))
    t += stats.summary_table(meas, KEYS, "chain_ms", pred=common.valid_service)
    stats.write_csv(run_dir + "/summary.csv", t)
    return t


if __name__ == "__main__":
    sys.exit(main())
