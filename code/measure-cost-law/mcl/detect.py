"""detect: the challenge with a known share p of the lines read from a slower route.

The region is held twice with the same content: in GPU memory, and as a mirror on the slow route. Line a is slow when
mix(a ^ place_key) < floor(p * 2^64) (--placement-seed), so the slow lines are a fixed, nested pseudorandom subset
and the answer does not depend on p. The kernel counts, per chain, the reads that went to the slow route.
--slow-route host (default): the mirror is in pinned host memory; peer: on another GPU (--peer-device); regen-pad:
there is no mirror, and the kernel rebuilds the slow lines from the seed (the region's content is a Philox pad).
Every p of --p is checked against the Python reference before it is timed.

Example:  python -m mcl.detect --size 60GiB --chains 1024 --rounds 64 --fanout 64
          python -m mcl.detect --size 60GiB --slow-route peer --peer-device 1
          python -m mcl.detect --size 60GiB --slow-route regen-pad
"""
import argparse
import random
import sys
import time

from . import common, numa, params, spec, stats
from .runlog import CsvLog, RunContext, dry_run

KEYS = ("p", "mode", "chains", "rounds", "fanout", "line_bytes")
FIELDS = (("launch", "rep", "warmup", "order_pos", "p", "thr", "mode", "chains", "rounds", "fanout",
           "line_bytes", "lines_M", "k_lines", "nonce_index", "nonce") + common.TIMING_COLS
          + ("slow_reads_total", "slow_reads_max_chain", "slow_frac_reads", "answer", "t_unix_ns")
          + common.CLOCK_COLS)
PEER_FIELDS = FIELDS + ("slow_route",) + common.PEER_CLOCK_COLS
REGEN_ROUTE = "regen-pad"
REGEN_FIELDS = FIELDS + ("slow_route",)


def fields_for(route):
    return PEER_FIELDS if route == "peer" else REGEN_FIELDS if route == REGEN_ROUTE else FIELDS


def regen_record(a, M, W, pad_key):
    from . import gpu as G
    return {
        "route": REGEN_ROUTE,
        "generator": dict(spec.GENERATOR_RECORD),
        "pad_key": "%016x" % pad_key,
        "calls_per_line": W // 2,
        "line_bytes": W * 8,
        "hidden_lines": "not read: a line a with mix(a ^ place_key) < thr (the placement of every detect route) is "
                        "computed by the kernel from the key (G(K, a)) instead of being loaded; the slow_reads_* "
                        "columns of results.csv count these regenerations; at p = 0 every line is loaded from HBM",
        "kernel_module": "-DMCL_DETECT=2 (mcl/kernels.cu, regen module: mcl_chase_*, mcl_fill_pad)",
        "kernel_names": list(G.REGEN_KERNEL_NAMES),
        "region": "one region in HBM of the measuring GPU, filled by mcl_fill_pad (the pad content); no mirror",
        "host_mirror_allocated": False,
        "peer_gpu_used": False,
        "measuring_device": a.device,
        "reference": "mcl/spec.py chain_final(content='pad'): the per-p checks compare the GPU's chains with it"}


def peer_idle_record(peer):
    import os
    from . import gpu as G
    from . import peerobs
    from .runlog import now_iso
    rec = {"claim_under_test": "the peer GPU runs nothing else during this run (the cheater's best case: a "
                               "neighbour in a real attack may be busy); only the one sample below is evidence, and "
                               "only for that instant",
           "checked_by": "nvidia-smi --query-compute-apps before the mirror is allocated (one sample, not monitoring)",
           "scope": "the peer GPU only (nvidia-smi -i <its UUID or PCI bus id>); no node-wide query; one instant",
           "observed_at": now_iso(), "this_process_pid": os.getpid()}
    if peer.smi_id:
        rec["compute_apps_before_allocation"] = G.run_cmd(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv", "-i", peer.smi_id])
    else:
        rec["compute_apps_before_allocation"] = {"not_queried": "no UUID or PCI bus id for the peer GPU"}
    o = peerobs.idle_observation(rec)
    rec.update(state=o["state"], best_case_supported=o["supported"], error=o["error"],
               listed_pids=[a["pid"] for a in o["listed"]], foreign_pids=[a["pid"] for a in o["foreign"]])
    return rec


def open_peer(cp, G, device, peer_device):
    n_dev = cp.cuda.runtime.getDeviceCount()
    if n_dev <= peer_device or peer_device == device:
        return None, "peer device %d not visible (%d devices; measuring device %d)" % (peer_device, n_dev, device)
    try:
        return G.Gpu(peer_device), None
    except cp.cuda.runtime.CUDARuntimeError as e:
        return None, ("peer device %d is visible (%d devices) but cannot be opened (context or stream): %s: %s"
                      % (peer_device, n_dev, type(e).__name__, e))


def setup_peer_route(run, cp, G, g, peer, peer_reason, device, peer_device):
    if peer is None:
        common.stop_before_measuring(run, "not_measured", common.EXIT_PEER_UNAVAILABLE, peer_reason,
                                     slow_route="peer", peer_device=peer_device)
    assert peer is not None
    try:
        G.enable_peer(g, peer)
    except (G.PeerUnavailable, cp.cuda.runtime.CUDARuntimeError) as e:
        common.stop_before_measuring(run, "not_measured", common.EXIT_PEER_UNAVAILABLE,
                                     "peer access from device %d to device %d cannot be enabled: %s"
                                     % (device, peer_device, e),
                                     slow_route="peer", peer_device=peer_device)
    run.meta["slow_route"] = {
        "route": "peer", "measuring_device": device, "peer_device": peer_device,
        "measuring_uuid": g.uuid, "peer_uuid": peer.uuid,
        "path_between": (run.meta.get("node_gpu_facts") or {}).get("topo_path"),
        "path_note": "nvidia-smi topo -p for this pair; which fabric served the reads was not observed",
        "peer_access_enabled_before_any_launch": True,
        "peer_gpu_otherwise_idle": peer_idle_record(peer),
        "host_mirror_allocated": False,
        "clock_samples": "NVML samples of both GPUs before and after every launch (results.csv: "
                         "sm_mhz_*, ... for the measuring GPU, peer_sm_mhz_*, ... for the peer GPU)"}
    run.write_meta()


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.detect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    params.add_numa(p)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="region size: in HBM AND as a pinned host mirror of the same size")
    p.add_argument("--chains", type=params.chains_t, default=1024)
    p.add_argument("--rounds", type=params.rounds_t, default=64)
    p.add_argument("--fanout", type=params.fanout_t, default=64)
    p.add_argument("--mode", choices=("warp", "thread"), default="warp")
    p.add_argument("--p", type=params.str_list, default=["0", "0.001", "0.003", "0.01", "0.03", "0.1"],
                   help="fractions of lines in host memory (decimal strings, 0 <= p < 1)")
    p.add_argument("--timings", type=params.timings_list, default=["service", "response"])
    p.add_argument("--placement-seed", type=params.seed_t, default=7)
    p.add_argument("--reps", type=params.reps_t, default=100, help=">= 1 (per p and timing)")
    p.add_argument("--warmup", type=params.warmup_t, default=3, help=">= 0")
    p.add_argument("--block", type=params.block_t, default=256)
    p.add_argument("--order-seed", type=int, default=12345)
    p.add_argument("--slow-route", choices=("host", "peer", REGEN_ROUTE), default="host",
                   help="where the slow lines are read from: host (default: a pinned host mirror) or peer (a mirror "
                        "on another GPU); regen-pad: nowhere, the kernel rebuilds them "
                        "from the seed (the region's content is a Philox pad). Never a fallback from one to another")
    p.add_argument("--peer-device", type=params.int_range(0, 63), default=1,
                   help="CUDA device index of the peer GPU (--slow-route peer; default 1, as in latency)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    params.check_block(a.block)
    W = a.line_bytes // 8
    M = params.lines_in(a.size, a.line_bytes)
    spec.validate(M, W, a.chains, a.rounds, a.fanout)
    thrs = {}
    for ps in a.p:
        try:
            thrs[ps] = spec.threshold(ps)
        except (ValueError, ArithmeticError) as e:
            raise SystemExit("bad --p value %r: %s" % (ps, e))
    if "0" not in thrs and not any(t == 0 for t in thrs.values()):
        print("note: no p = 0 baseline in --p; the summary's comparison columns will be empty")
    n_launch = len(thrs) * len(a.timings) * (a.reps + a.warmup)
    params.check_launches(n_launch)
    pkey = spec.place_key(a.placement_seed)
    peer_route = a.slow_route == "peer"
    regen_route = a.slow_route == REGEN_ROUTE
    pinned = 0 if (peer_route or regen_route) else M * a.line_bytes
    plan = {"region": {"lines_M": M, "line_bytes": a.line_bytes, "bytes_used": M * a.line_bytes,
                       "hbm_copy": True, "host_mirror_bytes": pinned},
            "host_pinned_bytes_max": pinned,
            "p": a.p, "thresholds": {k: str(v) for k, v in thrs.items()}, "timings": a.timings,
            "placement_seed": a.placement_seed, "place_key": "%016x" % pkey,
            "chains": a.chains, "rounds": a.rounds, "fanout": a.fanout, "mode": a.mode,
            "k_lines": a.chains * a.rounds * a.fanout, "reps": a.reps, "warmup": a.warmup,
            "launches": n_launch, "seed": a.seed}
    if peer_route:
        plan["slow_route"] = "peer"
        plan["peer_device"] = a.peer_device
        plan["region"]["peer_mirror_bytes"] = M * a.line_bytes
    pad_key = spec.pad_key(a.seed)
    if regen_route:
        plan["slow_route"] = REGEN_ROUTE
        plan["region"]["content"] = "philox-pad"
        plan["generator"] = dict(spec.GENERATOR_RECORD)
        plan["pad_key"] = "%016x" % pad_key
    if a.dry_run:
        dry_run("detect", plan)
        return 0
    numa_plan = numa.maybe_bind(a, "mcl.detect", argv, uses_host=True)
    campaign = common.campaign_check(a.out_root, "detect_peer" if peer_route else "detect_regen" if regen_route
                                     else "detect", pinned)

    from . import gpu as G
    with RunContext("detect", a, a.out_root, a.run_tag) as run:
        numa.record(run, numa_plan)
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        cp, np = G.cupy()
        g = G.Gpu(a.device)
        peer, peer_reason = None, None
        if peer_route:
            peer, peer_reason = open_peer(cp, G, a.device, a.peer_device)
        gpus = [g] + ([peer] if peer is not None else [])
        nv = G.record_gpu_start(run, gpus, a)
        dkey = spec.data_key(a.seed)
        if peer_route:
            setup_peer_route(run, cp, G, g, peer, peer_reason, a.device, a.peer_device)
            hbm = G.Region(g, "hbm", M, W, dkey)
            slow = G.Region(g, "peer", M, W, dkey, peer=peer, enable=False)
        elif regen_route:
            run.meta["slow_route"] = regen_record(a, M, W, pad_key)
            run.write_meta()
            hbm = G.Region(g, "pad", M, W, pad_key)
            slow = None
        else:
            hbm = G.Region(g, "hbm", M, W, dkey)
            slow = G.Region(g, "host", M, W, dkey)
        host = slow
        run.meta["regions"] = [hbm.info] if regen_route else [hbm.info, host.info]
        kmod = G.REGEN if regen_route else True
        slow_arg = pad_key if regen_route else host.ptr
        content = "pad" if regen_route else "words"
        fns = g.functions(W, kmod)
        realised = {}
        cnt = g.zeros(1, cp.uint64)
        with g.device, g.stream:
            for ps, thr in thrs.items():
                cnt.fill(0)
                fns["mcl_count_slow"]((g.sm_count * 8,), (256,), (np.uint64(M), np.uint64(pkey), np.uint64(thr), cnt))
                g.stream.synchronize()
                n = int(cnt.get(stream=g.stream)[0])
                realised[ps] = {"slow_lines": n, "fraction": n / float(M)}
        run.meta["realised_slow_lines"] = realised
        ch = G.Chaser(g, W, a.mode, a.chains, block=a.block, detect=kmod)

        checks, ok, answers = {}, True, set()
        for i, (ps, thr) in enumerate(thrs.items()):
            res, _ = G.check_chains(ch, hbm.ptr, M, W, a.seed, a.rounds, a.fanout, slow_ptr=slow_arg,
                                    pkey=pkey, thr=thr, rng=random.Random(a.seed + i), content=content)
            checks[ps] = res
            answers.add(res["answer_gpu"])
            ok = ok and res["ok"]
            print("check p=%s: %s answer=%s" % (ps, "ok" if res["ok"] else "FAILED", res["answer_gpu"]))
        same = len(answers) == 1
        checks["answer_independent_of_p"] = same
        ok = ok and same
        run.meta["checks"] = checks
        common.finish_checks(run, ok)
        if regen_route and not ok:
            run.meta["regen_checks_failed_before_timing"] = {
                "rule": "no timed launch is made after a failed reference check on the regen-pad route "
                        "(as on the peer route)",
                "failed": sorted(str(k) for k, v in checks.items()
                                 if (isinstance(v, dict) and not v.get("ok")) or v is False),
                "timed_launches_made": 0}
            run.write_meta()
            print("regen-pad reference check FAILED: this variant ends before any timed launch (meta.json "
                  "regen_checks_failed_before_timing)", file=sys.stderr)
            hbm.free()
            return common.exit_code(run)
        if peer_route and not ok:
            run.meta["peer_checks_failed_before_timing"] = {
                "rule": "no timed launch is made after a failed reference check on the peer route",
                "failed": sorted(str(k) for k, v in checks.items()
                                 if (isinstance(v, dict) and not v.get("ok")) or v is False),
                "timed_launches_made": 0}
            run.write_meta()
            print("peer-route reference check FAILED: this variant ends before any timed launch (meta.json "
                  "peer_checks_failed_before_timing)", file=sys.stderr)
            hbm.free()
            host.free()
            return common.exit_code(run)
        run.write_meta()

        log = CsvLog(run.path("results.csv"), fields_for(a.slow_route))
        rng = random.Random(a.order_seed)
        launch = 0
        measured = {}
        k = a.chains * a.rounds * a.fanout
        for rep in range(a.warmup + a.reps):
            order = [(ps, t) for ps in thrs for t in a.timings]
            rng.shuffle(order)
            for pos, (ps, timing) in enumerate(order):
                thr = thrs[ps]
                ni = run.nonce_index(launch)
                row = {"launch": launch, "rep": rep - a.warmup if rep >= a.warmup else rep,
                       "warmup": int(rep < a.warmup), "order_pos": pos, "p": ps, "thr": str(thr),
                       "mode": a.mode, "chains": a.chains, "rounds": a.rounds, "fanout": a.fanout,
                       "line_bytes": a.line_bytes, "lines_M": M, "k_lines": k, "nonce_index": ni,
                       "t_unix_ns": common.unix_ns()}
                row.update(common.clocks(nv, g, "before"))
                if peer_route:
                    row["slow_route"] = "peer"
                    row.update(common.peer_clocks(nv, peer, "before"))
                elif regen_route:
                    row["slow_route"] = REGEN_ROUTE
                nonce_v = spec.nonce(a.seed, ni)
                t_nonce = time.perf_counter_ns()
                r = ch.run(hbm.ptr, M, nonce_v, a.rounds, a.fanout, slow_ptr=slow_arg, pkey=pkey, thr=thr,
                           timing=timing, t_nonce_ns=t_nonce)
                row.update(common.clocks(nv, g, "after"))
                if peer_route:
                    row.update(common.peer_clocks(nv, peer, "after"))
                counts = [int(x) for x in ch.counts_host()]
                tot = sum(counts)
                row["nonce"] = "%016x" % nonce_v
                row.update(common.timing_fields(r))
                row.update({"slow_reads_total": tot, "slow_reads_max_chain": max(counts),
                            "slow_frac_reads": "%.6e" % (tot / float(k)), "answer": "%016x" % r["answer"]})
                log.row(row)
                srow = common.str_row(row)
                if rep >= a.warmup and (common.valid_service(srow) or common.is_response(srow)):
                    lab = "p=%s/%s" % (ps, timing)
                    measured[lab] = measured.get(lab, 0) + 1
                launch += 1
            if (rep + 1) % 10 == 0 or rep + 1 == a.warmup + a.reps:
                print("rep %d/%d done" % (rep + 1, a.warmup + a.reps))
        log.close()
        hbm.free()
        if host is not None:
            host.free()
        common.finish_coverage(run, ["p=%s/%s" % (ps, t) for ps in thrs for t in a.timings],
                               measured, sum(measured.values()))
        common.finish_support(run, "detect", measured)
        rc = common.exit_code(run)
    return rc


def auc(xs, ys):
    if not xs or not ys:
        return float("nan")
    allv = sorted([(v, 0) for v in xs] + [(v, 1) for v in ys])
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for t in range(i, j + 1):
            ranks[t] = (i + j) / 2.0 + 1.0
        i = j + 1
    rx = sum(r for r, (v, s) in zip(ranks, allv) if s == 0)
    n, m = len(xs), len(ys)
    return (rx - n * (n + 1) / 2.0) / (n * m)


def write_summary(run_dir):
    rows = stats.read_csv(run_dir + "/results.csv")
    meas = [r for r in rows if r["warmup"] == "0"]
    fails, unusable = {}, {}
    for r in meas:
        if r.get("timing") == "service" and r.get("hold_ok") != "1":
            fails[r["p"]] = fails.get(r["p"], 0) + 1
        elif common.unusable_service(r) or (r.get("timing") == "response" and not common.is_response(r)):
            k = (r["p"], r.get("timing"))
            unusable[k] = unusable.get(k, 0) + 1
    t = []
    for col, pred in (("device_service_ms", common.valid_service), ("host_response_ms", common.is_response)):
        sel = [r for r in meas if pred(r)]
        base = [float(r[col]) for r in sel if float(r["p"]) == 0.0]
        bd = stats.describe(base)

        def extra(grp, vals, base=base, bd=bd, col=col):
            d = stats.describe(vals)
            sr = [float(r["slow_reads_max_chain"]) for r in grp]
            out = {"slow_reads_max_chain_median": stats.describe(sr).get("median", ""),
                   "n_unusable_times_excluded": unusable.get((grp[0]["p"], grp[0]["timing"]), 0)}
            if col == "device_service_ms":
                out["n_hold_failures_excluded"] = fails.get(grp[0]["p"], 0)
            if base and vals:
                out.update({
                    "median_minus_p0_median_ms": d["median"] - bd["median"],
                    "frac_above_p0_max": sum(1 for v in vals if v > bd["max"]) / float(len(vals)),
                    "frac_above_p0_p99": sum(1 for v in vals if v > bd["p99"]) / float(len(vals)),
                    "auc_vs_p0": auc(vals, base),
                })
            return out
        t += stats.summary_table(sel, KEYS, col, extra=extra)
    t += stats.summary_table(meas, KEYS, "chain_ms", pred=common.valid_service)
    stats.write_csv(run_dir + "/summary.csv", t)
    return t


if __name__ == "__main__":
    sys.exit(main())
