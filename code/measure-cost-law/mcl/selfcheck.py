"""selfcheck: the GPU environment and the kernels' correctness on small regions (the first step of the smoke job).

Records versions, devices and their facts, compiles the kernels for every line size and records their register and
local-memory use, and checks every kernel against the Python reference on every route available (hbm, host, and peer
when a second GPU is visible).

Example:  python -m mcl.selfcheck
"""
import argparse
import sys

from . import common, params, spec
from .runlog import RunContext, dry_run


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.selfcheck", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("64MiB"))
    p.add_argument("--chains", type=params.int_range(1, 4096), default=37)
    p.add_argument("--rounds", type=params.int_range(1, 64), default=3)
    p.add_argument("--fanouts", type=params.fanout_list_t, default=[1, 5, 33, 64])
    p.add_argument("--peer-device", type=params.int_range(0, 63), default=1)
    p.add_argument("--routes", type=params.str_list, default=["hbm", "host", "peer"],
                   help="routes that must be checked (hbm and host are always needed)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    for r in a.routes:
        if r not in ("hbm", "host", "peer"):
            raise SystemExit("unknown route %r" % r)
    if "hbm" not in a.routes or "host" not in a.routes:
        raise SystemExit("--routes must contain hbm and host (the detect check needs both)")
    plan = {"size": a.size, "chains": a.chains, "rounds": a.rounds, "fanouts": a.fanouts,
            "line_bytes": [64, 128, 256], "seed": a.seed, "routes": a.routes,
            "note": "every fan-out on every requested route; a route that cannot run makes the run incomplete"}
    if a.dry_run:
        dry_run("selfcheck", plan)
        return 0
    from . import gpu as G
    with RunContext("selfcheck", a, a.out_root, a.run_tag, nonces=False) as run:
        run.meta["plan"] = plan
        cp, np = G.cupy()
        g = G.Gpu(a.device)
        gpus = [g]
        peer = None
        n = cp.cuda.runtime.getDeviceCount()
        if "peer" in a.routes and n > a.peer_device and a.peer_device != a.device:
            peer = G.Gpu(a.peer_device)
            gpus.append(peer)
            run.meta["can_access_peer"] = cp.cuda.runtime.deviceCanAccessPeer(a.device, a.peer_device)
        run.meta["devices_visible"] = n
        G.record_gpu_start(run, gpus, a)
        results, ok = [], True
        hold = {"service_launches": 0, "hold_failures": 0}
        route_runs, route_bad = {}, set()
        dkey = spec.data_key(a.seed)
        for b in (64, 128, 256):
            W = b // 8
            for det in (False, True):
                g.functions(W, det)
            run.meta["kernels_compiled"] = g.kernel_report()
            M = params.lines_in(a.size, b)
            routes = ["hbm", "host"] + (["peer"] if peer is not None else [])
            regions = {}
            for r in routes:
                try:
                    regions[r] = G.Region(g, r, M, W, dkey, peer=peer)
                    run.meta.setdefault("regions", []).append(dict(regions[r].info, size_bytes=a.size))
                except G.PeerUnavailable as e:
                    results.append({"line_bytes": b, "route": r, "skipped": str(e)})
            nonce_v = spec.nonce(a.seed, spec.CHECK_NONCE_INDEX)
            for mode in ("thread", "warp"):
                ch = G.Chaser(g, W, mode, a.chains)
                for nu in a.fanouts:
                    ref_ans, ref_finals = spec.challenge(a.seed, M, W, nonce_v, a.chains, a.rounds, nu)
                    for r, reg in regions.items():
                        res = ch.run(reg.ptr, M, nonce_v, a.rounds, nu)
                        ans = res["answer"]
                        hold["service_launches"] += 1
                        hold["hold_failures"] += 1 - res["hold_ok"]
                        fin = ch.finals_host()
                        good = ans == ref_ans and fin == ref_finals
                        ok = ok and good
                        route_runs[r] = route_runs.get(r, 0) + 1
                        if not good:
                            route_bad.add(r)
                        results.append({"line_bytes": b, "mode": mode, "fanout": nu, "route": r,
                                        "answer_gpu": "%016x" % ans, "answer_ref": "%016x" % ref_ans,
                                        "finals_equal": fin == ref_finals, "hold_ok": res["hold_ok"],
                                        "ok": good})
                        print("b=%d %s nu=%d %s: %s" % (b, mode, nu, r, "ok" if good else "FAILED"))
                chd = G.Chaser(g, W, mode, a.chains, detect=True)
                pkey, thr = spec.place_key(7), spec.threshold("0.3")
                nu = a.fanouts[-1]
                res = chd.run(regions["hbm"].ptr, M, nonce_v, a.rounds, nu,
                              slow_ptr=regions["host"].ptr, pkey=pkey, thr=thr)
                ans = res["answer"]
                hold["service_launches"] += 1
                hold["hold_failures"] += 1 - res["hold_ok"]
                fin = chd.finals_host()
                cnt = [int(x) for x in chd.counts_host()]
                ref = [spec.chain_final(dkey, M, W, nonce_v, i, a.rounds, nu, pkey=pkey, thr=thr)
                       for i in range(a.chains)]
                good = fin == [v for v, _ in ref] and cnt == [s for _, s in ref] and \
                    ans == spec.answer_from_finals([v for v, _ in ref])
                ok = ok and good
                results.append({"line_bytes": b, "mode": mode, "fanout": nu, "route": "detect p=0.3",
                                "slow_reads": sum(cnt), "ok": good})
                print("b=%d %s detect p=0.3: %s (slow reads %d)" % (b, mode, "ok" if good else "FAILED", sum(cnt)))
            fns = g.functions(W, False)
            cyc = g.zeros(200, cp.uint64)
            info = g.zeros(6, cp.uint64)
            for r, reg in regions.items():
                with g.device, g.stream:
                    fns["mcl_latency"]((1,), (32,), (np.uint64(reg.ptr), np.uint64(M), np.uint64(nonce_v),
                                                     np.uint32(10), np.uint32(200), cyc, info))
                    g.stream.synchronize()
                    inf = [int(x) for x in info.get(stream=g.stream)]
                    cy = [int(x) for x in cyc.get(stream=g.stream)]
                ref_v, _ = spec.chain_final(dkey, M, W, nonce_v, 0, 210, 1)
                good = inf[0] == ref_v
                ok = ok and good
                if not good:
                    route_bad.add(r)
                npc = (inf[4] - inf[3]) / float(max(1, inf[2] - inf[1]))
                srt = sorted(cy)
                results.append({"line_bytes": b, "route": r, "kernel": "latency", "ok": good,
                                "median_cycles": srt[len(srt) // 2], "overhead_cycles": inf[5],
                                "ns_per_cycle": npc})
                print("b=%d latency %s: %s (median %d cycles, overhead %d, %.4f ns/cycle)"
                      % (b, r, "ok" if good else "FAILED", srt[len(srt) // 2], inf[5], npc))
            for reg in regions.values():
                reg.free()
        run.meta["results"] = results
        run.meta["routes_checked"] = sorted(r for r in route_runs if r not in route_bad)
        run.meta["hold"] = hold
        common.finish_checks(run, ok)
        common.finish_coverage(run, a.routes, route_runs, sum(route_runs.values()))
        rc = common.exit_code(run)
    return rc


if __name__ == "__main__":
    sys.exit(main())
