"""detect_batched: detect's challenge answered by a batched adversary that gathers the slow lines from host memory.

The slow lines (detect's placement rule, share p) are missing from GPU memory. In each round the adversary's kernel
collects the addresses of the slow lines it needs, the processors gather those lines from pinned host memory
(cpu/mcl_batched.c), and the lines are copied to the GPU before the round continues. The honest computation and a
GPU-load comparison run in the same program, so every mode is timed on the same path.

host_response_ms runs on the host clock from the release of the nonce to the answer in host memory. The times are
those of this implementation, not bounds on what an adversary can do. A results.csv row does not repeat its CPU scope:
that is meta.json workers.scope in the same run directory.

Example:  python -m mcl.detect_batched --size 60GiB --line-bytes 64 --fanout 64
"""
import argparse
import random
import sys
import time

from . import batched, budget, common, numa, params, spec, stats, unit_cost
from .runlog import CsvLog, RunContext, dry_run

MODES = ("batched", "hybrid", "gpuload", "gpuload_cycle")
CHEATERS = ("batched", "hybrid")
C_PATH = ("batched", "hybrid", "gpuload_cycle")
CUPY_PATH = ("honest", "gpuload")
ALL_MODES = ("honest",) + MODES
PATH_NAME = {"C": "C path (mclb_cheat: the cycle kernel launched from C, the answer read from the status block)",
             "CuPy": "CuPy path (gpu.Chaser.run: the detect kernel, a separate answer kernel, an 8-byte copy, a stream "
                     "synchronisation)"}
KEYS = ("mode", "p", "timing", "chains", "rounds", "fanout", "line_bytes")
CHALLENGE_WAIT_S = 120.0
LARGE = {"chains": 131072, "rounds": 64, "fanout": 64, "reps": 20, "warmup": 1}
ROUND_TRIP_LABEL = "per-round round-trip cost of this implementation at 1,024 chains"
LARGE_LABEL = ("large geometry (131,072 chains x 64 rounds x fan-out 64, a chase geometry of the response-time runs): the end-to-end "
               "batched challenge where a round's batch is large; times of this implementation, not a bound")


def geometry_label(chains, rounds, fanout):
    c, r, nu = int(chains), int(rounds), int(fanout)
    if c == 1024:
        return ROUND_TRIP_LABEL + " (%d rounds, fan-out %d; not the throughput scale)" % (r, nu)
    if (c, r, nu) == (LARGE["chains"], LARGE["rounds"], LARGE["fanout"]):
        return LARGE_LABEL
    return "%d chains x %d rounds x fan-out %d: not a production geometry" % (c, r, nu)


FIELDS = ((("launch", "rep", "warmup", "order_pos", "mode", "p", "thr", "chains", "rounds", "fanout", "line_bytes",
            "lines_M", "k_lines", "direct_max", "nonce_index", "nonce") + common.TIMING_COLS
           + ("t_prepared_ns", "t_nonce_ns", "t_answer_ns",
              "answer", "ref_answer", "ref_reduced", "answer_ok",
              "slow_visits", "slow_visits_max_chain", "slow_visit_fraction", "staged_visits", "direct_visits",
              "chain_rounds_slow", "chain_rounds_posted", "chain_rounds_direct", "rounds_any_slow",
              "cycles", "batches", "worker_batches", "piece_batches", "workers_allowed", "workers_used_max",
              "workers_used_sum", "h2d_staged_payload_bytes", "max_batch_lines", "copies",
              "c_ns_total", "c_ns_wait_gpu", "c_ns_deliver", "c_ns_launch", "placed_lines", "t_unix_ns"))
          + common.CLOCK_COLS)
TIME_NOTE = ("host clock from the release of the nonce (nonce-independent preparation done before it) to the answer in "
             "host memory, of this implementation (the fastest adversary route built here); not a bound on what a "
             "cheater can do")
EXCESS_FORMULA = ("median slow visits (with repeats, including hybrid direct reads) / excess median response time "
                  "(median host_response_ms - the honest median host_response_ms) (descriptive: a quotient of medians "
                  "of end-to-end times; not a delivery rate, not the route's rate, not a bound)")
P_NOTE = ("p: the nominal placement parameter (slow when mix(a ^ place_key) < floor(p 2^64)); the realised fraction "
          "of slow lines is realised_slow_line_fraction; not a measured saving")
ROUTE_NOTE = ("a routed benchmark: for each p the main HBM allocation keeps its full size and its slow slots are "
              "poisoned (every word complemented: invertible); this implementation sources those visits from the host "
              "mirror (batched: gathered on the host, copied into the device buffer 'staged'; hybrid and gpuload: "
              "loaded by the GPU from the mapped mirror). No memory is freed; nothing here shows that the slow data "
              "reside only on the host, and no detection threshold follows from these runs")
STAGED_NOTE = ("the device buffer 'staged' (capacity x line bytes) holds the latest batch and keeps earlier batches' "
               "payload until overwritten; it is not cleared between nonces; a waiting chain reads only the "
               "positions of its own requests of the cycle just delivered")
PINNED_SCOPE = ("explicit application requests of this program (cudaHostAlloc: mirror, staging, request list, status "
                "block, the GPU's answer slot); page rounding and driver-internal staging are not included")
ANSWER_SLOT_BYTES = 64
GPU_DUMMY_WORD_BYTES = 8
CHECK_RULE = ("compared EVERY run, warm-ups included, untimed: the published answer of every mode (honest, gpuload, "
              "batched, hybrid, gpuload_cycle) equals the reference answer of its own nonce (the detect kernel of a "
              "separate gpu.Chaser instance at the current placement), which equals the host's XOR reduction of that "
              "instance's per-chain finals; C-path modes also: staged + direct visits = slow visits, no overflow; "
              "gpuload_cycle also: no request posted, no batch, one cycle. "
              "Sampled once per p (check nonce): both detect-kernel instances and the C-path modes' finals and slow "
              "counts of selected chains against mcl/spec.py. The first disagreement ends the run")
OLD_COLUMNS_NOTE = ("excess_median_response_ms, ratio_to_honest, slow_visits_per_excess_s: against the honest p = 0 "
                    "median (CuPy path): for a C-path mode they include the launch-path difference "
                    "(path_difference_ms); gpuload_median_ms, ratio_to_gpuload: against the CuPy gpuload (another "
                    "launch path). Kept as before; the like-for-like columns are own_path_* and "
                    "*_gpuload_cycle")
OWN_PATH_NOTE = ("own_path_p0_median_ms: the median host_response_ms of THIS mode at p = 0 (the honest computation "
                 "through this mode's own kernel and launch path); own_path_excess_median_ms = median - it")
PATH_DIFF_NOTE = ("path_difference_ms: the median of this C-path mode at p = 0 minus the honest p = 0 median (CuPy path); "
                  "path_difference_p25_ms / _p75_ms: its spread, the difference of the two quartile pairs (p25 - p75 "
                  "and p75 - p25 of the two samples: the widest quartile-to-quartile gap, descriptive, not an "
                  "interval)")
VS_CYCLE_NOTE = ("ratio_to_gpuload_cycle: median / the median of gpuload_cycle at the same p (same kernel and launch "
                 "path); excess_ratio_to_gpuload_cycle: own_path_excess_median_ms / gpuload_cycle's "
                 "own_path_excess_median_ms at the same p; quotients of the two modes' medians at this p, geometry "
                 "and timing (no best is selected), not bounds")
COMPARATORS_NOTE = (
    "two denominators, both in this row at the same geometry, p and timing: ratio_to_gpuload = median / the median of "
    "detect's GPU-load cheater `gpuload` (the ordinary detect kernel, CuPy launch path: a lane's two slot loads can issue "
    "before either is hashed, and there are no per-round global atomics); ratio_to_gpuload_cycle = median / the median of "
    "`gpuload_cycle` (the GPU-load cheater in the cycle kernel and the C launch path). The cycle kernel first processes a "
    "lane's fast slots, reduces the slow count, then iterates the set bits of the slow mask, recomputing each address and "
    "loading and hashing each slow line; on a round with a direct slow load, lane 0 sets the round flag and adds to two "
    "shared counters (per-round global atomics). These costs depend on p, and subtracting each mode's own p = 0 median "
    "does not remove them. NEITHER ratio isolates the cost of the transfer route or of the launch path (no "
    "matched-implementation control exists); neither is a bound or a measured saving")
TIMING_BACKGROUND_NOTE = (
    "detect_batched times every mode with the gather workers spinning: the pool's "
    "session is on from before the first timed launch to after the last, so the honest and the GPU-load modes, which "
    "gather nothing, run with allocated CPUs polling (up to every CPU of the mask but the first). Comparisons between "
    "the modes of this program share that background (same-background); comparing with a standalone detect run, whose "
    "CPUs are idle, is not like for like. Contention, socket power effects and a timing shift are possible and were not "
    "measured. link, in contrast, sleeps the pool while it times a bulk transfer")


def batched_workers_count(lib):
    try:
        return int(lib.L.mclb_pool_size())
    except Exception:
        return None


ROW_LABEL = "median for this mode, p, geometry and timing; not a bound"


def label(mode, ps, timing):
    return "%s/p=%s/%s" % (mode, ps, timing)


def c_path_consistent(mode, r, ex):
    ok = r.requests + ex["direct_reads"] == sum(ex["slow"]) and ex["overflow"] == 0
    if mode == "gpuload_cycle":
        ok = ok and r.requests == 0 and r.deliveries == 0 and ex["posted"] == 0 and r.cycles == 1
    return ok


def valid_row(r):
    if r.get("warmup") != "0":
        return False
    if r.get("answer_ok") != "1":
        return False
    return common.valid_service(r) or common.is_response(r)


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.detect_batched", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    params.add_numa(p)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="region size: in HBM AND as a pinned host mirror of the same size")
    p.add_argument("--chains", type=params.chains_t, default=1024)
    p.add_argument("--rounds", type=params.rounds_t, default=64)
    p.add_argument("--fanout", type=params.int_range(1, batched.MAX_FANOUT), default=64)
    p.add_argument("--p", type=params.str_list, default=["0", "0.001", "0.003", "0.01", "0.03", "0.1"],
                   help="nominal placement parameters (decimal strings, 0 <= p < 1)")
    p.add_argument("--modes", type=params.str_list, default=list(MODES), help="cheating modes (the honest p = 0 "
                                                                              "baseline always runs)")
    p.add_argument("--hybrid-max", type=params.int_range(1, batched.MAX_FANOUT), default=4,
                   help="hybrid: a chain-round with at most this many slow lines loads them by the GPU")
    p.add_argument("--placement-seed", type=params.seed_t, default=7)
    p.add_argument("--reps", type=params.reps_t, default=100, help=">= 1 (per mode, p and timing)")
    p.add_argument("--warmup", type=params.warmup_t, default=3, help=">= 0")
    p.add_argument("--block", type=params.block_t, default=256, help="block of the detect kernel and the cycle kernel")
    p.add_argument("--threads", type=params.threads_t, default=0,
                   help="gather workers; 0 = every CPU of this process's mask but the first")
    p.add_argument("--chunk-bytes", type=params.parse_size, default=params.parse_size("64KiB"),
                   help="lines per gathered chunk (x line size); one copy per run of ready chunks")
    p.add_argument("--streams", type=params.int_range(0, 8), default=2,
                   help="copy streams of a batch (0 = on the kernel stream); the next cycle waits for them")
    p.add_argument("--min-parallel-lines", type=params.int_range(1, 1 << 30), default=batched.MIN_PARALLEL_LINES,
                   help="a batch smaller than this is gathered by the calling thread alone (default the minimum "
                        "piece + 1). Two or more workers are guaranteed only on the EVEN-PIECE path: a batch of more "
                        "than m lines that fits the staging without wrapping and holds at most workers x chunk "
                        "lines, with at least two workers allowed; on the chunk path whole chunks are claimed "
                        "dynamically and one worker may gather them all (workers_used counts who did)")
    p.add_argument("--min-piece-lines", type=params.int_range(0, 1 << 30), default=batched.MIN_PIECE_LINES,
                   help="m: a batch that holds at most workers x chunk lines is cut into min(workers, ceil(n / m)) "
                        "even pieces (0: chunks only)")
    p.add_argument("--timeout-s", type=params.int_range(1, 3600), default=60, help="per challenge")
    p.add_argument("--order-seed", type=int, default=12345)
    return p


def items_of(a):
    out = [("honest", "0", "service"), ("honest", "0", "response")]
    out += [(m, ps, "response") for m in a.modes for ps in a.p]
    return out


def schedule(a, items=None):
    items = items_of(a) if items is None else items
    rng = random.Random(a.order_seed)
    out = []
    for _ in range(a.warmup + a.reps):
        order = list(items)
        rng.shuffle(order)
        out.append(order)
    return out


def plan_of(a):
    W = a.line_bytes // 8
    M = params.lines_in(a.size, a.line_bytes)
    spec.validate(M, W, a.chains, a.rounds, a.fanout)
    params.check_block(a.block)
    for m in a.modes:
        if m not in MODES:
            raise SystemExit("--modes: %r is not one of %s" % (m, ", ".join(MODES)))
    if a.chunk_bytes % a.line_bytes or a.chunk_bytes < a.line_bytes:
        raise SystemExit("--chunk-bytes must be a positive multiple of the line size")
    thrs = {}
    for ps in a.p:
        try:
            thrs[ps] = spec.threshold(ps)
        except (ValueError, ArithmeticError) as e:
            raise SystemExit("bad --p value %r: %s" % (ps, e))
    items = items_of(a)
    n_launch = len(items) * (a.reps + a.warmup)
    params.check_launches(n_launch)
    cap = a.chains * a.fanout
    chunk_lines = a.chunk_bytes // a.line_bytes
    staging = -(-cap // chunk_lines) * chunk_lines * a.line_bytes
    pinned = M * a.line_bytes
    explicit = {"host_mirror": pinned, "staging": staging, "request_list": 8 * cap, "status_block": 64,
                "answer_slot": ANSWER_SLOT_BYTES}
    beyond = sum(v for k, v in explicit.items() if k != "host_mirror")
    dev = {"hbm_region": pinned, "staged": cap * a.line_bytes, "chain_states": a.chains * batched.STATE_WORDS * 8,
           "slots": 8 * cap, "finals": 8 * a.chains, "counters": batched.COUNTER_WORDS * 8, "round_flags": 8 * a.rounds,
           "check_counters": 64, "detect_chasers": 2 * (2 * 8 * a.chains + 8 + 24),
           "gpu_dummy_word": GPU_DUMMY_WORD_BYTES}
    dev_beyond = sum(v for k, v in dev.items() if k != "hbm_region")
    plan = {"geometry": geometry_label(a.chains, a.rounds, a.fanout),
            "device_explicit_bytes": dev, "device_beyond_region_bytes": dev_beyond,
            "device_scope": ("explicit allocations of this program (the HBM region, the cheater's buffers, the two "
                             "gpu.Chaser instances' finals, counts, answer and hold words, gpu.Gpu's 8-byte dummy "
                             "word); the CUDA context, modules, CuPy pool rounding and allocator overhead are not "
                             "included: an application byte sum, not the GPU's peak memory"),
            "gather": {"min_parallel_lines": a.min_parallel_lines, "min_piece_lines": a.min_piece_lines,
                       "min_piece_lines_from": ("a constant (the default %d), not chosen by a pre-run"
                                                % batched.MIN_PIECE_LINES if a.min_piece_lines == batched.MIN_PIECE_LINES
                                                else "given on the command line"),
                       "rule": batched.GATHER_RULE},
            "launch_paths": {"C": [m for m in C_PATH if m in a.modes], "CuPy": ["honest"] +
                             [m for m in CUPY_PATH if m in a.modes], "names": PATH_NAME},
            "region": {"lines_M": M, "line_bytes": a.line_bytes, "bytes_used": pinned, "hbm_copy": True,
                       "hbm_copy_full_size_slow_slots_poisoned_at_p": True, "host_mirror_bytes": pinned},
            "placement": ROUTE_NOTE, "staged_buffer": STAGED_NOTE, "p_meaning": P_NOTE,
            "host_pinned_bytes_max": pinned,
            "staging_bytes": staging, "request_list_bytes": 8 * cap, "status_bytes": 64,
            "answer_slot_bytes": ANSWER_SLOT_BYTES, "pinned_explicit_bytes": explicit, "pinned_scope": PINNED_SCOPE,
            "pinned_beyond_mirror_bytes": beyond, "pinned_bytes_total": pinned + beyond,
            "p": a.p, "thresholds": {k: str(v) for k, v in thrs.items()}, "modes": ["honest"] + list(a.modes),
            "items": [list(x) for x in items], "placement_seed": a.placement_seed,
            "place_key": "%016x" % spec.place_key(a.placement_seed), "chains": a.chains, "rounds": a.rounds,
            "fanout": a.fanout, "k_lines": a.chains * a.rounds * a.fanout, "hybrid_max": a.hybrid_max,
            "capacity_lines_per_cycle": cap, "chunk_bytes": a.chunk_bytes, "chunk_lines": chunk_lines,
            "copy_streams": a.streams, "threads_requested": a.threads, "block": a.block,
            "reps": a.reps, "warmup": a.warmup, "launches": n_launch, "seed": a.seed, "time_note": TIME_NOTE,
            "check_rule": CHECK_RULE}
    return plan, W, M, thrs, items


def main(argv=None):
    a = build_parser().parse_args(argv)
    plan, W, M, thrs, items = plan_of(a)
    if a.dry_run:
        dry_run("detect_batched", plan)
        return 0
    numa_plan = numa.maybe_bind(a, "mcl.detect_batched", argv, uses_host=True)
    campaign = common.campaign_check(a.out_root, "detect_batched", plan["host_pinned_bytes_max"])

    from . import gpu as G
    with RunContext("detect_batched", a, a.out_root, a.run_tag) as run:
        numa.record(run, numa_plan)
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        bud = budget.Budget(run)
        why = bud.check_start()
        if why:
            common.stop_before_measuring(run, "stopped_budget", common.EXIT_STOPPED_BUDGET, why)
        with batched.prerequisite(run, "building and loading the C library (cpu/mcl_batched.c)"):
            lib = batched.load(run)
        cpus, wrec = batched.start_pool_checked(run, lib, a.threads)
        run.add_finalizer(lambda: batched.fallback_pool_stop(run, lib))
        with batched.prerequisite(run, "opening the GPU (CuPy, the CUDA context)"):
            cp, np = G.cupy()
            g = G.Gpu(a.device)
        nv = G.record_gpu_start(run, [g], a)
        td = batched.Teardown(run, lib, g, workers=wrec)
        dkey = spec.data_key(a.seed)
        pkey = spec.place_key(a.placement_seed)
        b = a.line_bytes
        with batched.prerequisite(run, "allocating and filling the HBM region and the pinned host mirror"):
            hbm = td.own(G.Region(g, "hbm", M, W, dkey))
            host = td.own(G.Region(g, "host", M, W, dkey))
        run.meta["regions"] = [hbm.info, host.info]
        with batched.prerequisite(run, "compiling the batched kernels (NVRTC)"):
            fns, krec = batched.functions(g, W)
        run.meta["kernels_batched"] = {"W=%d" % W: krec}
        u = np.uint64
        cap = plan["capacity_lines_per_cycle"]
        with batched.prerequisite(run, "allocating the cheater's device and pinned buffers"):
            out = td.own(batched.DevBuf(g, 64, "counters of the placement and check kernels"))
            state = td.own(batched.DevBuf(g, a.chains * batched.STATE_WORDS * 8, "cheater: chain states"))
            slots = td.own(batched.DevBuf(g, cap * 8, "cheater: slot numbers of the waiting chains"))
            finals = td.own(batched.DevBuf(g, a.chains * 8, "cheater: chain finals"))
            staged = td.own(batched.DevBuf(g, cap * b, "cheater: delivered lines ('staged': " + STAGED_NOTE + ")"))
            ctr = td.own(batched.DevBuf(g, batched.COUNTER_WORDS * 8, "cheater: counters"))
            flags = td.own(batched.DevBuf(g, a.rounds * 8, "cheater: rounds with a slow read"))
            req = td.own(batched.HostBuf(g, 8 * cap, "cheater: request list (mapped)"))
            status = td.own(batched.HostBuf(g, 64, "cheater: status block (mapped)"))
            staging = td.own(batched.HostBuf(g, plan["staging_bytes"], "cheater: staging"))
        with batched.prerequisite(run, "loading the CUDA driver for the C library (libcuda.so.1)"):
            run.meta["cuda_for_c"] = lib.use_cuda_for(cp)
        run.meta["workers"] = dict(wrec, pool=lib.pool_record(), scope=batched.cpu_scope(wrec, lib.pool_record()))
        with g.device:
            with batched.prerequisite(run, "making the C context (mclb_ctx_new: streams, events)"):
                cx = td.ctx(lib.ctx(host._host, M, b, staging.host, plan["staging_bytes"], plan["chunk_lines"],
                                    a.streams, cap, a.min_parallel_lines, len(cpus), min_piece=a.min_piece_lines))
            with batched.prerequisite(run, "the cycle kernel's handle (mclb_cycle)"):
                cycle_fn, how = batched.handle(fns["mclb_cycle"], "mclb_cycle")
        run.meta["cycle_kernel"] = {"handle_from": how, "grid": -(-a.chains * 32 // a.block), "block": a.block,
                                    "staging_slots": cx.slots}
        grid = -(-a.chains * 32 // a.block)

        def gpu_counts(fn, args):
            with g.device:
                cx.zero(out.ptr, 32)
            with g.device, g.stream:
                fn((g.sm_count * 8,), (256,), args)
            g.sync("detect_batched: a placement or check kernel")
            with g.device:
                return cx.read_words(out.ptr, 4)

        realised = {}
        for ps, thr in sorted(set(thrs.items()) | {("0", 0)}):
            n = gpu_counts(fns["mcl_count_slow"], (u(M), u(pkey), u(thr), u(out.ptr)))[0]
            realised[ps] = {"slow_lines": n, "fraction": n / float(M), "thr": str(thr)}
        run.meta["realised_slow_lines"] = realised
        by_thr = {int(v["thr"]): v["slow_lines"] for v in realised.values()}
        placed = {"thr": 0}
        place_log = {"changes": 0, "lines_written": 0, "mismatches": []}

        def place(thr):
            old = placed["thr"]
            if thr == old:
                return 0
            n = gpu_counts(fns["mclb_place"], (u(hbm.ptr), u(M), u(dkey), u(pkey), u(thr), u(old), u(out.ptr)))[0]
            want = abs(by_thr[thr] - by_thr[old])
            place_log["changes"] += 1
            place_log["lines_written"] += n
            if n != want:
                place_log["mismatches"].append({"from": str(old), "to": str(thr), "written": n, "expected": want})
            placed["thr"] = thr
            return n

        with batched.prerequisite(run, "allocating the two detect Chasers (device arrays, the pinned answer slot)"):
            ch = G.Chaser(g, W, "warp", a.chains, block=a.block, detect=True)
            ref = G.Chaser(g, W, "warp", a.chains, block=a.block, detect=True)
        ch.wait_bound_s = ref.wait_bound_s = CHALLENGE_WAIT_S

        def reference(nonce_v, thr):
            rr = ref.run(hbm.ptr, M, nonce_v, a.rounds, a.fanout, slow_ptr=host.ptr, pkey=pkey, thr=thr,
                         timing="response")
            return int(rr["answer"]), spec.answer_from_finals(ref.finals_host())

        def prepare(thr, direct_max):
            with g.device:
                cx.zero(ctr.ptr, batched.COUNTER_WORDS * 8)
                cx.zero(flags.ptr, a.rounds * 8)
            c = batched.CheatCfg()
            vals = {"cycle_fn": cycle_fn, "grid": grid, "block": a.block, "region": hbm.ptr, "host_dev": host.ptr,
                    "M": M, "nonce": 0, "pkey": pkey, "thr": thr, "chains": a.chains, "rounds": a.rounds,
                    "fanout": a.fanout, "state": state.ptr, "slots": slots.ptr, "finals": finals.ptr,
                    "req_lines_dev": req.dev, "req_lines_host": req.host, "staged": staged.ptr,
                    "counters": ctr.ptr, "status_dev": status.dev, "status_host": status.host,
                    "round_flags": flags.ptr, "direct_max": direct_max, "cap": cap,
                    "timeout_ns": a.timeout_s * 1000000000}
            for k, v in vals.items():
                setattr(c, k, int(v))
            return c

        def run_cheat(c, nonce):
            c.nonce = nonce
            r = cx.cheat(c)
            return r, time.perf_counter_ns()

        def cheat_extra():
            with g.device:
                st = cx.read_words(state.ptr, a.chains * batched.STATE_WORDS)
                cn = cx.read_words(ctr.ptr, batched.COUNTER_WORDS)
                fl = cx.read_words(flags.ptr, a.rounds)
                fin = cx.read_words(finals.ptr, a.chains)
            slow = [st[i * batched.STATE_WORDS + 6] for i in range(a.chains)]
            return {"slow": slow, "direct": sum(st[i * batched.STATE_WORDS + 7] for i in range(a.chains)),
                    "posted": cn[3], "direct_reads": cn[4], "direct_rounds": cn[5], "overflow": cn[6],
                    "rounds_any": sum(1 for x in fl if x), "finals": fin}

        modes_dm = {"batched": 0, "hybrid": a.hybrid_max, "gpuload_cycle": a.fanout}

        checks, ok, answers = {}, True, set()
        check_nonce = spec.nonce(a.seed, spec.CHECK_NONCE_INDEX)
        check_ps = a.p if "0" in a.p else ["0"] + list(a.p)
        stop = bud.reserve("after the set-up (before the check phase)")
        for i, ps in enumerate(check_ps):
            if stop:
                break
            if i:
                stop = bud.reserve("in the check phase, before p=%s" % ps)
                if stop:
                    break
            thr = thrs.get(ps, 0)
            place(thr)
            if place_log["mismatches"]:
                checks["p=%s" % ps] = {"ok": False, "placement_change": place_log["mismatches"][-1]}
                ok = False
                print("check p=%s: FAILED (placement change %s)" % (ps, place_log["mismatches"][-1]))
                break
            pc = gpu_counts(fns["mclb_check_place"], (u(hbm.ptr), u(M), u(dkey), u(pkey), u(thr), u(out.ptr)))
            place_ok = pc[0] == by_thr[thr] and pc[1] == 0 and pc[2] == 0
            res, _ = G.check_chains(ch, hbm.ptr, M, W, a.seed, a.rounds, a.fanout, slow_ptr=host.ptr, pkey=pkey,
                                    thr=thr, rng=random.Random(a.seed + i))
            res_ref, _ = G.check_chains(ref, hbm.ptr, M, W, a.seed, a.rounds, a.fanout, slow_ptr=host.ptr, pkey=pkey,
                                        thr=thr, rng=random.Random(a.seed + 500 + i))
            rec = {"placement": {"ok": place_ok, "slow_lines_poisoned": pc[0], "slow_lines_not_poisoned": pc[1],
                                 "fast_lines_changed": pc[2], "slow_lines_counted": by_thr[thr]},
                   "detect_kernel": res, "reference_instance": res_ref}
            good = place_ok and res["ok"] and res_ref["ok"] and res["answer_gpu"] == res_ref["answer_gpu"]
            answers.add(res["answer_gpu"])
            rng = random.Random(a.seed + 1000 + i)
            picks = sorted(set([0, a.chains - 1] + [rng.randrange(a.chains) for _ in range(3)]))
            refs = {c: spec.chain_final(dkey, M, W, check_nonce, c, a.rounds, a.fanout, pkey=pkey, thr=thr)
                    for c in picks}
            for m in a.modes:
                if m not in C_PATH:
                    continue
                cfg = prepare(thr, modes_dm[m])
                try:
                    with g.device:
                        r, _ = run_cheat(cfg, check_nonce)
                except batched.CPathError as e:
                    rec[m] = {"ok": False, "error": str(e), "context_unsafe": e.unsafe}
                    rec["ok"] = False
                    checks["p=%s" % ps] = rec
                    checks["c_path_failure"] = {"p": ps, "mode": m, "error": str(e), "context_unsafe": e.unsafe,
                                                "rule": "a C-path failure stops every further mode and GPU step"}
                    run.meta["checks"] = checks
                    run.write_meta()
                    print("check p=%s: FAILED (%s: the C path failed: %s)" % (ps, m, e))
                    raise
                ex = cheat_extra()
                bad = [c for c in picks if ex["finals"][c] != refs[c][0] or ex["slow"][c] != refs[c][1]]
                consistent = c_path_consistent(m, r, ex)
                same = "%016x" % r.answer == res["answer_gpu"]
                rec[m] = {"ok": same and not bad and consistent, "answer": "%016x" % r.answer,
                          "answer_equals_detect_kernel": same, "chains_checked_vs_python": picks,
                          "chains_wrong": bad, "staged_visits": r.requests, "direct_visits": ex["direct_reads"],
                          "slow_visits": sum(ex["slow"]), "cycles": r.cycles, "batches": r.deliveries,
                          "staged_plus_direct_equal_slow_visits": consistent}
                good = good and rec[m]["ok"]
            rec["ok"] = good
            checks["p=%s" % ps] = rec
            ok = ok and good
            print("check p=%s: %s (detect kernel %s, answer %s)" % (ps, "ok" if good else "FAILED",
                                                                     "ok" if res["ok"] else "FAILED",
                                                                     res["answer_gpu"]))
            if not good:
                break
        if stop:
            checks["check_phase"] = {"complete": False, "stopped_by_budget": stop,
                                     "p_checked": [x[2:] for x in checks if x.startswith("p=")]}
        else:
            checks["answer_independent_of_p"] = len(answers) == 1
            ok = ok and len(answers) == 1
        run.meta["checks"] = checks
        run.write_meta()

        log = CsvLog(run.path("results.csv"), FIELDS)
        sched = schedule(a, items)
        bud.plan([("launch", rep, tuple(item), max(unit_cost.detect_estimate(
                      item[0], item[1], item[2], a.chains, a.rounds, a.fanout, b), 1e-6))
                  for rep, order in enumerate(sched) for item in order],
                 "the planned order (schedule): every repetition's launches in their positions")
        launch, measured, failed = 0, {}, None
        k = a.chains * a.rounds * a.fanout
        run.meta["timing_background"] = {
            "gather_workers_spinning_during_timed_schedule": True,
            "workers": batched_workers_count(lib),
            "applies_to": ["honest (service and response)", "gpuload", "gpuload_cycle", "batched", "hybrid",
                           "the placement and the untimed reference between launches"],
            "note": TIMING_BACKGROUND_NOTE}
        if ok and not stop:
            lib.spin(True)
        for rep, order in enumerate(sched):
            if not ok or failed or stop:
                break
            for pos, (mode, ps, timing) in enumerate(order):
                stop = bud.admit("launch", rep, (mode, ps, timing))
                if stop:
                    break
                thr = 0 if mode == "honest" else thrs[ps]
                n_placed = place(thr)
                if place_log["mismatches"]:
                    failed = "placement change to p=%s wrote %d lines, %d expected: nothing more measured" % (
                        ps, place_log["mismatches"][-1]["written"], place_log["mismatches"][-1]["expected"])
                    break
                ni = run.nonce_index(launch)
                row = {"launch": launch, "rep": rep - a.warmup if rep >= a.warmup else rep,
                       "warmup": int(rep < a.warmup), "order_pos": pos, "mode": mode, "p": ps, "thr": str(thr),
                       "chains": a.chains, "rounds": a.rounds, "fanout": a.fanout, "line_bytes": b, "lines_M": M,
                       "k_lines": k, "direct_max": modes_dm.get(mode, ""), "nonce_index": ni,
                       "placed_lines": n_placed, "t_unix_ns": common.unix_ns()}
                row.update(common.clocks(nv, g, "before"))
                cfail, r, ex = None, None, None
                with g.device:
                    cfg = prepare(thr, modes_dm[mode]) if mode in C_PATH else None
                    t_prep = time.perf_counter_ns()
                    nonce_v = spec.nonce(a.seed, ni)
                    t_nonce = time.perf_counter_ns()
                    if mode in C_PATH:
                        try:
                            r, t_answer = run_cheat(cfg, nonce_v)
                        except batched.CPathError as e:
                            cfail, t_answer = e, time.perf_counter_ns()
                    else:
                        r = ch.run(hbm.ptr, M, nonce_v, a.rounds, a.fanout, slow_ptr=host.ptr, pkey=pkey, thr=thr,
                                   timing=timing, t_nonce_ns=t_nonce)
                        t_answer = t_nonce + r["host_response_ns"] if timing == "response" else None
                row.update(common.clocks(nv, g, "after"))
                row.update({"nonce": "%016x" % nonce_v, "t_prepared_ns": t_prep, "t_nonce_ns": t_nonce,
                            "t_answer_ns": "" if t_answer is None else t_answer})
                if mode in C_PATH:
                    row.update({"timing": "response", "host_response_ms": "%.6f" % ((t_answer - t_nonce) / 1e6)})
                    if cfail is not None:
                        failed = "run %d (%s, p=%s): the C-path run failed: %s" % (launch, mode, ps, cfail)
                        row["answer_ok"] = 0
                        log.row(row)
                        log.close()
                        checks["runs"] = {"ok": False, "failure": failed, "launches": launch, "rule": CHECK_RULE,
                                          "context_unsafe": cfail.unsafe}
                        run.meta["checks"] = checks
                        run.write_meta()
                        print("CHECK FAILED, nothing more measured: %s" % failed, file=sys.stderr)
                        raise cfail
                    ex = cheat_extra()
                    answer = int(r.answer)
                    tot = sum(ex["slow"])
                    consistent = c_path_consistent(mode, r, ex)
                    row.update({
                        "slow_visits": tot, "slow_visits_max_chain": max(ex["slow"]),
                        "slow_visit_fraction": "%.6e" % (tot / float(k)), "staged_visits": r.requests,
                        "direct_visits": ex["direct_reads"],
                        "chain_rounds_slow": ex["posted"] + ex["direct_rounds"], "chain_rounds_posted": ex["posted"],
                        "chain_rounds_direct": ex["direct_rounds"], "rounds_any_slow": ex["rounds_any"],
                        "cycles": r.cycles, "batches": r.deliveries, "worker_batches": r.worker_deliveries,
                        "piece_batches": r.piece_deliveries, "workers_allowed": r.workers_allowed,
                        "workers_used_max": r.workers_used_max, "workers_used_sum": r.workers_used_sum,
                        "h2d_staged_payload_bytes": r.bytes, "max_batch_lines": r.max_requests, "copies": r.copies,
                        "c_ns_total": r.t_end - r.t_start, "c_ns_wait_gpu": r.ns_wait_gpu,
                        "c_ns_deliver": r.ns_deliver, "c_ns_launch": r.ns_launch})
                else:
                    row.update(common.timing_fields(r))
                    counts = [int(x) for x in ch.counts_host()]
                    tot = sum(counts)
                    answer = int(r["answer"])
                    consistent = True
                    row.update({"slow_visits": tot, "slow_visits_max_chain": max(counts),
                                "slow_visit_fraction": "%.6e" % (tot / float(k)), "staged_visits": 0,
                                "direct_visits": tot, "h2d_staged_payload_bytes": 0})
                ref_ans, ref_red = reference(nonce_v, thr)
                good = answer == ref_ans == ref_red and consistent
                row.update({"answer": "%016x" % answer, "ref_answer": "%016x" % ref_ans,
                            "ref_reduced": "%016x" % ref_red, "answer_ok": int(good)})
                if not good:
                    failed = ("run %d (%s, p=%s, %s%s): answer %016x, the reference %016x (its finals reduce to "
                              "%016x)%s" % (launch, mode, ps, timing, ", warm-up" if rep < a.warmup else "", answer,
                                            ref_ans, ref_red,
                                            "" if consistent else "; staged %s + direct %s vs slow visits %d" % (
                                                row.get("staged_visits"), row.get("direct_visits"), tot)))
                log.row(row)
                srow = common.str_row(row)
                if valid_row(srow):
                    lab = label(mode, ps, timing)
                    measured[lab] = measured.get(lab, 0) + 1
                launch += 1
                bud.done()
                if failed:
                    break
            if failed or stop:
                break
            if (rep + 1) % 10 == 0 or rep + 1 == a.warmup + a.reps:
                print("rep %d/%d done" % (rep + 1, a.warmup + a.reps))
        lib.spin(False)
        log.close()
        if not place_log["mismatches"] and td.quiesce("before the HBM copy is restored"):
            place(0)
        checks["placements"] = dict(place_log, ok=not place_log["mismatches"])
        checks["runs"] = {"ok": failed is None, "failure": failed, "launches": launch, "rule": CHECK_RULE}
        ok = ok and failed is None and not place_log["mismatches"]
        if failed:
            print("CHECK FAILED, nothing more measured: %s" % failed, file=sys.stderr)
        run.meta["checks"] = checks
        common.finish_checks(run, ok, ran="check_phase" not in checks)
        common.finish_coverage(run, [label(*x) for x in items], measured, sum(measured.values()))
        common.finish_support(run, "detect_batched", measured)
        bud.finish(run)
        rc = common.exit_code(run)
    return rc


def _median(xs):
    d = stats.describe(xs)
    return d.get("median") if xs else None


def response_ms(r):
    return (int(r["t_answer_ns"]) - int(r["t_nonce_ns"])) / 1e6


def _quartiles(xs):
    v = sorted(float(x) for x in xs)
    return stats.quantile(v, 0.25), stats.quantile(v, 0.75)


PER_CYCLE_NOTE = ("per cycle: c_ns_deliver_per_cycle = median c_ns_deliver / median cycles, "
                  "c_ns_wait_gpu_per_cycle likewise (ns; a ratio of the medians of the run's rows, descriptive); "
                  "worker_batches_median: the batches of ONE CHALLENGE gathered by at least one worker (a count per "
                  "challenge, median over the rows; denominator one challenge, not a cycle"
                  "); worker_batches_per_batch_median: the median over the rows with at least one batch "
                  "of worker_batches / batches (the share of a challenge's batches gathered by workers); "
                  "workers_used_max: the most workers counted in one batch")


def summarize(rows, meta=None):
    meta = meta if isinstance(meta, dict) else {}
    realised = meta.get("realised_slow_lines") or {}
    scope = batched.scope_columns(meta)
    sel = [r for r in rows if valid_row(r)]
    resp = [dict(r, host_response_ms=response_ms(r)) for r in sel if r.get("timing") == "response"]
    by = {}
    for r in resp:
        by.setdefault((r["mode"], r["p"], r["chains"], r["rounds"], r["fanout"], r["line_bytes"]), []).append(
            float(r["host_response_ms"]))

    def med(mode, ps, g):
        xs = by.get((mode, ps) + g)
        return _median(xs) if xs else None

    def extra(grp, vals):
        d = stats.describe(vals)
        r0 = grp[0]
        mode, ps = r0["mode"], r0["p"]
        geo = (r0["chains"], r0["rounds"], r0["fanout"], r0["line_bytes"])
        path = "C" if mode in C_PATH else "CuPy"
        out = {"geometry": geometry_label(r0["chains"], r0["rounds"], r0["fanout"]), "launch_path": path,
               "note": TIME_NOTE, "p_meaning": P_NOTE,
               "realised_slow_line_fraction": (realised.get(ps) or {}).get("fraction", "")}
        for col in ("slow_visits", "staged_visits", "direct_visits", "h2d_staged_payload_bytes", "cycles", "batches",
                    "worker_batches", "piece_batches", "workers_allowed", "workers_used_max", "max_batch_lines",
                    "c_ns_wait_gpu", "c_ns_deliver", "c_ns_launch", "rounds_any_slow", "chain_rounds_slow"):
            xs = [float(r[col]) for r in grp if r.get(col) not in ("", None)]
            out[col + "_median"] = _median(xs) if xs else ""
        cyc = out["cycles_median"]
        for col in ("c_ns_deliver", "c_ns_wait_gpu"):
            m = out[col + "_median"]
            out[col + "_per_cycle"] = m / cyc if cyc not in ("", None) and cyc > 0 and m != "" else ""
        share = [int(r["worker_batches"]) / float(int(r["batches"])) for r in grp
                 if str(r.get("batches", "")).isdigit() and int(r["batches"]) > 0
                 and str(r.get("worker_batches", "")).isdigit()]
        out["worker_batches_per_batch_median"] = _median(share) if share else ""
        out["per_cycle_note"] = PER_CYCLE_NOTE
        out["label"] = ROW_LABEL
        base_med = med("honest", "0", geo)
        if base_med is not None:
            extra_ms = d["median"] - base_med
            out["excess_median_response_ms"] = extra_ms
            out["ratio_to_honest"] = d["median"] / base_med if base_med else ""
            sv = out["slow_visits_median"]
            if sv not in ("", None) and sv > 0 and extra_ms > 0:
                out["slow_visits_per_excess_s"] = sv / (extra_ms / 1e3)
                out["slow_visits_per_excess_s_is"] = EXCESS_FORMULA
        gm = med("gpuload", ps, geo)
        if mode in CHEATERS and gm is not None:
            out["gpuload_median_ms"] = gm
            out["ratio_to_gpuload"] = d["median"] / gm if gm else ""
        out["old_columns_note"] = OLD_COLUMNS_NOTE
        if mode in CHEATERS:
            out["comparators_note"] = COMPARATORS_NOTE
        own0 = med(mode, "0", geo) if mode != "honest" else base_med
        if own0 is not None:
            out["own_path_p0_median_ms"] = own0
            out["own_path_excess_median_ms"] = d["median"] - own0
            out["own_path_note"] = OWN_PATH_NOTE
        if mode in C_PATH and by.get((mode, "0") + geo) and by.get(("honest", "0") + geo):
            c25, c75 = _quartiles(by[(mode, "0") + geo])
            h25, h75 = _quartiles(by[("honest", "0") + geo])
            out["path_difference_ms"] = med(mode, "0", geo) - base_med
            out["path_difference_p25_ms"] = c25 - h75
            out["path_difference_p75_ms"] = c75 - h25
            out["path_difference_note"] = PATH_DIFF_NOTE
        if mode in CHEATERS:
            gc = med("gpuload_cycle", ps, geo)
            gc0 = med("gpuload_cycle", "0", geo)
            if gc is not None:
                out["gpuload_cycle_median_ms"] = gc
                out["ratio_to_gpuload_cycle"] = d["median"] / gc if gc else ""
                if own0 is not None and gc0 is not None:
                    gex = gc - gc0
                    out["gpuload_cycle_own_path_excess_median_ms"] = gex
                    out["excess_ratio_to_gpuload_cycle"] = (d["median"] - own0) / gex if gex > 0 else ""
                out["vs_gpuload_cycle_note"] = VS_CYCLE_NOTE
        out.update(scope)
        return out

    t = stats.summary_table(resp, KEYS, "host_response_ms", extra=extra)
    t += stats.summary_table([r for r in sel if r.get("timing") == "service"], KEYS, "device_service_ms",
                             extra=lambda grp, vals: dict(scope, geometry=geometry_label(
                                 grp[0]["chains"], grp[0]["rounds"], grp[0]["fanout"]), launch_path="CuPy",
                                 label=ROW_LABEL))
    return t


def write_summary(run_dir):
    import json
    import os
    rows = stats.read_csv(run_dir + "/results.csv")
    try:
        with open(os.path.join(run_dir, "meta.json")) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        meta = {}
    t = summarize(rows, meta)
    stats.write_csv(run_dir + "/summary.csv", t)
    return t


if __name__ == "__main__":
    sys.exit(main())
