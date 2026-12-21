"""link: the capacity of the host link, and the delivery of scattered lines from host memory.

Both measurements use one pinned, mapped host region of --size bytes, filled by the GPU with the challenge's content.
Bulk: contiguous copies between the host region and a GPU buffer, over a sweep of sizes, streams and directions.
Gathered: N random lines gathered by worker threads into pinned staging slots and copied to GPU memory, timed from the
indices on the host to the lines resident in GPU memory. Every transfer and delivery is verified, untimed. Rates are
those of this implementation. A gather row's CPU scope is meta.json workers.scope of the same run directory.

Example:  python -m mcl.link --size 60GiB
"""
import argparse
import ctypes
import random
import sys
import time

from . import batched, budget, common, numa, params, spec, stats, unit_cost
from .runlog import CsvLog, RunContext, dry_run

LINE_SIZES = (64, 128, 256)
MAX_LINES = 1 << 24
BEST_NOTE = ("best observed MEDIAN of this implementation (each configuration's median over its samples, the highest "
             "kept); not an upper bound on the link or the route")
SAMPLE_NOTE = "individual samples (results.csv rows); not medians, not bounds"
SUMMARY_NOTE = ("the distribution of one configuration's samples of this implementation (median, quantiles); not an "
                "upper bound on the link or the route")
BULK_POISON_XOR = 0xA5A5A5A5A5A5A5A5
PINNED_SCOPE = ("explicit application requests of this program (cudaHostAlloc: the region, the staging ring); page "
                "rounding and driver-internal staging are not included")
GROWTH_NOTE = ("4 -> all workers: growth = median lines/s with threads 0 (every worker) / median with threads 4, same "
               "line size, N, chunk and streams; 'grows' when the median with every worker is above every sample with "
               "4, 'does not grow' when it is at or below the median with 4, else 'overlaps'; a property of this "
               "implementation on this allocation (CPU scope), not of the link")
FIELDS = (("launch", "rep", "warmup", "order_pos", "kind", "direction", "bytes", "line_bytes", "lines",
           "threads_requested", "workers_allowed", "workers_used", "pieces", "max_worker_lines", "chunk_bytes",
           "chunk_lines", "streams", "staging_bytes",
           "slots", "nonce_index", "nonce", "host_ns", "event_ms", "lines_per_s", "bytes_per_s", "bytes_per_s_event",
           "c_ns_total", "c_ns_gathered", "c_ns_issued", "chunks", "copies", "by_workers", "by_caller", "ring_wraps",
           "session_begun_inside", "parts", "verified", "lines_checked", "pre_differing", "bad_lines",
           "host_sampled", "host_bad", "py_sampled", "py_bad", "t_unix_ns") + common.CLOCK_COLS)


def label(r):
    g = r.get
    if g("kind") == "bulk":
        return "bulk/%s/%s/s=%s" % (g("direction"), params.fmt_size(int(g("bytes"))), g("streams"))
    return "gather/b=%s/n=%s/t=%s/c=%s/s=%s" % (g("line_bytes"), g("lines"), g("threads_requested"),
                                               params.fmt_size(int(g("chunk_bytes"))), g("streams"))


def valid_row(r):
    if r.get("warmup") != "0":
        return False
    if r.get("kind") == "gather":
        return r.get("verified") == "1" and common.finite_pos(r.get("host_ns"))
    if r.get("kind") == "bulk":
        return (r.get("verified") == "1" and common.finite_pos(r.get("event_ms"))
                and common.finite_pos(r.get("host_ns")))
    return False


def rebuilt(r):
    out = dict(r)
    if r.get("kind") == "gather":
        n, b, ns = int(r["lines"]), int(r["line_bytes"]), int(r["host_ns"])
        out["lines_per_s"] = n * 1e9 / ns
        out["bytes_per_s"] = n * b * 1e9 / ns
    elif r.get("kind") == "bulk":
        z, ns, ev = int(r["bytes"]), int(r["host_ns"]), float(r["event_ms"])
        out["bytes_per_s"] = z * 1e9 / ns
        out["bytes_per_s_event"] = z / (ev / 1e3)
    return out


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.link", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    params.add_numa(p)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="the pinned host region (default 60GiB, the campaign's host size)")
    p.add_argument("--line-sizes", type=params.int_list, default=[64, 128, 256])
    p.add_argument("--lines", type=params.int_list_range(1, MAX_LINES),
                   default=[1024, 4096, 16384, 65536, 262144, 1048576, 4194304], help="batch sizes N")
    p.add_argument("--threads", type=params.int_list_range(0, params.MAX_THREADS), default=[1, 4, 0],
                   help="worker threads per delivery; 0 = every CPU of this process's mask but the first")
    p.add_argument("--chunk-bytes", type=params.size_list, default=params.size_list("64KiB,256KiB,1MiB"))
    p.add_argument("--streams", type=params.int_list_range(1, 8), default=[1, 2], help="copy streams per delivery")
    p.add_argument("--staging-bytes", type=params.parse_size, default=params.parse_size("64MiB"),
                   help="the pinned staging ring (in addition to the region)")
    p.add_argument("--bulk-sizes", type=params.size_list, default=params.size_list("64MiB,256MiB,1GiB,4GiB"))
    p.add_argument("--bulk-streams", type=params.int_list_range(1, 8), default=[1, 2, 4])
    p.add_argument("--reps", type=params.reps_t, default=10, help="timed repetitions per configuration (bulk and "
                                                                  "gather)")
    p.add_argument("--warmup", type=params.warmup_t, default=2, help="untimed repetitions before them")
    p.add_argument("--verify-sample-every", type=params.int_range(1, 1 << 30), default=64,
                   help="every k-th delivered line is also compared with the host region's own bytes (GPU)")
    p.add_argument("--py-sample", type=params.int_range(2, 64), default=4,
                   help="delivered lines per delivery copied back and checked against mcl/spec.py")
    p.add_argument("--min-parallel-lines", type=params.int_range(1, MAX_LINES), default=batched.MIN_PARALLEL_LINES,
                   help="a batch smaller than this is gathered by the calling thread alone (default the minimum "
                        "piece + 1). Two or more workers are guaranteed only on the EVEN-PIECE path: a batch of more "
                        "than m lines that fits the staging without wrapping and holds at most workers x chunk "
                        "lines, with at least two workers allowed; on the chunk path whole chunks are claimed "
                        "dynamically and one worker may gather them all (workers_used counts who did)")
    p.add_argument("--min-piece-lines", type=params.int_range(0, MAX_LINES), default=batched.MIN_PIECE_LINES,
                   help="m: a batch that fits the staging and holds at most workers x chunk lines is cut into "
                        "min(workers, ceil(N / m)) even pieces (0: chunks only)")
    p.add_argument("--order-seed", type=int, default=12345)
    return p


def check_args(a):
    for b in a.line_sizes:
        if b not in LINE_SIZES:
            raise SystemExit("--line-sizes: %d is not 64, 128 or 256" % b)
    if a.size % 4096 or a.size <= 0:
        raise SystemExit("--size must be a positive multiple of 4 KiB")
    for c in a.chunk_bytes:
        if c % 256 or c < 256:
            raise SystemExit("--chunk-bytes must be multiples of 256 bytes")
        if c > a.staging_bytes:
            raise SystemExit("--chunk-bytes %d is larger than --staging-bytes %d" % (c, a.staging_bytes))
    for s in a.bulk_sizes:
        if s > a.size:
            raise SystemExit("--bulk-sizes: %d bytes is larger than the region (%d)" % (s, a.size))
        if s % 4096 or s <= 0:
            raise SystemExit("--bulk-sizes must be positive multiples of 4 KiB")
    if max(a.lines) * max(a.line_sizes) > a.size:
        raise SystemExit("--lines x the largest line size exceeds the region")


def plan_of(a):
    configs = [(t, c, s) for t in a.threads for c in a.chunk_bytes for s in a.streams]
    gather_items = [(b, n, t, c, s) for b in a.line_sizes for n in a.lines for (t, c, s) in configs]
    bulk_items = [(d, z, s) for d in ("h2d", "d2h") for z in a.bulk_sizes for s in a.bulk_streams]
    dev_bytes = max(max(a.bulk_sizes), max(a.lines) * max(a.line_sizes))
    plan = {"region": {"bytes": a.size, "pinned_bytes": a.size,
                       "content": "word(g) of mcl/spec.py, data key of --seed (one region for every line size)",
                       "lines_per_size": {str(b): a.size // b for b in a.line_sizes}},
            "host_pinned_bytes_max": a.size, "staging_bytes": a.staging_bytes,
            "pinned_explicit_bytes": {"region": a.size, "staging": a.staging_bytes}, "pinned_scope": PINNED_SCOPE,
            "pinned_bytes_total": a.size + a.staging_bytes, "device_buffer_bytes": dev_bytes,
            "bulk_check": ("every transfer, warm-ups included, untimed: the destination's first bytes given another "
                           "key's words before it (every 64 B line checked to differ), every 64 B line compared with "
                           "word(g) after it (both directions, every part)"),
            "sample_note": SAMPLE_NOTE,
            "gather": {"line_sizes": a.line_sizes, "lines": a.lines, "threads": a.threads,
                       "chunk_bytes": a.chunk_bytes, "streams": a.streams, "items": len(gather_items),
                       "min_parallel_lines": a.min_parallel_lines, "min_piece_lines": a.min_piece_lines,
                       "min_piece_lines_from": "a constant (the default %d), not chosen by a pre-run"
                       % batched.MIN_PIECE_LINES if a.min_piece_lines == batched.MIN_PIECE_LINES
                       else "given on the command line", "gather_rule": batched.GATHER_RULE},
            "bulk": {"sizes": a.bulk_sizes, "streams": a.bulk_streams, "directions": ["h2d", "d2h"],
                     "items": len(bulk_items)},
            "reps": a.reps, "warmup": a.warmup, "verify_sample_every": a.verify_sample_every,
            "py_sample": a.py_sample, "launches": len(gather_items) * (a.reps + a.warmup), "seed": a.seed,
            "rate_note": BEST_NOTE}
    return plan, gather_items, bulk_items


def schedule(a, gather_items, bulk_items):
    rng = random.Random(a.order_seed)
    out = []
    for items in (bulk_items, gather_items):
        reps = []
        for _ in range(a.warmup + a.reps):
            order = list(items)
            rng.shuffle(order)
            reps.append(order)
        out.append(reps)
    return out[0], out[1]


PICK_SEED_XOR = 0x5EED
ORDER_NOTE = ("the first bulk and the first gathered repetition merged in proportion (the next unit is of the kind "
              "whose first repetition is the less far along; bulk on a tie), then the remaining bulk repetitions, "
              "the region check, the remaining gathered repetitions; positions as planned (schedule)")


def execution_order(bulk_sched, gather_sched):
    nb = len(bulk_sched[0]) if bulk_sched else 0
    ng = len(gather_sched[0]) if gather_sched else 0
    out, i, j = [], 0, 0
    while i < nb or j < ng:
        if j >= ng or (i < nb and i * ng <= j * nb):
            out.append(("bulk", 0, i))
            i += 1
        else:
            out.append(("gather", 0, j))
            j += 1
    out += [("bulk", rt, pos) for rt in range(1, len(bulk_sched)) for pos in range(len(bulk_sched[rt]))]
    out += [("gather", rt, pos) for rt in range(1, len(gather_sched)) for pos in range(len(gather_sched[rt]))]
    return out


def unit_key(kind, item):
    return (kind,) + tuple(item)


def budget_units(order, bulk_sched, gather_sched):
    out = []
    for kind, rt, pos in order:
        key = unit_key(kind, (bulk_sched if kind == "bulk" else gather_sched)[rt][pos])
        out.append((kind, rt, key, max(unit_cost.link_estimate(key), 1e-6)))
    return out


def region_check_estimate(a):
    return max(a.bulk_sizes) / unit_cost.LINK_BPS


def requested_labels(gather_items, bulk_items):
    req = [label({"kind": "bulk", "direction": d, "bytes": z, "streams": s}) for (d, z, s) in bulk_items]
    req += [label({"kind": "gather", "line_bytes": b, "lines": n, "threads_requested": t, "chunk_bytes": c,
                   "streams": s}) for (b, n, t, c, s) in gather_items]
    return req


def main(argv=None):
    a = build_parser().parse_args(argv)
    check_args(a)
    plan, gather_items, bulk_items = plan_of(a)
    params.check_launches(plan["launches"])
    if a.dry_run:
        dry_run("link", plan)
        return 0
    numa_plan = numa.maybe_bind(a, "mcl.link", argv, uses_host=True)
    campaign = common.campaign_check(a.out_root, "link", a.size)

    from . import gpu as G
    with RunContext("link", a, a.out_root, a.run_tag) as run:
        numa.record(run, numa_plan)
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        bud = budget.Budget(run)
        why = bud.check_start()
        if why:
            common.stop_before_measuring(run, "stopped_budget", common.EXIT_STOPPED_BUDGET, why)
        with batched.prerequisite(run, "building and loading the C library (cpu/mcl_batched.c)"):
            lib = batched.load(run)
        cpus, wrec = batched.start_pool_checked(run, lib, 0)
        run.add_finalizer(lambda: batched.fallback_pool_stop(run, lib))
        bulk_sched, gather_sched = schedule(a, gather_items, bulk_items)
        with batched.prerequisite(run, "opening the GPU (CuPy, the CUDA context)"):
            cp, np = G.cupy()
            g = G.Gpu(a.device)
        nv = G.record_gpu_start(run, [g], a)
        td = batched.Teardown(run, lib, g, workers=wrec)
        dkey = spec.data_key(a.seed)
        with batched.prerequisite(run, "allocating and filling the pinned host region"):
            host = td.own(G.Region(g, "host", a.size // 64, 8, dkey))
        run.meta["regions"] = [host.info]
        with batched.prerequisite(run, "allocating the device buffers and the staging ring"):
            dev = td.own(batched.DevBuf(g, plan["device_buffer_bytes"], "the delivery / bulk buffer"))
            out = td.own(batched.DevBuf(g, 64, "verification counters"))
            staging = td.own(batched.HostBuf(g, a.staging_bytes, "the staging ring"))
        with batched.prerequisite(run, "loading the CUDA driver for the C library (libcuda.so.1)"):
            run.meta["cuda_for_c"] = lib.use_cuda_for(cp)
        ctxs = {}
        run.meta["workers"] = dict(wrec, pool=lib.pool_record(), scope=batched.cpu_scope(wrec, lib.pool_record()))
        fns, kernels = {}, {}
        with batched.prerequisite(run, "compiling the batched kernels (NVRTC)"):
            for b in sorted(set(a.line_sizes) | {64}):
                fns[b], kernels["W=%d" % (b // 8)] = batched.functions(g, b // 8)
        run.meta["kernels_batched"] = kernels
        spare = len(cpus)
        with g.device, batched.prerequisite(run, "making the C context (mclb_ctx_new: streams, events)"):
            bctx = td.ctx(lib.ctx(host._host, a.size // 64, 64, staging.host, a.staging_bytes, a.staging_bytes // 64,
                                  max(a.bulk_streams), 1, 1 << 62, 0))
        ctxs["bulk"] = bctx

        def gpu_counts(fn, args):
            bctx.zero(out.ptr, 32)
            with g.device, g.stream:
                fn((g.sm_count * 8,), (256,), args)
            g.sync("link: a GPU counter kernel")
            with g.device:
                return bctx.read_words(out.ptr, 4)

        checks, ok = {}, True
        log = CsvLog(run.path("results.csv"), FIELDS)
        rng = random.Random(a.order_seed ^ PICK_SEED_XOR)
        measured = {}
        k_gather = len(gather_items)

        def count(row):
            srow = common.str_row(row)
            if valid_row(srow):
                measured[label(srow)] = measured.get(label(srow), 0) + 1

        u = np.uint64

        def fill(ptr, n_words, key):
            with g.device, g.stream:
                fns[64]["mcl_fill"]((g.sm_count * 8,), (256,), (u(ptr), u(n_words), u(key)))
            g.sync("link: the region fill")

        def differing(ptr, n_lines):
            return gpu_counts(fns[64]["mclb_check_place"], (u(ptr), u(n_lines), u(dkey), u(0), u(0), u(out.ptr)))[2]

        def bulk_unit(rep, pos):
            d, z, s = bulk_sched[rep][pos]
            nl = z // 64
            dst = dev.ptr if d == "h2d" else host.ptr
            if d == "d2h":
                fill(dev.ptr, z // 8, dkey)
            fill(dst, z // 8, dkey ^ BULK_POISON_XOR)
            pre = differing(dst, nl)
            row = {"rep": rep - a.warmup if rep >= a.warmup else rep, "warmup": int(rep < a.warmup),
                   "order_pos": pos, "kind": "bulk", "direction": d, "bytes": z, "streams": s,
                   "t_unix_ns": common.unix_ns()}
            row.update(common.clocks(nv, g, "before"))
            with g.device:
                r = bctx.bulk(dev.ptr, host._host, z, 0 if d == "h2d" else 1, s)
            row.update(common.clocks(nv, g, "after"))
            post = differing(dst, nl)
            verified = pre == nl and post == 0
            row.update({"event_ms": "%.6f" % r.event_ms, "host_ns": r.host_ns, "parts": r.parts,
                        "bytes_per_s_event": "%.6e" % (z / (r.event_ms / 1e3)) if r.event_ms > 0 else "",
                        "bytes_per_s": "%.6e" % (z * 1e9 / r.host_ns) if r.host_ns > 0 else "",
                        "verified": int(verified), "lines_checked": nl, "pre_differing": pre, "bad_lines": post})
            log.row(row)
            count(row)
            if verified:
                return None
            return ("bulk transfer %s of %d bytes on %d stream(s) (repetition %d%s) not verified: %d of %d destination "
                    "lines differed from the content before it (all must), %d differ after it (none may)"
                    % (d, z, s, row["rep"], ", warm-up" if row["warmup"] else "", pre, nl, post))

        def region_check():
            nb_words = max(a.bulk_sizes) // 8
            nb = max(a.bulk_sizes) // 64
            c_host = differing(host.ptr, nb)
            prng = random.Random(a.seed + 77)
            picks = sorted({prng.randrange(nb_words) for _ in range(64)} | {0, nb_words - 1})
            bad_words = [w for w in picks
                         if ctypes.c_uint64.from_address(host._host + 8 * w).value != spec.word(dkey, w)]
            return {"region_lines_checked_after": nb, "region_lines_not_intact": c_host,
                    "host_words_sampled": len(picks), "host_words_bad": bad_words[:8],
                    "intact": c_host == 0 and not bad_words}

        def gather_unit(rep, pos):
            b, n, t, c, s = gather_sched[rep][pos]
            launch = rep * k_gather + pos
            W, M = b // 8, a.size // b
            key = (b, c, s)
            if key not in ctxs:
                with g.device, batched.prerequisite(run, "making a C context (mclb_ctx_new: streams, events)"):
                    ctxs[key] = td.ctx(lib.ctx(host._host, M, b, staging.host, a.staging_bytes, c // b, s,
                                               max(a.lines), a.min_parallel_lines, spare, min_piece=a.min_piece_lines))
            cx = ctxs[key]
            nw = spare if t == 0 else min(t, spare)
            lib.check(lib.L.mclb_ctx_set_workers(cx.p, nw), "mclb_ctx_set_workers")
            ni = run.nonce_index(launch)
            nonce = spec.nonce(a.seed, ni)
            idx = lib.indices(n, nonce, M)
            row = {"launch": launch, "rep": rep - a.warmup if rep >= a.warmup else rep,
                   "warmup": int(rep < a.warmup), "order_pos": pos, "kind": "gather", "line_bytes": b,
                   "lines": n, "threads_requested": t, "chunk_bytes": c, "chunk_lines": c // b,
                   "streams": s, "staging_bytes": a.staging_bytes, "slots": cx.slots, "nonce_index": ni,
                   "nonce": "%016x" % nonce, "t_unix_ns": common.unix_ns()}
            row.update(common.clocks(nv, g, "before"))
            with g.device:
                t0 = time.perf_counter_ns()
                st = cx.deliver(ctypes.addressof(idx), n, dev.ptr, wait=True)
                t1 = time.perf_counter_ns()
            row.update(common.clocks(nv, g, "after"))
            dt = t1 - t0
            row.update({"host_ns": dt, "lines_per_s": "%.6e" % (n * 1e9 / dt) if dt > 0 else "",
                        "bytes_per_s": "%.6e" % (n * b * 1e9 / dt) if dt > 0 else "",
                        "c_ns_total": st.t_done - st.t_start, "c_ns_gathered": st.t_gathered - st.t_start,
                        "c_ns_issued": st.t_issued - st.t_start, "chunks": st.chunks, "copies": st.copies,
                        "workers_allowed": st.workers_allowed, "workers_used": st.workers_used,
                        "pieces": st.pieces, "max_worker_lines": st.max_worker_lines,
                        "by_workers": st.by_workers, "by_caller": st.by_caller, "ring_wraps": st.ring_wraps,
                        "session_begun_inside": st.session_begun_inside})
            cnt = gpu_counts(fns[b]["mclb_verify"], (np.uint64(dev.ptr), np.uint64(n), np.uint64(M),
                                                     np.uint64(nonce), np.uint64(dkey), np.uint64(host.ptr),
                                                     np.uint64(a.verify_sample_every), np.uint64(out.ptr)))
            want_samp = (n + a.verify_sample_every - 1) // a.verify_sample_every
            buf = (ctypes.c_uint64 * W)()
            py_bad, py_n = 0, 0
            for j in sorted({0, n - 1} | {rng.randrange(n) for _ in range(a.py_sample - 2)}):
                with g.device:
                    cx.copy_dtoh(ctypes.addressof(buf), dev.ptr + j * b, b)
                ai = batched.index(nonce, j, M)
                py_n += 1
                if int(idx[j]) != ai or [int(x) for x in buf] != spec.line_words(dkey, ai, W):
                    py_bad += 1
            verified = cnt[0] == 0 and cnt[2] == 0 and cnt[1] == want_samp and py_bad == 0
            row.update({"verified": int(verified), "lines_checked": n, "bad_lines": cnt[0], "host_sampled": cnt[1],
                        "host_bad": cnt[2], "py_sampled": py_n, "py_bad": py_bad})
            log.row(row)
            count(row)
            if verified:
                return None
            return ("delivery %d (b=%d, N=%d) failed its verification: %d lines differ from the content, %d of %d "
                    "sampled lines differ from the host copy (%d samples expected), %d of %d host-checked lines "
                    "wrong" % (launch, b, n, cnt[0], cnt[2], cnt[1], want_samp, py_bad, py_n))

        order = execution_order(bulk_sched, gather_sched)
        last_bulk = max([i for i, x in enumerate(order) if x[0] == "bulk"] or [-1])
        bud.plan(budget_units(order, bulk_sched, gather_sched), ORDER_NOTE,
                 after={last_bulk: region_check_estimate(a)} if last_bulk >= 0 else None)
        bulk_bad, region, region_bad, gather_bad = None, None, None, None
        deliveries, spinning = 0, False
        stop = bud.reserve("after the set-up")
        for i, (kind, rep, pos) in enumerate(order):
            if stop or bulk_bad or region_bad or gather_bad:
                break
            item = (bulk_sched if kind == "bulk" else gather_sched)[rep][pos]
            stop = bud.admit(kind, rep, unit_key(kind, item))
            if stop:
                break
            if kind == "bulk":
                if spinning:
                    lib.spin(False)
                    spinning = False
                bulk_bad = bulk_unit(rep, pos)
            else:
                if not spinning:
                    lib.spin(True)
                    spinning = True
                gather_bad = gather_unit(rep, pos)
                deliveries += 1
                if pos == k_gather - 1:
                    print("gather rep %d/%d done" % (rep + 1, a.warmup + a.reps))
            bud.done()
            if i == last_bulk and not bulk_bad:
                region = region_check()
                if not region["intact"]:
                    region_bad = "after the bulk sweep the region's first bytes do not hold the content"
        if spinning:
            lib.spin(False)
        log.close()
        if region is None and not bud.stopped and last_bulk >= 0:
            region = region_check()
        bulk_ok = bulk_bad is None and (region is None or region["intact"])
        checks["bulk_content"] = dict(
            region or {"region_check": "not run: the run stopped by the time budget before its bulk sweep ended"},
            ok=bulk_ok, failure=bulk_bad or region_bad,
            what="every bulk transfer, warm-ups included, untimed: its destination's bytes given another key's "
                 "words before it (every 64 B line checked to differ), every 64 B line compared with word(g) "
                 "after it (both directions, every part); after the sweep the region's first %d bytes hold "
                 "word(g) (GPU, every line) and a sample of host words agrees with mcl/spec.py" % max(a.bulk_sizes))
        checks["bulk_content"].pop("intact", None)
        checks["deliveries"] = {
            "ok": gather_bad is None,
            "rule": "every delivery: every line equal to the region's content (GPU), every %d-th line equal to the "
                    "host's own copy (GPU, mapped), %d lines and their indices checked on the host against "
                    "mcl/spec.py and mcl/batched.py" % (a.verify_sample_every, a.py_sample),
            "deliveries": deliveries, "failure": gather_bad}
        failed = bulk_bad or region_bad or gather_bad
        ok = ok and bulk_ok and gather_bad is None
        if failed:
            print("CHECK FAILED, nothing more measured: %s" % failed, file=sys.stderr)
        run.meta["checks"] = checks
        common.finish_checks(run, ok, ran=bud.i > 0 or failed is not None)
        common.finish_coverage(run, requested_labels(gather_items, bulk_items), measured, sum(measured.values()))
        common.finish_support(run, "link", measured)
        bud.finish(run)
        rc = common.exit_code(run)
    return rc


def _span(grp, col):
    vals = sorted({int(r[col]) for r in grp if str(r.get(col, "")).isdigit()})
    if not vals:
        return ""
    return str(vals[0]) if vals[0] == vals[-1] else "%d-%d" % (vals[0], vals[-1])


def growth(gat):
    by = {}
    for r in gat:
        by.setdefault((str(r["line_bytes"]), str(r["lines"]), str(r["chunk_bytes"]), str(r["streams"]),
                       str(r["threads_requested"])), []).append(r)
    out = {}
    for k, grp in by.items():
        if k[4] != "0" or k[:4] + ("4",) not in by:
            continue
        four = [float(x["lines_per_s"]) for x in by[k[:4] + ("4",)]]
        allw = [float(x["lines_per_s"]) for x in grp]
        m4, ma = stats.describe(four)["median"], stats.describe(allw)["median"]
        verdict = "grows" if ma > max(four) else ("does not grow" if ma <= m4 else "overlaps")
        out[k[:4]] = {"median_lines_per_s_at_4_workers": m4, "median_lines_per_s_at_all_workers": ma,
                      "growth_4_to_all": ma / m4 if m4 else "", "workers_used_at_4": _span(by[k[:4] + ("4",)],
                                                                                           "workers_used"),
                      "workers_used_at_all": _span(grp, "workers_used"), "grows_4_to_all": verdict,
                      "growth_note": GROWTH_NOTE}
    return out


def summaries(rows, meta=None):
    sel = [rebuilt(r) for r in rows if valid_row(r)]
    gat = [r for r in sel if r["kind"] == "gather"]
    blk = [r for r in sel if r["kind"] == "bulk"]
    gk = ("kind", "line_bytes", "lines", "threads_requested", "chunk_bytes", "streams")
    bk = ("kind", "direction", "bytes", "streams")
    scope = batched.scope_columns(meta)
    grow = growth(gat)

    def wx(grp, vals):
        r0 = grp[0]
        out = {"workers_allowed": _span(grp, "workers_allowed"), "workers_used": _span(grp, "workers_used"),
               "pieces": _span(grp, "pieces"), "max_worker_lines": _span(grp, "max_worker_lines")}
        out.update(scope)
        g = grow.get((str(r0["line_bytes"]), str(r0["lines"]), str(r0["chunk_bytes"]), str(r0["streams"])))
        if g and str(r0["threads_requested"]) == "0":
            out.update(g)
        return out
    t = []
    t += stats.summary_table(gat, gk, "lines_per_s", extra=wx)
    t += stats.summary_table(gat, gk, "bytes_per_s", extra=wx)
    t += stats.summary_table(blk, bk, "bytes_per_s_event")
    t += stats.summary_table(blk, bk, "bytes_per_s")
    for r in t:
        r["note"] = SUMMARY_NOTE
    best = {}
    for r in t:
        if r["kind"] == "gather" and r["value"] == "lines_per_s":
            k = ("gather", str(r["line_bytes"]), str(r["lines"]))
        elif r["kind"] == "bulk" and r["value"] == "bytes_per_s_event":
            k = ("bulk", str(r["direction"]), str(r["bytes"]))
        else:
            continue
        if k not in best or r["median"] > best[k]["median"]:
            best[k] = r
    out = []
    for k, r in sorted(best.items(), key=lambda kv: (kv[0][0], kv[0][1], int(kv[0][2]))):
        if k[0] == "gather":
            g = grow.get((k[1], k[2], str(r["chunk_bytes"]), str(r["streams"])))
            row = {"kind": "gather", "line_bytes": k[1], "lines": k[2], "rate": "lines_per_s",
                   "best_observed_median_lines_per_s": r["median"],
                   "best_observed_median_bytes_per_s": float(r["median"]) * int(k[1]), "n": r["n"],
                   "at_threads_requested": r["threads_requested"], "at_workers_allowed": r["workers_allowed"],
                   "at_workers_used": r["workers_used"], "at_pieces": r["pieces"],
                   "at_chunk_bytes": r["chunk_bytes"], "at_streams": r["streams"],
                   "grows_4_to_all_at_this_chunk_and_streams": g["grows_4_to_all"] if g else "not measured",
                   "growth_4_to_all_at_this_chunk_and_streams": g["growth_4_to_all"] if g else ""}
            row.update(scope)
            row["note"] = BEST_NOTE
            out.append(row)
        else:
            out.append({"kind": "bulk", "direction": k[1], "bytes": k[2], "rate": "bytes_per_s_event",
                        "best_observed_median_bytes_per_s": r["median"], "n": r["n"], "at_streams": r["streams"],
                        "note": BEST_NOTE})
    return t, out


def write_summary(run_dir):
    import json
    rows = stats.read_csv(run_dir + "/results.csv")
    try:
        with open(run_dir + "/meta.json") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        meta = None
    t, best = summaries(rows, meta)
    stats.write_csv(run_dir + "/summary.csv", t)
    stats.write_csv(run_dir + "/best_observed.csv", best)
    return t


if __name__ == "__main__":
    sys.exit(main())
