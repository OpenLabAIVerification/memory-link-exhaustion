"""linkpool: link exhaustion with a looped random pool in host memory and a ring buffer on the GPU.

The pool is pinned, mapped host memory cut into windows; the ring holds R windows in GPU memory beside the declared
region. A host thread copies the pool's windows in order into the ring and publishes the last complete one; each
challenge reads a share of its lines (--buf-share) from the readable windows and the rest from the region. Modes:
nostream (no copies during the challenges), honest (every window copied), withhold:omega (a share omega of the
windows is not copied, while the head is still published at the honest stream's pace; a read of a withheld window is
served from host memory). Times are taken on the GPU (device_service_ms); one GPU, no outside auditor.

Example:  python -m mcl.linkpool --pool-size 60GiB --region-size 60GiB
Offline summary:  python -m mcl.linkpool summarize RUN_DIR [--link-run LINK_RUN_DIR] [--out DIR]
"""
import argparse
import bisect
import json
import math
import os
import random
import sys
import threading
import time
from fractions import Fraction

from . import budget, common, numa, params, spec, stats
from .runlog import CsvLog, RunContext, dry_run

PROGRAM = "linkpool"
K_BUF = 0x3C6EF372FE94F82B
K_POOL = 0x6A09E667F3BCC909
K_SKIP = 0xBB67AE8584CAA73B
MODES = ("nostream", "honest", "withhold:0", "withhold:0.01", "withhold:0.1", "withhold:0.5", "withhold:1")
PACE_SMALL = 0.1
KERNEL_NAMES = ("mcl_fill", "mcl_hold", "mcl_answer", "mcl_lp_head", "mcl_lp_chase_thread", "mcl_lp_chase_warp")
KERNELS = os.path.join(params.CODE_DIR, "mcl", "kernels.cu")
KERNELS_LP = os.path.join(params.CODE_DIR, "mcl", "kernels_linkpool.cu")
CUDA_MEMCPY_HOST_TO_DEVICE = 1
MAX_INFLIGHT = 64
SWITCH_INTERVAL_S = 0.0002
READY_TIMEOUT_S = 120.0
STREAM_FIELDS = ("index", "pool_window", "slot", "mode", "skipped", "bytes", "issue_ns", "complete_ns", "due_ns",
                 "publish_ns")
BLOCK_FIELDS = ("pass", "block", "mode", "first_index", "switch_ns", "ready_ns", "launches_end_ns", "end_ns",
                "head_at_ready", "head_at_end")
FIELDS = (("launch", "pass", "block", "mode", "omega", "warmup", "rep", "order_pos", "chains", "rounds", "fanout",
           "kb", "line_bytes", "lines_M", "nonce_index", "nonce") + common.TIMING_COLS
          + ("head_gpu", "head_pub_before", "head_pub_after", "i_lo", "n_read", "windows_readable",
             "readable_withheld", "buf_reads", "ondemand_total", "ondemand_max_chain", "ondemand_frac",
             "published_during", "delivered_bytes_during", "t_enq_ns", "t_done_ns", "answer", "answer_kernel_ok",
             "check_chain", "check_ok", "valid", "invalid_reason", "t_unix_ns")
          + common.CLOCK_COLS)


def pool_key(seed):
    return spec.mix(seed ^ K_POOL)


def skip_key(seed):
    return spec.mix(seed ^ K_SKIP)


def omega_of(mode):
    return mode.split(":", 1)[1] if mode.startswith("withhold:") else "0"


def skip_params(omega):
    f = Fraction(str(omega))
    if f < 0 or f > 1:
        raise ValueError("omega must be in [0, 1], got %r" % (omega,))
    if f == 1:
        return 0, 1
    return spec.threshold(f), 0


def is_skipped(i, key, thr, all_):
    return bool(all_) or spec.mix(i ^ key) < thr


def buf_reads(share, nu):
    f = Fraction(str(share)) * nu
    kb = int(f) + (1 if f - int(f) >= Fraction(1, 2) else 0)
    return max(0, min(nu, kb))


def lp_chain_final(dkey, M, W, pkey, win_lines, NP, R, n_read, head, nonce_value, i, rounds, nu, kb,
                   skey=0, thr=0, all_=0):
    v = spec.chain_init(nonce_value, i)
    nod = 0
    i_lo = head + 1 - n_read
    span = n_read * win_lines
    for _ in range(rounds):
        acc = 0
        for s in range(nu):
            if s < kb:
                x = spec.mix(v ^ (((s + 1) * K_BUF) & spec.MASK)) % span
                idx = i_lo + x // win_lines
                ln = x % win_lines
                if is_skipped(idx, skey, thr, all_):
                    nod += 1
                words = spec.line_words(pkey, (idx % NP) * win_lines + ln, W)
            else:
                words = spec.line_words(dkey, spec.slot_address(v, s, M), W)
            acc ^= spec.slot_term(spec.line_digest(words), s)
        v = spec.mix(v ^ acc)
    return v, nod


class StreamView(object):
    def __init__(self, rows=None, arrays=None, n=None):
        if arrays is not None:
            self.issue_ns, self.publish_ns, self.delivered = arrays
            self.n = len(self.publish_ns) if n is None else n
            return
        self.issue_ns, self.publish_ns, self.delivered = [], [], []
        for k, r in enumerate(rows or ()):
            if int(r["index"]) != k:
                raise ValueError("stream log: index %s at position %d (not contiguous from 0)" % (r["index"], k))
            sk = str(r["skipped"]) == "1"
            self.delivered.append(not sk)
            self.issue_ns.append(None if sk or r["issue_ns"] in ("", None) else int(r["issue_ns"]))
            self.publish_ns.append(int(r["publish_ns"]))
        self.n = len(self.publish_ns)

    def __len__(self):
        return self.n

    def head_at(self, t_ns):
        return bisect.bisect_right(self.publish_ns, t_ns, 0, self.n) - 1


def launch_validity(view, head, n_read, R, block_first, t_enq_ns, t_done_ns):
    why = []
    if head < 0 or head >= len(view):
        return ["head %d was never published" % head]
    if view.publish_ns[head] > t_done_ns:
        why.append("head %d published after the launch ended" % head)
    before = view.head_at(t_enq_ns)
    if head < before:
        why.append("head %d is older than the head %d published before the launch was enqueued" % (head, before))
    i_lo = head + 1 - n_read
    if i_lo < block_first:
        why.append("readable windows from %d, before this block's first index %d" % (i_lo, block_first))
    read_slots = set(i % R for i in range(max(i_lo, 0), head + 1) if view.delivered[i])
    j = head + 1
    while read_slots and j < len(view):
        if j >= MAX_INFLIGHT and view.publish_ns[j - MAX_INFLIGHT] > t_done_ns:
            break
        if view.delivered[j] and j % R in read_slots:
            if view.issue_ns[j] < t_done_ns:
                why.append("the copy of index %d into readable slot %d (window %d) was issued %.3f ms before the "
                           "launch ended" % (j, j % R, i_lo + (j - i_lo) % R, (t_done_ns - view.issue_ns[j]) / 1e6))
            break
        j += 1
    return why


EST = {"pin_Bps": 2e9,
       "fill_host_Bps": 5e9,
       "fill_hbm_Bps": 100e9,
       "link_Bps": 20e9,
       "host_lines_per_s": 10e6,
       "hbm_launch_s": 0.002,
       "launch_overhead_s": 0.02,
       "mix_s": 2e-6,
       "setup_s": 90.0,
       "finish_s": 60.0}


def plan_launches(a):
    rng = random.Random(a.order_seed)
    per = a.reps // a.passes
    out = []
    for ps in range(a.passes):
        modes = list(a.modes)
        rng.shuffle(modes)
        for mode in modes:
            items = []
            for wu in range(a.warmup):
                for nu in a.fanouts:
                    items.append((nu, 1, wu))
            for rep in range(per):
                order = list(a.fanouts)
                rng.shuffle(order)
                for nu in order:
                    items.append((nu, 0, ps * per + rep))
            out.append((ps, mode, [(nu, wu, rep, pos) for pos, (nu, wu, rep) in enumerate(items)]))
    return out


def launch_cost_s(a, mode, nu):
    kb = buf_reads(a.buf_share, nu)
    om = float(Fraction(omega_of(mode)))
    host_reads = a.chains * a.rounds * kb * om
    return EST["launch_overhead_s"] + EST["hbm_launch_s"] + host_reads / EST["host_lines_per_s"]


def ref_cost_s(a, nu):
    W = a.line_bytes // 8
    return a.rounds * nu * (2 * W + 4) * EST["mix_s"]


def launch_estimate_s(a, mode, nu):
    return launch_cost_s(a, mode, nu) + ref_cost_s(a, nu)


def check_launches_s(a, mode):
    return sum(5 * ref_cost_s(a, nu) + launch_estimate_s(a, mode, nu) for nu in a.fanouts)


def block_start_s(a):
    return a.ring_windows * a.window_bytes / EST["link_Bps"]


def block_unit_key(b, ps, mode):
    return "block %d (pass %d, %s): references, next block's start" % (b, ps, mode)


def budget_units(a, blocks):
    seen = set()
    first = []
    for _, mode, _ in blocks:
        first.append(mode not in seen)
        seen.add(mode)
    units = []
    for b, (ps, mode, items) in enumerate(blocks):
        for nu, _, _, _ in items:
            units.append(("launch", ps, "%s/nu=%d" % (mode, nu), launch_cost_s(a, mode, nu)))
        w = sum(ref_cost_s(a, nu) for nu, _, _, _ in items)
        if b + 1 < len(blocks):
            w += block_start_s(a) + (check_launches_s(a, blocks[b + 1][1]) if first[b + 1] else 0.0)
        units.append(("block", ps, block_unit_key(b, ps, mode), max(w, 1e-6)))
    return units


def estimate(a):
    blocks = plan_launches(a)
    launches = sum(launch_estimate_s(a, mode, nu) for _, mode, items in blocks for nu, _, _, _ in items)
    first = set()
    checks = 0.0
    for _, mode, _ in blocks:
        if mode not in first:
            first.add(mode)
            checks += check_launches_s(a, mode)
    block_starts = len(blocks) * block_start_s(a)
    calib = (a.calib_windows + a.ring_windows) * a.window_bytes / EST["link_Bps"]
    parts = {"setup_s": EST["setup_s"], "pin_pool_s": a.pool_size / EST["pin_Bps"],
             "fill_pool_s": a.pool_size / EST["fill_host_Bps"], "fill_region_s": a.region_size / EST["fill_hbm_Bps"],
             "calibration_s": calib, "block_starts_s": block_starts, "launches_s": launches,
             "check_launches_s": checks, "finish_s": EST["finish_s"]}
    parts["total_s"] = sum(parts.values())
    parts["assumptions"] = dict(EST)
    parts["note"] = ("an ESTIMATE from stated assumptions (mcl/linkpool.py EST), not a measurement; the on-node stop "
                     "budget (mcl/budget.py) protects the job if it is wrong")
    return parts


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.linkpool", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    params.add_numa(p)
    p.add_argument("--pool-size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="the pool in pinned host memory (default 60GiB, the campaign's pinprobe size; at most 64GiB)")
    p.add_argument("--region-size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="the declared region in HBM (default 60GiB, as detect)")
    p.add_argument("--window-bytes", type=params.parse_size, default=params.parse_size("32MiB"))
    p.add_argument("--ring-windows", type=params.int_range(2, 1 << 16), default=128, help="R")
    p.add_argument("--guard", type=params.int_range(0, 1 << 16), default=16, help="g: readable = the last R - g")
    p.add_argument("--buf-share", default="0.25", help="share of each round's reads on the ring (decimal)")
    p.add_argument("--chains", type=params.chains_t, default=1024)
    p.add_argument("--rounds", type=params.rounds_t, default=64)
    p.add_argument("--fanouts", type=params.int_list_range(1, params.MAX_FANOUT), default=[64, 8])
    p.add_argument("--mode", choices=("warp", "thread"), default="warp")
    p.add_argument("--modes", type=params.str_list, default=list(MODES),
                   help="blocks: nostream, honest, withhold:<omega> (default: %s)" % ",".join(MODES))
    p.add_argument("--reps", type=params.reps_t, default=100, help="timed launches per mode and fan-out")
    p.add_argument("--passes", type=params.int_range(1, 1000), default=4,
                   help="blocks per mode (the timed launches are split evenly; --reps must be a multiple)")
    p.add_argument("--warmup", type=params.warmup_t, default=3, help="untimed launches per fan-out at each block start")
    p.add_argument("--block", type=params.block_t, default=256)
    p.add_argument("--order-seed", type=int, default=12345)
    p.add_argument("--pool-key", default=None, help="64-bit pool key (hex 0x... or decimal); default from --seed")
    p.add_argument("--skip-seed", type=params.seed_t, default=11, help="the withheld-window choice's key seed")
    p.add_argument("--inflight", type=params.int_range(1, MAX_INFLIGHT), default=4, help="copies the streamer keeps queued")
    p.add_argument("--calib-windows", type=params.int_range(8, 1 << 20), default=512,
                   help="windows of the honest calibration stream at the start (T_w, the withholding pace)")
    p.add_argument("--estimate", action="store_true", help="print the time estimate (JSON) and exit")
    return p


def check_args(a):
    W = a.line_bytes // 8
    if a.window_bytes % a.line_bytes or a.window_bytes % 4096:
        raise SystemExit("--window-bytes must be a multiple of the line size and of 4 KiB")
    if a.pool_size % a.window_bytes:
        raise SystemExit("--pool-size must be a whole number of windows (%d bytes)" % a.window_bytes)
    if a.pool_size > 64 * 2**30:
        raise SystemExit("--pool-size: at most 64GiB (spec)")
    NP = a.pool_size // a.window_bytes
    if NP <= a.ring_windows:
        raise SystemExit("the pool (%d windows) must be larger than the ring (%d windows)" % (NP, a.ring_windows))
    if a.guard >= a.ring_windows:
        raise SystemExit("--guard must be smaller than --ring-windows")
    if a.inflight > max(1, a.guard):
        raise SystemExit("--inflight must not exceed --guard (a queued copy must never target a readable slot)")
    if a.reps % a.passes:
        raise SystemExit("--reps must be a multiple of --passes")
    for m in a.modes:
        if m not in ("nostream", "honest") and not m.startswith("withhold:"):
            raise SystemExit("unknown mode %r" % m)
        if m.startswith("withhold:"):
            try:
                skip_params(omega_of(m))
            except (ValueError, ArithmeticError) as e:
                raise SystemExit("bad mode %r: %s" % (m, e))
    if len(set(a.modes)) != len(a.modes) or len(set(a.fanouts)) != len(a.fanouts):
        raise SystemExit("--modes and --fanouts must not repeat")
    try:
        sh = Fraction(str(a.buf_share))
    except (ValueError, ZeroDivisionError):
        raise SystemExit("bad --buf-share %r" % a.buf_share)
    if not 0 < sh <= 1:
        raise SystemExit("--buf-share must be in (0, 1]")
    M = params.lines_in(a.region_size, a.line_bytes)
    for nu in a.fanouts:
        spec.validate(M, W, a.chains, a.rounds, nu)
        if buf_reads(a.buf_share, nu) < 1:
            raise SystemExit("--buf-share x fan-out %d rounds to no buffer read" % nu)
    if a.pool_key is not None:
        try:
            k = int(a.pool_key, 0)
        except ValueError:
            raise SystemExit("bad --pool-key %r" % a.pool_key)
        if not 0 <= k < 2**64:
            raise SystemExit("--pool-key must be a 64-bit value")
    blocks = plan_launches(a)
    params.check_launches(sum(len(it) for _, _, it in blocks) + 2 * len(a.fanouts) * len(a.modes))
    return blocks


def the_plan(a):
    W = a.line_bytes // 8
    M = params.lines_in(a.region_size, a.line_bytes)
    win_lines = a.window_bytes // a.line_bytes
    NP = a.pool_size // a.window_bytes
    pk = int(a.pool_key, 0) if a.pool_key is not None else pool_key(a.seed)
    shapes = {str(nu): {"fanout": nu, "kb": buf_reads(a.buf_share, nu), "chains": a.chains, "rounds": a.rounds,
                        "buf_reads_per_launch": a.chains * a.rounds * buf_reads(a.buf_share, nu)}
              for nu in a.fanouts}
    modes = {}
    for m in a.modes:
        thr, al = skip_params(omega_of(m))
        modes[m] = {"omega": omega_of(m), "skip_thr": str(thr), "skip_all": al}
    return {"pool": {"bytes": a.pool_size, "windows_NP": NP, "pool_key": "%016x" % pk,
                     "content": "word(g) = mix(pool_key + (g+1) GOLDEN), filled by the GPU through the mapped "
                                "pointer; never regenerated",
                     "pinned": "cudaHostAlloc Portable|Mapped, one allocation"},
            "ring": {"windows_R": a.ring_windows, "window_bytes": a.window_bytes, "bytes": a.ring_windows *
                     a.window_bytes, "win_lines": win_lines, "guard_g": a.guard,
                     "n_read": a.ring_windows - a.guard, "placement": "HBM (cudaMalloc)"},
            "region": {"bytes": M * a.line_bytes, "lines_M": M, "line_bytes": a.line_bytes,
                       "content": "word(g) of data_key(seed), as detect", "placement": "HBM"},
            "host_pinned_bytes_max": a.pool_size,
            "host_pinned_explicit": {"pool": a.pool_size, "head word": 64, "answer slot": 64},
            "buf_share": str(a.buf_share), "shapes": shapes, "modes": modes, "mode": a.mode,
            "skip_key": "%016x" % skip_key(a.skip_seed), "skip_seed": a.skip_seed,
            "reps": a.reps, "passes": a.passes, "warmup": a.warmup, "order_seed": a.order_seed,
            "inflight": a.inflight, "calib_windows": a.calib_windows, "timing": "service",
            "line_words": W, "seed": a.seed, "data_key": "%016x" % spec.data_key(a.seed),
            "check_rule": "every launch: the answer vs the answer of all GPU per-chain values, and ONE sampled chain "
                          "(check_chain) vs lp_chain_final with the launch's head and mode (final value and on-demand "
                          "count); the first block of each mode: chains 0, c-1 and 3 random on the check nonce"}


def functions(g, W):
    from . import gpu
    gpu.require_nvrtc()
    with open(KERNELS) as f:
        src = f.read()
    with open(KERNELS_LP) as f:
        src += "\n// ---------------- mcl/kernels_linkpool.cu ----------------\n" + f.read()
    opts = ("-DLINE_WORDS=%d" % W, "-DMCL_DETECT=0")
    with g.device:
        mod = g.cp.RawModule(code=src, options=opts)
        fns = {name: mod.get_function(name) for name in KERNEL_NAMES}
    attrs = {}
    for name, fn in fns.items():
        at = {}
        for attr in ("num_regs", "local_size_bytes", "shared_size_bytes", "max_threads_per_block"):
            try:
                at[attr] = getattr(fn, attr)
            except Exception:
                pass
        attrs[name] = at
    return mod, fns, {"options": list(opts), "attributes": attrs,
                      "sources": ["mcl/kernels.cu", "mcl/kernels_linkpool.cu"]}


def calibration_pace(pub_ns):
    gaps = sorted(pub_ns[k] - pub_ns[k - 1] for k in range(1, len(pub_ns)))
    t_w = int(stats.quantile(gaps, 0.5))
    span_ns = pub_ns[-1] - pub_ns[0]
    pace = max(1.0, span_ns / float(len(pub_ns) - 1)) if span_ns > 0 else float(max(1, t_w))
    return pace, t_w, span_ns


class Streamer(threading.Thread):
    def __init__(self, g, pool_host, ring_ptr, head_hptr, Wb, R, NP, inflight):
        threading.Thread.__init__(self, name="linkpool-streamer", daemon=True)
        import ctypes
        self.g, self.pool_host, self.ring_ptr, self.Wb, self.R, self.NP = g, pool_host, ring_ptr, Wb, R, NP
        self.inflight = inflight
        self._head = ctypes.c_uint64.from_address(head_hptr)
        self._head.value = 0
        self.cv = threading.Condition()
        self.cmd = {"mode": "pause", "gen": 0}
        self.gen = 0
        self.first_index = {}
        self.first_issue_ns = {}
        self.log = []
        self.v_issue, self.v_pub, self.v_deliv = [], [], []
        self.published = -1
        self.pending = []
        self._sched = None
        self.pace_stats = {}
        self.idle = True
        self.error = None
        with g.device:
            self.stream = g.cp.cuda.Stream(non_blocking=True)
            self.events = [g.cp.cuda.Event(disable_timing=True) for _ in range(inflight)]

    def command(self, mode, **kw):
        with self.cv:
            self.gen += 1
            self.cmd = dict(kw, mode=mode, gen=self.gen, issued=0)
            self.cv.notify_all()
            return self.gen

    def wait_until(self, pred, what, timeout=READY_TIMEOUT_S):
        t_end = time.monotonic() + timeout
        with self.cv:
            while True:
                if self.error is not None:
                    raise RuntimeError("the streamer failed: %s" % self.error)
                if pred():
                    return
                left = t_end - time.monotonic()
                if left <= 0:
                    raise RuntimeError("the streamer did not reach %s within %.0f s (published %d)"
                                       % (what, timeout, self.published))
                self.cv.wait(min(left, 0.05))

    def ready(self, gen, count):
        self.wait_until(lambda: gen in self.first_index and self.published >= self.first_index[gen] + count - 1,
                        "%d windows of command %d" % (count, gen))
        return self.first_index[gen]

    def stop(self):
        with self.cv:
            self.gen += 1
            self.cmd = {"mode": "exit", "gen": self.gen}
            self.cv.notify_all()
        if self.ident is not None:
            self.join(60.0)
        from . import gpu as G
        with self.g.device:
            G.sync_stream(self.stream, "the streamer's stream, before the pool and the ring are freed")
        if self.is_alive():
            raise RuntimeError("the streamer thread did not end within 60 s of its exit command")

    def run(self):
        try:
            with self.g.device:
                self._loop()
        except BaseException as e:
            with self.cv:
                self.error = "%s: %s" % (type(e).__name__, e)
                self.cv.notify_all()

    def _issue(self, cmd, free_events):
        i = len(self.log) + len(self.pending)
        t = time.monotonic_ns()
        if cmd["gen"] not in self.first_index:
            self.first_index[cmd["gen"]] = i
            self.first_issue_ns[cmd["gen"]] = t
        mode = cmd["mode"]
        skipped = mode == "withhold" and is_skipped(i, cmd["skip_key"], cmd["skip_thr"], cmd["skip_all"])
        ev = None
        if not skipped:
            ev = free_events.pop()
            src = self.pool_host + (i % self.NP) * self.Wb
            dst = self.ring_ptr + (i % self.R) * self.Wb
            self.g.cp.cuda.runtime.memcpyAsync(dst, src, self.Wb, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream.ptr)
            ev.record(self.stream)
        cmd["issued"] = cmd.get("issued", 0) + 1
        self.pending.append((i, ev, t, cmd.get("tag", mode), skipped, cmd.get("pace_ns", 0), cmd["gen"]))

    def _loop(self):
        free_events = list(self.events)
        while True:
            with self.cv:
                cmd = self.cmd
                if cmd["mode"] == "exit" and not self.pending:
                    return
                active = cmd["mode"] in ("honest", "withhold") or (
                    cmd["mode"] == "fill" and cmd.get("issued", 0) < cmd["count"])
                self.idle = not active and not self.pending
                if self.idle:
                    self.cv.notify_all()
                    self.cv.wait(0.05)
                    continue
            while active and len(self.pending) < self.inflight and free_events and (
                    cmd["mode"] != "fill" or cmd.get("issued", 0) < cmd["count"]):
                with self.cv:
                    if self.cmd is not cmd:
                        break
                    self._issue(cmd, free_events)
            if not self.pending:
                continue
            i, ev, t_issue, tag, skipped, pace_ns, gen = self.pending.pop(0)
            if ev is not None:
                ev.synchronize()
                t_complete = time.monotonic_ns()
                free_events.append(ev)
            else:
                t_complete = None
            due, sc = None, None
            if pace_ns:
                sc = self._sched
                if sc is None or sc[0] != gen:
                    prev = (max(self.log[-1][-1], self.first_issue_ns.get(gen, 0)) if self.log
                            else time.monotonic_ns())
                    sc = self._sched = [gen, i, prev + pace_ns]
                due = int(round(sc[2] + (i - sc[1]) * pace_ns))
                now = time.monotonic_ns()
                if due > now:
                    time.sleep((due - now) / 1e9)
            self._head.value = i
            t_pub = time.monotonic_ns()
            if due is not None:
                ps = self.pace_stats.setdefault(tag, {"paced": 0, "late_ns_max": 0, "reanchors": 0,
                                                      "reanchor_ns": 0})
                ps["paced"] += 1
                ps["late_ns_max"] = max(ps["late_ns_max"], t_pub - due)
                over = t_pub - due - self.inflight * pace_ns
                if over > 0 and sc is not None:
                    sc[2] += over
                    ps["reanchors"] += 1
                    ps["reanchor_ns"] += int(over)
            row = (i, i % self.NP, i % self.R, tag, int(skipped), 0 if skipped else self.Wb,
                   "" if skipped else t_issue, "" if t_complete is None else t_complete, "" if due is None else due,
                   t_pub)
            with self.cv:
                self.log.append(row)
                self.v_issue.append(None if skipped else t_issue)
                self.v_deliv.append(not skipped)
                self.v_pub.append(t_pub)
                self.published = i
                self.cv.notify_all()

    def head_word(self):
        return int(self._head.value)

    def view(self):
        with self.cv:
            n = len(self.v_pub)
        return StreamView(arrays=(self.v_issue, self.v_pub, self.v_deliv), n=n)


class LpChaser(object):
    def __init__(self, g, fns, mode, c, block, head_dptr):
        from . import gpu as G
        cp = g.cp
        self.G, self.g, self.fns, self.mode, self.c, self.block = G, g, fns, mode, c, block
        self.kern = fns["mcl_lp_chase_thread" if mode == "thread" else "mcl_lp_chase_warp"]
        self.finals = g.zeros(c, cp.uint64)
        self.ondemand = g.zeros(c, cp.uint64)
        self.ans = g.zeros(1, cp.uint64)
        self.hold_out = g.zeros(3, cp.uint64)
        self.head_dev = g.zeros(1, cp.uint64)
        self.head_dptr = head_dptr
        self.slot = g.answer_slot()
        with g.device:
            self.ev0, self.ev1, self.ev2 = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
        threads = c if mode == "thread" else c * 32
        self.grid = int(math.ceil(threads / float(block)))
        self.agrid = int(math.ceil(c / 256.0))

    def run(self, region_ptr, M, ring_ptr, pool_dptr, nonce, rounds, nu, kb, n_read, win_lines, R, NP,
            skey, thr, all_):
        G, g = self.G, self.g
        np = g.np
        s = g.stream
        rt = g.cp.cuda.runtime
        args = (np.uint64(region_ptr), np.uint64(M), np.uint64(ring_ptr), np.uint64(pool_dptr), self.head_dev,
                np.uint64(nonce), np.uint32(self.c), np.uint32(rounds), np.uint32(nu), np.uint32(kb),
                np.uint64(n_read), np.uint64(win_lines), np.uint64(R), np.uint64(NP), np.uint64(skey),
                np.uint64(thr), np.uint32(all_), self.finals, self.ondemand)
        with g.device, s:
            t0 = time.perf_counter_ns()
            self.fns["mcl_hold"]((1,), (32,), (np.uint64(G.HOLD_NS), np.uint64(G.HOLD_NS * G.HOLD_CYCLE_CAP_PER_NS),
                                               self.hold_out))
            self.fns["mcl_lp_head"]((1,), (32,), (np.uint64(self.head_dptr), self.head_dev))
            self.ev0.record(s)
            self.kern((self.grid,), (self.block,), args)
            self.ev1.record(s)
            self.fns["mcl_answer"]((self.agrid,), (256,), (self.finals, np.uint32(self.c), self.ans))
            rt.memcpyAsync(self.slot.hptr, self.ans.data.ptr, 8, G.CUDA_MEMCPY_DEVICE_TO_HOST, s.ptr)
            self.ev2.record(s)
            t_enq = time.perf_counter_ns()
            G.sync_stream(s, "the link-pool challenge")
            answer = self.slot.answer()
            h = [int(x) for x in self.hold_out.get(stream=s)]
            head = int(self.head_dev.get(stream=s)[0])
            elapsed = g.cp.cuda.get_elapsed_time
            held, enq = h[1] - h[0], t_enq - t0
            out = {"timing": "service", "device_service_ms": elapsed(self.ev0, self.ev2),
                   "chain_ms": elapsed(self.ev0, self.ev1), "enqueue_ns": enq, "held_ns": held,
                   "hold_ok": int(h[2] == 1 and held >= G.HOLD_NS and enq <= G.HOLD_NS * G.HOLD_VALID_FRACTION),
                   "host_response_ns": None, "answer": answer, "head": head}
            self.ans.fill(0)
            G.sync_stream(s, "re-arming the answer buffer")
            self.slot.clear()
        return out

    def finals_host(self):
        with self.g.device:
            return [int(x) for x in self.finals.get(stream=self.g.stream)]

    def ondemand_host(self):
        with self.g.device:
            return [int(x) for x in self.ondemand.get(stream=self.g.stream)]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "summarize":
        return summarize_main(argv[1:])
    a = build_parser().parse_args(argv)
    params.check_block(a.block)
    blocks = check_args(a)
    plan = the_plan(a)
    est = estimate(a)
    plan["estimate"] = est
    if a.estimate:
        print(json.dumps(est, indent=2, sort_keys=True))
        return 0
    if a.dry_run:
        dry_run(PROGRAM, plan)
        return 0
    numa_plan = numa.maybe_bind(a, "mcl.linkpool", argv, uses_host=True)
    campaign = common.campaign_check(a.out_root, PROGRAM, a.pool_size)
    from . import gpu as G
    with RunContext(PROGRAM, a, a.out_root, a.run_tag) as run:
        numa.record(run, numa_plan)
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        run.meta["no_secret_workload"] = ("the link time a withholding streamer frees is measured (stream rates), not "
                                          "used: no other work runs on the link or the GPU")
        run.meta["key_note"] = ("timing strategies, not key secrecy: the pool key is recorded here; no mode "
                                "regenerates the pool")
        bud = budget.Budget(run)
        bud.plan(budget_units(a, blocks), order="mcl/linkpool.py plan_launches (order seed %d) and budget_units: per "
                                                "block its launches, then one 'block' unit (its references, the next "
                                                "block's start)" % a.order_seed)
        why = bud.check_start()
        left = bud.left()
        bud.rec["job_estimate_s"] = est["total_s"]
        if why is None and left is not None and est["total_s"] > left - bud.margin:
            why = ("the whole job is estimated at %.0f s (mcl/linkpool.py estimate), %.0f s are left before the "
                   "deadline, %.0f s of them the reserve: nothing measured" % (est["total_s"], left, bud.margin))
            bud._stop("start", None, left, est["total_s"], why)
        if why is not None:
            bud.finish(run)
            common.stop_before_measuring(run, "stopped_budget", common.EXIT_STOPPED_BUDGET, why)
        rc = _measure(run, a, blocks, plan, bud, G)
    return rc


def _measure(run, a, blocks, plan, bud, G):
    W = a.line_bytes // 8
    M = plan["region"]["lines_M"]
    R, g_, n_read = a.ring_windows, a.guard, a.ring_windows - a.guard
    Wb = a.window_bytes
    win_lines = Wb // a.line_bytes
    NP = a.pool_size // Wb
    pk = int(plan["pool"]["pool_key"], 16)
    skey = skip_key(a.skip_seed)
    dkey = spec.data_key(a.seed)
    cp, np = G.cupy()
    g = G.Gpu(a.device)
    nv = G.record_gpu_start(run, [g], a)
    region = G.Region(g, "hbm", M, W, dkey)
    pool = G.Region(g, "host", NP * win_lines, W, pk)
    pool.info["what"] = "the pool (%d windows of %d bytes)" % (NP, Wb)
    with g.device:
        ring_mem = cp.cuda.Memory(R * Wb)
    ring_ptr = int(ring_mem.ptr)
    head_h = G.pinned_alloc(g, 64, "the published head word")
    head_d, how = G.host_device_pointer(g, head_h)
    run.meta["regions"] = [region.info, pool.info,
                           {"route": "ring (hbm)", "bytes": R * Wb, "windows": R, "window_bytes": Wb},
                           {"route": "head word (pinned, mapped)", "bytes": 64, "device_pointer_method": how}]
    mod, fns, krec = functions(g, W)
    run.meta["kernels_linkpool"] = krec
    ch = LpChaser(g, fns, a.mode, a.chains, a.block, head_d)
    st = Streamer(g, pool._host, ring_ptr, head_h, Wb, R, NP, a.inflight)
    old_switch = sys.getswitchinterval()
    sys.setswitchinterval(SWITCH_INTERVAL_S)
    run.meta["streamer"] = {"thread": "Python threading.Thread; CuPy memcpyAsync / Event.synchronize on its own "
                                      "non-blocking stream", "inflight": a.inflight,
                            "switch_interval_s": SWITCH_INTERVAL_S, "switch_interval_before_s": old_switch,
                            "clock": "time.monotonic_ns (host monotonic)"}
    stopped = {"done": False}

    def _stop_streamer():
        if not stopped["done"]:
            stopped["done"] = True
            st.stop()
            sys.setswitchinterval(old_switch)
    run.add_finalizer(_stop_streamer)
    st.start()
    run.write_meta()

    gen = st.command("honest", tag="calibration")
    first = st.ready(gen, R + a.calib_windows)
    st.command("pause")
    st.wait_until(lambda: st.idle, "idle after the calibration")
    cal = [r for r in st.log[first + R:first + R + a.calib_windows]]
    pace, t_w, span_ns = calibration_pace([r[-1] for r in cal])
    dur = span_ns / 1e9
    run.meta["calibration"] = {"windows": len(cal), "first_index": first + R, "median_window_ns": t_w,
                               "elapsed_ns": span_ns, "pace_ns": pace,
                               "rate_Bps": (len(cal) - 1) * Wb / dur if dur > 0 else None,
                               "rate_from_median_Bps": Wb * 1e9 / t_w if t_w > 0 else None,
                               "use": "pace_ns (elapsed ns per index of the honest calibration stream): the "
                                      "withholding streamer's ABSOLUTE publication schedule (index i of a block due "
                                      "at anchor + (i - i0) pace_ns; stream.csv due_ns); median_window_ns: a record"}
    print("calibration: %d windows, %.3f ms per index elapsed (%.2f GB/s), median interval %.3f ms" % (
        len(cal), pace / 1e6, Wb / (pace / 1e9) / 1e9, t_w / 1e6))
    run.write_meta()

    log = CsvLog(run.path("results.csv"), FIELDS)
    blog = CsvLog(run.path("blocks.csv"), BLOCK_FIELDS)
    checks = {}
    per_launch = {"rule": plan["check_rule"], "launches": 0, "ok": 0, "failed_valid": [], "failed_invalid": []}
    measured = {}
    launch = 0
    first_block = set()
    all_ok = True
    block_rows = []
    for b, (ps, mode, items) in enumerate(blocks):
        om = omega_of(mode)
        thr, al = skip_params(om) if mode.startswith("withhold:") else (0, 0)
        t_switch = time.monotonic_ns()
        if mode == "nostream":
            gen = st.command("fill", count=R, tag="nostream-fill")
            bfirst = st.ready(gen, R)
            st.wait_until(lambda: st.idle, "idle after the nostream fill")
        elif mode == "honest":
            gen = st.command("honest", tag="honest")
            bfirst = st.ready(gen, R)
        else:
            gen = st.command("withhold", tag=mode, skip_key=skey, skip_thr=thr, skip_all=al, pace_ns=pace)
            bfirst = st.ready(gen, R)
        t_ready = time.monotonic_ns()
        head_ready = st.published
        print("block %d (pass %d): %s, first index %d, ready at head %d" % (b, ps, mode, bfirst, head_ready))
        if mode not in first_block:
            first_block.add(mode)
            for nu in a.fanouts:
                res = _check_launch(ch, st, a, mode, nu, region, ring_ptr, pool, M, W, n_read, win_lines, R, NP, skey,
                                    thr, al, dkey, pk, bfirst)
                checks["%s/nu=%d" % (mode, nu)] = res
                all_ok = all_ok and res["ok"]
                print("check %s nu=%d: %s" % (mode, nu, "ok" if res["ok"] else "FAILED"))
        pending = []
        for nu, wu, rep, pos in items:
            why = bud.admit("launch", ps, "%s/nu=%d" % (mode, nu))
            if why is not None:
                break
            kb = buf_reads(a.buf_share, nu)
            ni = run.nonce_index(launch)
            nonce_v = spec.nonce(a.seed, ni)
            row = {"launch": launch, "pass": ps, "block": b, "mode": mode, "omega": om, "warmup": wu, "rep": rep,
                   "order_pos": pos, "chains": a.chains, "rounds": a.rounds, "fanout": nu, "kb": kb,
                   "line_bytes": a.line_bytes, "lines_M": M, "nonce_index": ni, "nonce": "%016x" % nonce_v,
                   "n_read": n_read, "t_unix_ns": common.unix_ns()}
            row.update(common.clocks(nv, g, "before"))
            row["head_pub_before"] = st.head_word()
            t_enq = time.monotonic_ns()
            r = ch.run(region.ptr, M, ring_ptr, pool.ptr, nonce_v, a.rounds, nu, kb, n_read, win_lines, R, NP,
                       skey, thr, al)
            t_done = time.monotonic_ns()
            row["head_pub_after"] = st.head_word()
            row.update(common.clocks(nv, g, "after"))
            finals = ch.finals_host()
            od = ch.ondemand_host()
            h = r["head"]
            row.update(common.timing_fields(r))
            row.update({"head_gpu": h, "i_lo": h + 1 - n_read, "windows_readable": n_read,
                        "readable_withheld": sum(1 for i in range(h + 1 - n_read, h + 1)
                                                 if mode.startswith("withhold:") and is_skipped(i, skey, thr, al)),
                        "buf_reads": a.chains * a.rounds * kb, "ondemand_total": sum(od),
                        "ondemand_max_chain": max(od), "ondemand_frac": "%.6e" % (sum(od) / float(a.chains * a.rounds
                                                                                              * kb)),
                        "t_enq_ns": t_enq, "t_done_ns": t_done, "answer": "%016x" % r["answer"],
                        "answer_kernel_ok": int(r["answer"] == spec.answer_from_finals(finals))})
            ci = random.Random("%d/%d" % (a.seed, launch)).randrange(a.chains)
            row["check_chain"] = ci
            pending.append((row, finals[ci], od[ci], thr, al))
            launch += 1
            bud.done()
        t_lend = time.monotonic_ns()
        block_admitted = False
        if bud.stopped is None:
            block_admitted = bud.admit("block", ps, block_unit_key(b, ps, mode)) is None
        for row, fin, odc, thr_, al_ in pending:
            ref_v, ref_od = lp_chain_final(dkey, M, W, pk, win_lines, NP, R, n_read, row["head_gpu"],
                                           int(row["nonce"], 16), row["check_chain"], a.rounds, row["fanout"],
                                           row["kb"], skey, thr_, al_)
            row["check_ok"] = int(ref_v == fin and ref_od == odc and row["answer_kernel_ok"] == 1)
        block_rows.append({"pass": ps, "block": b, "mode": mode, "first_index": bfirst, "switch_ns": t_switch,
                           "ready_ns": t_ready, "launches_end_ns": t_lend, "head_at_ready": head_ready,
                           "pending": pending})
        _judge_and_write(st, block_rows, log, blog, n_read, R, Wb, per_launch, measured, final=False)
        if block_admitted:
            bud.done()
        if bud.stopped:
            break
    t_end = time.monotonic_ns()
    st.command("pause")
    st.wait_until(lambda: st.idle, "idle at the end")
    _judge_and_write(st, block_rows, log, blog, n_read, R, Wb, per_launch, measured, final=True, t_end=t_end)
    log.close()
    blog.close()
    _write_stream(run, st)
    run.meta["streamer"]["pacing"] = {
        "rule": "withholding modes: absolute schedule, index i due at anchor + (i - i0) x calibration pace_ns "
                "(stream.csv due_ns); at most --inflight windows of catch-up, beyond that the anchor moves "
                "(reanchors, reanchor_ns: the schedule time given up); late_ns_max: the latest publication after its "
                "due time", "pace_ns": pace, "per_mode": st.pace_stats}
    _stop_streamer()
    all_ok = all_ok and not per_launch["failed_valid"]
    checks["per_launch"] = per_launch
    run.meta["checks"] = checks
    common.finish_checks(run, all_ok)
    region.free()
    pool.free()
    labels = ["%s/nu=%d" % (m, nu) for m in a.modes for nu in a.fanouts]
    common.finish_coverage(run, labels, measured, sum(measured.values()))
    bud.finish(run)
    if not bud.stopped:
        try:
            write_summary(run.dir)
        except Exception as e:
            run.meta["summary_error"] = "%s: %s" % (type(e).__name__, e)
            print("summary not written: %s: %s" % (type(e).__name__, e), file=sys.stderr)
    return common.exit_code(run)


def _check_launch(ch, st, a, mode, nu, region, ring_ptr, pool, M, W, n_read, win_lines, R, NP, skey, thr, al, dkey,
                  pk, bfirst):
    kb = buf_reads(a.buf_share, nu)
    nonce_v = spec.nonce(a.seed, spec.CHECK_NONCE_INDEX)
    t_enq = time.monotonic_ns()
    r = ch.run(region.ptr, M, ring_ptr, pool.ptr, nonce_v, a.rounds, nu, kb, n_read, win_lines, R, NP, skey, thr, al)
    t_done = time.monotonic_ns()
    finals, od = ch.finals_host(), ch.ondemand_host()
    h = r["head"]
    st.wait_until(lambda: st.published >= h + R or st.idle, "past the check launch's readable windows")
    why = launch_validity(st.view(), h, n_read, R, bfirst, t_enq, t_done)
    rng = random.Random("%d/check/%s/%d" % (a.seed, mode, nu))
    picks = sorted(set([0, a.chains - 1] + [rng.randrange(a.chains) for _ in range(3)]))
    bad = []
    for i in picks:
        v, n = lp_chain_final(dkey, M, W, pk, win_lines, NP, R, n_read, r["head"], nonce_v, i, a.rounds, nu, kb,
                              skey, thr, al)
        if v != finals[i] or n != od[i]:
            bad.append({"chain": i, "gpu": "%016x" % finals[i], "ref": "%016x" % v, "gpu_ondemand": od[i],
                        "ref_ondemand": n})
    from_f = spec.answer_from_finals(finals)
    return {"nonce_index": "CHECK (2^64-1)", "nonce": "%016x" % nonce_v, "head_gpu": r["head"],
            "block_first_index": bfirst, "answer_gpu": "%016x" % r["answer"], "answer_from_finals": "%016x" % from_f,
            "answer_kernel_ok": r["answer"] == from_f, "chains_checked": picks, "chain_mismatches": bad,
            "ondemand_total": sum(od), "hold_ok": r["hold_ok"], "valid": not why, "invalid_reason": "; ".join(why),
            "ok": r["answer"] == from_f and (not bad or bool(why)),
            "rule": "a chain mismatch on an INVALID check launch (a read may have raced a copy) is recorded, not a "
                    "failure; the answer kernel must agree with the GPU's own chain values in every case"}


def _judge_and_write(st, block_rows, log, blog, n_read, R, Wb, per_launch, measured, final, t_end=None):
    view = st.view()
    keep = 0 if final else 1
    while len(block_rows) > keep:
        br = block_rows.pop(0)
        end = block_rows[0]["switch_ns"] if block_rows else (t_end if t_end is not None else time.monotonic_ns())
        for row, _, _, _, _ in br["pending"]:
            why = launch_validity(view, row["head_gpu"], n_read, R, br["first_index"], row["t_enq_ns"],
                                  row["t_done_ns"])
            row["valid"] = int(not why)
            row["invalid_reason"] = "; ".join(why)
            pubs = [k for k in range(view.head_at(row["t_enq_ns"]) + 1, view.head_at(row["t_done_ns"]) + 1)]
            row["published_during"] = len(pubs)
            row["delivered_bytes_during"] = sum(Wb for k in pubs if view.delivered[k])
            per_launch["launches"] += 1
            if row["check_ok"]:
                per_launch["ok"] += 1
            elif row["valid"]:
                per_launch["failed_valid"].append(row["launch"])
            else:
                per_launch["failed_invalid"].append(row["launch"])
            if row["warmup"] == 0 and common.valid_service(common.str_row(row)):
                lab = "%s/nu=%d" % (row["mode"], row["fanout"])
                measured[lab] = measured.get(lab, 0) + 1
            log.row(row)
        blog.row({"pass": br["pass"], "block": br["block"], "mode": br["mode"], "first_index": br["first_index"],
                  "switch_ns": br["switch_ns"], "ready_ns": br["ready_ns"], "launches_end_ns": br["launches_end_ns"],
                  "end_ns": end, "head_at_ready": br["head_at_ready"], "head_at_end": view.head_at(end)})


def _write_stream(run, st):
    with st.cv:
        rows = list(st.log)
    w = CsvLog(run.path("stream.csv"), STREAM_FIELDS)
    for r in rows:
        w.row(dict(zip(STREAM_FIELDS, r)))
    w.close()


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


RATE_PHASES = ("block", "train", "launches", "refs")


def _int_or_none(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def pace_rates(stream_rows, block_rows, launch_rows=()):
    pub = [int(r["publish_ns"]) for r in stream_rows]
    cum = [0]
    for r in stream_rows:
        cum.append(cum[-1] + int(r["bytes"]))
    train = {}
    for r in launch_rows:
        b = r.get("block")
        if b in (None, "") or r.get("t_enq_ns") in (None, "") or r.get("t_done_ns") in (None, ""):
            continue
        lo, hi = int(r["t_enq_ns"]), int(r["t_done_ns"])
        cur = train.get(str(b))
        train[str(b)] = [lo, hi] if cur is None else [min(cur[0], lo), max(cur[1], hi)]
    out = {}
    for b in block_rows:
        acc = out.setdefault(b["mode"], dict([(p, [0, 0, 0]) for p in RATE_PHASES], launches_per_block=[]))
        ready, end = int(b["ready_ns"]), int(b["end_ns"])
        lend = _int_or_none(b.get("launches_end_ns"))
        split = lend is not None and ready <= lend <= end
        spans = (("block", (ready, end)), ("train", train.get(str(b["block"]))),
                 ("launches", (ready, lend) if split else None), ("refs", (lend, end) if split else None))
        for what, span in spans:
            if not span or span[1] <= span[0]:
                continue
            lo = bisect.bisect_left(pub, span[0])
            hi = bisect.bisect_left(pub, span[1])
            acc[what][0] += hi - lo
            acc[what][1] += cum[hi] - cum[lo]
            acc[what][2] += span[1] - span[0]
            if what == "launches":
                acc["launches_per_block"].append([hi - lo, cum[hi] - cum[lo], span[1] - span[0]])
    return out


def _pace_columns(rates, modes, window_bytes):
    def r(mode, what):
        x = (rates.get(mode) or {}).get(what)
        if not x or x[2] <= 0:
            return None, None
        return x[0] * 1e9 / x[2], x[1] * 1e9 / x[2]
    out = {}
    for mode in modes:
        row = {}
        for what in ("block", "train"):
            idx, bps = r(mode, what)
            hidx, hbps = r("honest", what)
            row["indices_per_s_" + what] = idx if idx is not None else ""
            row["delivered_GBps_" + what] = bps / 1e9 if bps is not None else ""
            row["index_rate_vs_honest_" + what] = (idx / hidx - 1.0) if idx is not None and hidx else ""
        for what in ("launches", "refs"):
            idx, bps = r(mode, what)
            row["indices_per_s_" + what] = idx if idx is not None else ""
            row["delivered_GBps_" + what] = bps / 1e9 if bps is not None else ""
        per = sorted(x[1] / x[2] for x in (rates.get(mode) or {}).get("launches_per_block", ()) if x[2] > 0)
        row["n_blocks_launches"] = len(per)
        row["delivered_GBps_launches_block_median"] = stats.quantile(per, 0.5) if per else ""
        row["delivered_GBps_launches_block_min"] = per[0] if per else ""
        row["delivered_GBps_launches_block_max"] = per[-1] if per else ""
        lb, rb = row["delivered_GBps_launches"], row["delivered_GBps_refs"]
        row["refs_vs_launches_delivered"] = (rb / lb - 1.0) if lb not in ("", 0, 0.0) and rb != "" else ""
        out[mode] = row
    for mode in modes:
        row = out[mode]
        if mode == "honest":
            row["bandwidth_comparison"] = "reference (honest)"
            continue
        if mode == "nostream":
            row["bandwidth_comparison"] = ""
            continue
        om = Fraction(omega_of(mode))
        problems = []
        for what in ("block", "train"):
            idx, bps = r(mode, what)
            hidx, hbps = r("honest", what)
            cidx, _ = r("withhold:0", what)
            if idx is None or hidx is None:
                problems.append("no %s rate of this mode or of honest" % what)
                continue
            own = abs(idx - hidx) * window_bytes
            ctl = abs(cidx - hidx) * window_bytes if cidx is not None else None
            pace_diff = own if ctl is None else max(own, ctl)
            row["pacing_diff_GBps_" + what] = pace_diff / 1e9
            if om == 0:
                continue
            freed = hbps - bps
            row["freed_GBps_" + what] = freed / 1e9
            if ctl is None:
                problems.append("no withhold:0 control (%s)" % what)
            if not pace_diff <= PACE_SMALL * abs(freed):
                problems.append("%s: pacing difference %.4g GB/s > %.2g x freed %.4g GB/s" % (
                    what, pace_diff / 1e9, PACE_SMALL, freed / 1e9))
        if om == 0:
            row["bandwidth_comparison"] = "control (paced, nothing withheld)"
        else:
            row["bandwidth_comparison"] = "OK" if not problems else "DIAGNOSTIC: " + "; ".join(problems)
    return out


CENSOR_SHARE = 0.05


def run_geometry(meta, timed):
    args = meta.get("args") or {}
    R, g = _int_or_none(args.get("ring_windows")), _int_or_none(args.get("guard"))
    inflight = _int_or_none(args.get("inflight"))
    if inflight is None:
        inflight = _int_or_none((meta.get("streamer") or {}).get("inflight"))
    nr = {r.get("n_read") for r in timed if r.get("n_read") not in (None, "")}
    n_read = int(nr.pop()) if len(nr) == 1 else (R - g if R is not None and g is not None else None)
    cal = meta.get("calibration") or {}
    tw, basis = _f(cal.get("pace_ns")), "meta.json calibration pace_ns"
    if not tw:
        tw, basis = _f(cal.get("median_window_ns")), "meta.json calibration median_window_ns"
    horizon = None
    if tw and g is not None and inflight is not None and g + 1 - inflight > 0:
        horizon = (g + 1 - inflight) * tw / 1e6
    return {"R": R, "g": g, "n_read": n_read, "inflight": inflight, "T_w_ns": tw if tw else None,
            "T_w_basis": basis if tw else "", "horizon_ms": horizon}


def censoring(n_valid, n_invalid, geo):
    n = n_valid + n_invalid
    share = n_invalid / float(n) if n else ""
    return {"invalid_share": share, "censored": "CENSORED" if n and share > CENSOR_SHARE else "",
            "censor_horizon_ms": geo["horizon_ms"] if geo["horizon_ms"] is not None else ""}


def censor_note(row, geo):
    h = ("about (g + 1 - inflight) x T_w = (%s + 1 - %s) x %s ns (%s) = %.3f ms" % (
        geo["g"], geo["inflight"], "%.0f" % geo["T_w_ns"], geo["T_w_basis"], geo["horizon_ms"])
        if geo["horizon_ms"] is not None else "about (g + 1 - inflight) x T_w (not known for this run directory)")
    s = ("censoring: the horizon (censor_horizon_ms) is the nominal time to a POSSIBLE overwrite under steady "
         "delivery, %s (host-observed, head snapshot to t_done), not a bound on valid times; "
         "censored = CENSORED when n_invalid > %g of the usable launches (n_valid + n_invalid): a warning that "
         "selection may bias the valid-only times; read invalid_reason / n_invalid_overwrite (invalid by a copy into "
         "a read slot) and both observed distributions (valid-only, and median/p99/max_all_usable_ms and "
         "ratio_to_honest_all_usable with n_invalid: observed times, not an estimate of what the invalid launches "
         "would have taken)" % (h, CENSOR_SHARE))
    return s + ("" if row.get("censored") else " (not censored here)")


def withheld_in_view(mode, nu, usable, hon_valid, geo):
    if not mode.startswith("withhold:"):
        return {}
    cell = [r for r in usable if r["fanout"] == nu and r["mode"] == mode]
    if any(r.get("readable_withheld") in (None, "") for r in cell):
        return {}
    valid = [r for r in cell if r["valid"] == "1"]
    seen_v = [float(r["device_service_ms"]) for r in valid if int(r["readable_withheld"]) >= 1]
    seen_a = [float(r["device_service_ms"]) for r in cell if int(r["readable_withheld"]) >= 1]
    om = Fraction(omega_of(mode))
    out = {"n_nothing_withheld_in_view": len(valid) - len(seen_v),
           "n_nothing_withheld_in_view_all_usable": len(cell) - len(seen_a),
           "share_nothing_withheld_in_view": (len(valid) - len(seen_v)) / float(len(valid)) if valid else "",
           "expected_share_nothing_withheld_in_view": (float((1 - om) ** geo["n_read"])
                                                       if geo["n_read"] is not None else ""),
           "n_read": geo["n_read"] if geo["n_read"] is not None else "",
           "R": geo["R"] if geo["R"] is not None else "", "guard": geo["g"] if geo["g"] is not None else "",
           "n_withheld_in_view": len(seen_v), "n_withheld_in_view_all_usable": len(seen_a)}
    if seen_v:
        dv = stats.describe(seen_v)
        out["median_ms_withheld_in_view"] = dv["median"]
        if hon_valid:
            mh = stats.describe(hon_valid)
            out["ratio_to_honest_withheld_in_view"] = dv["median"] / mh["median"]
            out["share_above_honest_max_withheld_in_view"] = sum(1 for v in seen_v if v > mh["max"]) / float(
                len(seen_v))
            from .detect import auc
            out["auc_vs_honest_withheld_in_view"] = auc(seen_v, hon_valid)
    if seen_a:
        out["median_all_usable_ms_withheld_in_view"] = stats.describe(seen_a)["median"]
        if hon_valid:
            mh = max(hon_valid)
            out["share_above_honest_max_all_usable_withheld_in_view"] = sum(1 for v in seen_a if v > mh) / float(
                len(seen_a))
    return out


def withheld_note(row, geo):
    if "n_withheld_in_view" not in row:
        return ""
    return ("; withheld in view (exposure, not a recorded fetch): a launch reads n_read = R - g = %s - %s = %s windows; "
            "with readable_withheld = 0 no withheld window is in view and it makes no on-demand reads (not an honest "
            "timing baseline or a detection probability: the streamer is still in the withholding mode): "
            "n_nothing_withheld_in_view counts those (valid launches; "
            "*_all_usable: all usable), expected share (1 - omega)^(R - g) = (1 - %s)^%s = %s; *_withheld_in_view: "
            "the same statistics over the launches with at least one withheld window in view "
            "(readable_withheld >= 1; such a launch may not have fetched from it: ondemand_total counts the observed "
            "fetches, ondemand_median is its median over the cell's usable launches) (consecutive launches share most "
            "of their readable windows: not independent draws)" % (
                geo["R"], geo["g"], geo["n_read"], row["omega"], geo["n_read"],
                "%.4g" % row["expected_share_nothing_withheld_in_view"]
                if row["expected_share_nothing_withheld_in_view"] != "" else "?"))


def write_summary(run_dir, out_dir=None, link_run=None):
    out_dir = out_dir or run_dir
    with open(os.path.join(run_dir, "meta.json")) as f:
        meta = json.load(f)
    rows = stats.read_csv(os.path.join(run_dir, "results.csv"))
    timed = [r for r in rows if r["warmup"] == "0"]
    usable = [r for r in timed if common.valid_service(r)]
    out = []
    fanouts = sorted({r["fanout"] for r in timed}, key=int, reverse=True)
    modes = list((meta.get("args") or {}).get("modes") or []) or sorted({r["mode"] for r in timed})
    geo = run_geometry(meta, timed)
    for nu in fanouts:
        def sel(mode, valid_only):
            return [float(r["device_service_ms"]) for r in usable if r["fanout"] == nu and r["mode"] == mode
                    and (r["valid"] == "1" or not valid_only)]
        hon_all, hon_valid = sel("honest", False), sel("honest", True)
        nos_valid = sel("nostream", True)
        for mode in modes:
            cell = [r for r in timed if r["fanout"] == nu and r["mode"] == mode]
            if not cell:
                continue
            vals_v, vals_a = sel(mode, True), sel(mode, False)
            d = stats.describe(vals_v)
            row = {"fanout": nu, "mode": mode, "omega": omega_of(mode), "kb": cell[0]["kb"],
                   "n_timed": len(cell), "n_hold_failures": sum(1 for r in cell if r["hold_ok"] != "1"),
                   "n_unusable": sum(1 for r in cell if r["hold_ok"] == "1" and not common.valid_service(r)),
                   "n_invalid": sum(1 for r in cell if common.valid_service(r) and r["valid"] != "1"),
                   "n_valid": len(vals_v), "n_check_failed": sum(1 for r in cell if r["check_ok"] != "1")}
            for k in ("median", "p1", "p99", "min", "max"):
                row["%s_ms" % k] = d.get(k, "")
            da = stats.describe(vals_a) if vals_a else {}
            for k in ("median", "p99", "max"):
                row["%s_all_usable_ms" % k] = da.get(k, "")
            row.update(censoring(row["n_valid"], row["n_invalid"], geo))
            row["n_invalid_overwrite"] = sum(1 for r in cell if common.valid_service(r) and r["valid"] != "1"
                                             and "into readable slot" in (r.get("invalid_reason") or ""))
            row.update(withheld_in_view(mode, nu, usable, hon_valid, geo))
            od = [float(r["ondemand_total"]) for r in cell if common.valid_service(r)]
            row["ondemand_median"] = stats.describe(od).get("median", "") if od else ""
            if hon_valid and vals_v:
                mh = stats.describe(hon_valid)
                row["median_minus_honest_ms"] = d["median"] - mh["median"]
                row["ratio_to_honest"] = d["median"] / mh["median"]
                row["share_above_honest_max"] = sum(1 for v in vals_v if v > mh["max"]) / float(len(vals_v))
                from .detect import auc
                row["auc_vs_honest"] = auc(vals_v, hon_valid)
            if hon_valid and vals_a:
                mh = max(hon_valid)
                row["share_above_honest_max_all_usable"] = sum(1 for v in vals_a if v > mh) / float(len(vals_a))
                row["ratio_to_honest_all_usable"] = da["median"] / stats.describe(hon_valid)["median"]
            if mode == "honest" and nos_valid and vals_v:
                mn = stats.describe(nos_valid)
                row["honest_cost_vs_nostream_ms"] = d["median"] - mn["median"]
                row["honest_ratio_to_nostream"] = d["median"] / mn["median"]
                row["honest_share_above_nostream_max"] = sum(1 for v in vals_v if v > mn["max"]) / float(len(vals_v))
            dur = [(float(r["delivered_bytes_during"]) * 1e9 / (int(r["t_done_ns"]) - int(r["t_enq_ns"])))
                   for r in cell if common.valid_service(r) and int(r["t_done_ns"]) > int(r["t_enq_ns"])]
            row["stream_Bps_during_launch_median"] = stats.describe(dur).get("median", "") if dur else ""
            row["note"] = ("times: device_service_ms of valid launches (hold_ok, intervals > 0, valid = 1); "
                           "share_above_honest_max: launches of this mode slower than the slowest valid honest launch "
                           "of the same fan-out (batch A's comparison); *_all_usable also counts invalid launches; "
                           + censor_note(row, geo) + withheld_note(row, geo))
            out.append(row)
    stats.write_csv(os.path.join(out_dir, "summary.csv"), out)
    srows = stats.read_csv(os.path.join(run_dir, "stream.csv"))
    brows = stats.read_csv(os.path.join(run_dir, "blocks.csv"))
    wb = ((meta.get("plan") or {}).get("ring") or {}).get("window_bytes") or max(
        [int(r["bytes"]) for r in srows] or [0])
    pace = _pace_columns(pace_rates(srows, brows, rows), modes, wb)
    cal = meta.get("calibration") or {}
    link = link_rate(link_run) if link_run else {}
    srow_out = []
    for mode in modes:
        late = sorted(int(r["publish_ns"]) - int(r["due_ns"]) for r in srows
                      if r.get("mode") == mode and r.get("due_ns") not in (None, ""))
        srow_out.append(dict({"mode": mode,
                         "calibration_GBps": (cal.get("rate_Bps") or 0) / 1e9 if cal.get("rate_Bps") else "",
                         "link_h2d_GBps": link.get("best_median_Bps", 0) / 1e9 if link.get("best_median_Bps") else "",
                         "link_source": link.get("source", "")}, **pace.get(mode, {})))
        srow_out[-1]["publish_late_ms_median"] = stats.quantile(late, 0.5) / 1e6 if late else ""
        srow_out[-1]["publish_late_ms_max"] = late[-1] / 1e6 if late else ""
        srow_out[-1]["pace_note"] = (
            "indices_per_s_*: ALL stream indices (skipped ones included) published per elapsed second; "
            "delivered_GBps_*: delivered bytes per elapsed second, pooled over the mode's blocks; launches = the "
            "BROAD launch period [ready_ns, launches_end_ns) of each block (blocks.csv; the first block of a mode "
            "includes its check launches, their waits for the streamer progress and their CPU reference chains, before "
            "the first recorded enqueue; read delivered_GBps_train beside it, which still includes gaps between "
            "launches), per block: delivered_GBps_launches_block_median/min/max over n_blocks_launches; "
            "refs = [launches_end_ns, end_ns), the harness's reference phase (sampled-chain references, judging); "
            "refs_vs_launches_delivered = refs / launches - 1 (how the stream differs during the reference phase); block = "
            "ready to block end, launches + refs: it INCLUDES THE HARNESS'S REFERENCE PHASE; train = first launch "
            "enqueued to last launch done; freed = honest delivered - this "
            "mode's; pacing_diff = max over this mode and the withhold:0 control of |index rate - honest's| x window "
            "bytes; bandwidth_comparison OK only when pacing_diff <= %g x |freed| over block and train, else "
            "DIAGNOSTIC; publish_late_*: publication after the paced due time (stream.csv due_ns)" % PACE_SMALL)
    stats.write_csv(os.path.join(out_dir, "stream_summary.csv"), srow_out)
    return out, srow_out


def link_rate(link_run):
    from . import link
    rows = stats.read_csv(os.path.join(link_run, "results.csv"))
    groups = {}
    for r in rows:
        if r.get("kind") == "bulk" and r.get("direction") == "h2d" and link.valid_row(r):
            rb = link.rebuilt(r)
            groups.setdefault((r["bytes"], r["streams"]), []).append(rb["bytes_per_s_event"])
    best = None
    for k, v in groups.items():
        m = stats.describe(v)["median"]
        if best is None or m > best[0]:
            best = (m, k)
    if best is None:
        return {"source": "%s: no verified bulk h2d row" % link_run}
    return {"best_median_Bps": best[0], "source": "%s: bulk h2d %s bytes, %s stream(s), median of %d" % (
        os.path.basename(os.path.normpath(link_run)), best[1][0], best[1][1], len(groups[best[1]]))}


def print_summary(rows, srows):
    print("link-pool summary (device_service_ms; median/p1/p99/x_hon/share/auc: VALID launches; *_all: every usable "
          "launch, invalid ones included; share = launches slower than the slowest valid honest)")
    head = "%-6s %-15s %5s %5s %5s %10s %10s %10s %8s %6s %6s %10s %10s %10s %10s %8s %s"
    print(head % ("fanout", "mode", "n", "inval", "chkF", "median", "p1", "p99", "x_hon", "share", "auc", "share_all",
                  "med_all", "p99_all", "max_all", "x_hon_all", "censored"))
    for r in rows:
        def fm(k, f="%.4f", empty=""):
            v = r.get(k, "")
            return f % v if isinstance(v, float) else (str(v) or empty)
        print(head % (
            r["fanout"], r["mode"], r["n_valid"], r["n_invalid"], r["n_check_failed"], fm("median_ms"), fm("p1_ms"),
            fm("p99_ms"), fm("ratio_to_honest", "%.3f"), fm("share_above_honest_max", "%.2f"),
            fm("auc_vs_honest", "%.2f"), fm("share_above_honest_max_all_usable", "%.2f"), fm("median_all_usable_ms"),
            fm("p99_all_usable_ms"), fm("max_all_usable_ms"), fm("ratio_to_honest_all_usable", "%.3f"),
            r.get("censored", "")))
        if r["mode"] == "honest" and "honest_cost_vs_nostream_ms" in r:
            print("       honest vs nostream: +%.4f ms (x%.3f), share above the nostream max %.2f" % (
                r["honest_cost_vs_nostream_ms"], r["honest_ratio_to_nostream"], r["honest_share_above_nostream_max"]))
        if r.get("censored"):
            hz = r.get("censor_horizon_ms", "")
            print("       CENSORED: %d of %d usable launches invalid (%.1f %% > %g %%; %s by a copy into a read slot): "
                  "selection may bias the valid-only times; nominal time to a possible overwrite under steady "
                  "delivery (not a bound on valid times) about (g + 1 - inflight) x T_w = %s; read invalid_reason / "
                  "n_invalid_overwrite and both distributions (valid-only, and med_all / p99_all / max_all / "
                  "x_hon_all with the invalid count)" % (
                      r["n_invalid"], r["n_valid"] + r["n_invalid"], 100 * r["invalid_share"], 100 * CENSOR_SHARE,
                      r.get("n_invalid_overwrite", "?"), ("%.3f ms" % hz) if isinstance(hz, float) else "unknown"))
        if "n_withheld_in_view" in r and Fraction(r["omega"]) > 0:
            ex = r.get("expected_share_nothing_withheld_in_view", "")
            print("       no withheld window in view (no on-demand reads; exposure, not a fetch count: ondemand_total): "
                  "%d of %d valid launches (%d of %d usable); "
                  "expected share (1 - omega)^(R - g) = (1 - %s)^(%s - %s) = %s (n_read %s)" % (
                      r["n_nothing_withheld_in_view"], r["n_valid"], r["n_nothing_withheld_in_view_all_usable"],
                      r["n_valid"] + r["n_invalid"], r["omega"], r.get("R", "?"), r.get("guard", "?"),
                      ("%.4f" % ex) if isinstance(ex, float) else "?", r.get("n_read", "?")))
            print("       launches with >= 1 withheld window in view: n %d; median %s, x_hon %s, share %s, auc %s; "
                  "all usable: n %d, med_all %s, share_all %s" % (
                      r["n_withheld_in_view"], fm("median_ms_withheld_in_view", empty="-"),
                      fm("ratio_to_honest_withheld_in_view", "%.3f", "-"),
                      fm("share_above_honest_max_withheld_in_view", "%.2f", "-"),
                      fm("auc_vs_honest_withheld_in_view", "%.2f", "-"), r["n_withheld_in_view_all_usable"],
                      fm("median_all_usable_ms_withheld_in_view", empty="-"),
                      fm("share_above_honest_max_all_usable_withheld_in_view", "%.2f", "-")))
    print("stream rate per mode (delivered GB/s, pooled over the mode's blocks) in the broad launch period [ready, "
          "launches end] (includes the first block's setup checks, waits for the streamer and CPU references; read "
          "delivered_GBps_train below beside it) (per block: median [min, max], blocks) | in the harness's "
          "reference phase [launches end, block end] (refs/launches - 1) | calibration; link h2d")
    for s in srows:
        def g(k, f="%.3f"):
            v = s.get(k, "")
            return f % v if isinstance(v, float) else (str(v) or "-")
        print("  %-15s %s (%s [%s, %s], n=%s) | %s (%s) | calibration %s; link %s %s" % (
            s["mode"], g("delivered_GBps_launches"), g("delivered_GBps_launches_block_median"),
            g("delivered_GBps_launches_block_min"), g("delivered_GBps_launches_block_max"),
            s.get("n_blocks_launches", 0), g("delivered_GBps_refs"), g("refs_vs_launches_delivered", "%+.4f"),
            g("calibration_GBps", "%.2f"), g("link_h2d_GBps", "%.2f"), s.get("link_source", "")))
    print("pace per mode (all indices/s incl. skipped; delivered GB/s; vs honest) over the whole block (includes the "
          "harness's reference phase) | the launch train")
    for s in srows:
        def h(k, f):
            v = s.get(k, "")
            return f % v if isinstance(v, float) else (str(v) or "-")
        print("  %-15s %s/s %s GB/s %s | %s/s %s GB/s %s  %s" % (
            s["mode"], h("indices_per_s_block", "%.1f"), h("delivered_GBps_block", "%.3f"),
            h("index_rate_vs_honest_block", "%+.4f"), h("indices_per_s_train", "%.1f"),
            h("delivered_GBps_train", "%.3f"), h("index_rate_vs_honest_train", "%+.4f"),
            s.get("bandwidth_comparison", "")))


def summarize_main(argv):
    p = argparse.ArgumentParser(prog="python -m mcl.linkpool summarize")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--link-run", default=None, help="a mcl.link run directory (its bulk h2d rate is shown)")
    p.add_argument("--out", default=None, help="write the tables here (default: each run directory)")
    a = p.parse_args(argv)
    for d in a.run_dirs:
        out = a.out
        if out:
            out = os.path.join(out, os.path.basename(os.path.normpath(d)))
            os.makedirs(out, exist_ok=True)
        rows, srows = write_summary(d, out, a.link_run)
        print("== %s" % d)
        print_summary(rows, srows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
