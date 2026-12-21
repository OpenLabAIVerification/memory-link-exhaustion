import ctypes
import hashlib
import os
import platform
import socket

from . import params, runlog

SRC = os.path.join(params.CODE_DIR, "cpu", "mcl_batched.c")
HEADER = os.path.join(params.CODE_DIR, "cpu", "mcl_batched.h")
KERNELS = os.path.join(params.CODE_DIR, "mcl", "kernels.cu")
KERNELS_BATCHED = os.path.join(params.CODE_DIR, "mcl", "kernels_batched.cu")
KERNEL_NAMES = ("mclb_cycle", "mclb_verify", "mclb_place", "mclb_check_place", "mcl_fill", "mcl_count_slow")
LIBCUDA = "libcuda.so.1"

MASK = (1 << 64) - 1
K_IDX = 0x9C6E6C4E3A0F2D57
STATE_WORDS = 8
COUNTER_WORDS = 8
STATUS_WORDS = 8
MAX_FANOUT = 1024
MIN_PIECE_LINES = 64
MIN_PARALLEL_LINES = MIN_PIECE_LINES + 1
GATHER_RULE = ("a batch of at least min_parallel_lines lines that fits the staging without wrapping and holds at most "
               "workers x chunk lines is cut into min(workers, ceil(n / min_piece_lines)) even pieces, piece k gathered "
               "by worker k; a larger batch into chunks of chunk_bytes claimed by the workers in turn through the "
               "staging ring; a smaller batch (or one of a single piece) is gathered by the calling thread alone. "
               "workers_used counts the workers that gathered a non-empty share (one increment each); "
               "workers_allowed is how many the delivery was allowed")


def index(nonce, j, M):
    from .spec import mix
    return mix(nonce ^ mix(((j + 1) * K_IDX) & MASK)) % M


U64 = ctypes.c_uint64
VP = ctypes.c_void_p
CU = ctypes.c_int
CF = ctypes.CFUNCTYPE

API_TYPES = (
    ("ctx_get_current", CF(CU, ctypes.POINTER(VP))),
    ("ctx_set_current", CF(CU, VP)),
    ("stream_create", CF(CU, ctypes.POINTER(VP), ctypes.c_uint)),
    ("stream_destroy", CF(CU, VP)),
    ("stream_query", CF(CU, VP)),
    ("stream_synchronize", CF(CU, VP)),
    ("stream_wait_event", CF(CU, VP, VP, ctypes.c_uint)),
    ("event_create", CF(CU, ctypes.POINTER(VP), ctypes.c_uint)),
    ("event_destroy", CF(CU, VP)),
    ("event_record", CF(CU, VP, VP)),
    ("event_query", CF(CU, VP)),
    ("event_synchronize", CF(CU, VP)),
    ("event_elapsed", CF(CU, ctypes.POINTER(ctypes.c_float), VP, VP)),
    ("memcpy_htod_async", CF(CU, U64, VP, ctypes.c_size_t, VP)),
    ("memcpy_dtoh_async", CF(CU, VP, U64, ctypes.c_size_t, VP)),
    ("launch_kernel", CF(CU, VP, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                         ctypes.c_uint, ctypes.c_uint, VP, ctypes.POINTER(VP), ctypes.POINTER(VP))),
)


class MclbApi(ctypes.Structure):
    _fields_ = list(API_TYPES)


def _u64_struct(name, names):
    return type(name, (ctypes.Structure,), {"_fields_": [(n, U64) for n in names]})


DSTATS_FIELDS = ("lines", "bytes", "chunks", "copies", "workers_used", "by_workers", "by_caller", "ring_wraps",
                 "t_start", "t_gathered", "t_issued", "t_done", "session_begun_inside",
                 "workers_allowed", "pieces", "max_worker_lines")
CHEAT_CFG_FIELDS = ("cycle_fn", "grid", "block", "region", "host_dev", "M", "nonce", "pkey", "thr",
                    "chains", "rounds", "fanout", "state", "slots", "finals", "req_lines_dev", "req_lines_host",
                    "staged", "counters", "status_dev", "status_host", "round_flags", "direct_max", "cap",
                    "timeout_ns")
CHEAT_RES_FIELDS = ("answer", "cycles", "deliveries", "requests", "max_requests", "bytes", "copies",
                    "t_start", "t_end", "ns_wait_gpu", "ns_deliver", "ns_launch", "session_begun_inside",
                    "worker_deliveries", "workers_allowed", "workers_used_max", "workers_used_sum",
                    "piece_deliveries")
ARGS_FIELDS = ("region", "host_dev", "M", "nonce", "pkey", "thr", "chains", "rounds", "fanout", "nwarps",
               "state", "slots", "finals", "req_lines", "staged", "counters", "status", "round_flags",
               "seq", "first", "direct_max", "cap", "pad0", "pad1")

DStats = _u64_struct("DStats", DSTATS_FIELDS)
CheatCfg = _u64_struct("CheatCfg", CHEAT_CFG_FIELDS)
CheatRes = _u64_struct("CheatRes", CHEAT_RES_FIELDS)
MclbArgs = _u64_struct("MclbArgs", ARGS_FIELDS)


class BulkRes(ctypes.Structure):
    _fields_ = [("event_ms", ctypes.c_double), ("host_ns", U64), ("parts", U64)]


def struct_dict(s):
    return {n: getattr(s, n) for n, _ in s._fields_}


def source_sha256():
    h = hashlib.sha256()
    for p in (SRC, HEADER):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def build(build_root=None):
    from .runlog import run_cmd
    host = socket.gethostname().split(".")[0]
    out_dir = os.path.join(build_root or os.path.join(params.CODE_DIR, "build"), host)
    os.makedirs(out_dir, exist_ok=True)
    digest = source_sha256()
    lib = os.path.join(out_dir, "libmclb-%s.so" % digest[:16])
    tmp = "%s.tmp-%d" % (lib, os.getpid())
    cc = os.environ.get("CC", "cc")
    flags = ["-O3", "-std=c11", "-pthread", "-shared", "-fPIC", "-Wall", "-Wextra"]
    cmd = [cc] + flags + ["-o", tmp, SRC, "-ldl"]
    r = run_cmd(cmd, timeout=300)
    rec = {"cmd": " ".join(cmd), "rc": r["rc"], "output": r["out"], "source_sha256": digest,
           "cc_version": run_cmd([cc, "--version"])["out"], "machine": platform.machine()}
    if r["rc"] != 0:
        raise SystemExit("building the batched host route (cpu/mcl_batched.c) failed:\n%s\n%s" % (rec["cmd"], r["out"]))
    os.replace(tmp, lib)
    with open(lib, "rb") as f:
        rec["lib_sha256"] = hashlib.sha256(f.read()).hexdigest()
    rec["lib"] = lib
    return lib, rec


class Lib(object):
    def __init__(self, path):
        L = ctypes.CDLL(path)
        self.L = L
        P = ctypes.POINTER
        sig = {
            "mclb_error": (ctypes.c_char_p, ()),
            "mclb_version": (ctypes.c_int, ()),
            "mclb_now_ns": (U64, ()),
            "mclb_set_api": (ctypes.c_int, (P(MclbApi),)),
            "mclb_load_cuda": (ctypes.c_int, (ctypes.c_char_p,)),
            "mclb_gather": (ctypes.c_int, (U64, U64, ctypes.c_uint32, VP, U64, U64)),
            "mclb_make_indices": (None, (VP, U64, U64, U64)),
            "mclb_pool_start": (ctypes.c_int, (ctypes.c_int, P(ctypes.c_int))),
            "mclb_pool_size": (ctypes.c_int, ()),
            "mclb_pool_pinned": (ctypes.c_int, ()),
            "mclb_pool_pin_failed": (ctypes.c_int, ()),
            "mclb_pool_spinning": (ctypes.c_int, ()),
            "mclb_pool_spin": (ctypes.c_int, (ctypes.c_int,)),
            "mclb_pool_stop": (ctypes.c_int, ()),
            "mclb_pool_busy": (ctypes.c_int, ()),
            "mclb_pool_unsafe": (ctypes.c_int, ()),
            "mclb_ctx_new": (VP, (U64, U64, ctypes.c_uint32, U64, U64, U64, ctypes.c_int, U64, U64)),
            "mclb_ctx_slots": (U64, (VP,)),
            "mclb_ctx_set_workers": (ctypes.c_int, (VP, ctypes.c_int)),
            "mclb_ctx_set_min_piece_lines": (ctypes.c_int, (VP, U64)),
            "mclb_ctx_sync": (ctypes.c_int, (VP,)),
            "mclb_ctx_quiesce": (ctypes.c_int, (VP, U64)),
            "mclb_ctx_unsafe": (ctypes.c_int, (VP,)),
            "mclb_ctx_free": (ctypes.c_int, (VP,)),
            "mclb_deliver": (ctypes.c_int, (VP, VP, U64, U64, ctypes.c_int, P(DStats), U64)),
            "mclb_copy_dtoh": (ctypes.c_int, (VP, U64, U64, U64)),
            "mclb_copy_htod": (ctypes.c_int, (VP, U64, U64, U64)),
            "mclb_bulk": (ctypes.c_int, (VP, U64, U64, U64, ctypes.c_int, ctypes.c_int, P(BulkRes))),
            "mclb_cheat": (ctypes.c_int, (VP, P(CheatCfg), P(CheatRes))),
        }
        for name, (res, args) in sig.items():
            f = getattr(L, name)
            f.restype = res
            f.argtypes = list(args)
        self.api_source = None
        self._keep = None
        self.pool = {"workers": 0, "cpus": []}
        self.pool_owner = None

    def error(self):
        e = self.L.mclb_error()
        return e.decode("utf-8", "replace") if e else ""

    def check(self, rc, what):
        if rc != 0:
            raise CPathError(rc, "%s failed: %s" % (what, self.error()))

    def use_cuda_for(self, cp):
        fake = getattr(cp, "_mclb_fake_api", None)
        if fake is not None:
            table, keep = fake(MclbApi, MclbArgs)
            self._keep = (table, keep)
            self.check(self.L.mclb_set_api(ctypes.byref(table)), "mclb_set_api")
            self.api_source = "fake CuPy driver (tests/fakegpu): not CUDA"
        else:
            rc = self.L.mclb_load_cuda(LIBCUDA.encode())
            if rc != 0:
                raise SystemExit("the batched host route cannot use the CUDA driver: %s" % self.error())
            self.api_source = "%s (dlopen, CUDA driver API)" % LIBCUDA
        return self.api_source

    def start_pool(self, cpus):
        n = len(cpus)
        arr = (ctypes.c_int * max(n, 1))(*cpus) if n else None
        self.check(self.L.mclb_pool_start(n, arr), "mclb_pool_start")
        self.pool = {"workers": self.L.mclb_pool_size(), "cpus": list(cpus)}
        return self.pool

    def pool_record(self):
        return dict(self.pool, pinned=self.L.mclb_pool_pinned(), pin_failed=self.L.mclb_pool_pin_failed())

    def spin(self, on):
        with runlog.driver_wait(WAIT_POOL_S, "mclb_pool_spin"):
            self.check(self.L.mclb_pool_spin(1 if on else 0), "mclb_pool_spin")

    def stop_pool(self):
        with runlog.driver_wait(WAIT_POOL_S, "mclb_pool_stop"):
            rc = self.L.mclb_pool_stop()
        if rc == MCLB_RELEASE_FAILED:
            raise ReleaseError(rc, "mclb_pool_stop: %s" % self.error())
        return rc == 0

    def indices(self, n, nonce, M):
        arr = (U64 * max(n, 1))()
        self.L.mclb_make_indices(ctypes.cast(arr, VP), n, nonce, M)
        return arr

    def ctx(self, region_host, M, b, staging, staging_bytes, chunk_lines, nstreams, max_lines, min_parallel,
            workers, min_piece=MIN_PIECE_LINES):
        p = self.L.mclb_ctx_new(region_host, M, b, staging, staging_bytes, chunk_lines, nstreams, max_lines,
                                min_parallel)
        if not p:
            raise RuntimeError("mclb_ctx_new failed: %s" % self.error())
        c = Ctx(self, p)
        self.check(self.L.mclb_ctx_set_workers(p, workers), "mclb_ctx_set_workers")
        self.check(self.L.mclb_ctx_set_min_piece_lines(p, min_piece), "mclb_ctx_set_min_piece_lines")
        c.slots = int(self.L.mclb_ctx_slots(p))
        return c


class Ctx(object):
    def __init__(self, lib, p):
        self.lib, self.p, self.slots = lib, p, 0

    def deliver(self, idx_ptr, n, dst, wait=True, timeout_ns=0):
        st = DStats()
        with runlog.driver_wait((timeout_ns / 1e9 if timeout_ns else 60.0) + WAIT_RETIRE_S + WAIT_DRAIN_S + WAIT_MARGIN_S,
                                "mclb_deliver"):
            self.lib.check(self.lib.L.mclb_deliver(self.p, idx_ptr, n, dst, 1 if wait else 0, ctypes.byref(st),
                                                   timeout_ns), "mclb_deliver")
        return st

    def bulk(self, dev, host, nbytes, direction, nstreams):
        r = BulkRes()
        with runlog.driver_wait(copy_wait_s(nbytes), "mclb_bulk"):
            self.lib.check(self.lib.L.mclb_bulk(self.p, dev, host, nbytes, direction, nstreams, ctypes.byref(r)),
                           "mclb_bulk")
        return r

    def copy_dtoh(self, dst, src, n):
        with runlog.driver_wait(copy_wait_s(n), "mclb_copy_dtoh"):
            self.lib.check(self.lib.L.mclb_copy_dtoh(self.p, dst, src, n), "mclb_copy_dtoh")

    def copy_htod(self, dst, src, n):
        with runlog.driver_wait(copy_wait_s(n), "mclb_copy_htod"):
            self.lib.check(self.lib.L.mclb_copy_htod(self.p, dst, src, n), "mclb_copy_htod")

    def read_words(self, dev_ptr, n):
        buf = (U64 * max(n, 1))()
        if n:
            self.copy_dtoh(ctypes.addressof(buf), dev_ptr, 8 * n)
        return [int(x) for x in buf[:n]]

    def zero(self, dev_ptr, nbytes):
        if nbytes:
            z = ctypes.create_string_buffer(int(nbytes))
            self.copy_htod(dev_ptr, ctypes.addressof(z), nbytes)

    def cheat(self, cfg):
        r = CheatRes()
        t = int(getattr(cfg, "timeout_ns", 0) or 0)
        with runlog.driver_wait((t / 1e9 if t else 30.0) + WAIT_DRAIN_S + WAIT_MARGIN_S, "mclb_cheat"):
            self.lib.check(self.lib.L.mclb_cheat(self.p, ctypes.byref(cfg), ctypes.byref(r)), "mclb_cheat")
        return r

    def sync(self):
        with runlog.driver_wait(copy_wait_s(0), "mclb_ctx_sync"):
            self.lib.check(self.lib.L.mclb_ctx_sync(self.p), "mclb_ctx_sync")

    def quiesce(self, bound_ns=0):
        if not self.p:
            return False
        with runlog.driver_wait((bound_ns / 1e9 if bound_ns else WAIT_DRAIN_S) + WAIT_MARGIN_S, "mclb_ctx_quiesce"):
            return self.lib.L.mclb_ctx_quiesce(self.p, bound_ns) == 0

    def unsafe(self):
        return bool(self.p) and self.lib.L.mclb_ctx_unsafe(self.p) != 0

    def free(self):
        if self.p:
            with runlog.driver_wait(WAIT_DRAIN_S + WAIT_MARGIN_S, "mclb_ctx_free"):
                rc = self.lib.L.mclb_ctx_free(self.p)
            if rc == MCLB_RELEASE_FAILED:
                self.p = None
                raise ReleaseError(rc, "mclb_ctx_free: %s" % self.lib.error())
            if rc != 0:
                return False
            self.p = None
        return True


class CPathError(RuntimeError):
    def __init__(self, rc, msg):
        RuntimeError.__init__(self, msg)
        self.rc = rc
        self.unsafe = rc == MCLB_UNSAFE


class ReleaseError(CPathError):
    """A release failed after the context was shown idle (MCLB_RELEASE_FAILED from mclb_ctx_free or
    mclb_pool_stop)."""


MCLB_UNSAFE = -2
MCLB_RELEASE_FAILED = -3
MCLB_INVALID = -4

WAIT_DRAIN_S = 60.0
WAIT_RETIRE_S = 10.0
WAIT_MARGIN_S = 30.0
WAIT_POOL_S = 120.0
WAIT_FLOOR_BPS = 50e6


def copy_wait_s(nbytes):
    return WAIT_DRAIN_S + WAIT_DRAIN_S + WAIT_MARGIN_S + float(nbytes) / WAIT_FLOOR_BPS


def load(run=None, build_root=None):
    path, rec = build(build_root)
    lib = Lib(path)
    rec["version"] = lib.L.mclb_version()
    if run is not None:
        run.meta["batched_build"] = rec
    return lib


class DevBuf(object):
    def __init__(self, g, nbytes, what):
        self.g = g
        with g.device:
            self._mem = g.cp.cuda.Memory(int(max(nbytes, 8)))
        self.ptr = int(self._mem.ptr)
        self.nbytes = int(nbytes)
        self.what = what

    def free(self):
        if self.g.holding():
            return
        self._mem = None


class HostBuf(object):
    def __init__(self, g, nbytes, what):
        from . import gpu as G
        self.g = g
        self.host = G.pinned_alloc(g, int(nbytes), what)
        self.dev, self.how = G.host_device_pointer(g, self.host)
        self.nbytes = int(nbytes)
        self.what = what
        ctypes.memset(self.host, 0, int(nbytes))

    def free(self):
        if self.g.holding():
            return
        if self.host is not None:
            with self.g.device:
                self.g.sync("freeing a pinned buffer")
            self.g.free_pinned(self.host)
            self.host = None


SHARED_RULE = ("a failure of a prerequisite every variant of the job shares (building "
               "the C library, loading the CUDA driver, compiling the kernels, the cycle kernel's handle, opening the "
               "GPU, a pinned or device allocation, making a C context) or a teardown that failed closed ends the "
               "program with exit status %d: slurm/common.sh mcl (MCL_JOB_WIDE_STOP=1) skips the job's remaining "
               "variants" % 11)
_HELD = []


QUIESCENCE_NOT_SHOWN = "quiescence not shown"
RELEASE_ERROR = "release error after quiescence"


def shared_failure(run, what, reason, fail_closed=False, kind=None):
    from . import common, runlog
    import sys
    if fail_closed:
        runlog.latch_fail_closed("%s: %s" % (what, reason))
    prev = run.meta.get("shared_failure")
    rec = {"what": what, "reason": reason, "fail_closed": bool(fail_closed) or bool(prev and prev.get("fail_closed")),
           "exit_status": common.EXIT_SHARED_FAILURE, "rule": SHARED_RULE}
    if kind or rec["fail_closed"]:
        rec["kind"] = QUIESCENCE_NOT_SHOWN if rec["fail_closed"] else kind
    if prev and prev.get("what") != what:
        rec["earlier"] = prev
    run.meta["shared_failure"] = rec
    try:
        sys.stderr.write("SHARED PREREQUISITE FAILED (%s; exit status %d, job-wide%s): %s\n"
                         % (what, common.EXIT_SHARED_FAILURE, ", FAIL CLOSED" if rec["fail_closed"] else "", reason))
    except Exception:
        pass
    return rec


class prerequisite(object):
    def __init__(self, run, what):
        self.run, self.what = run, what

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        from . import common
        if exc_type is None:
            return False
        if issubclass(exc_type, SystemExit):
            if exc is None or exc.code is None or isinstance(exc.code, int):
                return False
            reason = str(exc.code)
        elif issubclass(exc_type, Exception):
            reason = "%s: %s" % (exc_type.__name__, exc)
        else:
            return False
        shared_failure(self.run, self.what, reason)
        raise SystemExit(common.EXIT_SHARED_FAILURE)


class Teardown(object):
    SHOWN = ("releasing", "done", "release_failed")
    FINISHED = ("done", "release_failed")

    def __init__(self, run, lib, g, workers=None):
        self.run, self.lib, self.g, self.workers = run, lib, g, workers
        self.ctxs, self.bufs = [], []
        self.state = "open"
        self.steps = []
        try:
            lib.pool_owner = self
        except AttributeError:
            pass
        run.add_finalizer(self.finish)
        if isinstance(getattr(g, "teardowns", None), list):
            g.teardowns.append(self)
        req = getattr(run, "require_cleanup", None)
        if req is not None:
            req("the batched teardown (mcl/batched.py Teardown)", self.verdict_reached)

    def quiescence_shown(self):
        return self.state in Teardown.SHOWN

    def verdict_reached(self):
        from . import runlog
        if self.state in Teardown.FINISHED:
            return True
        return self.state == "fail_closed" and bool(runlog.FAIL_CLOSED) and bool(getattr(self.g, "held", None))

    def ctx(self, c):
        self.ctxs.append(c)
        return c

    def own(self, buf):
        self.bufs.append(buf)
        return buf

    def quiesce(self, where):
        if self.state != "open":
            return False
        why = []
        for i, c in enumerate(self.ctxs):
            if c.p and not c.quiesce():
                why.append("a C context: %s" % self.lib.error())
                rest = len([x for x in self.ctxs[i + 1:] if x.p])
                if rest:
                    why.append("%d other C context(s) not polled after the first failure (held with the rest)" % rest)
                break
        if self.lib.L.mclb_pool_unsafe():
            why.append("the worker pool: a failed delivery's workers did not retire within the bound")
        if not why:
            try:
                with self.g.device:
                    self.g.sync("the teardown: the CuPy stream")
            except Exception as e:
                why.append("the CuPy stream: %s: %s" % (type(e).__name__, e))
        if why:
            self._fail_closed(where, why)
            return False
        self.steps.append("quiescent (%s)" % where)
        return True

    def _fail_closed(self, where, why):
        from . import runlog
        reason = "quiescence not established %s: %s" % (where, "; ".join(why))
        runlog.latch_fail_closed("teardown (%s): %s" % (where, "; ".join(why)), self, self.g)
        self.g.hold_pinned(reason)
        _HELD.append(self)
        self.state = "fail_closed"
        try:
            self.run.meta["teardown"] = {
                "fail_closed": True, "completed": False, "verdict": QUIESCENCE_NOT_SHOWN, "where": where, "why": why,
                "steps": self.steps,
                "held": [getattr(b, "what", None) or "the %s region" % getattr(b, "route", "?") for b in self.bufs] +
                        ["%d C context(s)" % len(self.ctxs)],
                "rule": "nothing freed, reused or overwritten; released by the CUDA driver's teardown of the context "
                        "at process exit (mcl/batched.py Teardown)"}
        finally:
            shared_failure(self.run, "teardown (%s)" % where, "; ".join(why), fail_closed=True)

    def finish(self):
        from . import runlog
        if self.state != "open":
            return
        try:
            ok = self.quiesce("at the teardown")
        except BaseException as e:
            self._fail_closed("at the teardown", ["the quiescence check raised %s: %s" % (type(e).__name__, e)])
            return
        if not ok:
            return
        if runlog.FAIL_CLOSED:
            self._fail_closed("at the teardown", ["the process had already failed closed (%s)"
                                                  % runlog.FAIL_CLOSED.reason()])
            return
        self.state = "releasing"
        errors = []
        freed_ctxs = 0
        for c in reversed(self.ctxs):
            try:
                freed, err = c.free(), None
            except ReleaseError as e:
                errors.append("freeing a C context (idle, partially released): %s" % e)
                continue
            except BaseException as e:
                freed, err = False, "%s: %s" % (type(e).__name__, e)
            if not freed:
                self._fail_closed("freeing a C context", ["mclb_ctx_free refused: %s" % (err or self.lib.error())])
                return
            freed_ctxs += 1
        self.steps.append("%d C context(s) freed" % len(self.ctxs) if freed_ctxs == len(self.ctxs) else
                          "%d of %d C context(s) freed; %d with a release error" % (
                              freed_ctxs, len(self.ctxs), len(self.ctxs) - freed_ctxs))
        pool, join_error = None, None
        try:
            pool = self.lib.pool_record()
            stopped, err = self.lib.stop_pool(), None
        except ReleaseError as e:
            stopped, err, join_error = True, None, str(e)
            errors.append("stopping the worker pool (a join failed): %s" % e)
        except BaseException as e:
            stopped, err = False, "%s: %s" % (type(e).__name__, e)
        if not stopped:
            self._fail_closed("stopping the worker pool", ["mclb_pool_stop refused: %s" % (err or self.lib.error())])
            return
        self.steps.append("worker pool stopped and joined" if join_error is None else
                          "worker pool stopped; a join FAILED")
        if self.workers is not None:
            self.run.meta["workers"] = dict(self.workers, pool=pool, scope=cpu_scope(self.workers, pool))
        buf_errors = []
        for b in reversed(self.bufs):
            try:
                b.free()
            except BaseException as e:
                buf_errors.append("%s: %s: %s" % (getattr(b, "what", None) or "the %s region" % getattr(b, "route", "?"),
                                                  type(e).__name__, e))
        errors += buf_errors
        if errors:
            self.steps.append("%d of %d buffer(s) NOT released: %s" % (len(buf_errors), len(self.bufs),
                                                                     "; ".join(buf_errors)) if buf_errors else
                              "%d buffer(s) released, the last made first" % len(self.bufs))
            self.state = "release_failed"
            self.run.meta["teardown"] = {
                "fail_closed": False, "completed": False, "verdict": RELEASE_ERROR, "failed_steps": errors,
                "steps": self.steps,
                "rule": "quiescence was established (every stream idle, the pool not unsafe) before a release failed "
                        "(a buffer's free, or the destroy of an idle C context's stream or event, a "
                        "worker's join: each named in failed_steps): a partially released, IDLE context, not one that "
                        "was never shown safe; the run is a job-wide failure (exit status 11, no summary); what is "
                        "left is released by the process's exit (mcl/batched.py Teardown)"}
            shared_failure(self.run, "teardown (%s)" % RELEASE_ERROR, "; ".join(errors), kind=RELEASE_ERROR)
            return
        self.steps.append("%d buffer(s) released, the last made first" % len(self.bufs))
        self.state = "done"
        self.run.meta["teardown"] = {"fail_closed": False, "completed": True, "steps": self.steps,
                                     "rule": "every stream idle first (C contexts, then the CuPy stream); then the "
                                             "contexts, the pool and the buffers (mcl/batched.py Teardown)"}


def worker_cpus(requested=0):
    try:
        allowed = sorted(os.sched_getaffinity(0))
        how = "os.sched_getaffinity"
    except AttributeError:
        allowed = list(range(os.cpu_count() or 1))
        how = "os.cpu_count (no affinity call on this system: workers not pinned)"
    spare = allowed[1:]
    n = len(spare) if requested == 0 else min(requested, len(spare))
    pin = hasattr(os, "sched_getaffinity") and platform.system() == "Linux"
    cpus = [c if pin else -1 for c in spare[:n]]
    rec = {"allowed_cpus": allowed, "allowed_count": len(allowed), "mask_from": how,
           "calling_thread": "unpinned; CPU %s is left to it (no worker)" % (allowed[0] if allowed else "-"),
           "workers": n, "worker_cpus": spare[:n], "pinned_per_worker": pin, "requested": requested,
           "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK")}
    return cpus, rec


PREFLIGHT_RULE = ("before any large allocation (the GPU, the region, staging) the "
                  "program starts its gather pool on the CPUs of its mask AFTER the NUMA binding, waits until every "
                  "worker runs (and so has made its pinning attempt), and judges the pool by mcl.evidence.pool_problems "
                  "(the mask against SLURM_CPUS_PER_TASK, the workers against the mask, every worker pinned on Linux, "
                  "the CPU scope recorded): a short pool ends the run at once, nothing measured (exit 8, status "
                  "not_measured); the job script then skips its remaining runs (slurm/common.sh mcl, "
                  "MCL_JOB_WIDE_STOP). a pool that cannot be CREATED "
                  "(Lib.start_pool raises: pthread_create failed, the C library's error, any error on its return "
                  "path) is the same job-wide preflight failure: the error kept in meta.json 'preflight', whatever "
                  "part of the pool started stopped and joined, exit 8")


def fallback_pool_stop(run, lib):
    from . import runlog
    if getattr(lib, "pool_owner", None) is not None:
        return
    if runlog.FAIL_CLOSED:
        run.meta["pool_stop_fallback"] = {
            "verdict": "not called", "latch": runlog.FAIL_CLOSED.reason(),
            "why": "the process failed closed before the fallback stop: the worker pool is held with the other owners "
                   "until the hard exit; mclb_pool_stop (pthread_join) is not entered"}
        return
    try:
        ok = lib.stop_pool()
    except ReleaseError as e:
        shared_failure(run, "stopping the worker pool (fallback, before the teardown existed)", str(e), kind=RELEASE_ERROR)
        run.meta["pool_stop_fallback"] = {"verdict": RELEASE_ERROR, "error": str(e)}
        return
    except BaseException as e:
        shared_failure(run, "stopping the worker pool (fallback, before the teardown existed)",
                       "%s: %s" % (type(e).__name__, e), fail_closed=True)
        run.meta["pool_stop_fallback"] = {"verdict": QUIESCENCE_NOT_SHOWN, "error": "%s: %s" % (type(e).__name__, e)}
        return
    if not ok:
        shared_failure(run, "stopping the worker pool (fallback, before the teardown existed)",
                       "mclb_pool_stop refused: %s" % lib.error(), fail_closed=True)
        run.meta["pool_stop_fallback"] = {"verdict": QUIESCENCE_NOT_SHOWN, "error": "mclb_pool_stop refused"}


def start_pool_checked(run, lib, requested):
    from . import common, evidence
    cpus, wrec = worker_cpus(requested)
    try:
        lib.start_pool(cpus)
    except Exception as e:
        _pool_not_created(run, lib, cpus, wrec, "%s: %s" % (type(e).__name__, e))
    started = None
    try:
        lib.spin(True)
        lib.spin(False)
    except RuntimeError as e:
        started = str(e)
    pool = lib.pool_record()
    run.meta["workers"] = dict(wrec, pool=pool, scope=cpu_scope(wrec, pool))
    probs = ([] if started is None else ["the workers did not all start: %s" % started]) + \
        evidence.pool_problems(run.meta)
    run.meta["preflight"] = {"rule": PREFLIGHT_RULE, "ok": not probs, "problems": probs,
                             "slurm_cpus_per_task": wrec.get("slurm_cpus_per_task"),
                             "allowed_count": wrec.get("allowed_count"), "workers": pool.get("workers"),
                             "pinned": pool.get("pinned"), "pin_failed": pool.get("pin_failed")}
    if probs:
        try:
            lib.stop_pool()
        except ReleaseError as e:
            probs.append("stopping the short pool: %s" % e)
            run.meta["preflight"]["problems"] = probs
        common.stop_before_measuring(run, "not_measured", common.EXIT_SHORT_POOL,
                                     "the job's CPU pool is not what it requested, found before any large allocation"
                                     ": %s" % "; ".join(probs))
    print("preflight: %d allowed logical CPUs, %d gather workers started, %s pinned; SLURM_CPUS_PER_TASK %s" % (
        wrec.get("allowed_count"), pool.get("workers"), pool.get("pinned") if wrec.get("pinned_per_worker")
        else "none (not Linux)", wrec.get("slurm_cpus_per_task") or "-"))
    return cpus, wrec


def _pool_not_created(run, lib, cpus, wrec, error):
    from . import common, evidence
    cleanup = "Lib.stop_pool called: the started part of the pool, if any, stopped and joined"
    try:
        lib.stop_pool()
    except Exception as e:
        cleanup = "Lib.stop_pool failed (%s: %s)" % (type(e).__name__, e)
    try:
        left = int(lib.L.mclb_pool_size())
    except Exception:
        left = None
    lib.pool = {"workers": left if left is not None else 0, "cpus": list(cpus)}
    try:
        pool = lib.pool_record()
    except Exception:
        pool = dict(lib.pool)
    pool.update(start_error=error, workers_after_cleanup=left, cleanup=cleanup)
    run.meta["workers"] = dict(wrec, pool=pool, scope=cpu_scope(wrec, pool))
    probs = ["the gather pool of %d workers could not be created (%s); %s, %s workers left" % (
        len(cpus), error, cleanup, "unknown" if left is None else left)] + evidence.pool_problems(run.meta)
    run.meta["preflight"] = {"rule": PREFLIGHT_RULE, "ok": False, "problems": probs, "pool_creation_error": error,
                             "slurm_cpus_per_task": wrec.get("slurm_cpus_per_task"),
                             "allowed_count": wrec.get("allowed_count"), "workers_requested": len(cpus),
                             "workers": left, "pinned": pool.get("pinned"), "pin_failed": pool.get("pin_failed")}
    common.stop_before_measuring(run, "not_measured", common.EXIT_SHORT_POOL,
                                 "the job's CPU pool could not be created, found before any large allocation"
                                 ": %s" % "; ".join(probs), pool_creation_error=error)


SCOPE_RULE = ("every gathered rate and batched time is of THIS allocation: the "
              "logical CPUs this process may use (its mask: the job's CPUs, narrowed by the NUMA binding), of the "
              "node's online logical CPUs; one gather worker per allowed CPU but the first (left to the calling "
              "thread); workers_used counts per delivery the workers that gathered a non-empty share. SMT siblings "
              "are not told apart. Not an all-core ceiling, not a bound on the route")


def cpu_scope(wrec, pool=None, sysfs=None):
    from . import cpu, numa
    allowed = list(wrec.get("allowed_cpus") or [])
    cov = cpu.coverage(allowed, None, sysfs=sysfs)
    cov["coverage_reason"] = str(cov.get("coverage_reason")).replace(", None workers", "")
    node = cov.get("node_online_cpu_count")
    node_from = "sysfs online CPUs"
    if not node:
        node, node_from = os.cpu_count(), "os.cpu_count (the node's online CPUs not readable)"
    pool = pool or {}
    workers = pool.get("workers", wrec.get("workers"))
    pinned = pool.get("pinned")
    text = ("CPU scope: %d allowed logical CPUs (%s) of the node's %s logical CPUs (%s; coverage %s: %s); %s gather "
            "workers allowed (one per allowed CPU but the first, which is left to the calling thread), %s pinned; "
            "workers_used: counted per delivery; SMT siblings not told apart; not an all-core ceiling"
            % (len(allowed), numa.format_cpulist(allowed) if allowed else "none", node, node_from, cov.get("coverage"),
               cov.get("coverage_reason"), workers,
               pinned if wrec.get("pinned_per_worker") else "none (not Linux: not pinned)"))
    return {"allowed_logical": len(allowed), "node_logical": node, "node_logical_from": node_from,
            "coverage": cov.get("coverage"), "coverage_reason": cov.get("coverage_reason"),
            "sockets": cov.get("sockets"), "cores_fully_allowed": cov.get("cores_fully_allowed"),
            "cores_partly_allowed": cov.get("cores_partly_allowed"), "threads_per_core": cov.get("threads_per_core"),
            "workers_allowed": workers, "workers_pinned": pinned, "rule": SCOPE_RULE, "scope": text}


def scope_columns(meta):
    w = (meta or {}).get("workers") if isinstance(meta, dict) else None
    s = (w or {}).get("scope") if isinstance(w, dict) else None
    s = s if isinstance(s, dict) else {}
    return {"cpu_allowed_logical": s.get("allowed_logical", ""), "cpu_node_logical": s.get("node_logical", ""),
            "cpu_coverage": s.get("coverage", ""), "cpu_scope": s.get("scope", "CPU scope not recorded")}


def functions(g, W):
    from . import gpu
    gpu.require_nvrtc()
    with open(KERNELS) as f:
        src = f.read()
    with open(KERNELS_BATCHED) as f:
        src += "\n// ---------------- mcl/kernels_batched.cu ----------------\n" + f.read()
    opts = ("-DLINE_WORDS=%d" % W, "-DMCL_DETECT=0")
    with g.device:
        mod = g.cp.RawModule(code=src, options=opts)
        fns = {name: mod.get_function(name) for name in KERNEL_NAMES}
    attrs = {}
    for name, fn in fns.items():
        a = {}
        for attr in ("num_regs", "local_size_bytes", "shared_size_bytes", "max_threads_per_block",
                     "ptx_version", "binary_version"):
            try:
                a[attr] = getattr(fn, attr)
            except Exception:
                pass
        attrs[name] = a
    return fns, {"options": list(opts), "attributes": attrs,
                 "sources": [os.path.relpath(KERNELS, params.CODE_DIR), os.path.relpath(KERNELS_BATCHED, params.CODE_DIR)]}


def handle(fn, name):
    errors = []
    for how, get in (("kernel.ptr", lambda: fn.kernel.ptr), ("ptr", lambda: fn.ptr)):
        try:
            h = int(get())
            if h:
                return h, how
            errors.append("%s is 0" % how)
        except Exception as e:
            errors.append("%s: %s: %s" % (how, type(e).__name__, e))
    raise SystemExit("cannot obtain the CUDA function handle of %s from CuPy (%s): the batched cheater cannot launch "
                     "its kernel; nothing measured" % (name, "; ".join(errors)))
