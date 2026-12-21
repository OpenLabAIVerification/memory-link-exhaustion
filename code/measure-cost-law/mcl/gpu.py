import ctypes
import math
import os
import time

from . import nvrtc, spec
from . import runlog as _runlog
from .runlog import meminfo, memlock_limit, run_cmd

KERNEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.cu")
KERNEL_NAMES = ("mcl_fill", "mcl_chase_thread", "mcl_chase_warp", "mcl_answer",
                "mcl_count_slow", "mcl_latency", "mcl_hold")
REGEN = "regen"
REGEN_KERNEL_NAMES = KERNEL_NAMES + ("mcl_fill_pad",)

CUDA_HOST_ALLOC_PORTABLE = 0x01
CUDA_HOST_ALLOC_MAPPED = 0x02
CUDA_MEMCPY_DEVICE_TO_HOST = 2

HOLD_NS = 2000000
HOLD_VALID_FRACTION = 0.5
HOLD_CYCLE_CAP_PER_NS = 8
TIMINGS = ("service", "response")

_cp = None
_np = None

ALLOC_FAILURES = []


def cupy():
    global _cp, _np
    if _cp is None:
        nvrtc.preload()
        try:
            import cupy as cp
            import numpy as np
        except Exception as e:
            raise SystemExit("CuPy/NumPy cannot be imported (%s: %s). Run slurm/setup.sh and use "
                             "the virtual environment it creates." % (type(e).__name__, e))
        _cp, _np = cp, np
    return _cp, _np


_NVRTC = {}


def nvrtc_verdict():
    if "rec" not in _NVRTC:
        cp, _ = cupy()
        _NVRTC["rec"] = nvrtc.check(lambda: cp.cuda.nvrtc.getVersion())
    return _NVRTC["rec"]


def require_nvrtc(run=None, deps_rec=None):
    rec = nvrtc_verdict()
    extra = nvrtc.deps_problems(deps_rec)
    if rec.get("ok") is True and not extra:
        return rec
    probs = list(rec.get("problems") or ([] if rec.get("ok") is not True and extra else ["unknown"]))
    probs += ["deps.check: %s" % x for x in extra]
    if rec.get("ok") is True:
        rec = dict(rec, ok=False, problems=list(rec.get("problems") or []) + ["deps.check: %s" % x for x in extra])
    why = ("this process's own NVRTC check failed: %s; no GPU work is accepted, nothing is measured"
           % "; ".join(probs))
    if run is not None:
        run.meta["refused"] = {"reason": why, "finding": "own NVRTC check", "nvrtc_library": rec}
        run.meta.setdefault("versions", {})["nvrtc_library"] = rec
        try:
            run.write_meta()
        except Exception:
            pass
    import sys
    sys.stderr.write("REFUSED (exit status %d): %s\n" % (EXIT_REFUSED, why))
    raise SystemExit(EXIT_REFUSED)


EXIT_REFUSED = 6


def versions():
    cp, np = cupy()
    out = {"cupy": cp.__version__, "numpy": np.__version__}
    rt = cp.cuda.runtime
    for key, fn in (("cuda_runtime", "runtimeGetVersion"), ("cuda_driver", "driverGetVersion")):
        try:
            out[key] = getattr(rt, fn)()
        except Exception as e:
            out[key] = "unavailable: %r" % (e,)
    try:
        out["nvrtc"] = cp.cuda.nvrtc.getVersion()
    except Exception as e:
        out["nvrtc"] = "unavailable: %r" % (e,)
    out["nvrtc_library"] = nvrtc_verdict()
    try:
        import pynvml
        out["pynvml"] = getattr(pynvml, "__version__", "present")
    except Exception:
        out["pynvml"] = None
    return out


def _uuid_str(raw):
    if isinstance(raw, (bytes, bytearray)) and len(raw) == 16:
        h = bytes(raw).hex()
        return "GPU-%s-%s-%s-%s-%s" % (h[:8], h[8:12], h[12:16], h[16:20], h[20:])
    if raw is None:
        return None
    return str(raw)


def _jsonable(v):
    if isinstance(v, (bytes, bytearray)):
        try:
            return bytes(v).split(b"\0")[0].decode("ascii")
        except UnicodeDecodeError:
            return bytes(v).hex()
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return repr(v)


class Nvml(object):
    def __init__(self):
        self.ok = False
        self.error = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.ok = True
        except Exception as e:
            self.error = "%s: %s" % (type(e).__name__, e)
        self.handles = {}
        self.lookup = {}

    def _by(self, fns, gid, errors):
        for fn in fns:
            f = getattr(self.nv, fn, None)
            if f is None:
                errors.append("%s: not in pynvml" % fn)
                continue
            for arg in (gid, gid.encode()):
                try:
                    return f(arg)
                except Exception as e:
                    errors.append("%s(%r): %r" % (fn, arg, e))
        return None

    def handle(self, gpu):
        key = (gpu.uuid, gpu.pci)
        if key not in self.handles:
            h, by, errors = None, None, []
            if self.ok and gpu.uuid:
                h = self._by(("nvmlDeviceGetHandleByUUID",), gpu.uuid, errors)
                by = "uuid" if h is not None else None
            if self.ok and h is None and gpu.pci:
                h = self._by(("nvmlDeviceGetHandleByPciBusId_v2", "nvmlDeviceGetHandleByPciBusId"),
                             gpu.pci, errors)
                by = "pci" if h is not None else None
            self.handles[key] = h
            self.lookup["%s|%s" % key] = {"by": by, "errors": errors[-6:],
                                          "per_launch_samples": h is not None}
        return self.handles[key]

    def sample(self, gpu):
        out = {"sm_mhz": "", "mem_mhz": "", "temp_c": "", "power_w": "", "clock_reasons": ""}
        h = self.handle(gpu)
        if h is None:
            return out
        nv = self.nv
        for key, fn in (("sm_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                        ("mem_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)),
                        ("temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
                        ("power_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000.0)):
            try:
                out[key] = fn()
            except Exception:
                pass
        for fname in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
            f = getattr(nv, fname, None)
            if f is not None:
                try:
                    out["clock_reasons"] = "0x%x" % f(h)
                    break
                except Exception:
                    pass
        return out


SMI_CORE = ("index,name,uuid,pci.bus_id,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,"
            "clocks.max.mem,clocks.applications.graphics,clocks.applications.memory,power.draw,"
            "power.limit,enforced.power.limit,temperature.gpu,persistence_mode,compute_mode")
SMI_EXTRA = "clocks_throttle_reasons.active"


def smi_snapshot(uuid):
    if not uuid:
        return {"not_queried": "no UUID or PCI bus id for this GPU: nvidia-smi without -i would describe every GPU "
                               "of the node, so it is not run"}
    sel = ["-i", uuid]
    return {
        "query": run_cmd(["nvidia-smi"] + sel + ["--query-gpu=" + SMI_CORE, "--format=csv"]),
        "query_extra": run_cmd(["nvidia-smi"] + sel + ["--query-gpu=" + SMI_EXTRA, "--format=csv"]),
        "q_clock_power_perf": run_cmd(["nvidia-smi", "-q"] + sel + ["-d", "CLOCK,POWER,PERFORMANCE,TEMPERATURE"]),
    }


def node_gpu_facts(gpus):
    ids = [g.smi_id for g in gpus if g.smi_id]
    out = {"scope": "the run's own GPUs only (by UUID, else PCI bus id); no node-wide query",
           "gpus": ids, "not_queried": [g.dev for g in gpus if not g.smi_id],
           "nvlink_status": {i: run_cmd(["nvidia-smi", "nvlink", "-s", "-i", i]) for i in ids}}
    if len(ids) >= 2:
        out["topo_path"] = run_cmd(["nvidia-smi", "topo", "-p", "-i", "%s,%s" % (ids[0], ids[1])])
    return out


def sync_stream(stream, what, bound_s=None):
    with _runlog.driver_wait(bound_s or _runlog.DEFAULT_DRIVER_WAIT_S, what):
        stream.synchronize()


class Gpu(object):
    def sync(self, what, bound_s=None):
        sync_stream(self.stream, what, bound_s)

    def __init__(self, dev):
        cp, np = cupy()
        self.cp, self.np = cp, np
        self.dev = dev
        n = cp.cuda.runtime.getDeviceCount()
        if dev >= n:
            raise SystemExit("device %d requested but only %d visible (CUDA_VISIBLE_DEVICES=%r)"
                             % (dev, n, os.environ.get("CUDA_VISIBLE_DEVICES")))
        self.device = cp.cuda.Device(dev)
        with self.device:
            self.stream = cp.cuda.Stream(non_blocking=True)
            from . import runlog
            box = [self.stream]
            prov = runlog.provisional_owner(
                "opening GPU %d: its first work (the dummy word zeroed on its nonblocking stream) was queued and has not "
                "been shown finished" % dev, box)
            dummy = None
            try:
                with self.stream:
                    dummy = cp.zeros(1, dtype=cp.uint64)
                box.append(dummy)
                sync_stream(self.stream, "opening the GPU: its first work")
            except BaseException as e:
                prov.commit(
                    "opening GPU %d: its first work (the dummy word zeroed on its nonblocking stream) could not be "
                    "shown finished: %s: %s" % (dev, type(e).__name__, e))
                raise
            late = prov.disarm()
            runlog.honour_signals(late)
            self.dummy_u64 = dummy
        self.props = cp.cuda.runtime.getDeviceProperties(dev)
        self.uuid = _uuid_str(self.props.get("uuid"))
        try:
            self.pci = self.device.pci_bus_id
        except Exception:
            self.pci = None
        self.smi_id = self.uuid or self.pci
        if not self.smi_id:
            print("WARNING: device %d has neither UUID nor PCI bus id: clocks will not be "
                  "recorded per GPU" % dev)
        self.name = _jsonable(self.props.get("name"))
        self.sm_count = int(self.props.get("multiProcessorCount", 132))
        self._mods = {}
        self.pinned = {}
        self.pinned_stats = {"allocated": 0, "freed": 0}
        self.release_failed = {}
        self._answer_slot = None
        self.closed = False
        self.held = None
        self.teardowns = []

    def zeros(self, n, dtype):
        with self.device:
            with self.stream:
                a = self.cp.zeros(n, dtype=dtype)
            sync_stream(self.stream, "zeroing a device array")
        return a

    def answer_slot(self):
        if self._answer_slot is None:
            self._answer_slot = AnswerSlot(self)
        return self._answer_slot

    def _held_reason(self):
        if self.held:
            return self.held
        from . import runlog
        return runlog.FAIL_CLOSED.reason()

    def _unshown_teardowns(self, need=("releasing", "done", "release_failed")):
        return [t for t in self.teardowns if getattr(t, "state", None) not in need]

    def holding(self):
        why = self._held_reason()
        if why:
            return why
        unshown = self._unshown_teardowns()
        if unshown:
            return ("a batched teardown of this GPU's buffers has not shown quiescence (state %s)"
                    % ", ".join(str(getattr(t, "state", None)) for t in unshown))
        return None

    def free_pinned(self, hptr):
        if self.holding():
            return
        if hptr in self.release_failed:
            return
        if hptr in self.pinned:
            try:
                with self.device:
                    self.cp.cuda.runtime.freeHost(hptr)
            except BaseException as e:
                self.release_failed[hptr] = "%s: %s" % (type(e).__name__, e)
                raise
            del self.pinned[hptr]
            self.pinned_stats["freed"] += 1

    def hold_pinned(self, reason):
        from . import runlog
        if not runlog.FAIL_CLOSED:
            runlog.latch_fail_closed("GPU %d held: %s" % (self.dev, reason), self)
        self.held = reason

    def close(self):
        if self.closed:
            return dict(self.pinned_stats, live=len(self.pinned))
        unfinished = self._unshown_teardowns(need=("done", "release_failed"))
        if unfinished and not self._held_reason():
            from . import runlog
            why = ("closing GPU %d: %d batched teardown(s) of its buffers did not finish after shown quiescence "
                   "(state %s; quiescence not shown)" % (self.dev, len(unfinished),
                                                         ", ".join(str(getattr(t, "state", None)) for t in unfinished)))
            runlog.latch_fail_closed(why, self, *unfinished)
            self.hold_pinned(why)
            raise GpuCloseError(why)
        if self._held_reason():
            self.closed = True
            return dict(self.pinned_stats, live=len(self.pinned), held_at_close=len(self.pinned),
                        held_reason=self._held_reason())
        try:
            with self.device:
                sync_stream(self.stream, "the GPU close: the stream before the pinned memory is freed")
        except BaseException as e:
            from . import runlog
            why = "closing GPU %d: its stream could not be synchronised: %s: %s" % (self.dev, type(e).__name__, e)
            runlog.latch_fail_closed(why, self)
            self.hold_pinned(why)
            raise GpuCloseError(why)
        earlier = sorted(h for h in self.pinned if h in self.release_failed)
        left = sorted(h for h in self.pinned if h not in self.release_failed)
        errors = []
        for h in left:
            try:
                self.free_pinned(h)
            except BaseException as e:
                errors.append("freeHost of 0x%x (%s): %s: %s" % (int(h), (self.pinned.get(h) or (0, "?"))[1],
                                                                  type(e).__name__, e))
        self._answer_slot = None
        self.closed = True
        rec = dict(self.pinned_stats, released_at_close=len(left) - len(errors), live=len(self.pinned))
        if errors:
            rec["release_errors"] = errors
        if earlier:
            rec["release_failed_earlier"] = [
                "0x%x (%s): %s" % (int(h), (self.pinned.get(h) or (0, "?"))[1], self.release_failed[h]) for h in earlier]
            rec["not_retried_at_close"] = len(earlier)
        return rec

    def info(self):
        keep = ("name", "totalGlobalMem", "multiProcessorCount", "clockRate", "memoryClockRate",
                "memoryBusWidth", "l2CacheSize", "persistingL2CacheMaxSize", "major", "minor",
                "unifiedAddressing", "canMapHostMemory", "pageableMemoryAccess",
                "pageableMemoryAccessUsesHostPageTables", "directManagedMemAccessFromHost",
                "pciBusID", "pciDeviceID", "pciDomainID", "maxThreadsPerMultiProcessor",
                "regsPerMultiprocessor", "sharedMemPerMultiprocessor", "eccEnabled")
        d = {k: _jsonable(self.props[k]) for k in keep if k in self.props}
        d["device_index"] = self.dev
        d["uuid"] = self.uuid
        d["pci_bus_id"] = self.pci
        with self.device:
            free, total = self.cp.cuda.runtime.memGetInfo()
        d["mem_free_at_start"] = free
        d["mem_total"] = total
        return d

    def functions(self, W, detect):
        mode = 2 if detect == REGEN else int(bool(detect))
        key = (W, mode)
        if key not in self._mods:
            require_nvrtc()
            with open(KERNEL_FILE) as f:
                src = f.read()
            opts = ("-DLINE_WORDS=%d" % W, "-DMCL_DETECT=%d" % mode)
            with self.device:
                mod = self.cp.RawModule(code=src, options=opts)
                fns = {name: mod.get_function(name) for name in (REGEN_KERNEL_NAMES if mode == 2 else KERNEL_NAMES)}
            attrs = {}
            for name, fn in fns.items():
                a = {}
                for attr in ("num_regs", "local_size_bytes", "shared_size_bytes",
                             "max_threads_per_block", "ptx_version", "binary_version"):
                    try:
                        a[attr] = getattr(fn, attr)
                    except Exception:
                        pass
                attrs[name] = a
            self._mods[key] = (mod, fns, {"options": list(opts), "attributes": attrs})
        return self._mods[key][1]

    def kernel_report(self):
        return {"W=%d,detect=%d" % (k[0], int(k[1])): v[2] for k, v in self._mods.items()}


def record_clock_policy(run):
    run.meta["clock_policy"] = {
        "mode": "observe only",
        "note": ("no clock, power limit or GPU setting is changed by this package; clocks, "
                 "power, temperature and clock-event reasons are recorded by nvidia-smi "
                 "queries at start and end and by NVML samples before and after every launch")}
    print("clocks: observed only (never changed)")


def record_gpu_start(run, gpus, args):
    run.meta["versions"] = versions()
    require_nvrtc(run)
    from . import deps
    run.meta["deps"] = deps.check()
    require_nvrtc(run, run.meta["deps"])
    run.meta["gpus"] = [g.info() for g in gpus]
    from . import numa
    numa.record_gpu(run, gpus[0].pci)
    run.meta["node_gpu_facts"] = node_gpu_facts(gpus)
    run.meta["smi_start"] = {str(g.smi_id): smi_snapshot(g.smi_id) for g in gpus}
    record_clock_policy(run)
    run.meta["timing_constants"] = {"hold_ns": HOLD_NS, "hold_valid_fraction": HOLD_VALID_FRACTION,
                                    "hold_cycle_cap_per_ns": HOLD_CYCLE_CAP_PER_NS}
    nv = Nvml()
    for g in gpus:
        nv.handle(g)
    run.meta["nvml"] = {"available": nv.ok, "error": nv.error, "lookup": nv.lookup}
    run.write_meta()

    def _end():
        pinned = {}
        failed = []
        for g in gpus:
            try:
                pinned[str(g.dev)] = g.close()
            except BaseException as e:
                pinned[str(g.dev)] = {"error": repr(e), "live": len(g.pinned)}
                failed.append((g, e))
        run.meta["pinned_host_memory"] = pinned
        for g, e in failed:
            from . import batched
            batched.shared_failure(run, "closing GPU %d (%s)" % (g.dev, batched.QUIESCENCE_NOT_SHOWN),
                                   "%s: %s" % (type(e).__name__, e), fail_closed=True)
            run.meta.setdefault("cleanup_failures", []).append({
                "step": "closing GPU %d" % g.dev, "kind": batched.QUIESCENCE_NOT_SHOWN, "error": repr(e)})
        errs = {d: r["release_errors"] for d, r in pinned.items() if isinstance(r, dict) and r.get("release_errors")}
        if errs:
            from . import batched
            for d, e in sorted(errs.items()):
                run.meta.setdefault("cleanup_failures", []).append({
                    "step": "closing GPU %s: releasing its pinned memory" % d, "kind": batched.RELEASE_ERROR,
                    "error": "; ".join(e)})
            batched.shared_failure(run, "closing the GPU (%s)" % batched.RELEASE_ERROR,
                                   "; ".join("GPU %s: %s" % (d, "; ".join(e)) for d, e in sorted(errs.items())),
                                   kind=batched.RELEASE_ERROR)
        state["closed"] = True
        from . import runlog
        if runlog.FAIL_CLOSED:
            run.meta["smi_end"] = {
                "skipped": True, "latch": runlog.FAIL_CLOSED.reason(),
                "why": "the process failed closed before the end snapshot: no nvidia-smi (or any other command) is started "
                       "after the fail-closed latch; the process ends by its hard exit"}
        else:
            run.meta["smi_end"] = {str(g.smi_id): smi_snapshot(g.smi_id) for g in gpus}
        run.meta["kernels"] = {str(g.dev): g.kernel_report() for g in gpus}
        if ALLOC_FAILURES:
            run.meta["host_alloc_failures"] = list(ALLOC_FAILURES)
    state = {"closed": False}
    run.add_finalizer(_end)
    req = getattr(run, "require_cleanup", None)
    if req is not None:
        req("closing the GPU(s) (gpu.record_gpu_start)", lambda: state["closed"])
    return nv


class PeerUnavailable(Exception):
    pass


class GpuCloseError(RuntimeError):
    """A GPU's stream could not be synchronised at its close: nothing was freed."""


def enable_peer(gpu, peer):
    cp = gpu.cp
    rt = cp.cuda.runtime
    can = rt.deviceCanAccessPeer(gpu.dev, peer.dev)
    if not can:
        raise PeerUnavailable("device %d cannot access device %d (deviceCanAccessPeer = 0)"
                              % (gpu.dev, peer.dev))
    with gpu.device:
        try:
            rt.deviceEnablePeerAccess(peer.dev)
        except rt.CUDARuntimeError as e:
            if "AlreadyEnabled" not in str(e):
                raise
    return True


def host_device_pointer(gpu, hptr):
    with gpu.device:
        return _host_device_pointer(gpu.cp, hptr)


def _host_device_pointer(cp, hptr):
    rt = cp.cuda.runtime
    f = getattr(rt, "hostGetDevicePointer", None)
    if f is not None:
        try:
            return int(f(hptr, 0)), "cudaHostGetDevicePointer"
        except Exception:
            pass
    f = getattr(rt, "pointerGetAttributes", None)
    if f is not None:
        try:
            attrs = f(hptr)
            dp = int(attrs.devicePointer)
            if dp:
                return dp, "cudaPointerGetAttributes.devicePointer"
        except Exception:
            pass
    return int(hptr), "UVA host pointer"


def pinned_alloc(gpu, nbytes, what):
    cp = gpu.cp
    if gpu.closed:
        raise RuntimeError("pinned_alloc on a closed Gpu")
    try:
        with gpu.device:
            h = int(cp.cuda.runtime.hostAlloc(nbytes, CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED))
    except Exception as e:
        fail = {"what": what, "requested_bytes": nbytes, "error": "%s: %s" % (type(e).__name__, e),
                "rlimit_memlock": memlock_limit(), "meminfo": meminfo(),
                "slurm_mem_per_node_mb": os.environ.get("SLURM_MEM_PER_NODE"),
                "slurm_mem_per_gpu_mb": os.environ.get("SLURM_MEM_PER_GPU")}
        ALLOC_FAILURES.append(fail)
        raise SystemExit(
            "pinned (page-locked, mapped) host allocation of %d bytes for %s failed: %s\n"
            "This is a limit of the node or of the job (memlock limit %s, Slurm memory request "
            "%s MB), not a wrong answer. Without sudo, submit the campaign again with a smaller "
            "host region: run_all.sh --host-size <size> (README, 'Host memory')."
            % (nbytes, what, fail["error"], fail["rlimit_memlock"], fail["slurm_mem_per_node_mb"]))
    gpu.pinned[h] = (nbytes, what)
    gpu.pinned_stats["allocated"] += 1
    return h


class Region(object):
    def __init__(self, gpu, route, M, W, dkey, peer=None, enable=True):
        cp, np = gpu.cp, gpu.np
        self.gpu, self.route, self.M, self.W = gpu, route, M, W
        self.nbytes = M * W * 8
        self.info = {"route": route, "lines": M, "line_bytes": W * 8, "bytes": self.nbytes}
        self._mem = None
        self._host = None
        t0 = time.perf_counter()
        if route == "hbm":
            with gpu.device:
                self._mem = cp.cuda.Memory(self.nbytes)
            self.ptr = int(self._mem.ptr)
            filler = gpu
        elif route == "peer":
            if peer is None:
                raise PeerUnavailable("no peer GPU visible")
            if enable:
                enable_peer(gpu, peer)
            with peer.device:
                self._mem = cp.cuda.Memory(self.nbytes)
            self.ptr = int(self._mem.ptr)
            filler = peer
            self.info["peer_device"] = peer.dev
            self.info["peer_uuid"] = peer.uuid
        elif route == "pad":
            with gpu.device:
                self._mem = cp.cuda.Memory(self.nbytes)
            self.ptr = int(self._mem.ptr)
            filler = gpu
            self.info["content"] = "philox-pad"
        elif route == "host":
            self._host = pinned_alloc(gpu, self.nbytes, "a %s host region" % route)
            self.ptr, how = host_device_pointer(gpu, self._host)
            self.info["host_pointer"] = "0x%x" % self._host
            self.info["device_pointer_method"] = how
            self.info["pinned_bytes"] = self.nbytes
            filler = gpu
        else:
            raise ValueError("unknown route %r" % route)
        self.info["alloc_seconds"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        n_words = M * W
        if route == "pad":
            fns = filler.functions(W, REGEN)
            with filler.device:
                with filler.stream:
                    fns["mcl_fill_pad"]((filler.sm_count * 8,), (256,),
                                        (np.uint64(self.ptr), np.uint64(M), np.uint64(dkey)))
                sync_stream(filler.stream, "the region fill")
        else:
            fns = filler.functions(W, False)
            with filler.device:
                with filler.stream:
                    fns["mcl_fill"]((filler.sm_count * 8,), (256,),
                                    (np.uint64(self.ptr), np.uint64(n_words), np.uint64(dkey)))
                sync_stream(filler.stream, "the region fill")
        self.info["fill_seconds"] = time.perf_counter() - t0
        self.info["filled_by_device"] = filler.dev
        if self._host is not None:
            from . import numa
            self.info["host_numa"] = numa.buffer_placement(self._host, self.nbytes)

    def free(self):
        if self.gpu.holding():
            return
        if self._host is not None:
            with self.gpu.device:
                sync_stream(self.gpu.stream, "the region free: the stream before the pinned memory is freed")
            self.gpu.free_pinned(self._host)
            self._host = None
        self._mem = None


class AnswerSlot(object):
    def __init__(self, gpu):
        self.gpu = gpu
        self.hptr = pinned_alloc(gpu, 64, "the answer slot")
        self._ans = ctypes.c_uint64.from_address(self.hptr)

    def clear(self):
        self._ans.value = 0

    def answer(self):
        return int(self._ans.value)


class Chaser(object):
    def __init__(self, gpu, W, mode, c, block=256, detect=False):
        cp = gpu.cp
        if mode not in ("thread", "warp"):
            raise ValueError("mode must be thread or warp")
        if block % 32 != 0 or not (32 <= block <= 1024):
            raise ValueError("block must be a multiple of 32 in [32, 1024]")
        self.gpu, self.W, self.mode, self.c, self.block, self.detect = gpu, W, mode, c, block, detect
        self.fns = gpu.functions(W, detect)
        self.kern = self.fns["mcl_chase_thread" if mode == "thread" else "mcl_chase_warp"]
        self.finals = gpu.zeros(c, cp.uint64)
        self.counts = gpu.zeros(c, cp.uint64) if detect else gpu.dummy_u64
        self.ans = gpu.zeros(1, cp.uint64)
        self.hold_out = gpu.zeros(3, cp.uint64)
        self.slot = gpu.answer_slot()
        with gpu.device:
            self.ev0 = cp.cuda.Event()
            self.ev1 = cp.cuda.Event()
            self.ev2 = cp.cuda.Event()
        threads = c if mode == "thread" else c * 32
        self.grid = int(math.ceil(threads / float(block)))
        self.agrid = int(math.ceil(c / 256.0))
        if self.grid >= 2**31:
            raise SystemExit("too many chains for one launch: grid %d" % self.grid)

    wait_bound_s = None

    def _sync(self, s, what):
        if self.wait_bound_s:
            sync_stream(s, "Chaser.run: " + what, self.wait_bound_s)
        else:
            s.synchronize()

    def _args(self, region_ptr, slow_ptr, M, nonce, rounds, nu, pkey, thr):
        np = self.gpu.np
        return (np.uint64(region_ptr), np.uint64(slow_ptr), np.uint64(M), np.uint64(nonce),
                np.uint32(self.c), np.uint32(rounds), np.uint32(nu), np.uint64(pkey),
                np.uint64(thr), self.finals, self.counts)

    def run(self, region_ptr, M, nonce, rounds, nu, slow_ptr=None, pkey=0, thr=0,
            timing="service", t_nonce_ns=None):
        if timing not in TIMINGS:
            raise ValueError("timing must be one of %s" % (TIMINGS,))
        np = self.gpu.np
        g = self.gpu
        s = g.stream
        rt = g.cp.cuda.runtime
        slot = self.slot
        sp = slow_ptr if slow_ptr is not None else region_ptr
        out = {"timing": timing, "device_service_ms": None, "chain_ms": None,
               "host_response_ns": None, "enqueue_ns": None, "held_ns": None, "hold_ok": None}
        with g.device, s:
            if timing == "service":
                args = self._args(region_ptr, sp, M, nonce, rounds, nu, pkey, thr)
                t0 = time.perf_counter_ns()
                self.fns["mcl_hold"]((1,), (32,), (np.uint64(HOLD_NS),
                                                   np.uint64(HOLD_NS * HOLD_CYCLE_CAP_PER_NS),
                                                   self.hold_out))
                self.ev0.record(s)
                self.kern((self.grid,), (self.block,), args)
                self.ev1.record(s)
                self.fns["mcl_answer"]((self.agrid,), (256,), (self.finals, np.uint32(self.c), self.ans))
                rt.memcpyAsync(slot.hptr, self.ans.data.ptr, 8, CUDA_MEMCPY_DEVICE_TO_HOST, s.ptr)
                self.ev2.record(s)
                t_enq = time.perf_counter_ns()
                self._sync(s, "the service challenge")
                answer = slot.answer()
                h = [int(x) for x in self.hold_out.get(stream=s)]
                elapsed = g.cp.cuda.get_elapsed_time
                held, enq = h[1] - h[0], t_enq - t0
                out.update({"device_service_ms": elapsed(self.ev0, self.ev2),
                            "chain_ms": elapsed(self.ev0, self.ev1), "enqueue_ns": enq,
                            "held_ns": held,
                            "hold_ok": int(h[2] == 1 and held >= HOLD_NS
                                           and enq <= HOLD_NS * HOLD_VALID_FRACTION)})
            else:
                t0 = t_nonce_ns if t_nonce_ns is not None else time.perf_counter_ns()
                args = self._args(region_ptr, sp, M, nonce, rounds, nu, pkey, thr)
                self.kern((self.grid,), (self.block,), args)
                self.fns["mcl_answer"]((self.agrid,), (256,), (self.finals, np.uint32(self.c), self.ans))
                rt.memcpyAsync(slot.hptr, self.ans.data.ptr, 8, CUDA_MEMCPY_DEVICE_TO_HOST, s.ptr)
                t_enq = time.perf_counter_ns()
                self._sync(s, "the response challenge")
                answer = slot.answer()
                t1 = time.perf_counter_ns()
                out.update({"host_response_ns": t1 - t0, "enqueue_ns": t_enq - t0})
            self.ans.fill(0)
            self._sync(s, "re-arming the answer buffer")
            slot.clear()
        out["answer"] = answer
        return out

    def finals_host(self):
        with self.gpu.device:
            return [int(x) for x in self.finals.get(stream=self.gpu.stream)]

    def counts_host(self):
        with self.gpu.device:
            return self.counts.get(stream=self.gpu.stream)


def check_chains(chaser, region_ptr, M, W, seed, rounds, nu, n_random=3, slow_ptr=None,
                 pkey=None, thr=0, rng=None, content="words"):
    import random
    rng = rng or random.Random(seed)
    nonce_v = spec.nonce(seed, spec.CHECK_NONCE_INDEX)
    r = chaser.run(region_ptr, M, nonce_v, rounds, nu, slow_ptr=slow_ptr, pkey=pkey or 0, thr=thr)
    ans = r["answer"]
    finals = chaser.finals_host()
    c = chaser.c
    picks = sorted(set([0, c - 1] + [rng.randrange(c) for _ in range(n_random)]))
    dkey = spec.data_key(seed) if content == "words" else spec.pad_key(seed)
    bad = []
    counts = chaser.counts_host() if chaser.detect else None
    for i in picks:
        if content == "words":
            ref_v, ref_slow = spec.chain_final(dkey, M, W, nonce_v, i, rounds, nu, pkey=pkey, thr=thr)
        else:
            ref_v, ref_slow = spec.chain_final(dkey, M, W, nonce_v, i, rounds, nu, pkey=pkey, thr=thr, content=content)
        if ref_v != finals[i]:
            bad.append({"chain": i, "gpu": "%016x" % finals[i], "ref": "%016x" % ref_v})
        elif pkey is not None and chaser.detect:
            got = int(counts[i])
            if got != ref_slow:
                bad.append({"chain": i, "gpu_slow": got, "ref_slow": ref_slow})
    from_finals = spec.answer_from_finals(finals)
    res = {
        "nonce_index": "CHECK (2^64-1)",
        "nonce": "%016x" % nonce_v,
        "answer_gpu": "%016x" % ans,
        "answer_from_finals": "%016x" % from_finals,
        "answer_kernel_ok": ans == from_finals,
        "hold_ok": r["hold_ok"],
        "chains_checked": picks,
        "chain_mismatches": bad,
        "ok": (ans == from_finals) and not bad,
    }
    return res, finals
