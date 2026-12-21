import ctypes
import itertools
import os
import re
import time
import weakref

import numpy as _np
from mcl import spec

__version__ = "fake-0"
uint64 = _np.uint64
uint32 = _np.uint32

_addr = itertools.count(1 << 20, 1 << 40)
_buffers = {}
_arrays = weakref.WeakValueDictionary()
_live = weakref.WeakSet()
_host_mem = {}
LOG = []
_fake_ms = [0.0]
_PINNED = {"allocated": 0, "freed": 0, "live": {}}


def _write_alloc_report():
    path = os.environ.get("FAKE_ALLOC_REPORT")
    if path:
        import json
        with open(path, "w") as f:
            json.dump({"allocated": _PINNED["allocated"], "freed": _PINNED["freed"],
                       "live_bytes": sorted(_PINNED["live"].values())}, f)


import atexit
atexit.register(_write_alloc_report)


class _Buf(object):
    def __init__(self, nbytes, kind, device, base=None):
        self.base = next(_addr) if base is None else base
        self.nbytes = nbytes
        self.kind = kind
        self.device = device
        self.dkey = None
        _buffers[self.base] = self


def _buf(ptr):
    b = _buffers.get(int(ptr))
    if b is None:
        raise RuntimeError("fake cupy: pointer 0x%x is not the base of an allocation" % int(ptr))
    return b


class _Ptr(object):
    def __init__(self, ptr):
        self.ptr = ptr


class Stream(object):
    _ids = itertools.count(0x5000)

    def __init__(self, non_blocking=False, name=None):
        if name is None and os.environ.get("FAKE_STREAM_FAIL_DEV") not in (None, "") and \
                _cur_dev[0] == int(os.environ["FAKE_STREAM_FAIL_DEV"]):
            raise _Runtime.CUDARuntimeError("cudaErrorDevicesUnavailable: all CUDA-capable devices are busy or "
                                            "unavailable (FAKE_STREAM_FAIL_DEV)")
        self.ptr = next(Stream._ids)
        self.queue = []
        self.name = name or "stream-0x%x" % self.ptr
        self.device = _cur_dev[0] if name is None else None
        _streams[self.ptr] = self

    def __enter__(self):
        _stream_stack.append(self)
        return self

    def __exit__(self, *a):
        _stream_stack.pop()
        return False

    def __repr__(self):
        return self.name

    def synchronize(self):
        _device_scope("Stream.synchronize", self.device)
        q, self.queue = self.queue, []
        for op in q:
            op()
        for arr in list(_live):
            if arr.pending is self:
                arr.pending = None

    @property
    def done(self):
        path = os.environ.get("FAKE_QUERY_LOG")
        if path:
            with open(path, "a") as f:
                f.write("stream_query %s\n" % self.name)
        self.synchronize()
        return True


_streams = {}
_LEGACY = Stream(name="legacy-default-stream")
_stream_stack = []


def _current_stream():
    return _stream_stack[-1] if _stream_stack else _LEGACY


def _device_synchronize():
    for s in list(_streams.values()):
        s.synchronize()


class ndarray(object):
    def __init__(self, n, dtype):
        self.dtype = dtype
        self._v = [0] * n
        self._b = _Buf(n * 8, "array", _cur_dev[0])
        self.data = _Ptr(self._b.base)
        self.pending = _current_stream()
        _arrays[self._b.base] = self
        _live.add(self)

    def fill(self, v):
        s = _current_stream()
        self.pending = s

        def op():
            self._v = [int(v)] * len(self._v)
        s.queue.append(op)

    def get(self, stream=None):
        s = stream if stream is not None else _current_stream()
        assert self.pending is None or self.pending is s, \
            "array read on %r while its initialisation is pending on %r" % (s, self.pending)
        s.synchronize()
        return _np.asarray(list(self._v))

    def __len__(self):
        return len(self._v)


def zeros(n, dtype=None):
    return ndarray(int(n), dtype)


_cur_dev = [0]
_peer_enabled = set()
_ENABLE_CALLS = [0]
_PINNED_DEV = {}


def _device_scope(call, want):
    path = os.environ.get("FAKE_DEVICE_LOG")
    if path:
        import json
        with open(path, "a") as f:
            f.write(json.dumps({"call": call, "current": _cur_dev[0], "intended": want}) + "\n")
    if os.environ.get("FAKE_DEVICE_STRICT") == "1" and want is not None:
        assert _cur_dev[0] == want, "%s on device %d, not on the intended device %d" % (call, _cur_dev[0], want)


class _Runtime(object):
    class CUDARuntimeError(RuntimeError):
        pass

    def __init__(self):
        self.n_devices = int(os.environ.get("FAKE_N_DEVICES", "2"))

    def getDeviceCount(self):
        return self.n_devices

    def getDeviceProperties(self, dev):
        return {"name": b"Fake H100", "uuid": bytes(range(dev, dev + 16)), "multiProcessorCount": 4,
                "totalGlobalMem": 80 * 2**30, "clockRate": 1980000, "major": 9, "minor": 0}

    def memGetInfo(self):
        return (79 * 2**30, 80 * 2**30)

    def hostAlloc(self, n, flags):
        assert flags == 3, flags
        limit = os.environ.get("FAKE_PINNED_LIMIT")
        if limit is not None and n > int(limit):
            raise self.CUDARuntimeError("cudaErrorMemoryAllocation: out of memory")
        if n <= 16 * 2**20 or (_real_mode() and n <= _real_limit()):
            mem = ctypes.create_string_buffer(n)
            base = ctypes.addressof(mem)
            _host_mem[base] = mem
            b = _Buf(n, "host", None, base=base).base
        else:
            b = _Buf(n, "host", None).base
        _PINNED["allocated"] += 1
        _PINNED["live"][b] = n
        _PINNED_DEV[b] = _cur_dev[0]
        _device_scope("hostAlloc", _cur_dev[0])
        return b

    def freeHost(self, p):
        assert int(p) in _PINNED["live"], "freeHost of 0x%x: not a live pinned allocation" % int(p)
        _device_scope("freeHost", _PINNED_DEV.get(int(p)))
        for s in _streams.values():
            assert not s.queue, "freeHost while %r has pending work" % s
        n = _PINNED["live"][int(p)]
        q = _emu_pending_in(int(p), n)
        if q:
            _ownership("freeHost of 0x%x (%d bytes) while %d queued C-context operation(s) use it" % (int(p), n, q))
            raise AssertionError("freeHost of 0x%x while %d queued C-context operation(s) use it" % (int(p), q))
        _free_log("host", int(p), n)
        del _buffers[int(p)]
        _host_mem.pop(int(p), None)
        del _PINNED["live"][int(p)]
        _PINNED["freed"] += 1

    def hostGetDevicePointer(self, p, flags):
        _device_scope("hostGetDevicePointer", _PINNED_DEV.get(int(p)))
        return int(p)

    def memcpyAsync(self, dst, src, size, kind, stream):
        if kind == 1:
            return _h2d_window(dst, src, size, stream)
        assert kind == 2 and size == 8, (kind, size)
        s = _streams[int(stream)]
        arr = _arrays[int(src)]
        assert arr.pending is None or arr.pending is s, "copy of an array pending on another stream"
        assert int(dst) in _host_mem or any(b <= int(dst) < b + len(m) for b, m in _host_mem.items())

        def op():
            ctypes.c_uint64.from_address(int(dst)).value = int(arr._v[0])
            _fake_ms[0] += 0.005
        s.queue.append(op)

    def deviceSynchronize(self):
        _device_synchronize()

    def deviceCanAccessPeer(self, a, b):
        return int(os.environ.get("FAKE_PEER_ACCESS", "1") or 0)

    def deviceEnablePeerAccess(self, peer):
        _device_scope("deviceEnablePeerAccess", _cur_dev[0])
        _ENABLE_CALLS[0] += 1
        nth = os.environ.get("FAKE_ENABLE_PEER_FAIL_NTH")
        if nth and _ENABLE_CALLS[0] == int(nth):
            raise self.CUDARuntimeError("cudaErrorDevicesUnavailable: peer access refused (FAKE_ENABLE_PEER_FAIL_NTH)")
        key = (_cur_dev[0], peer)
        if key in _peer_enabled:
            raise self.CUDARuntimeError("cudaErrorPeerAccessAlreadyEnabled")
        _peer_enabled.add(key)

    def runtimeGetVersion(self):
        return 12040

    def driverGetVersion(self):
        return 12040


class _Nvrtc(object):
    def getVersion(self):
        import ctypes
        for path in filter(None, os.environ.get("FAKE_NVRTC_LOAD", "").split(os.pathsep)):
            _NVRTC_HANDLES.append(ctypes.CDLL(path))
        _NVRTC_CALLS[0] += 1
        v = os.environ.get("FAKE_NVRTC_VERSION", "12.6")
        if os.environ.get("FAKE_NVRTC_VERSION_FROM_CALL"):
            ver, n = os.environ["FAKE_NVRTC_VERSION_FROM_CALL"].split(":")
            if _NVRTC_CALLS[0] >= int(n):
                v = ver
        major, minor = v.split(".")
        return (int(major), int(minor))


_NVRTC_HANDLES = []
_NVRTC_CALLS = [0]


class Device(object):
    def __init__(self, dev=None):
        self.id = _cur_dev[0] if dev is None else dev
        self.pci_bus_id = "0000:%02X:00.0" % (0x18 + self.id)

    def __enter__(self):
        self._old = _cur_dev[0]
        _cur_dev[0] = self.id
        return self

    def __exit__(self, *a):
        _cur_dev[0] = self._old
        return False

    def synchronize(self):
        _device_synchronize()


class Event(object):
    def __init__(self, *args, **kwargs):
        self.t = None
        self._stream = None
        self._done = True

    def record(self, stream=None):
        s = stream if stream is not None else _current_stream()
        self._stream = s
        self._done = False

        def op():
            self.t = _fake_ms[0]
            self._done = True
        s.queue.append(op)

    def synchronize(self):
        s = self._stream
        while s is not None and not self._done and s.queue:
            op = s.queue.pop(0)
            op()


class Memory(object):
    _calls = [0]

    def __init__(self, n):
        Memory._calls[0] += 1
        nth = os.environ.get("FAKE_DEVICE_ALLOC_FAIL_NTH")
        if nth and Memory._calls[0] == int(nth):
            raise _Runtime.CUDARuntimeError("cudaErrorMemoryAllocation: out of memory (FAKE_DEVICE_ALLOC_FAIL_NTH)")
        self._real = False
        if _real_mode() and n <= _real_limit():
            self._real = True
            self._mem = ctypes.create_string_buffer(max(int(n), 8))
            base = ctypes.addressof(self._mem)
            _host_mem[base] = self._mem
            _REAL_DEVICE[base] = int(n)
            self._b = _Buf(n, "device", _cur_dev[0], base=base)
        else:
            self._b = _Buf(n, "device", _cur_dev[0])
        self.ptr = self._b.base

    def __del__(self):
        try:
            if self._real:
                q = _emu_pending_in(self.ptr, self._b.nbytes)
                if q:
                    _ownership("device allocation 0x%x (%d bytes) released while %d queued C-context operation(s) "
                               "use it" % (self.ptr, self._b.nbytes, q))
                _free_log("device", self.ptr, self._b.nbytes)
        except Exception:
            pass


def _ownership(msg):
    path = os.environ.get("FAKE_OWNERSHIP_LOG")
    if path:
        with open(path, "a") as f:
            f.write("fake CuPy: %s\n" % msg)


def _free_log(kind, ptr, n):
    path = os.environ.get("FAKE_FREE_LOG")
    if path:
        with open(path, "a") as f:
            f.write("%s 0x%x %d\n" % (kind, int(ptr), int(n)))


def _containing(ptr):
    p = int(ptr)
    for b in list(_buffers.values()):
        if b.base <= p < b.base + max(1, b.nbytes):
            return b, p - b.base
    raise RuntimeError("fake cupy: pointer 0x%x is inside no allocation" % p)


def _h2d_window(dst, src, size, stream):
    s = _streams[int(stream)]
    sb, soff = _containing(src)
    db, doff = _containing(dst)
    assert sb.kind == "host", "link-pool copy from %s memory" % sb.kind
    assert db.kind == "device", "link-pool copy into %s memory" % db.kind
    assert soff + size <= sb.nbytes and doff + size <= db.nbytes, "copy beyond an allocation"
    assert sb.dkey is not None, "copy of a host region that was never filled"

    def op():
        sl = float(os.environ.get("FAKE_H2D_SLEEP_S", "0") or 0)
        if sl:
            time.sleep(sl)
        if not hasattr(db, "windows"):
            db.windows = {}
        src_off = soff
        if os.environ.get("FAKE_H2D_SHIFT") == "1":
            src_off = (soff + int(size)) % sb.nbytes
        db.windows[doff] = (sb.dkey, src_off, int(size))
    s.queue.append(op)


_LP_POISON = 0xA5A5A5A5A5A5A5A5


def _emu_pending_in(ptr, n):
    lib = _EMU_LIBS.get(8)
    if lib is None or os.environ.get("FAKE_MCLB_PENDING") != "1":
        return 0
    return int(lib.mclb_emu_pending_in(ctypes.c_uint64(int(ptr)), ctypes.c_uint64(int(n))))


def _allocation_of(ptr):
    p = int(ptr)
    for base, mem in _host_mem.items():
        if base <= p < base + len(mem):
            return base, len(mem)
    return None


def _check_reuse(name, args):
    if os.environ.get("FAKE_MCLB_PENDING") != "1":
        return
    for a in args:
        if isinstance(a, ndarray):
            continue
        try:
            v = int(a)
        except (TypeError, ValueError):
            continue
        al = _allocation_of(v) if v else None
        if al and _emu_pending_in(al[0], al[1]):
            _ownership("%s launched on 0x%x (allocation 0x%x, %d bytes) while queued C-context work uses it"
                       % (name, v, al[0], al[1]))


_RAISE_COUNT = {}


def _maybe_raise(name):
    spec_ = os.environ.get("FAKE_RAISE_AT")
    if not spec_:
        return
    want, k = spec_.rsplit(":", 1)
    if want != name:
        return
    _RAISE_COUNT[name] = _RAISE_COUNT.get(name, 0) + 1
    if _RAISE_COUNT[name] == int(k):
        raise RuntimeError("an exception injected at launch %d of %s (FAKE_RAISE_AT)" % (int(k), name))


def get_elapsed_time(a, b):
    assert a.t is not None and b.t is not None, "event not completed (stream not synchronised)"
    bad = os.environ.get("FAKE_ELAPSED")
    if bad == "zero":
        return 0.0
    if bad == "nan":
        return float("nan")
    return b.t - a.t


class _Cuda(object):
    runtime = _Runtime()
    nvrtc = _Nvrtc()
    Device = Device
    Stream = Stream
    Event = Event
    Memory = Memory
    get_elapsed_time = staticmethod(get_elapsed_time)


cuda = _Cuda()


def _u(x):
    return int(x)


class _Fn(object):
    num_regs = 40
    local_size_bytes = 0

    def __init__(self, name, W, detect, mode=None):
        self.name, self.W, self.detect = name, W, detect
        self.mode = int(bool(detect)) if mode is None else mode

    def __call__(self, grid, block, args):
        _maybe_raise(self.name)
        s = _current_stream()
        for a in args:
            if isinstance(a, ndarray):
                assert a.pending is None or a.pending is s, \
                    "%s on %r uses an array whose initialisation is pending on %r" % (self.name, s, a.pending)
        for a in args:
            if isinstance(a, ndarray):
                a.pending = s
        dev = _cur_dev[0]
        LOG.append((self.name, dev, grid, block, repr(s)))

        def op():
            _check_reuse(self.name, args)
            old = _cur_dev[0]
            _cur_dev[0] = dev
            try:
                getattr(self, "_" + self.name)(grid, block, *args)
            finally:
                _cur_dev[0] = old
        s.queue.append(op)

    def _mcl_fill(self, grid, block, ptr, n_words, dkey):
        b = _buf(ptr)
        assert _u(n_words) * 8 <= b.nbytes, "fill beyond the allocation"
        if b.kind == "device":
            assert b.device == _cur_dev[0], "fill launched on another device than the allocation"
        b.dkey = _u(dkey)
        if _real_mode() and b.base in _host_mem:
            _real_fill(b.base, _u(n_words), _u(dkey))

    def _region_key(self, ptr, M):
        b = _buf(ptr)
        assert _u(M) * self.W * 8 <= b.nbytes, "region smaller than M lines"
        if b.kind == "device" and b.device != _cur_dev[0]:
            assert (_cur_dev[0], b.device) in _peer_enabled, "peer read without peer access"
        assert b.dkey is not None, "region read before it was filled"
        return b.dkey

    def _mcl_fill_pad(self, grid, block, ptr, M, pad_key):
        assert self.mode == 2, "mcl_fill_pad outside the regen module"
        b = _buf(ptr)
        assert _u(M) * self.W * 8 <= b.nbytes, "fill beyond the allocation"
        if b.kind == "device":
            assert b.device == _cur_dev[0], "fill launched on another device than the allocation"
        b.dkey = _u(pad_key)
        b.content = "pad"

    def _regen_chase(self, region, pad_key, M, nonce, c, rounds, nu, pkey, thr, finals, counts):
        b = _buf(region)
        rkey = self._region_key(region, M)
        assert getattr(b, "content", "words") == "pad", "the regen kernels read a region that holds no pad content"
        W, Mi, pk, th = self.W, _u(M), _u(pkey), _u(thr)
        reads, nregen = [], 0
        for i in range(_u(c)):
            v = spec.chain_init(_u(nonce), i)
            ns = 0
            for _ in range(_u(rounds)):
                acc = 0
                for s in range(_u(nu)):
                    a = spec.slot_address(v, s, Mi)
                    if spec.is_slow(a, pk, th):
                        words = spec.pad_line_words(_u(pad_key), a, W)
                        ns += 1
                    else:
                        words = spec.pad_line_words(rkey, a, W)
                        reads.append(a)
                    acc ^= spec.slot_term(spec.line_digest(words), s)
                v = spec.mix(v ^ acc)
            if _u(c) == int(os.environ.get("FAKE_WRONG_CHAINS", "0") or 0) and i == 0:
                v ^= 1
            finals._v[i] = v
            counts._v[i] = ns
            nregen += ns
        path = os.environ.get("FAKE_READ_LOG")
        if path:
            import json
            with open(path, "a") as f:
                f.write(json.dumps({"pkey": pk, "thr": th, "M": Mi, "read_lines": sorted(set(reads)),
                                    "reads": len(reads), "regenerated": nregen, "region_kind": b.kind,
                                    "region_device": b.device, "current": _cur_dev[0]}) + "\n")
        _fake_ms[0] += 1.0

    def _chase(self, region, slow, M, nonce, c, rounds, nu, pkey, thr, finals, counts):
        if self.mode == 2:
            return self._regen_chase(region, slow, M, nonce, c, rounds, nu, pkey, thr, finals, counts)
        dkey = self._region_key(region, M)
        if getattr(_buf(region), "content", "words") != "words":
            raise AssertionError("a words-content kernel reads a pad region")
        if self.detect:
            assert self._region_key(slow, M) == dkey
            path = os.environ.get("FAKE_SLOW_LOG")
            if path:
                import json
                sb, rb = _buf(slow), _buf(region)
                with open(path, "a") as f:
                    f.write(json.dumps({"slow_kind": sb.kind, "slow_device": sb.device, "region_kind": rb.kind,
                                        "region_device": rb.device, "current": _cur_dev[0]}) + "\n")
        for i in range(_u(c)):
            v, s = spec.chain_final(dkey, _u(M), self.W, _u(nonce), i, _u(rounds), _u(nu),
                                    pkey=_u(pkey) if self.detect else None, thr=_u(thr))
            if _u(c) == int(os.environ.get("FAKE_WRONG_CHAINS", "0") or 0) and i == 0:
                v ^= 1
            finals._v[i] = v
            if self.detect:
                counts._v[i] = s
        sl = float(os.environ.get("FAKE_KERNEL_SLEEP_S", "0") or 0)
        if sl:
            time.sleep(sl)
        _fake_ms[0] += 1.0

    def _mcl_chase_thread(self, grid, block, *a):
        assert grid[0] * block[0] >= _u(a[4])
        self._chase(*a)

    def _mcl_chase_warp(self, grid, block, *a):
        assert grid[0] * block[0] >= 32 * _u(a[4]) and block[0] % 32 == 0
        self._chase(*a)

    def _mcl_answer(self, grid, block, finals, c, ans):
        assert grid[0] * block[0] >= _u(c)
        x = ans._v[0]
        for i in range(_u(c)):
            x ^= spec.out_term(finals._v[i], i)
        ans._v[0] = x
        _fake_ms[0] += 0.01

    def _mcl_hold(self, grid, block, hold_ns, cycle_cap, out):
        g0 = 7000
        if os.environ.get("FAKE_HOLD_FAIL") == "1":
            out._v[:3] = [g0, g0 + 10, 2]
        else:
            out._v[:3] = [g0, g0 + _u(hold_ns), 1]

    def _mcl_count_slow(self, grid, block, M, pkey, thr, count):
        count._v[0] += sum(1 for a in range(_u(M)) if spec.is_slow(a, _u(pkey), _u(thr)))

    def _mcl_lp_head(self, grid, block, head_host, head_dev):
        head_dev._v[0] = int(ctypes.c_uint64.from_address(_u(head_host)).value)

    def _lp_chase(self, region, M, ring, pool, head_dev, nonce, c, rounds, nu, kb, n_read, wl, R, NP, skey, thr,
                  all_, finals, ondemand):
        from mcl import linkpool
        sl = float(os.environ.get("FAKE_LP_CHASE_SLEEP_S", "0") or 0)
        if sl:
            time.sleep(sl)
        rkey = self._region_key(region, M)
        pb = _buf(pool)
        assert pb.kind == "host" and pb.dkey is not None, "the pool must be filled pinned host memory"
        rb = _buf(ring)
        assert rb.kind == "device" and rb.device == _cur_dev[0], "the ring must be on the measuring GPU"
        windows = dict(getattr(rb, "windows", {}))
        W, Mi, h, wl, nr = self.W, _u(M), int(head_dev._v[0]), _u(wl), _u(n_read)
        i_lo = h + 1 - nr
        span = nr * wl
        total = 0
        for i in range(_u(c)):
            v = spec.chain_init(_u(nonce), i)
            nod = 0
            for _ in range(_u(rounds)):
                acc = 0
                for s in range(_u(nu)):
                    if s < _u(kb):
                        x = spec.mix(v ^ (((s + 1) * linkpool.K_BUF) & spec.MASK)) % span
                        idx = i_lo + x // wl
                        ln = x % wl
                        if linkpool.is_skipped(idx, _u(skey), _u(thr), _u(all_)):
                            nod += 1
                            words = spec.line_words(pb.dkey, (idx % _u(NP)) * wl + ln, W)
                        else:
                            ent = windows.get((idx % _u(R)) * wl * W * 8)
                            if ent is None or ent[2] != wl * W * 8:
                                words = [_LP_POISON] * W
                            else:
                                words = spec.line_words(ent[0], ent[1] // (W * 8) + ln, W)
                    else:
                        words = spec.line_words(rkey, spec.slot_address(v, s, Mi), W)
                    acc ^= spec.slot_term(spec.line_digest(words), s)
                v = spec.mix(v ^ acc)
            finals._v[i] = v
            ondemand._v[i] = nod
            total += nod
        _fake_ms[0] += 1.0 + total * float(os.environ.get("FAKE_LP_MS_PER_ONDEMAND", "0.001") or 0)

    def _mcl_lp_chase_thread(self, grid, block, *a):
        assert grid[0] * block[0] >= _u(a[6])
        self._lp_chase(*a)

    def _mcl_lp_chase_warp(self, grid, block, *a):
        assert grid[0] * block[0] >= 32 * _u(a[6]) and block[0] % 32 == 0
        self._lp_chase(*a)

    def _mcl_latency(self, grid, block, region, M, nonce, n_warm, n_reads, cycles, info):
        dkey = self._region_key(region, M)
        v, _ = spec.chain_final(dkey, _u(M), self.W, _u(nonce), 0, _u(n_warm) + _u(n_reads), 1)
        n = _u(n_reads)
        assert len(cycles._v) >= n
        b = _buf(region)
        if b.kind == "host":
            base = int(os.environ.get("FAKE_LAT_HOST_CYCLES", "2000"))
        else:
            base = 900 if b.device == _cur_dev[0] else 1500
        for i in range(n):
            cycles._v[i] = base + (i % 13)
        _z = os.environ.get("FAKE_LAT_ZERO_EVERY")
        _dz = 0
        if _z:
            _k, _zr = _z.split(":")
            _here = "host" if b.kind == "host" else ("hbm" if b.device == _cur_dev[0] else "peer")
            if _zr == _here:
                for i in range(0, n, int(_k)):
                    _dz += int(cycles._v[i])
                    cycles._v[i] = 0
        dclk = sum(int(cycles._v[i]) for i in range(n)) + 200 * n
        info._v[:6] = [v, 1000, 1000 + dclk, 5000, 5000 + dclk * 6 // 11, 30]
        for item in filter(None, os.environ.get("FAKE_LAT_BAD", "").split(",")):
            kind, route = item.split(":")
            here = "host" if b.kind == "host" else ("hbm" if b.device == _cur_dev[0] else "peer")
            if route == here:
                if kind == "clk0":
                    info._v[2] = info._v[1]
                elif kind == "gt0":
                    info._v[4] = info._v[3]
                elif kind == "clkneg":
                    info._v[1], info._v[2] = info._v[2], info._v[1]
                elif kind == "short":
                    info._v[2] = info._v[1] + base // 2
                elif kind == "sum":
                    info._v[2] = info._v[1] + (dclk - 200 * n) // 2


class RawModule(object):
    def __init__(self, code=None, options=()):
        assert "extern \"C\" __global__ void mcl_chase_warp" in code
        assert "extern \"C\" __global__ void mcl_hold" in code
        o = " ".join(options)
        self.W = int(re.search(r"-DLINE_WORDS=(\d+)", o).group(1))
        self.mode = int(re.search(r"-DMCL_DETECT=(\d)", o).group(1))
        self.detect = self.mode == 1
        assert self.mode in (0, 1, 2), "MCL_DETECT must be 0, 1 or 2"
        if self.mode == 2:
            assert "extern \"C\" __global__ void mcl_fill_pad" in code
        self.batched = "extern \"C\" __global__ void mclb_cycle" in code

    def get_function(self, name):
        if self.batched:
            assert not self.detect, "the batched module is compiled with -DMCL_DETECT=0"
            return _BFn(name, self.W)
        if name == "mcl_fill_pad" and self.mode != 2:
            raise AttributeError("fake cupy: mcl_fill_pad exists in the regen module (-DMCL_DETECT=2) only")
        return _Fn(name, self.W, self.detect, self.mode)


_REAL_DEVICE = {}
_EMU_LIBS = {}


def _real_mode():
    return os.environ.get("FAKE_REAL_MEMORY") == "1"


def _real_limit():
    return int(os.environ.get("FAKE_REAL_LIMIT", str(256 * 2**20)))


def _emu_lib(W):
    if W not in _EMU_LIBS:
        d = os.environ.get("FAKE_MCLB_EMU_DIR")
        assert d, "FAKE_MCLB_EMU_DIR is not set: the batched kernels have no emulator (tests/batched_support.py)"
        lib = ctypes.CDLL(os.path.join(d, "libmclb_emu_%d.so" % W))
        lib.mclb_emu_kernel.restype = ctypes.c_uint64
        lib.mclb_emu_kernel.argtypes = [ctypes.c_char_p]
        lib.mclb_emu_launch.restype = ctypes.c_int
        lib.mclb_emu_launch.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_uint,
                                        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
        lib.mclb_emu_fill_api.restype = None
        lib.mclb_emu_set_corrupt.restype = None
        lib.mclb_emu_set_corrupt.argtypes = [ctypes.c_longlong]
        lib.mclb_emu_set_corrupt_nth.restype = None
        lib.mclb_emu_set_corrupt_nth.argtypes = [ctypes.c_ulonglong, ctypes.c_ulonglong]
        lib.mclb_emu_launches.restype = ctypes.c_ulonglong
        lib.mclb_emu_set_pending.restype = None
        lib.mclb_emu_set_pending.argtypes = [ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_int,
                                             ctypes.c_int]
        lib.mclb_emu_set_fail_query_nth.restype = None
        lib.mclb_emu_set_fail_query_nth.argtypes = [ctypes.c_ulonglong]
        lib.mclb_emu_set_fail_stream_create.restype = None
        lib.mclb_emu_set_fail_stream_create.argtypes = [ctypes.c_int]
        lib.mclb_emu_pending_in.restype = ctypes.c_ulonglong
        lib.mclb_emu_pending_in.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.mclb_emu_pending_total.restype = ctypes.c_ulonglong
        assert lib.mclb_emu_line_words() == W
        _EMU_LIBS[W] = lib
    return _EMU_LIBS[W]


def _inside_real(ptr, nbytes):
    p = int(ptr)
    for base, mem in _host_mem.items():
        if base <= p and p + nbytes <= base + len(mem):
            return True
    return False


def _real_fill(base, n_words, dkey):
    if os.environ.get("FAKE_MCLB_EMU_DIR"):
        lib = _emu_lib(8)
        args = (ctypes.c_uint64 * 3)(base, n_words, dkey)
        assert lib.mclb_emu_launch(lib.mclb_emu_kernel(b"mcl_fill"), 2, 64, args, 3) == 0
        return
    arr = (ctypes.c_uint64 * n_words).from_address(base)
    for g in range(n_words):
        arr[g] = spec.word(dkey, g)


class _Handle(object):
    def __init__(self, ptr):
        self.ptr = ptr


_BATCHED_ARGS = {"mclb_verify": (8, (0, 7)), "mclb_place": (7, (0, 6)), "mclb_check_place": (6, (0, 5)),
                 "mcl_fill": (3, (0,)), "mcl_count_slow": (4, (3,)), "mclb_cycle": (1, ())}


class _BFn(object):
    num_regs = 48
    local_size_bytes = 0

    def __init__(self, name, W):
        assert name in _BATCHED_ARGS, name
        self.name, self.W = name, W
        self.lib = _emu_lib(W)
        self.kernel = _Handle(int(self.lib.mclb_emu_kernel(name.encode())))
        assert self.kernel.ptr, name

    def __call__(self, grid, block, args):
        _maybe_raise(self.name)
        n, ptrs = _BATCHED_ARGS[self.name]
        assert len(args) == n, (self.name, len(args))
        for a in args:
            assert not isinstance(a, ndarray), "%s: the batched kernels take raw pointers (np.uint64)" % self.name
        vals = [int(a) for a in args]
        for i in ptrs:
            assert vals[i] == 0 or _inside_real(vals[i], 8), \
                "%s: argument %d (0x%x) is not real memory (FAKE_REAL_MEMORY=1?)" % (self.name, i, vals[i])
        s = _current_stream()
        LOG.append((self.name, _cur_dev[0], grid, block, repr(s)))

        def op():
            _check_reuse(self.name, vals)
            arr = (ctypes.c_uint64 * n)(*vals)
            assert self.lib.mclb_emu_launch(self.kernel.ptr, int(grid[0]), int(block[0]), arr, n) == 0
            _fake_ms[0] += 0.01
        s.queue.append(op)


def _mclb_fake_api(table_type, args_type):
    assert _real_mode(), "the batched host route needs FAKE_REAL_MEMORY=1 in the fake"
    lib = _emu_lib(8)
    table = table_type()
    lib.mclb_emu_fill_api(ctypes.byref(table))
    after = os.environ.get("FAKE_MCLB_AFTER_FAIL", "")
    lib.mclb_emu_set_pending(1 if os.environ.get("FAKE_MCLB_PENDING") == "1" else 0,
                             int(os.environ.get("FAKE_MCLB_FAIL_HTOD_NTH", "0")),
                             int(os.environ.get("FAKE_MCLB_FAIL_LAUNCH_NTH", "0")),
                             1 if after == "sticky" else 0, 1 if after == "never_idle" else 0)
    lib.mclb_emu_set_fail_query_nth(int(os.environ.get("FAKE_MCLB_FAIL_QUERY_NTH", "0")))
    lib.mclb_emu_set_fail_stream_create(1 if os.environ.get("FAKE_MCLB_FAIL_STREAM_CREATE") == "1" else 0)
    at = os.environ.get("FAKE_MCLB_CORRUPT")
    lib.mclb_emu_set_corrupt(int(at) if at else -1)
    nth = os.environ.get("FAKE_MCLB_CORRUPT_NTH")
    lib.mclb_emu_set_corrupt_nth(int(nth) if nth else 0, int(os.environ.get("FAKE_MCLB_CORRUPT_MIN", "0")))
    drop = os.environ.get("FAKE_MCLB_DROP_NTH")
    if drop:
        lib.mclb_emu_set_drop.argtypes = [ctypes.c_ulonglong, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int,
                                          ctypes.c_int]
        lib.mclb_emu_set_drop(0 if drop == "all" else int(drop), 1 if drop == "all" else 0,
                              int(os.environ.get("FAKE_MCLB_DROP_MIN", "0")),
                              1 if os.environ.get("FAKE_MCLB_DROP_MODE", "drop") == "short" else 0,
                              {"h2d": 1, "d2h": 2}.get(os.environ.get("FAKE_MCLB_DROP_DIR", "both"), 3))
    pf = os.environ.get("FAKE_MCLB_PLACE_FAULT_NTH")
    if pf:
        for el in _EMU_LIBS.values():
            el.mclb_emu_set_place_fault.argtypes = [ctypes.c_ulonglong]
            el.mclb_emu_set_place_fault(int(pf))
    keep = [lib]
    derr = os.environ.get("FAKE_MCLB_DESTROY_ERROR", "")
    dlog = os.environ.get("FAKE_MCLB_DESTROY_LOG")
    if derr or dlog:
        which, _, code = derr.partition(":")
        code = int(code or 400)
        for field, kind in (("event_destroy", "event"), ("stream_destroy", "stream")):
            cur = getattr(table, field)
            orig = type(cur)(ctypes.cast(cur, ctypes.c_void_p).value)

            def wrapped(h, orig=orig, kind=kind):
                rc = orig(h)
                if which in (kind, "both"):
                    rc = code
                if dlog:
                    with open(dlog, "a") as f:
                        f.write("%s %d\n" % (kind, rc))
                return rc
            cb = type(cur)(wrapped)
            setattr(table, field, cb)
            keep.append(cb)
    return table, keep
