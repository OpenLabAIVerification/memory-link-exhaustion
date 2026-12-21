import atexit
import os
import runpy
import signal
import sys
import weakref


def _append(path, line):
    with open(path, "a") as f:
        f.write(line)


def main():
    module, args = sys.argv[1], sys.argv[2:]
    faults = set(x for x in os.environ.get("EXIT_FAULT", "").split(",") if x)
    marker = os.environ.get("EXIT_MARKER")
    if marker:
        atexit.register(_append, marker, "atexit ran: the interpreter's normal shutdown\n")
    from mcl import batched, runlog
    from mcl import gpu as G
    import cupy
    st = {"exiting": False, "in_close": False, "synced": False, "dummy": False}

    orig_exit = runlog.RunContext.__exit__

    def __exit__(self, *a):
        st["exiting"] = True
        return orig_exit(self, *a)
    runlog.RunContext.__exit__ = __exit__

    orig_close = G.Gpu.close

    def close(self):
        st["in_close"] = True
        try:
            return orig_close(self)
        finally:
            st["in_close"] = False
    G.Gpu.close = close

    if "meta_enospc" in faults:
        orig_wm = runlog.RunContext.write_meta

        def write_meta(self):
            if self.meta.get("end_time"):
                raise OSError(28, "No space left on device (injected: the final meta.json write)")
            return orig_wm(self)
        runlog.RunContext.write_meta = write_meta

    if "early_snapshot" in faults or "early_snapshot_final_ok" in faults:
        orig_rgs = G.record_gpu_start

        def record_gpu_start(*a, **k):
            st["full"] = True
            raise OSError(28, "No space left on device (injected: the GPU-start snapshot)")
        G.record_gpu_start = record_gpu_start
        orig_wm2 = runlog.RunContext.write_meta

        def write_meta2(self):
            if st.get("full") and "early_snapshot" in faults:
                raise OSError(28, "No space left on device (injected: output volume full from the GPU-start snapshot)")
            return orig_wm2(self)
        runlog.RunContext.write_meta = write_meta2

    if "flush" in faults:
        orig_fl = runlog._Tee.flush

        def flush(self):
            if st["exiting"]:
                raise OSError(28, "No space left on device (injected: flushing the run's log)")
            return orig_fl(self)
        runlog._Tee.flush = flush

    if "term_after_verdict" in faults:
        orig_pub = runlog._SignalRecorder.publish

        def publish(self):
            orig_pub(self)
            os.kill(os.getpid(), signal.SIGTERM)
        runlog._SignalRecorder.publish = publish

    if "term_at_restore" in faults:
        orig_res = runlog._SignalRecorder.restore

        def restore(self):
            orig_res(self)
            os.kill(os.getpid(), signal.SIGTERM)
        runlog._SignalRecorder.restore = restore

    if "zero_clock" in faults:
        import time as _time
        _time.perf_counter_ns = lambda: 1234567890123

    if "chaser_fail" in faults:
        orig_ci = G.Chaser.__init__

        def chaser_init(self, *a, **k):
            if k.get("detect"):
                raise RuntimeError("cudaErrorMemoryAllocation (injected: the detect Chaser's allocation)")
            return orig_ci(self, *a, **k)
        G.Chaser.__init__ = chaser_init

    for fault, meth in (("term_in_deliver", "deliver"), ("term_in_cheat", "cheat")):
        if fault in faults:
            def make(orig):
                done = [False]

                def wrapped(self, *a, **k):
                    if not done[0]:
                        done[0] = True
                        os.kill(os.getpid(), signal.SIGTERM)
                    return orig(self, *a, **k)
                return wrapped
            setattr(batched.Ctx, meth, make(getattr(batched.Ctx, meth)))

    hang = {"n": 0}

    orig_sync = cupy.Stream.synchronize

    def synchronize(self):
        if "hang_sync" in faults:
            k = hang["n"]
            hang["n"] += 1
            if k == int(os.environ.get("HANG_AFTER", "1")):
                if os.environ.get("HANG_MODE") == "blocked":
                    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
                if os.environ.get("HANG_MARKER"):
                    _append(os.environ["HANG_MARKER"], "hanging\n")
                import time
                time.sleep(3600)
        if "first_sync" in faults and not st["synced"]:
            st["synced"] = True
            raise RuntimeError("cudaErrorLaunchFailure (injected: the process's first stream synchronisation)")
        if "close_sync" in faults and st["in_close"]:
            raise RuntimeError("cudaErrorIllegalAddress (injected: the stream synchronisation in Gpu.close)")
        st["synced"] = True
        return orig_sync(self)
    cupy.Stream.synchronize = synchronize

    if os.environ.get("DUMMY_LOG"):
        orig_zeros = cupy.zeros

        def zeros(*a, **k):
            arr = orig_zeros(*a, **k)
            if not st["dummy"]:
                st["dummy"] = True
                weakref.finalize(arr, _append, os.environ["DUMMY_LOG"], "the GPU's dummy word released\n")
            return arr
        cupy.zeros = zeros

    if "release_error" in faults or "close_release_error" in faults:
        orig_fp = G.Gpu.free_pinned

        def free_pinned(self, hptr):
            if (("release_error" in faults or st["in_close"]) and not self.held and hptr in self.pinned):
                raise RuntimeError("cudaErrorInvalidValue: freeHost failed (injected: a persistent release error)")
            return orig_fp(self, hptr)
        G.Gpu.free_pinned = free_pinned

    if "pool_refuses" in faults:
        batched.Lib.stop_pool = lambda self: False

    if "no_teardown" in faults:
        batched.Teardown.finish = lambda self: None

    if "join_error" in faults:
        import ctypes
        work = os.path.join(os.path.dirname(os.path.abspath(marker or "x")), "join-hooks")
        os.makedirs(work, exist_ok=True)
        cc = os.path.join(work, "cc-hooks")
        with open(cc, "w") as f:
            f.write('#!/bin/sh\nexec cc -DMCLB_TEST_HOOKS "$@"\n')
        os.chmod(cc, 0o755)
        os.environ["CC"] = cc
        orig_load = batched.load

        def load(run=None, build_root=None):
            lib = orig_load(run, os.path.join(work, "build"))
            ctypes.c_int.in_dll(getattr(lib.L, "_real", lib.L), "mclb_test_fail_join_at").value = 0
            return lib
        batched.load = load

    if "freehost_error" in faults:
        rt = cupy.cuda.runtime
        log = os.environ.get("FREEHOST_LOG")

        def free_host(p):
            if log:
                _append(log, "freeHost 0x%x\n" % int(p))
            raise rt.CUDARuntimeError("cudaErrorInvalidValue: invalid argument (injected in the runtime's freeHost: "
                                      "a persistent release error; nothing freed)")
        rt.freeHost = free_host

    if "numa_contradicted" in faults:
        from mcl import numa as _numa
        orig_rec = _numa.record

        def record(run, *a, **k):
            r = orig_rec(run, *a, **k)
            if a:
                n = run.meta.setdefault("numa", {})
                n["binding_verified"] = False
                n["binding_verified_reason"] = "injected (tests/exitpath_batched.py numa_contradicted)"
            return r
        _numa.record = record

    if os.environ.get("CMD_LOG"):
        import subprocess
        cmd_log = os.environ["CMD_LOG"]
        orig_popen_init = subprocess.Popen.__init__

        def popen_init(self, args, *a, **k):
            argv = [args] if isinstance(args, (str, bytes)) else list(args)
            _append(cmd_log, "latched=%d %s\n" % (int(bool(runlog.FAIL_CLOSED)), " ".join(str(x) for x in argv)))
            if argv and os.path.basename(str(argv[0])) == "nvidia-smi":
                args = ["true"]
            return orig_popen_init(self, args, *a, **k)
        subprocess.Popen.__init__ = popen_init

    if os.environ.get("POOL_LOG"):
        pool_log = os.environ["POOL_LOG"]

        class LProxy(object):
            def __init__(self, real, lib):
                self._real, self._lib = real, lib

            def __getattr__(self, name):
                f = getattr(self._real, name)
                if name != "mclb_pool_stop":
                    return f
                lib = self._lib

                def counted(*a):
                    _append(pool_log, "mclb_pool_stop latched=%d owner=%s\n" % (
                        int(bool(runlog.FAIL_CLOSED)),
                        "teardown" if getattr(lib, "pool_owner", None) is not None else "none"))
                    return f(*a)
                return counted
        orig_lib_init = batched.Lib.__init__

        def lib_init(self, path):
            orig_lib_init(self, path)
            self.L = LProxy(self.L, self)
        batched.Lib.__init__ = lib_init

    for fault, meth in (("int_in_deliver", "deliver"), ("int_in_cheat", "cheat")):
        if fault in faults:
            def make_int(orig):
                done = [False]

                def wrapped(self, *a, **k):
                    if not done[0]:
                        done[0] = True
                        os.kill(os.getpid(), signal.SIGINT)
                    return orig(self, *a, **k)
                return wrapped
            setattr(batched.Ctx, meth, make_int(getattr(batched.Ctx, meth)))

    if os.environ.get("ALLOC_LOG"):
        alloc_log = os.environ["ALLOC_LOG"]

        def logged(owner, name, label):
            orig = getattr(owner, name)

            def f(*a, **k):
                _append(alloc_log, "%s\n" % label)
                return orig(*a, **k)
            setattr(owner, name, f)
        logged(G, "record_gpu_start", "record_gpu_start")
        logged(G, "pinned_alloc", "pinned_alloc")
        for owner, name in ((G.Region, "Region"), (batched.DevBuf, "DevBuf"), (batched.HostBuf, "HostBuf")):
            def make_init(orig, label):
                def init(self, *a, **k):
                    _append(alloc_log, "%s\n" % label)
                    return orig(self, *a, **k)
                return init
            owner.__init__ = make_init(owner.__init__, name)

    if os.environ.get("HANDBACK_PROBE"):
        import json
        probe_path = os.environ["HANDBACK_PROBE"]
        hb_at = int(os.environ.get("HANDBACK_AT", "0"))
        hb_sig = getattr(signal, "SIG" + os.environ.get("HANDBACK_SIG", "TERM"))
        hb_how = os.environ.get("HANDBACK_HOW", "call")
        hb = {"lines": 0, "injected": [], "disarm": [], "disarm_raised": [], "replayed": [], "opened": False,
              "latch_after_disarm": None, "handlers_after_disarm": None, "present_sent": False}
        orig_disarm_fn, orig_honour_fn = runlog._Provisional.disarm, runlog.honour_signals
        codes = {orig_disarm_fn.__code__, orig_honour_fn.__code__} | set(
            getattr(f, "__code__") for n, f in vars(runlog._Provisional).items()
            if n not in ("__init__", "commit") and hasattr(f, "__code__"))

        def dump():
            with open(probe_path, "w") as f:
                json.dump(hb, f, default=str)

        def hname(h):
            return getattr(h, "__name__", None) or type(h).__name__

        def local(frame, event, arg):
            if event == "line":
                hb["lines"] += 1
                if hb["lines"] == hb_at:
                    h = signal.getsignal(hb_sig)
                    hb["injected"].append({"line_event": hb_at, "where": "%s:%d" % (frame.f_code.co_name,
                                                                                    frame.f_lineno),
                                           "handler": hname(h), "signal": int(hb_sig)})
                    dump()
                    if hb_how == "kill":
                        os.kill(os.getpid(), hb_sig)
                    elif callable(h):
                        h(hb_sig, frame)
            return local

        def tracer(frame, event, arg):
            if event == "call" and frame.f_code in codes:
                return local
            return None

        def disarm(self):
            sys.settrace(tracer)
            try:
                r = orig_disarm_fn(self)
            except BaseException as e:
                hb["disarm_raised"].append(type(e).__name__)
                hb["latch_after_disarm"] = list(runlog.FAIL_CLOSED.signals)
                hb["handlers_after_disarm"] = [hname(signal.getsignal(s)) for s in (signal.SIGTERM, signal.SIGINT)]
                dump()
                raise
            hb["disarm"].append(list(int(s) for s in r))
            hb["latch_after_disarm"] = list(runlog.FAIL_CLOSED.signals)
            hb["handlers_after_disarm"] = [hname(signal.getsignal(s)) for s in (signal.SIGTERM, signal.SIGINT)]
            dump()
            return r
        runlog._Provisional.disarm = disarm

        def honour(signums):
            hb["replayed"].append(list(int(s) for s in signums))
            dump()
            return orig_honour_fn(signums)
        runlog.honour_signals = honour

        orig_ginit = G.Gpu.__init__

        def ginit(self, *a, **k):
            ok = False
            try:
                r = orig_ginit(self, *a, **k)
                ok = True
                return r
            finally:
                sys.settrace(None)
                hb["opened"] = ok
                dump()
        G.Gpu.__init__ = ginit

        if os.environ.get("HANDBACK_PRESENT") == "1":
            orig_zeros2 = cupy.zeros

            def zeros2(*a, **k):
                arr = orig_zeros2(*a, **k)
                if not hb["present_sent"]:
                    hb["present_sent"] = True
                    os.kill(os.getpid(), hb_sig)
                return arr
            cupy.zeros = zeros2
        dump()

    sys.argv = [module] + args
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
