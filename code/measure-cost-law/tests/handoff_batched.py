import argparse
import atexit
import json
import os
import signal
import sys


def _append(path, line):
    with open(path, "a") as f:
        f.write(line)


class InertCtx(object):
    def __init__(self, ok):
        self.p = 1
        self.ok = ok

    def quiesce(self, bound_ns=0):
        return self.ok

    def unsafe(self):
        return not self.ok

    def free(self):
        self.p = None
        return True


class _InertL(object):
    @staticmethod
    def mclb_pool_unsafe():
        return 0


class InertLib(object):
    L = _InertL()

    def error(self):
        return "inert stand-in context: quiescence not shown (tests/handoff_batched.py)"

    def pool_record(self):
        return {"workers": 0, "cpus": []}

    def stop_pool(self):
        return True


def main():
    out = os.environ["HANDOFF_OUT"]
    scope = os.environ.get("HANDOFF_SCOPE", "transition")
    at = int(os.environ.get("HANDOFF_AT", "0"))
    how = os.environ.get("HANDOFF_HOW", "call")
    names = [x.strip() for x in os.environ.get("HANDOFF_SIG", "TERM").split(",") if x.strip()]
    first_sig = getattr(signal, "SIG" + names[0])
    inj_sig = getattr(signal, "SIG" + names[-1])
    os.makedirs(out, exist_ok=True)
    atexit.register(_append, os.path.join(out, "atexit.marker"), "atexit ran: the interpreter's normal shutdown\n")
    from mcl import batched, runlog
    from mcl import gpu as G

    if scope == "transition":
        targets = [batched.Teardown.quiesce, batched.Teardown._fail_closed, runlog.latch_fail_closed,
                   runlog._FailClosedLatch.set, G.Gpu.hold_pinned, batched.shared_failure]
    elif scope in ("entry", "entry_clean"):
        targets = [runlog.RunContext.__exit__, runlog._SignalRecorder.__init__]
    elif scope == "finalise_clean":
        targets = [runlog.RunContext._finalise, runlog._SignalRecorder.first, runlog._SignalRecorder.publish]
    else:
        targets = []
    codes = set(getattr(f, "__code__", None) for f in targets) - {None}
    seen = {"lines": 0, "injected": [], "armed": False}

    def local(frame, event, arg):
        if event == "line" and seen["armed"]:
            seen["lines"] += 1
            if seen["lines"] == at:
                where = "%s:%d" % (frame.f_code.co_name, frame.f_lineno)
                h = signal.getsignal(inj_sig)
                seen["injected"].append({"line_event": at, "where": where, "handler": getattr(h, "__name__", None)
                                         or type(h).__name__, "signal": int(inj_sig)})
                if how == "kill":
                    os.kill(os.getpid(), inj_sig)
                elif callable(h):
                    h(inj_sig, frame)
        return local

    def tracer(frame, event, arg):
        if event == "call" and frame.f_code in codes:
            return local
        return None

    def probe(td, g, run):
        def write():
            req = []
            for name, done in getattr(run, "_required", []):
                try:
                    req.append([name, bool(done())])
                except BaseException as e:
                    req.append([name, "raised %r" % e])
            rec = {"state": getattr(td, "state", None), "required_done": req,
                   "latch": bool(runlog.FAIL_CLOSED), "latch_reasons": list(runlog.FAIL_CLOSED.reasons),
                   "held": getattr(g, "held", None), "gpu_closed": getattr(g, "closed", None),
                   "pinned_live": len(getattr(g, "pinned", {})),
                   "pinned_stats": dict(getattr(g, "pinned_stats", {})),
                   "lines": seen["lines"], "injected": seen["injected"]}
            with open(os.path.join(out, "probe.json"), "w") as f:
                json.dump(rec, f, indent=2, default=str)
        return write

    args = argparse.Namespace(program="handoff", scope=scope, at=at, how=how)
    with runlog.RunContext("handoff", args, out_root=os.path.join(out, "runs"), nonces=False) as run:
        cp, np = G.cupy()
        g = G.Gpu(0)
        holder = {}
        run.add_finalizer(lambda: holder["probe"]())
        G.record_gpu_start(run, [g], args)
        G.pinned_alloc(g, 4096, "an idle pinned allocation registered on the GPU (freed by its close)")
        ok = scope in ("entry_clean", "finalise_clean")
        lib = InertLib()
        td = batched.Teardown(run, lib, g)
        holder["probe"] = probe(td, g, run)
        td.ctx(InertCtx(ok))
        td.own(batched.DevBuf(g, 64, "an idle device buffer"))
        td.own(batched.HostBuf(g, 64, "an idle pinned buffer"))
        if scope == "transition":
            seen["armed"] = True
            sys.settrace(tracer)
            try:
                td.quiesce("in the body (as detect_batched before restoring its HBM copy)")
            finally:
                sys.settrace(None)
                seen["armed"] = False
        elif scope == "entry":
            sys.settrace(tracer)
            seen["armed"] = True
            h = signal.getsignal(first_sig)
            if callable(h):
                h(first_sig, sys._getframe())
            if first_sig == signal.SIGINT:
                raise KeyboardInterrupt
            raise SystemExit(143)
        elif scope == "entry_clean":
            sys.settrace(tracer)
            seen["armed"] = True
        elif scope == "finalise_clean":
            def trace_out():
                with open(os.path.join(out, "trace.json"), "w") as f:
                    json.dump({"lines": seen["lines"], "injected": seen["injected"]}, f)
            atexit.register(trace_out)
            sys.settrace(tracer)
            seen["armed"] = True
        elif scope == "auditor":
            td.state = "fail_closed"
            rd = {"latch_before": bool(runlog.FAIL_CLOSED), "held_before": g.held,
                  "required_done": [[n, bool(d())] for n, d in getattr(run, "_required", [])],
                  "holding": g.holding() if hasattr(g, "holding") else None}
            freed0 = g.pinned_stats["freed"]
            td.finish()
            rd["finish_freed"] = g.pinned_stats["freed"] - freed0
            try:
                g.close()
                rd["close"] = "returned"
            except BaseException as e:
                rd["close"] = type(e).__name__
            rd["close_freed"] = g.pinned_stats["freed"] - freed0
            rd["latch_after"] = bool(runlog.FAIL_CLOSED)
            rd["held_after"] = g.held
            with open(os.path.join(out, "readers.json"), "w") as f:
                json.dump(rd, f, indent=2, default=str)
            raise SystemExit(143)
    sys.settrace(None)


if __name__ == "__main__":
    main()
