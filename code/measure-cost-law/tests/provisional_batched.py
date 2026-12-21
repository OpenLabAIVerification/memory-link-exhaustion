import json
import os
import signal
import sys

sys.path.insert(0, os.getcwd())


def main():
    import cupy as cp
    from mcl import gpu as G, runlog
    events, st = [], {"handler_ran": False, "term_sent": False}

    def pre_latch_handler(signum, frame):
        st["handler_ran"] = True
        events.append(["handler", bool(runlog.FAIL_CLOSED)])
    signal.signal(signal.SIGTERM, pre_latch_handler)

    orig_zeros, orig_sync = cp.zeros, cp.Stream.synchronize

    def zeros(*a, **k):
        events.append(["work", bool(runlog.FAIL_CLOSED)])
        arr = orig_zeros(*a, **k)
        if os.environ.get("PROV_TERM") == "1" and not st["term_sent"]:
            st["term_sent"] = True
            os.kill(os.getpid(), signal.SIGTERM)
        return arr

    def sync(self):
        events.append(["sync", bool(runlog.FAIL_CLOSED)])
        if os.environ.get("PROV_SYNC_FAIL") == "1" and not st.get("failed"):
            st["failed"] = True
            raise RuntimeError("cudaErrorLaunchFailure (injected: the first stream synchronisation)")
        return orig_sync(self)
    cp.zeros, cp.Stream.synchronize = zeros, sync

    raised = None
    g = None
    try:
        g = G.Gpu(0)
    except BaseException as e:
        raised = "%s: %s" % (type(e).__name__, e)
    events.append(["after", bool(runlog.FAIL_CLOSED)])
    out = {"events": events, "handler_ran": st["handler_ran"], "raised": raised,
           "latched": bool(runlog.FAIL_CLOSED), "reasons": list(runlog.FAIL_CLOSED.reasons),
           "signals_recorded": list(runlog.FAIL_CLOSED.signals), "held": len(runlog.FAIL_CLOSED._held),
           "handler_is_pre_latch": signal.getsignal(signal.SIGTERM) is pre_latch_handler}
    with open(os.environ["PROV_OUT"], "w") as f:
        json.dump(out, f)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
