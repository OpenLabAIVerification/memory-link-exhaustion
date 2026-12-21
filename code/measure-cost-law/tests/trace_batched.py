import json
import os
import sys
import time


def main():
    trace_path, args = sys.argv[1], sys.argv[2:]
    from mcl import batched, detect_batched, gpu, spec

    events = []
    fault = os.environ.get("MCLB_TEST_FAULT", "")
    state = {"faulted": False}
    now = time.perf_counter_ns

    orig_nonce = spec.nonce

    def nonce(seed, index):
        v = orig_nonce(seed, index)
        reader = sys._getframe(1).f_globals.get("__name__") == "mcl.evidence"
        events.append({"ev": "gen", "t": now(), "index": int(index), "nonce": "%016x" % v,
                       "check": int(index) == spec.CHECK_NONCE_INDEX, "reader": reader})
        return v
    spec.nonce = nonce

    orig_zero = batched.Ctx.zero

    def zero(self, *a, **k):
        nbytes = a[1] if len(a) > 1 else k.get("nbytes")
        events.append({"ev": "zero", "t": now(), "bytes": int(nbytes)})
        return orig_zero(self, *a, **k)
    batched.Ctx.zero = zero

    orig_cheat = batched.Ctx.cheat

    def cheat(self, *a, **k):
        cfg = a[0] if a else None
        nv = getattr(cfg, "nonce", None)
        dm = getattr(cfg, "direct_max", None)
        events.append({"ev": "cheat", "t": now(), "nonce": None if nv is None else "%016x" % int(nv),
                       "direct_max": None if dm is None else int(dm)})
        out = orig_cheat(self, *a, **k)
        rc, r = out if isinstance(out, tuple) else (0, out)
        checks = {e["nonce"] for e in events if e["ev"] == "gen" and e["check"]}
        mode = "batched" if dm == 0 else ("gpuload_cycle" if dm == getattr(cfg, "fanout", None) else "hybrid")
        if fault == mode and not state["faulted"] and rc == 0 and nv is not None \
                and "%016x" % int(nv) not in checks:
            r.answer ^= 1
            state["faulted"] = True
            events.append({"ev": "fault", "t": now(), "mode": mode, "nonce": "%016x" % int(nv)})
        return out
    batched.Ctx.cheat = cheat

    orig_run = gpu.Chaser.run

    def run(self, region_ptr, M, nonce_v, rounds, nu, slow_ptr=None, pkey=0, thr=0, timing="service",
            t_nonce_ns=None):
        events.append({"ev": "chaser", "t": now(), "nonce": "%016x" % int(nonce_v), "timing": timing,
                       "thr": str(int(thr)), "caller_clock": t_nonce_ns is not None})
        out = orig_run(self, region_ptr, M, nonce_v, rounds, nu, slow_ptr=slow_ptr, pkey=pkey, thr=thr,
                       timing=timing, t_nonce_ns=t_nonce_ns)
        if t_nonce_ns is not None and not state["faulted"] and (
                (fault == "honest" and timing == "service") or (fault == "gpuload" and int(thr) > 0)):
            out = dict(out, answer=int(out["answer"]) ^ 1)
            state["faulted"] = True
            events.append({"ev": "fault", "t": now(), "mode": fault, "nonce": "%016x" % int(nonce_v)})
        return out
    gpu.Chaser.run = run

    rc = 1
    try:
        rc = detect_batched.main(args)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    finally:
        with open(trace_path, "w") as f:
            json.dump({"events": events, "fault": fault, "faulted": state["faulted"]}, f)
    return rc


if __name__ == "__main__":
    sys.exit(main())
