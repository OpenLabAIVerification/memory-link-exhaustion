import atexit
import ctypes
import os
import runpy
import sys


def main():
    how, module, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    if how not in ("return-path", "pthread"):
        raise SystemExit("HOW must be return-path or pthread")
    from mcl import batched

    state = {"lib": None, "started": "-"}

    def report():
        lib = state["lib"]
        size = lib.L.mclb_pool_size() if lib is not None else "-"
        sys.stdout.write("POOLFAIL pool_size_at_exit=%s started_by_c=%s\n" % (size, state["started"]))
        sys.stdout.flush()
    atexit.register(report)

    orig_start = batched.Lib.start_pool

    def start_pool(self, cpus):
        state["lib"] = self
        if how == "pthread":
            return orig_start(self, cpus)
        orig_start(self, cpus)
        state["started"] = self.L.mclb_pool_size()
        raise RuntimeError("mclb_pool_start failed: an error injected on the return path after the pool started "
                           "(%d workers)" % state["started"])
    batched.Lib.start_pool = start_pool

    if how == "pthread":
        work = os.environ["POOLFAIL_DIR"]
        cc = os.path.join(work, "cc-hooks")
        with open(cc, "w") as f:
            f.write('#!/bin/sh\nexec cc -DMCLB_TEST_HOOKS "$@"\n')
        os.chmod(cc, 0o755)
        os.environ["CC"] = cc
        orig_load = batched.load

        def load(run=None, build_root=None):
            lib = orig_load(run, os.path.join(work, "build"))
            ctypes.c_int.in_dll(lib.L, "mclb_test_fail_create_at").value = 1
            return lib
        batched.load = load

    sys.argv = [module] + args
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
