import json
import os
import runpy
import sys
import time


def main():
    module, args = sys.argv[1], sys.argv[2:]
    from mcl import budget

    default = float(os.environ.get("FAKE_PASS_S", "0"))
    costs = json.loads(os.environ.get("FAKE_PASS_COSTS", "") or "{}")
    setup_s = float(os.environ.get("FAKE_SETUP_S", "0"))
    checks_s = float(os.environ.get("FAKE_CHECKS_S", "0"))
    state = {"extra": 0.0, "setup": False, "checks": False}

    def cost(kind, rep):
        c = costs.get(kind, default)
        if isinstance(c, list):
            c = c[rep] if rep < len(c) else default
        return float(c)

    def clock():
        return time.time() + state["extra"]

    def first_call(what):
        if not state["setup"]:
            state["setup"] = True
            state["extra"] += setup_s
        if what == "admit" and not state["checks"]:
            state["checks"] = True
            state["extra"] += checks_s

    budget.clock = clock
    if not hasattr(budget.Budget, "admit"):
        orig_begin, orig_end = getattr(budget.Budget, "begin"), getattr(budget.Budget, "end")
        ends = {}

        def begin(self):
            first_call("admit")
            return orig_begin(self)

        def end(self, kind, passes_left):
            k = "bulk" if kind.startswith("bulk") else "gather" if kind.startswith("gather") else "launch"
            ends[k] = ends.get(k, 0) + 1
            state["extra"] += cost(k, ends[k] - 1)
            return orig_end(self, kind, passes_left)
        setattr(budget.Budget, "begin", begin)
        setattr(budget.Budget, "end", end)
        sys.argv = [module] + args
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        return

    orig_reserve, orig_admit, orig_done = budget.Budget.reserve, budget.Budget.admit, budget.Budget.done

    def reserve(self, where):
        first_call("reserve")
        return orig_reserve(self, where)

    def admit(self, *a, **k):
        first_call("admit")
        return orig_admit(self, *a, **k)

    def done(self):
        kind, rep = self.units[self.i][:2]
        state["extra"] += cost(kind, rep) / self.pass_size[(kind, rep)]
        return orig_done(self)

    budget.Budget.reserve = reserve
    budget.Budget.admit = admit
    budget.Budget.done = done
    sys.argv = [module] + args
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
