import contextlib
import io
import os
import random
import sys
import zlib
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)
from mcl import budget, detect_batched as db, link, time_estimate as te, unit_cost

DEADLINE, SETUP, REGION = 3600.0, 56.0, 2.147
SEEDS = range(100)
RESULTS = os.path.join(CODE, "..", "..", "experiments", "measure-cost-law", "results", "20261129")
_INP = {}


def inp(results=None):
    r = results or RESULTS
    if r not in _INP:
        _INP[r] = te.inputs(r)
    return _INP[r]


class R(object):
    meta = {}


def link_units(seed):
    a = link.build_parser().parse_args(["--order-seed", str(seed)])
    _, gi, bi = link.plan_of(a)
    bsch, gsch = link.schedule(a, gi, bi)
    order = link.execution_order(bsch, gsch)
    units = link.budget_units(order, bsch, gsch)
    last_bulk = max(i for i, x in enumerate(order) if x[0] == "bulk")
    return a, units, last_bulk


def detect_units(seed):
    a = db.build_parser().parse_args(["--chains", "131072", "--rounds", "64", "--fanout", "64", "--reps", "20",
                                      "--warmup", "1", "--order-seed", str(seed)])
    sched = db.schedule(a, db.items_of(a))
    units = [("launch", rep, tuple(it), unit_cost.detect_estimate(it[0], it[1], it[2], 131072, 64, 64, 64))
             for rep, order in enumerate(sched) for it in order]
    return a, units


def p_of(key):
    return float(key[1]) if key[0] != "honest" else 0.0


def model_link(scn, results=None):
    i = inp(results)
    hbm, B, Bh = te.hbm_pass_Bps(i, scn), te.link_Bps(i, scn), te.host_pass_Bps(i, scn)
    fixed = te._end("fixed_s", scn)

    def cost(key):
        if key[0] == "bulk":
            _, d, z, s = key
            return (3 * z / hbm + z / B) if d == "h2d" else (z / hbm + 3 * z / Bh + z / B)
        _, b, n, t, c, s = key
        wk = 1 if n <= te.MIN_PIECE else (te.ALL_WORKERS if t == 0 else min(t, te.ALL_WORKERS))
        return n / te.gather_rate(i, b, wk, scn) + n * b / B + n * b / hbm + (n / 64.0) * b / Bh + fixed
    return cost


def lognormal(base, sigma, salt):
    rng = {}

    def cost(key):
        if key not in rng:
            rng[key] = random.Random(zlib.crc32(("%s|%s" % (salt, key)).encode())).lognormvariate(0.0, sigma)
        return base(key) * rng[key]
    return cost


LINK_SHAPES = {
    "model high (time_estimate's per-item cost at the high scenario)": lambda: model_link("high"),
    "model sunday_rates": lambda: model_link("sunday_rates"),
    "bulk x3, gather x0.5 of the offline shape": lambda: (
        lambda key: unit_cost.link_estimate(key) * (3.0 if key[0] == "bulk" else 0.5)),
    "offline shape x lognormal(sigma 0.5) per item": lambda: lognormal(unit_cost.link_estimate, 0.5, 1),
    "bulk ~ bytes^2 (expensive large transfers), gather uniform": lambda: (
        lambda key: (key[2] / 1e9) ** 2 + 0.05 if key[0] == "bulk" else 0.03),
    "uniform per pass: bulk 285 s / gather 90 s per repetition": lambda: (
        lambda key: 285.0 / 24 if key[0] == "bulk" else 90.0 / 378),
}
DETECT_SHAPES = {
    "0.2 + 150p batched/hybrid, 0.2 + 10p others (worked example)": lambda: (
        lambda key: 0.2 + (150 if key[0] in ("batched", "hybrid") else 10) * p_of(key)),
    "0.05 + 300p batched/hybrid, 0.05 + 20p others (cheap low p)": lambda: (
        lambda key: 0.05 + (300 if key[0] in ("batched", "hybrid") else 20) * p_of(key)),
    "uniform 1 s": lambda: (lambda key: 1.0),
    "offline shape x lognormal(sigma 0.5) per item": lambda: lognormal(
        lambda key: unit_cost.detect_estimate(key[0], key[1], key[2], 131072, 64, 64, 64), 0.5, 2),
    "gpuload cheap, batched 20x more per p": lambda: (
        lambda key: 0.1 + (200 if key[0] == "batched" else (40 if key[0] == "hybrid" else 2)) * p_of(key)),
}
AVAIL = DEADLINE - budget.MARGIN_S
SCALES = (("fits (true total %.0f s)" % (0.62 * DEADLINE), 0.62 * DEADLINE),
          ("fits (true total %.0f s)" % (0.90 * AVAIL), 0.90 * AVAIL),
          ("too long (true total %.0f s)" % (1.05 * AVAIL), 1.05 * AVAIL),
          ("too long (true total %.0f s)" % (1.25 * AVAIL), 1.25 * AVAIL))
RULES = ("offline weights", "weight 1")


def simulate(units, cost, scale, last_bulk=None, weight_one=False):
    costs = [cost(u[2]) * scale for u in units]
    t = {"now": 1.0e9}
    with mock.patch.object(budget, "clock", lambda: t["now"]):
        bud = budget.Budget(R(), environ={"MCL_DEADLINE_UNIX": str(int(1.0e9 + DEADLINE))})
        t["now"] += SETUP
        plan = [(u[0], u[1], u[2], 1.0) for u in units] if weight_one else units
        after = {last_bulk: link.region_check_estimate(link.build_parser().parse_args([]))} \
            if last_bulk is not None else None
        bud.plan(plan, after=None if weight_one else after)
        true_rem = [0.0] * (len(units) + 1)
        for i in range(len(units) - 1, -1, -1):
            true_rem[i] = true_rem[i + 1] + costs[i] + (REGION if i == last_bulk else 0.0)
        worst = 0.0
        for i, u in enumerate(units):
            pr = bud.projection()[0]
            if i > 0 and true_rem[i] > 0:
                worst = max(worst, pr / true_rem[i])
            if bud.admit(u[0], u[1], u[2]):
                return True, i, t["now"] - 1.0e9, worst
            t["now"] += costs[i]
            bud.done()
            if i == last_bulk:
                t["now"] += REGION
    return False, len(units), t["now"] - 1.0e9, worst


def scale_for(units, cost, last_bulk, total_target):
    base = sum(cost(u[2]) for u in units)
    return (total_target - SETUP - (REGION if last_bulk is not None else 0.0)) / base


def cell(make_units, mk, target, rule, seeds=SEEDS):
    false_stops = late = stops = 0
    worst = 0.0
    stop_clock = []
    fit = target <= AVAIL
    for seed in seeds:
        got = make_units(seed)
        units = got[1]
        lb = got[2] if len(got) > 2 else None
        cost = mk()
        sc = scale_for(units, cost, lb, target)
        with contextlib.redirect_stdout(io.StringIO()):
            stopped, idx, end, w = simulate(units, cost, sc, lb, weight_one=rule.startswith("weight 1"))
        worst = max(worst, w)
        stops += stopped
        if fit and stopped:
            false_stops += 1
        if not fit:
            if (not stopped) or end > AVAIL + 1e-6:
                late += 1
            stop_clock.append(end)
    return {"stops": stops, "false_stops": false_stops, "late": late, "latest_stop": max(stop_clock) if stop_clock else None,
            "worst": worst, "fit": fit, "n": len(list(seeds))}


def line(sname, label, rule, c):
    return "%-62s | %-28s | %-27s | stopped %3d/%d | %s | max projection/true remaining %.2f" % (
        sname[:62], label, rule, c["stops"], c["n"],
        ("FALSE STOPS %d" % c["false_stops"]) if c["fit"] else (
            "LATE STOPS %d (latest stop at %.0f s of %.0f s)" % (c["late"], c["latest_stop"], AVAIL)), c["worst"])


def run(name, make_units, shapes):
    print("=== %s" % name)
    for sname, mk in shapes.items():
        for label, target in SCALES:
            for rule in RULES:
                print(line(sname, label, rule, cell(make_units, mk, target, rule)))
                sys.stdout.flush()


def main():
    if len(sys.argv) > 1:
        global RESULTS
        RESULTS = sys.argv[1]
    run("link (production plan, 24 bulk + 378 gathered units x 12 repetitions)", link_units, LINK_SHAPES)
    run("detect_batched LARGE plan (546 launches)", detect_units, DETECT_SHAPES)


if __name__ == "__main__":
    main()
