import math

MAX_LOSS_FRACTION = 0.05
MIN_VALID = {"chase": 40, "detect": 80, "throughput": 3, "cpu_route": 10, "latency": 10000}
MIN_VALID_BATCHED = {"link": 10, "detect_batched": 80}
MIN_VALID_DB_LARGE = 19
DB_LARGE_CHAINS = 131072


def min_valid(prog, meta=None):
    if prog == "detect_batched" and isinstance(meta, dict) and \
            (meta.get("args") or {}).get("chains") == DB_LARGE_CHAINS:
        return MIN_VALID_DB_LARGE
    return MIN_VALID.get(prog, MIN_VALID_BATCHED.get(prog))


def planned_per_item(prog, meta):
    plan = (meta or {}).get("plan") if isinstance(meta, dict) else None
    if not isinstance(plan, dict):
        return None
    reps = plan.get("reps")
    if not isinstance(reps, int) or isinstance(reps, bool) or reps <= 0:
        return None
    if prog == "latency":
        reads = plan.get("reads")
        if not isinstance(reads, int) or isinstance(reads, bool) or reads <= 0:
            return None
        return reps * reads
    return reps


def needed(prog, planned, meta=None):
    return max(min_valid(prog, meta) or 1, int(math.ceil((1.0 - MAX_LOSS_FRACTION) * planned - 1e-9)))


def is_production(meta):
    camp = (meta or {}).get("campaign") if isinstance(meta, dict) else None
    return isinstance(camp, dict) and bool(camp.get("smoke_job"))


def evaluate(prog, meta, counts, requested=None, production=None):
    if production is None:
        production = is_production(meta)
    if requested is None:
        cov = (meta or {}).get("coverage") if isinstance(meta, dict) else None
        requested = (cov or {}).get("requested") or [] if isinstance(cov, dict) else []
    planned = planned_per_item(prog, meta)
    mv = min_valid(prog, meta)
    rec = {"enforced": bool(production), "max_loss_fraction": MAX_LOSS_FRACTION,
           "min_valid": mv, "planned_per_item": planned, "items": {}, "insufficient": []}
    if mv is None:
        return rec, []
    if planned is None:
        rec["insufficient"].append("the plan's repetitions cannot be read from meta.json")
    else:
        need = needed(prog, planned, meta)
        rec["needed_per_item"] = need
        for lab in requested:
            valid = int(counts.get(lab, 0) or 0)
            rec["items"][lab] = {"planned": planned, "valid": valid, "lost": max(planned - valid, 0)}
            if valid < need:
                rec["insufficient"].append("%s: %d valid of %d planned (need >= %d)" % (lab, valid, planned, need))
    probs = []
    if production and rec["insufficient"]:
        probs.append("insufficient support (>= max(%d, %d%% of planned) valid samples per item): %s"
                     % (mv, int(round(100 * (1 - MAX_LOSS_FRACTION))), "; ".join(rec["insufficient"][:6])))
    return rec, probs
