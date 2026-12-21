"""time_estimate: the wall time of the batched route's jobs against their time limits, as a range.

Reads the tables of earlier runs (detect.csv, chase.csv, throughput.csv) and prices the work of each job under three
named scenarios. An estimate, not a measurement and not an upper bound; the stop budget of mcl/budget.py protects a
job whose real time is longer.

Example:  python -m mcl.time_estimate --results RESULTS_DIR [--json]
"""
import argparse
import csv
import json
import math
import os
import re
import sys

MIN_MARGIN = 2.0
ALL_WORKERS = 31
MIN_PIECE = 64
O_C = 0.053 + 0.038 + 0.013 + 0.005
O_P = 0.053 + 0.005
T_SPEC = {8: 0.025, 16: 0.047}
SPEC_CHAINS_PER_P = 15
PESSIMISTIC_Bps = 2e9
HBM_SAFETY_FACTOR = 10.0
ASSUMED = {
    "link_Bps_low": 25e9,
    "host_pass_Bps_low": 20e9,
    "hbm_pass_Bps_sunday_rates": 100e9,
    "pessimistic_Bps": PESSIMISTIC_Bps,
    "C_CYCLE_s": (50e-6, 200e-6),
    "T_PLACE_64_s": (0.025, 0.100),
    "host_factor": (1.0, 2.0),
    "fixed_s": (1e-3, 2e-3),
    "per_index_s": (0.0, 10e-9),
    "module_s": (0.0, 10.0),
}
ENDS = ("low", "high")
SCENARIOS = ("low", "sunday_rates", "high")
SCENARIO_NOTE = {
    "low": "every assumed interval at its LOW end",
    "sunday_rates": ("the HIGH end of every assumption except the rates: link copies at the 29 November runs' best host-route rate "
                     "(R_host), passes over host memory through the mapped pointer at that route's 64 B rate "
                     "(R_host_64), passes over GPU memory at 100 GB/s. The 29 November runs' mapped "
                     "random-read throughput is not a measured lower bound on these copies, fills or checks"),
    "high": ("PESSIMISTIC, the high end of the range: the HIGH end of every assumption, and every host/link copy, "
             "every pass over host memory through the mapped pointer and every pass over GPU memory at 2 GB/s "
             "(assumed, not measured); its margin is the one judged"),
}


def _side(scenario):
    return "low" if scenario == "low" else "high"


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _ts(run_id):
    m = re.search(r"-(\d{8})T(\d{2})(\d{2})(\d{2})-", run_id)
    return int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4)) if m else None


def inputs(results):
    det = _rows(os.path.join(results, "detect.csv"))
    chase = _rows(os.path.join(results, "chase.csv"))
    thr = _rows(os.path.join(results, "throughput.csv"))
    out = {"H": {}, "G": {}, "R_zc": {}, "R_cpu": {}, "R_cpu_by_offered": {}, "R_hbm_Bps": 0.0, "R_host_Bps": 0.0,
           "R_host_64_Bps": 0.0, "R_peer": {}, "T_run": 0.0, "sources": {},
           "L": {}, "R_hbm_by_line_Bps": {}, "R_hbm_floor_Bps": 0.0, "R_hbm_floor_line_bytes": None}
    for r in det:
        try:
            out["L"].setdefault((int(r["line_bytes"]), r["p"]), int(float(r["slow_lines_L"])))
        except (KeyError, ValueError):
            pass
    for r in det:
        if r["mode"] != "warp" or r["timing"] != "response":
            continue
        b, nu, c = int(r["line_bytes"]), int(r["fanout"]), int(r["chains"])
        out["G"][(b, c, nu, r["p"])] = float(r["median_ms"]) / 1e3
        if r["p"] == "0":
            out["H"][(b, c, nu)] = float(r["median_ms"]) / 1e3
        if float(r["p"]) >= 0.01 and float(r["extra_ms"]) > 0:
            rate = float(r["slow_reads_median"]) / (float(r["extra_ms"]) / 1e3)
            out["R_zc"][b] = min(out["R_zc"].get(b, rate), rate)
    for r in chase:
        if r["mode"] == "warp" and r["timing"] == "response" and r["rounds"] == "64":
            out["H"].setdefault((int(r["line_bytes"]), int(r["chains"]), int(r["fanout"])), float(r["median_ms"]) / 1e3)
    for r in thr:
        if r["route"] == "cpu":
            out["R_cpu_by_offered"][(int(r["line_bytes"]), int(r["offered_parallelism"]))] = \
                float(r["median_lines_per_s"])
            if r["offered_parallelism"] == "32":
                out["R_cpu"][int(r["line_bytes"])] = float(r["median_lines_per_s"])
        elif r["route"] == "peer":
            out["R_peer"][int(r["line_bytes"])] = max(out["R_peer"].get(int(r["line_bytes"]), 0.0),
                                                      float(r["median_lines_per_s"]))
        elif r["route"] == "hbm":
            out["R_hbm_Bps"] = max(out["R_hbm_Bps"], float(r["median_logical_bytes_per_s"]))
            lb = int(r["line_bytes"])
            out["R_hbm_by_line_Bps"][lb] = max(out["R_hbm_by_line_Bps"].get(lb, 0.0),
                                               float(r["median_logical_bytes_per_s"]))
        elif r["route"] == "host":
            out["R_host_Bps"] = max(out["R_host_Bps"], float(r["median_logical_bytes_per_s"]))
            if r["line_bytes"] == "64":
                out["R_host_64_Bps"] = max(out["R_host_64_Bps"], float(r["median_logical_bytes_per_s"]))
    by_job = {}
    for r in det:
        by_job.setdefault(r["job"], set()).add(r["run_id"])
    for job, ids in by_job.items():
        ts = sorted(t for t in (_ts(x) for x in ids) if t is not None)
        for a, b in zip(ts, ts[1:]):
            out["T_run"] = max(out["T_run"], float(b - a))
    if out["R_hbm_by_line_Bps"]:
        out["R_hbm_floor_line_bytes"] = min(out["R_hbm_by_line_Bps"], key=lambda k: out["R_hbm_by_line_Bps"][k])
        out["R_hbm_floor_Bps"] = out["R_hbm_by_line_Bps"][out["R_hbm_floor_line_bytes"]]
    out["sources"] = {"detect.csv": len(det), "chase.csv": len(chase), "throughput.csv": len(thr)}
    return out


def _end(name, end):
    v = ASSUMED[name]
    return v[ENDS.index(_side(end))]


def link_Bps(inp, end):
    if end == "low":
        return ASSUMED["link_Bps_low"]
    if end == "sunday_rates":
        return inp["R_host_Bps"] or PESSIMISTIC_Bps
    return PESSIMISTIC_Bps


def host_pass_Bps(inp, end):
    if end == "low":
        return ASSUMED["host_pass_Bps_low"]
    if end == "sunday_rates":
        return inp["R_host_64_Bps"] or PESSIMISTIC_Bps
    return PESSIMISTIC_Bps


def hbm_floor(inp):
    floor = inp.get("R_hbm_floor_Bps") or 0.0
    if floor <= 0:
        return {"Bps": PESSIMISTIC_Bps, "source": "no route-hbm rows in throughput.csv: the assumed pessimistic rate",
                "floor_Bps": None, "factor": None}
    return {"Bps": floor / HBM_SAFETY_FACTOR, "floor_Bps": floor, "factor": HBM_SAFETY_FACTOR,
            "source": ("the 29 November runs' lowest saturated GPU-memory rate (throughput.csv, route hbm, line size %s B: %.4g B/s, "
                       "the best offered parallelism of the line size with the lowest best) / %g (safety factor)" % (
                           inp.get("R_hbm_floor_line_bytes"), floor, HBM_SAFETY_FACTOR))}


def hbm_pass_Bps(inp, end):
    if end == "low":
        return inp["R_hbm_Bps"] if inp["R_hbm_Bps"] > 0 else ASSUMED["hbm_pass_Bps_sunday_rates"]
    if end == "sunday_rates":
        return ASSUMED["hbm_pass_Bps_sunday_rates"]
    return hbm_floor(inp)["Bps"]


def rates(inp, end):
    out = {"link_copy_Bps": link_Bps(inp, end), "mapped_host_pass_Bps": host_pass_Bps(inp, end),
           "gpu_memory_pass_Bps": hbm_pass_Bps(inp, end)}
    out["gpu_memory_pass_source"] = {
        "low": "the 29 November runs' best GPU-memory rate (throughput.csv, route hbm, best row)",
        "sunday_rates": "an assumed 100 GB/s (the sunday_rates scenario's)",
        "high": hbm_floor(inp)["source"]}[end]
    return out


def per_worker(inp, b, end):
    offered = {p: v for (bb, p), v in inp["R_cpu_by_offered"].items() if bb == b}
    if not offered:
        offered = {32: min(inp["R_cpu"].values())}
    if _side(end) == "high":
        return offered.get(32, min(offered.values())) / 32.0
    return max(offered.values()) / 32.0


def gather_rate(inp, b, workers, end):
    cap = max(v for (bb, _), v in inp["R_cpu_by_offered"].items() if bb == b) if any(
        bb == b for (bb, _) in inp["R_cpu_by_offered"]) else inp["R_cpu"][b]
    return min(max(workers, 1) * per_worker(inp, b, end), cap)


def batch_workers(n):
    return 1 if n <= MIN_PIECE else min(ALL_WORKERS, int(math.ceil(n / float(MIN_PIECE))))


def production_args(b, chains, nu, reps, warmup, rounds=64):
    from . import detect_batched as db
    return db.build_parser().parse_args(["--line-bytes", str(b), "--chains", str(chains), "--rounds", str(rounds),
                                         "--fanout", str(nu), "--reps", str(reps), "--warmup", str(warmup)])


def placement_plan(inp, a):
    from . import detect_batched as db, params, spec
    b = a.line_bytes
    M = params.lines_in(a.size, b)
    check_ps = list(a.p) if "0" in a.p else ["0"] + list(a.p)
    launch_ps = [("0" if mode == "honest" else ps) for order in db.schedule(a, db.items_of(a))
                 for (mode, ps, _t) in order]

    def thr(ps):
        return 0 if ps == "0" else spec.threshold(ps)

    def lines(ps):
        if ps == "0":
            return 0
        got = inp["L"].get((b, ps))
        return got if got is not None else int(round(M * float(ps)))

    estimated = sorted(set(ps for ps in check_ps + launch_ps if ps != "0" and (b, ps) not in inp["L"]))
    seq = ["0"] + check_ps + launch_ps + ["0"]
    seg_of = (["check"] * len(check_ps)) + (["timed"] * len(launch_ps)) + ["final"]
    out = {s: {"launches": 0, "lines_written": 0, "bytes_written": 0} for s in ("check", "timed", "final")}
    for (x, y), seg in zip(zip(seq, seq[1:]), seg_of):
        if thr(x) != thr(y):
            out[seg]["launches"] += 1
            n = abs(lines(y) - lines(x))
            out[seg]["lines_written"] += n
            out[seg]["bytes_written"] += n * b
    out["readback"] = {"passes": len(check_ps), "bytes": len(check_ps) * M * b}
    out["total_bytes_written"] = sum(out[s]["bytes_written"] for s in ("check", "timed", "final"))
    out["check_ps"], out["launches"], out["slow_lines_estimated_for"] = check_ps, len(launch_ps), estimated
    out["order_seed"] = a.order_seed
    return out


def detect_batched_run(inp, b, chains, nu, reps, warmup, end, rounds=64,
                       ps=("0", "0.001", "0.003", "0.01", "0.03", "0.1"),
                       modes=("batched", "hybrid", "gpuload", "gpuload_cycle"), size=60 << 30):
    H = inp["H"][(b, chains, nu)]
    K = chains * rounds * nu
    r_zc = inp["R_zc"][b]
    scale = chains / 131072.0
    M = size // b
    W = b // 8
    hf = _end("host_factor", end)
    B = link_Bps(inp, end)
    c_cycle = _end("C_CYCLE_s", end)
    t_place = _end("T_PLACE_64_s", end) * (M / float((60 << 30) // 64))
    fixed = _end("fixed_s", end)

    def G(p):
        meas = inp["G"].get((b, chains, nu, p))
        return meas if meas is not None else H + K * float(p) / r_zc

    def Bt(p):
        if float(p) <= 0:
            return H + c_cycle
        n = chains * nu * float(p)
        per_line = max(1.0 / gather_rate(inp, b, batch_workers(n), end), 1.0 / r_zc) + b / B
        return H + (rounds + 1) * c_cycle + K * float(p) * per_line

    per_rep = 2 * (H + H + O_P * scale * hf + fixed)
    for m in modes:
        for p in ps:
            timed = Bt(p) if m in ("batched", "hybrid") else G(p)
            host = (O_C if m in ("batched", "hybrid", "gpuload_cycle") else O_P) * scale * hf + fixed
            per_rep += timed + G(p) + host
    t_spec = T_SPEC[W] * (rounds * nu) / 4096.0 * hf
    check = 0.0
    for p in ps:
        check += 2 * G(p) + SPEC_CHAINS_PER_P * t_spec
        for m in modes:
            if m in ("batched", "hybrid"):
                check += Bt(p) + O_C * scale * hf
            elif m == "gpuload_cycle":
                check += G(p) + O_C * scale * hf
    a = production_args(b, chains, nu, reps, warmup, rounds)
    a.p, a.modes, a.size = list(ps), list(modes), size
    plan = placement_plan(inp, a)
    hbm = hbm_pass_Bps(inp, end)

    def placed(seg):
        return plan[seg]["launches"] * t_place + plan[seg]["bytes_written"] / hbm
    readback = plan["readback"]["bytes"] / hbm
    place_check, place_timed, place_final = placed("check"), placed("timed"), placed("final")
    check += place_check + readback
    per_rep_all = per_rep + place_timed / float(reps + warmup)
    total = inp["T_run"] + check + (reps + warmup) * per_rep + place_timed + place_final
    return {"line_bytes": b, "chains": chains, "fanout": nu, "reps": reps, "warmup": warmup,
            "per_rep_s": per_rep_all, "check_s": check, "fixed_s": inp["T_run"], "estimate_s": total,
            "gpu_memory_Bps": hbm,
            "passes": {"placement_launches": {s: plan[s]["launches"] for s in ("check", "timed", "final")},
                       "bytes_written": {s: plan[s]["bytes_written"] for s in ("check", "timed", "final")},
                       "total_bytes_written": plan["total_bytes_written"],
                       "readback_passes": plan["readback"]["passes"], "readback_bytes": plan["readback"]["bytes"],
                       "s_placement_check": place_check, "s_placement_timed": place_timed,
                       "s_placement_final": place_final, "s_readback": readback,
                       "writes_alone_at_2GBps_s": plan["total_bytes_written"] / PESSIMISTIC_Bps,
                       "readback_alone_at_2GBps_s": plan["readback"]["bytes"] / PESSIMISTIC_Bps,
                       "order_seed": plan["order_seed"], "slow_lines_estimated_for": plan["slow_lines_estimated_for"],
                       "launches": plan["launches"]}}


def link_run(inp, end, size=60 << 30):
    from . import link
    a = link.build_parser().parse_args([])
    B = link_Bps(inp, end)
    Bh = host_pass_Bps(inp, end)
    hbm = hbm_pass_Bps(inp, end)
    fixed = _end("fixed_s", end)
    per_index = _end("per_index_s", end)
    per = 0.0
    gather = {}
    for b in a.line_sizes:
        for n in a.lines:
            for t in a.threads:
                w = 1 if n <= MIN_PIECE else (ALL_WORKERS if t == 0 else min(t, ALL_WORKERS))
                t_gather = n / gather_rate(inp, b, w, end)
                t_copy = n * b / B
                t_deliv = max(t_gather, t_copy) if end == "low" else t_gather + t_copy
                t_verify = n * b / hbm + (n / 64.0) * b / Bh
                one = t_deliv + t_verify + n * per_index + fixed
                k = len(a.chunk_bytes) * len(a.streams)
                gather["%d B, threads %d" % (b, t)] = gather.get("%d B, threads %d" % (b, t), 0.0) + k * one
                per += k * one
    bulk = 0.0
    for z in a.bulk_sizes:
        for s in a.bulk_streams:
            bulk += 3 * z / hbm + z / B
            bulk += z / hbm + 3 * z / Bh + z / B
    per += bulk
    after = max(a.bulk_sizes) / Bh
    modules = 2 * _end("module_s", end)
    total = inp["T_run"] + modules + after + (a.reps + a.warmup) * per
    return {"per_rep_s": per, "bulk_per_rep_s": bulk, "gather_per_rep_s": gather, "fixed_s": inp["T_run"] + modules,
            "estimate_s": total, "reps": a.reps, "warmup": a.warmup}


PEER_PS = ("0", "0.001", "0.003", "0.01", "0.03", "0.1", "0.2", "0.3", "0.5", "0.9")


def detect_peer_run(inp, b, nu, end, chains=1024, rounds=64, reps=100, warmup=3, ps=PEER_PS, size=60 << 30):
    H = inp["H"][(b, chains, nu)]
    K = chains * rounds * nu
    hf = _end("host_factor", end)
    fixed = _end("fixed_s", end)
    scale = chains / 131072.0
    r_peer = inp.get("R_peer", {}).get(b) or inp["R_zc"][b]
    r_zc = inp["R_zc"][b]

    def G(p):
        if end == "low":
            return H
        return H + K * float(p) / (r_peer if end == "sunday_rates" else r_zc)

    per_launch_host = O_P * scale * hf + fixed
    per_rep = sum(2 * (G(p) + per_launch_host) for p in ps)
    t_spec = T_SPEC[b // 8] * (rounds * nu) / 4096.0 * hf
    check = sum(G(p) + 5 * t_spec for p in ps)
    total = inp["T_run"] + check + (reps + warmup) * per_rep
    fills = 2 * size / PESSIMISTIC_Bps
    return {"line_bytes": b, "chains": chains, "fanout": nu, "reps": reps, "warmup": warmup, "per_rep_s": per_rep,
            "check_s": check, "fixed_s": inp["T_run"], "estimate_s": total, "fills_at_pessimistic_s": fills,
            "slow_rate_input": {"low": None, "sunday_rates": r_peer, "high": r_zc}[end],
            "slow_rate_input_is": {"low": "none (the slow reads are assumed fully overlapped: extra time 0)",
                                   "sunday_rates": ("R_peer: the peer route's best observed rate at this line size in "
                                                    "the 29 November runs' throughput.csv" if inp.get("R_peer", {}).get(b) else
                                                    "R_zc (no peer rate in the 29 November runs' tables: the host route's slowest "
                                                    "implied rate)"),
                                   "high": "R_zc: the HOST route's slowest implied rate at this line size (detect.csv, "
                                           "p >= 0.01): the peer route assumed no faster than the host route was; NOT "
                                           "a peer rate"}[end]}


PEER_SCENARIO_LABEL = (
    "detect_peer's scenarios are MODEL OUTPUTS with their own inputs, not the host route's and not a measurement (no peer "
    "run exists yet): low = the peer reads fully overlapped (extra time 0); sunday_rates = K p / R_peer with R_peer the "
    "peer route's best observed rate at that line size in the 29 November runs' throughput.csv (the line-size inputs are in "
    "'R_peer_lines_per_s'); high = K p / R_zc with R_zc the HOST route's slowest implied rate (the peer assumed no "
    "faster than the host route was). The fixed cost of a variant is T_run, the 29 November runs' start-to-start gap between detect "
    "runs (36 s: a start-up WITH a 60 GiB pinned mirror), standing for the start-up, the two 60 GiB region fills and the "
    "checks together; it is not a measured bound for this job. The 'priced_fills' sensitivity charges the two 60 GiB fills "
    "of each variant at the pessimistic 2 GB/s in place of T_run. The margin printed for the high end is the model's, "
    "never a measured or guaranteed one; the first use of the job records its real setup, check and launch times")


def jobs(inp):
    from . import detect_batched as db
    L = db.LARGE
    out = {}
    out["detect_peer"] = {}
    for end in SCENARIOS:
        runs = [detect_peer_run(inp, b, nu, end) for b in (64, 128) for nu in (64, 8)]
        out["detect_peer"][end] = {"runs": runs, "estimate_s": sum(r["estimate_s"] for r in runs),
                                   "rates": rates(inp, end), "label": PEER_SCENARIO_LABEL,
                                   "R_peer_lines_per_s": dict(inp.get("R_peer") or {}),
                                   "R_zc_lines_per_s": dict(inp["R_zc"])}
        out["detect_peer"][end]["priced_fills_estimate_s"] = sum(
            r["estimate_s"] - r["fixed_s"] + r["fills_at_pessimistic_s"] for r in runs)
    for b in (64, 128):
        name = "detect_batched_%d" % b
        out[name] = {}
        for end in SCENARIOS:
            runs = [detect_batched_run(inp, b, 1024, 64, 100, 3, end), detect_batched_run(inp, b, 1024, 8, 100, 3, end),
                    detect_batched_run(inp, b, L["chains"], L["fanout"], L["reps"], L["warmup"], end,
                                       rounds=L["rounds"])]
            out[name][end] = {"runs": runs, "estimate_s": sum(r["estimate_s"] for r in runs), "rates": rates(inp, end)}
    out["link"] = {end: {"runs": [link_run(inp, end)], "estimate_s": link_run(inp, end)["estimate_s"],
                         "rates": rates(inp, end)} for end in SCENARIOS}
    return out


def limits(slurm_dir):
    out = {}
    for job in ("link", "detect_batched_64", "detect_batched_128", "detect_peer"):
        with open(os.path.join(slurm_dir, job + ".sbatch")) as f:
            m = re.search(r"^#SBATCH --time=(\d+):(\d+):(\d+)$", f.read(), re.M)
        out[job] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mcl.time_estimate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="the 29 November runs' results directory (detect.csv, chase.csv, "
                                                    "throughput.csv)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    inp = inputs(a.results)
    js = jobs(inp)
    lim = limits(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "slurm"))
    rep = {"inputs": {"H_s": {"%d B, %d chains, fan-out %d" % k: v for k, v in sorted(inp["H"].items())},
                      "R_zc_lines_per_s": inp["R_zc"], "R_cpu_lines_per_s_at_offered_32": inp["R_cpu"],
                      "R_cpu_lines_per_s": {"%d B, offered %d" % k: v for k, v in
                                            sorted(inp["R_cpu_by_offered"].items())},
                      "R_hbm_Bps": inp["R_hbm_Bps"], "R_host_Bps": inp["R_host_Bps"],
                      "R_hbm_floor_Bps": inp.get("R_hbm_floor_Bps"),
                      "R_hbm_floor_line_bytes": inp.get("R_hbm_floor_line_bytes"),
                      "HBM_SAFETY_FACTOR": HBM_SAFETY_FACTOR,
                      "R_host_64_Bps": inp["R_host_64_Bps"], "T_run_s": inp["T_run"], "sources": inp["sources"]},
           "assumed": dict(ASSUMED, O_C_s=O_C, O_P_s=O_P, T_SPEC_s=T_SPEC, SPEC_CHAINS_PER_P=SPEC_CHAINS_PER_P,
                           ALL_WORKERS=ALL_WORKERS, MIN_MARGIN=MIN_MARGIN),
           "scenarios": SCENARIO_NOTE, "jobs": {}}
    ok = True
    for job, j in sorted(js.items()):
        lo, sr, hi = (j[s]["estimate_s"] for s in SCENARIOS)
        margin = lim[job] / hi
        ok = ok and margin >= MIN_MARGIN
        rep["jobs"][job] = {"low": j["low"], "sunday_rates": j["sunday_rates"], "high": j["high"],
                            "low_s": lo, "sunday_rates_s": sr, "high_s": hi, "limit_s": lim[job],
                            "estimate_s": hi, "runs": j["high"]["runs"], "margin": margin,
                            "fits": margin >= MIN_MARGIN, "meets_min_margin": margin >= MIN_MARGIN,
                            "sunday_rates_margin": lim[job] / sr, "sunday_rates_fits": lim[job] / sr >= MIN_MARGIN,
                            "margin_at_low": lim[job] / lo, "high_scenario": "pessimistic (SCENARIO_NOTE['high'])"}
        if job == "detect_peer":
            pf = j["high"]["priced_fills_estimate_s"]
            rep["jobs"][job].update({
                "label": PEER_SCENARIO_LABEL,
                "R_peer_lines_per_s": {str(k): v for k, v in sorted(j["high"]["R_peer_lines_per_s"].items())},
                "R_zc_lines_per_s": {str(k): v for k, v in sorted(j["high"]["R_zc_lines_per_s"].items())},
                "slow_rate_inputs_by_run": [{"scenario": s, "line_bytes": r["line_bytes"], "fanout": r["fanout"],
                                             "slow_rate_lines_per_s": r["slow_rate_input"],
                                             "slow_rate_is": r["slow_rate_input_is"]}
                                            for s in SCENARIOS for r in j[s]["runs"]],
                "priced_fills": {"estimate_s_high_end": pf, "margin": lim[job] / pf,
                                 "fills_per_variant_s": j["high"]["runs"][0]["fills_at_pessimistic_s"],
                                 "note": "the specified passes (two 60 GiB fills per variant) at the pessimistic 2 GB/s "
                                         "in place of the fixed T_run: a model output, never a measured or guaranteed "
                                         "margin"}})
    if a.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        hf_ = hbm_floor(inp)
        print("high = the PESSIMISTIC scenario: every host/link copy and mapped host pass at %.0f GB/s (assumed); every "
              "pass inside GPU memory at %.1f GB/s = %s; sunday_rates = the 29 November runs' host-route rates for the copies and "
              "mapped passes, GPU-memory passes at 100 GB/s; a job meets the planning "
              "margin when limit / high >= %.0f" % (PESSIMISTIC_Bps / 1e9, hf_["Bps"] / 1e9, hf_["source"], MIN_MARGIN))
        for job, j in sorted(rep["jobs"].items()):
            print("%s: estimate %.0f - %.0f s (low - high), limit %d s, margin at the high end %.2f (%s); "
                  "sunday_rates %.0f s, margin %.2f (%s)" % (
                      job, j["low_s"], j["high_s"], j["limit_s"], j["margin"],
                      "meets the 2x margin" if j["fits"] else "DOES NOT MEET the %gx margin" % MIN_MARGIN,
                      j["sunday_rates_s"], j["sunday_rates_margin"],
                      "meets it" if j["sunday_rates_fits"] else "does not meet it"))
            for lo, sr, hi in zip(j["low"]["runs"], j["sunday_rates"]["runs"], j["high"]["runs"]):
                print("   %s: %.0f / %.0f / %.0f s (low / sunday_rates / high; %.2f / %.2f / %.2f s per repetition x "
                      "%d, + %.0f / %.0f / %.0f s checks, + %.0f / %.0f / %.0f s fixed)" % (
                          ", ".join("%s %s" % (k, lo[k]) for k in ("line_bytes", "chains", "fanout") if k in lo)
                          or "link", lo["estimate_s"], sr["estimate_s"], hi["estimate_s"], lo["per_rep_s"],
                          sr["per_rep_s"], hi["per_rep_s"], lo["reps"] + lo["warmup"], lo.get("check_s", 0.0),
                          sr.get("check_s", 0.0), hi.get("check_s", 0.0), lo["fixed_s"], sr["fixed_s"],
                          hi["fixed_s"]))
            for hi in j["high"]["runs"]:
                ps_ = hi.get("passes")
                if ps_:
                    print("   passes of %d B, %d chains, fan-out %d (high): %d placement launches (check %d, timed %d, "
                          "final %d) writing %.1f GB (%.1f s at 2 GB/s alone), %d full read-backs of %.1f GB (%.1f s at "
                          "2 GB/s alone); priced at %.1f GB/s: placements %.1f + %.1f + %.1f s, read-backs %.1f s "
                          "(production schedule, order seed %d)" % (
                              hi["line_bytes"], hi["chains"], hi["fanout"], sum(ps_["placement_launches"].values()),
                              ps_["placement_launches"]["check"], ps_["placement_launches"]["timed"],
                              ps_["placement_launches"]["final"], ps_["total_bytes_written"] / 1e9,
                              ps_["writes_alone_at_2GBps_s"], ps_["readback_passes"], ps_["readback_bytes"] / 1e9,
                              ps_["readback_alone_at_2GBps_s"], hi["gpu_memory_Bps"] / 1e9, ps_["s_placement_check"],
                              ps_["s_placement_timed"], ps_["s_placement_final"], ps_["s_readback"],
                              ps_["order_seed"]))
            if job == "detect_peer":
                print("   LABEL (model outputs, not measured; their inputs): %s" % PEER_SCENARIO_LABEL)
                print("   inputs: R_peer lines/s by line size %s; R_zc (the host route's slowest implied rate) %s" % (
                    j["R_peer_lines_per_s"] or "none in the 29 November runs' tables", j["R_zc_lines_per_s"]))
                print("   specified passes priced: the two 60 GiB fills of each variant at %.0f GB/s in place of the "
                      "fixed %.0f s: high end %.0f s, margin %.2f (a model output, not a measured margin)" % (
                          PESSIMISTIC_Bps / 1e9, j["high"]["runs"][0]["fixed_s"], j["priced_fills"]["estimate_s_high_end"],
                          j["priced_fills"]["margin"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
