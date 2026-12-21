"""report: the measurement tables of a set of runs, recomputed from the raw files.

Standard library only and deterministic: the same raw files give the same bytes. Nothing under a runs directory is
written.

  python -m mcl.report RUNS_DIR [RUNS_DIR ...] OUT_DIR
  python -m mcl.report --import-bundle TAR.gz --dest RUNS_DIR
  python -m mcl.report --verify-answers RUNS_DIR [...] OUT_DIR
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from . import common, evidence, latency, params, spec, stats, throughput
from .numa import parse_cpulist

TABLES = ("runs.csv", "environment.csv", "latency.csv", "throughput.csv", "chase.csv", "detect.csv", "limits.csv",
          "costlaw.csv", "costlaw_series.csv", "checks.csv", "sources.csv")
TABULATED = ("latency", "throughput", "chase", "detect", "cpu_route")
BATCHED_TABLES = ("link.csv", "detect_batched.csv")
BATCHED_TABULATED = ("link", "detect_batched")
PEER_TABLES = ("detect_peer.csv",)
REGEN_TABLES = ("detect_regen.csv",)
REGEN_ROUTE = evidence.REGEN_ROUTE
BEST_LABEL = "best observed median of this implementation, not an upper bound"
DB_LABEL = "median for this mode, p, geometry and timing; not a bound"
LOW_NS = (200.0, 300.0)
BUNDLE_PREFIX = "experiments/measure-cost-law/"

LATENCY_BASIS = latency.BASIS["ns_net"]
THROUGHPUT_NOTE = "fastest observed rate of this workload; not an upper bound on the route"
THROUGHPUT_CELL_NOTE = ("median logical visit rate (lines/s) of this configuration; not the best of its route's sweep "
                        "(best_observed marks that) and not an upper bound on the route")
TIME_BASIS = {
    "service": "device-service time (CUDA events, chase + answer + copy; hold_ok = 1 rows); not tau_H: the cold "
               "start-up is not measured",
    "response": "warm host-response time (host clock, nonce available to answer read, warm process); not tau_H: the "
                "cold start-up is not measured",
}
RATE_BASIS = {
    "service": "k / median device-service time (the device-service rate, the stand-in for rho_H = k/tau_H used here; "
               "not k/tau_H)",
    "response": "k / median warm host-response time (the warm host-response rate, the stand-in for rho_H = k/tau_H "
                "used here; not k/tau_H)",
}
TIME_COL = {"service": "device_service_ms", "response": "host_response_ms"}
TIME_NAME = {"service": "device-service time", "response": "warm host-response time"}

P_BASIS = ("p = nominal fraction of host-routed lines (the placement hash's threshold) in a mirrored benchmark: the "
           "region is in GPU memory and in full in pinned host memory, reads of routed lines go to the host copy; no "
           "GPU memory is freed")
REFERENCE_BASIS = ("reference_mu_over_rho_obs_ms = mu_L / rho_obs, a model-based reference under two substitutions: "
                   "mu_L = the model's mean distinct count of slow lines (the same for every nonce of the cell; not "
                   "the realised distinct count V) and rho_obs = the host route's best observed logical rate at this "
                   "line size (not a cap on the delivery rate); not 1T's per-answer floor and not a check of it")
PEER_P_BASE = ("p = nominal fraction of peer-GPU-routed lines (the placement hash's threshold) in a mirrored "
               "benchmark: the region is in GPU memory and in full in the memory of a second GPU, reads of routed "
               "lines go to that copy through peer access; no GPU memory is freed; ")
PEER_P_BASIS = (PEER_P_BASE + "the cheater's best case: no other compute application was listed on the peer GPU at the "
                "one sample taken before allocation (peer_gpu_observation: an instant, not monitoring; a neighbour in a "
                "real attack may be busy)")
PEER_P_BASIS_QUALIFIED = (PEER_P_BASE + "NOT labelled the cheater's best case: this run does not establish that the "
                          "peer GPU was otherwise idle (peer_gpu_observation says what was observed, when and where)")
PEER_REFERENCE_BASIS = ("reference_mu_over_rho_peer_obs_ms = mu_L / rho_peer_obs, a model-based reference under two "
                        "substitutions: mu_L = the model's mean distinct count of slow lines (the same for every nonce "
                        "of the cell; not the realised distinct count V) and rho_peer_obs = the peer route's best "
                        "observed logical rate at this line size in the SAME bundle's throughput job (matched by "
                        "bundle and line size; job, run and size are in the rho_* columns; not a cap on the "
                        "delivery rate); not 1T's per-answer floor and not a check of it")
PEER_REFERENCE_BASIS_BORROWED = (
    "reference_mu_over_rho_peer_obs_ms = mu_L / rho_peer_obs, a model-based reference under two substitutions: mu_L = "
    "the model's mean distinct count of slow lines (the same for every nonce of the cell; not the realised distinct "
    "count V) and rho_peer_obs = the peer route's best observed logical rate at this line size in the throughput job of "
    "ANOTHER bundle (borrowed: this run's own bundle has no peer-route throughput job; the bundle, job and run are in "
    "the rho_* columns, and rho_note says whether the node and both GPUs are the same); not a cap on the delivery "
    "rate; not 1T's per-answer floor and not a check of it")
PLUG_IN_FLOOR_BASIS = ("plug_in_floor_rho_peer_over_rho_H = rho_peer_obs / rho_H: the peer route's best observed "
                       "logical rate over this configuration's honest-rate stand-in (k / median %s at p = 0 of this run "
                       "directory): a labelled plug-in scale for reading the table, NOT a detection threshold, not a "
                       "certified limit, not a result: where the cheater becomes slower than every honest answer is "
                       "share_above_p0_max in this run, nothing more")
ILLUSTRATION_BASIS = ("1 + reference / median at p = 0: an additive, no-overlap illustration (the honest median plus "
                      "the reference, as if no host fetch overlapped honest work); not a prediction of 1T")
RATIO_BASIS = ("plug-in scale: the route's best observed logical rate over this configuration's honest-rate stand-in; "
               "not an observed detection threshold, not a certified limit, not a freed-memory result")


def cross_bundle_note(bundle, rho_bundle):
    if rho_bundle in (None, "") or rho_bundle == bundle:
        return None
    return ("CROSS-BUNDLE pairing: the timed run is of bundle %s, the reference rate of bundle %s (a benchmark of "
            "another bundle, not a within-bundle reference and not an independent observation; select bundle = "
            "rho_bundle for a within-bundle reference)" % (bundle, rho_bundle))


def quotient_basis(timing):
    return ("k_p_over_extra_median_per_s = nominal slow visits k p divided by the excess median %s (extra_ms); "
            "mu_L_over_extra_median_per_s = the model's mean distinct count mu_L divided by the same; quotients of a "
            "nominal or model count by a difference of medians, not fetch rates" % TIME_NAME[timing])


def separation_basis(timing, n, n0):
    return ("%s; %d runs at this p against the %d runs at p = 0 of the same run directory; share_above_p0_max = "
            "share strictly above the largest p = 0 time; auc_vs_p0 = P(X > Y) + P(X = Y)/2 over all pairs; an "
            "empirical separation in one run, not a calibrated detection probability" % (TIME_NAME[timing], n, n0))


def denominator_label(source, x):
    return "%s, %d B, nu = %d, %s, %d chains x %d rounds: k = %d / median %s %s ms" % (
        source, x["line_bytes"], x["fanout"], x["mode"], x["chains"], x["rounds"], x["k_lines"],
        TIME_NAME[x["timing"]], fnum(x["median_ms"]))


def fnum(x):
    if x is None:
        return ""
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return "%.9g" % x if math.isfinite(x) else ""
    return str(x)


def write_table(path, fields, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow([fnum(r.get(f)) for f in fields])
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w", newline="") as f:
        f.write(buf.getvalue())
    os.replace(tmp, path)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def ratio(a, b):
    return a / b if (a is not None and b not in (None, 0, 0.0)) else None


def median_of(vals):
    d = stats.describe(vals)
    return d.get("median")


def mu_L(L, M, k):
    if k <= 0 or L <= 0:
        return 0.0
    if M == 1:
        return float(L)
    return -float(L) * math.expm1(k * math.log1p(-1.0 / M))


def expected_repeats(M, first, n):
    if n <= 0:
        return 0.0
    if M == 1:
        return float(n - (1 if first == 0 else 0))
    lq = math.log1p(-1.0 / M)
    return n + M * math.exp(first * lq) * math.expm1(n * lq)


def auc(xs, ys):
    if not xs or not ys:
        return None
    s = 0.0
    for x in xs:
        for y in ys:
            s += 1.0 if x > y else (0.5 if x == y else 0.0)
    return s / (len(xs) * len(ys))


def share_above(vals, bound):
    return sum(1 for v in vals if v > bound) / float(len(vals)) if vals else None


def chain_addresses(dkey, M, W, nonce, steps):
    mix, mask, gold, ka, ks = spec.mix, spec.MASK, spec.GOLDEN, spec.K_ADDR, spec.K_SLOT
    v = spec.chain_init(nonce, 0)
    out = []
    for _ in range(steps):
        a = mix(v ^ ka) % M
        out.append(a)
        d = 0
        g = a * W + 1
        for j in range(W):
            d = mix(d ^ mix((dkey + (g + j) * gold) & mask))
        v = mix(v ^ mix(d ^ ks))
    return out, v


def classify_reads(addr_lists):
    seen = set()
    out = []
    for addrs, n_warm in addr_lists:
        last = {}
        kinds = []
        for k, a in enumerate(addrs):
            if k >= n_warm:
                if a in last:
                    kinds.append(("launch", k - last[a]))
                elif a in seen:
                    kinds.append(("earlier", None))
                else:
                    kinds.append(("none", None))
            last[a] = k
        seen.update(addrs)
        out.append(kinds)
    return out


def smi_query(rec):
    out = ((rec or {}).get("out") or "").strip().splitlines()
    if len(out) < 2:
        return {}
    head = [h.strip() for h in out[0].split(",")]
    vals = [v.strip() for v in out[1].split(",")]
    return dict(zip(head, vals))


def smi_active_reasons(text):
    out, inside = [], False
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("Clocks Event Reasons Counters") or s.startswith("Clocks Throttle Reasons Counters"):
            inside = False
            continue
        if s.startswith("Clocks Event Reasons") or s.startswith("Clocks Throttle Reasons"):
            inside = True
            continue
        if inside:
            m = re.match(r"^(.+?)\s*:\s*(.+)$", s)
            if not m:
                inside = False
                continue
            if m.group(2).strip() == "Active":
                out.append(m.group(1).strip())
            elif m.group(2).strip() not in ("Not Active", "N/A"):
                inside = False
    return out


def smi_counter(text, name):
    m = re.search(r"%s\s*:\s*(\d+)\s*us" % re.escape(name), text or "")
    return int(m.group(1)) if m else None


def smi_fields(rec):
    q = smi_query((rec or {}).get("query"))
    ex = ((rec or {}).get("query_extra") or {}).get("out", "").strip().splitlines()
    text = ((rec or {}).get("q_clock_power_perf") or {}).get("out", "")
    return {"index": q.get("index"), "pstate": q.get("pstate"),
            "sm_mhz": (q.get("clocks.current.sm [MHz]") or "").replace(" MHz", ""),
            "sm_max_mhz": (q.get("clocks.max.sm [MHz]") or "").replace(" MHz", ""),
            "mem_mhz": (q.get("clocks.current.memory [MHz]") or "").replace(" MHz", ""),
            "temp_c": q.get("temperature.gpu"), "power_w": (q.get("power.draw [W]") or "").replace(" W", ""),
            "reasons_hex": ex[1].strip() if len(ex) > 1 else None,
            "reasons_active": ";".join(smi_active_reasons(text)),
            "sw_power_cap_us": smi_counter(text, "SW Power Capping"),
            "hw_slowdown_us": smi_counter(text, "HW Thermal Slowdown")}


class Run(object):
    def __init__(self, bundle, root, name, meta):
        self.bundle, self.root, self.run_id, self.meta = bundle, root, name, meta
        self.path = os.path.join(root, name)
        env = ((meta.get("host") or {}).get("env") or {})
        self.env = env
        self.program = meta.get("program")
        self.job = str(env.get("SLURM_JOB_ID", ""))
        self.job_name = env.get("SLURM_JOB_NAME", "")
        camp = meta.get("campaign") if isinstance(meta.get("campaign"), dict) else {}
        self.smoke_job = str(camp.get("smoke_job")) if camp.get("smoke_job") else ""
        self.role = "production" if (self.smoke_job and self.smoke_job != self.job) else "smoke or unbound"
        self.args = meta.get("args") or {}
        self.line_bytes = self.args.get("line_bytes")
        self.problems = None
        self.route = "host"
        self.has_rows = os.path.isfile(os.path.join(root, name, "results.csv"))

    def key(self):
        return (self.bundle, self.run_id)

    def not_measured(self):
        s = self.meta.get("stopped_before_measuring")
        if self.meta.get("status") == "not_measured" and isinstance(s, dict):
            return s.get("exit_status"), s.get("reason")
        return None


def discover(runs_dirs):
    runs = []
    for root in runs_dirs:
        bundle = os.path.basename(os.path.normpath(root))
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if os.path.isdir(d) and os.path.isfile(os.path.join(d, "meta.json")):
                meta, err = evidence.read_meta(d)
                r = Run(bundle, root, name, meta or {})
                if meta is None:
                    r.problems = [err]
                runs.append(r)
    for r in runs:
        if r.problems is None:
            r.problems = evidence.run_problems(r.path, production=(r.role == "production"))
        if r.program == "detect":
            rows, _ = evidence.read_rows(os.path.join(r.path, "results.csv"))
            r.route = evidence.route_identity(r.meta, rows or None)[0]
    return runs


def usable(r):
    return r.role == "production" and not r.problems and r.program in TABULATED


def usable_batched(r):
    return r.role == "production" and not r.problems and r.program in BATCHED_TABULATED


def manifests(root):
    out = []
    d = os.path.join(root, "slurm-logs")
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.startswith("submitted-"):
            continue
        cluster, jobs, gate = None, [], None
        with open(os.path.join(d, fn)) as f:
            for line in f:
                m = re.search(r"\bcluster=(\S+)", line)
                if line.startswith("# campaign:") and m:
                    cluster = m.group(1)
                m = re.match(r"^job (\S+) (\d+)", line)
                if m:
                    jobs.append((m.group(1), m.group(2)))
                m = re.match(r"^# gate: GATE OPEN: smoke job ([0-9]+) passed ", line)
                if m and gate is None:
                    gate = m.group(1)
        smoke = [j for n, j in jobs if n == "smoke"]
        out.append((os.path.join("slurm-logs", fn), cluster, smoke[0] if smoke else gate, jobs))
    return out


def gate_root(root, smoke, runs_dirs):
    for d in [root] + [x for x in runs_dirs if x != root]:
        if evidence.load_report(d, smoke)[0] is not None:
            return d
    return root


def manifest_gate_digests(root):
    out = {}
    d = os.path.join(root, "slurm-logs")
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.startswith("submitted-"):
            continue
        dig = None
        with open(os.path.join(d, fn)) as f:
            for line in f:
                m = re.match(r"^# gate: GATE OPEN: smoke job [0-9]+ passed .*\breport \S+ sha256 ([0-9a-f]{64})\s*$",
                             line)
                if m and dig is None:
                    dig = m.group(1)
        out[os.path.join("slurm-logs", fn)] = dig
    return out


def gate_reports(runs_dirs, job, cluster):
    out = []
    for d in runs_dirs:
        for p in evidence.report_candidates(d, job):
            try:
                with open(p) as f:
                    rep = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(rep, dict) and not evidence.report_identity_problems(rep, job, cluster):
                out.append((d, p, rep, evidence.sha256_file(p)))
    return out


def gate_report_for(runs_dirs, job, cluster, sha, home=None):
    cands = gate_reports(runs_dirs, job, cluster)
    if sha:
        hit = [c for c in cands if c[3] == sha]
        if hit:
            return hit[0][:3] + ([],)
        return None, None, None, ["no smoke report of job %s on cluster %s with sha256 %s among the given bundles "
                                  "(found: %s)" % (job, cluster, sha[:8] + "…", ", ".join(
                                      "%s %s" % (os.path.basename(c[1]), c[3][:8] + "…") for c in cands) or "none")]
    for d in ([home] if home else []) + [x for x in runs_dirs if x != home]:
        rep, path, err = evidence.load_report(d, job)
        if rep is not None:
            if evidence.report_identity_problems(rep, job, cluster):
                return d, path, rep, evidence.report_identity_problems(rep, job, cluster)
            return d, path, rep, []
    return None, None, None, ["no smoke report for job %s under any given bundle" % job]


def run_gate_problems(runs, rep):
    out = []
    b = rep.get("binding") if isinstance(rep.get("binding"), dict) else {}
    for r in runs:
        if r.meta.get("code_tree_sha256") != b.get("code_tree_sha256"):
            out.append("%s: code tree %s is not the report's binding %s" % (
                r.run_id, str(r.meta.get("code_tree_sha256"))[:12], str(b.get("code_tree_sha256"))[:12]))
    for prog in sorted({evidence.program_of(r.meta) for r in runs}):
        out += ["gate of %s: %s" % (prog, x) for x in evidence.gate_problems(rep, prog)]
    return out


def is_peer(r):
    return r.program == "detect" and r.route == "peer"


def launch_samples(r, prefix=""):
    name = "launches.csv" if r.program == "latency" else "results.csv"
    p = os.path.join(r.path, name)
    if r.program not in ("latency", "chase", "detect", "throughput") + BATCHED_TABULATED or not os.path.isfile(p):
        return None
    sm, temp, power, reasons, n = [], [], [], [], 0
    for row in read_csv(p):
        got = False
        for w in ("before", "after"):
            v = fl(row.get(prefix + "sm_mhz_" + w))
            if v is not None:
                got = True
                sm.append(v)
                for lst, key in ((temp, "temp_c_"), (power, "power_w_")):
                    x = fl(row.get(prefix + key + w))
                    if x is not None:
                        lst.append(x)
                if row.get(prefix + "clock_reasons_" + w) not in (None, ""):
                    reasons.append(row.get(prefix + "clock_reasons_" + w))
        n += got
    return n, sm, temp, power, reasons


ENV_FIELDS = ("bundle", "run_id", "program", "job", "job_name", "role", "start_time", "end_time", "host",
              "gpu_role", "gpu_uuid", "gpu_pci_bus_id", "cuda_device_index", "smi_index", "cuda_visible_devices",
              "slurm_job_gpus",
              "start_pstate", "start_sm_mhz", "start_mem_mhz", "start_temp_c", "start_power_w",
              "start_throttle_reasons_hex", "start_throttle_reasons_active", "start_sw_power_cap_us",
              "end_pstate", "end_sm_mhz", "end_mem_mhz", "end_temp_c", "end_power_w",
              "end_throttle_reasons_hex", "end_throttle_reasons_active", "end_sw_power_cap_us",
              "sm_max_mhz", "launches_sampled", "sample_sm_mhz_min", "sample_sm_mhz_max", "sample_temp_c_min",
              "sample_temp_c_max", "sample_power_w_max", "sample_clock_reasons_nonzero", "sample_clock_reasons_values",
              "cpu_mask", "cpu_count", "numa_mode", "numa_bound", "numa_target_node", "gpu_numa_node",
              "mempolicy", "binding_verified", "cpu_placement_coverage", "code_tree_sha256", "git_commit",
              "code_dir_dirty", "status", "evidence")


ENV_BIND_FIELDS = ("cpu_mask_before_bind", "cpu_count_before_bind")


def env_fields(rows):
    if not any(x.get("cpu_mask_before_bind") not in (None, "") and x.get("cpu_mask") != x.get("cpu_mask_before_bind")
               for x in rows):
        return ENV_FIELDS
    i = ENV_FIELDS.index("cpu_count") + 1
    return ENV_FIELDS[:i] + ENV_BIND_FIELDS + ENV_FIELDS[i:]


def effective_cpus(numa):
    now, before = numa.get("allowed_cpus_now"), numa.get("allowed_cpus")
    if not now or now == before:
        return before, numa.get("allowed_cpu_count")
    try:
        return now, len(parse_cpulist(now))
    except ValueError:
        return now, None


def environment_rows(runs):
    out = []
    for r in runs:
        m = r.meta
        numa = m.get("numa") or {}
        cpl = m.get("cpu_placement") or {}
        eff_mask, eff_count = effective_cpus(numa)
        base = {"bundle": r.bundle, "run_id": r.run_id, "program": r.program, "job": r.job, "job_name": r.job_name,
                "role": r.role, "start_time": m.get("start_time"), "end_time": m.get("end_time"),
                "host": (m.get("host") or {}).get("hostname"),
                "cuda_visible_devices": r.env.get("CUDA_VISIBLE_DEVICES"), "slurm_job_gpus": r.env.get("SLURM_JOB_GPUS"),
                "cpu_mask": eff_mask, "cpu_count": eff_count,
                "cpu_mask_before_bind": numa.get("allowed_cpus"), "cpu_count_before_bind": numa.get("allowed_cpu_count"),
                "numa_mode": numa.get("mode"), "numa_bound": numa.get("numa_bound"),
                "numa_target_node": numa.get("target_node"), "gpu_numa_node": numa.get("gpu_numa_node"),
                "mempolicy": numa.get("mempolicy_now"), "binding_verified": numa.get("binding_verified"),
                "cpu_placement_coverage": cpl.get("coverage_reason") and "%s (%s)" % (cpl.get("coverage"),
                                                                                    cpl.get("coverage_reason")),
                "code_tree_sha256": m.get("code_tree_sha256"), "git_commit": (m.get("git") or {}).get("commit"),
                "code_dir_dirty": (m.get("git") or {}).get("code_dir_dirty"), "status": m.get("status"),
                "evidence": "complete" if not r.problems else "; ".join(r.problems)}
        gpus = m.get("gpus") or []
        samples = launch_samples(r)
        if not gpus:
            out.append(dict(base, gpu_role="none (no GPU used)"))
            continue
        for g in gpus:
            row = dict(base, gpu_role="measuring" if g.get("device_index") == r.args.get("device", 0) else "peer",
                       gpu_uuid=g.get("uuid"), gpu_pci_bus_id=g.get("pci_bus_id"),
                       cuda_device_index=g.get("device_index"))
            for when, tag in (("smi_start", "start"), ("smi_end", "end")):
                f = smi_fields((m.get(when) or {}).get(g.get("uuid")))
                row.update({tag + "_pstate": f["pstate"], tag + "_sm_mhz": f["sm_mhz"], tag + "_mem_mhz": f["mem_mhz"],
                            tag + "_temp_c": f["temp_c"], tag + "_power_w": f["power_w"],
                            tag + "_throttle_reasons_hex": f["reasons_hex"],
                            tag + "_throttle_reasons_active": f["reasons_active"] or "none",
                            tag + "_sw_power_cap_us": f["sw_power_cap_us"]})
                row["smi_index"] = f["index"]
                row["sm_max_mhz"] = f["sm_max_mhz"]
            gsamples = samples if row["gpu_role"] == "measuring" else None
            if row["gpu_role"] == "peer" and is_peer(r):
                gsamples = launch_samples(r, "peer_")
            if gsamples is not None:
                n, sm, temp, power, reasons = gsamples
                nz = [x for x in reasons if x not in ("0x0", "0", "0x0000000000000000")]
                row.update({"launches_sampled": n, "sample_sm_mhz_min": min(sm) if sm else None,
                            "sample_sm_mhz_max": max(sm) if sm else None,
                            "sample_temp_c_min": min(temp) if temp else None,
                            "sample_temp_c_max": max(temp) if temp else None,
                            "sample_power_w_max": max(power) if power else None,
                            "sample_clock_reasons_nonzero": len(nz),
                            "sample_clock_reasons_values": ";".join(sorted(set(reasons)))})
            out.append(row)
    return out


ENDPOINT_TABLES = ("endpoint_coverage.csv",)
ENDPOINT_FIELDS = ("bundle", "run_id", "program", "job", "gpu_role", "gpu_uuid", "cuda_device_index", "launch_rows",
                   "endpoints_expected", "endpoints_with_all_fields", "sm_mhz_before", "sm_mhz_after",
                   "mem_mhz_before", "mem_mhz_after", "temp_c_before", "temp_c_after", "power_w_before",
                   "power_w_after", "clock_reasons_before", "clock_reasons_after", "missing_observation_endpoints",
                   "idle_reason_endpoints", "sm_below_max_endpoints", "adverse_event_endpoints", "sm_mhz_min",
                   "sm_mhz_max", "sm_max_mhz", "mem_mhz_min", "mem_mhz_max", "reasons_seen", "coverage_complete",
                   "basis")
ENDPOINT_BASIS = ("endpoints_expected = 2 x launch_rows (a NVML sample just before and just after every launch row, "
                  "warm-ups included; rows of the CPU route have none); each *_before / *_after column counts the "
                  "endpoints where that field is usable; missing_observation_endpoints = endpoints lacking any of the "
                  "five fields; idle_reason_endpoints = endpoints whose only clock-event reason is GpuIdle (known "
                  "idle-SM behaviour of a GPU that executes no SM work); sm_below_max_endpoints = SM clock below the "
                  "GPU's maximum; adverse_event_endpoints = any other clock-event reason (power cap, thermal, "
                  "slowdown, a clock setting); sampled times, not continuous monitoring")


def _launch_rows_file(r):
    return os.path.join(r.path, "launches.csv" if r.program == "latency" else "results.csv")


def endpoint_rows(runs, env):
    from . import peerobs
    emax = {(e["bundle"], e["run_id"], e["gpu_role"]): e for e in env}
    out = []
    for r in runs:
        p = _launch_rows_file(r)
        if r.program not in ("latency", "chase", "detect", "throughput") + BATCHED_TABULATED or not os.path.isfile(p):
            continue
        rows = read_csv(p)
        expect = (lambda x: x.get("route") != "cpu") if r.program == "throughput" else None
        for role, prefix in (("measuring", ""), ("peer", "peer_")):
            if role == "peer" and not is_peer(r):
                continue
            e = emax.get((r.bundle, r.run_id, role)) or {}
            cov = peerobs.coverage(rows, prefix, fl(e.get("sm_max_mhz")), expect)
            if cov["launch_rows"] == 0:
                continue
            f = cov["fields"]
            out.append(({"bundle": r.bundle, "run_id": r.run_id, "program": r.program, "job": r.job,
                         "gpu_role": role, "gpu_uuid": e.get("gpu_uuid"), "cuda_device_index": e.get("cuda_device_index"),
                         "launch_rows": cov["launch_rows"], "endpoints_expected": cov["endpoints_expected"],
                         "endpoints_with_all_fields": cov["endpoints_complete"],
                         "sm_mhz_before": f["sm_mhz"]["before"], "sm_mhz_after": f["sm_mhz"]["after"],
                         "mem_mhz_before": f["mem_mhz"]["before"], "mem_mhz_after": f["mem_mhz"]["after"],
                         "temp_c_before": f["temp_c"]["before"], "temp_c_after": f["temp_c"]["after"],
                         "power_w_before": f["power_w"]["before"], "power_w_after": f["power_w"]["after"],
                         "clock_reasons_before": f["clock_reasons"]["before"],
                         "clock_reasons_after": f["clock_reasons"]["after"],
                         "missing_observation_endpoints": cov["missing"], "idle_reason_endpoints": cov["idle"],
                         "sm_below_max_endpoints": cov["sm_below_max"], "adverse_event_endpoints": cov["adverse"],
                         "sm_mhz_min": min(cov["sm"]) if cov["sm"] else None,
                         "sm_mhz_max": max(cov["sm"]) if cov["sm"] else None, "sm_max_mhz": cov["sm_max"],
                         "mem_mhz_min": min(cov["mem"]) if cov["mem"] else None,
                         "mem_mhz_max": max(cov["mem"]) if cov["mem"] else None,
                         "reasons_seen": ";".join("0x%x x%d" % kv for kv in sorted(cov["reasons_seen"].items())),
                         "coverage_complete": "yes" if cov["complete"] else "no", "basis": ENDPOINT_BASIS}, cov))
    out.sort(key=lambda x: (x[0]["bundle"], x[0]["run_id"], x[0]["gpu_role"]))
    return out


LAT_FIELDS = ("bundle", "job", "run_id", "line_bytes", "route", "size_bytes", "lines_M", "launches", "n",
              "min_ns_net", "p1_ns_net", "median_ns_net", "p99_ns_net", "p99_9_ns_net", "max_ns_net",
              "t_slow_median_ns_net", "t_slow_p99_ns_net", "hbm_median_ns_net", "hbm_p99_ns_net", "n_below_200ns",
              "n_below_300ns", "median_ns_net_without_all_below_200", "median_ns_net_without_first_time_below_200",
              "expected_repeats_within_launch_cell_total", "expected_repeats_any_earlier_read_cell_total",
              "repeats_within_launch_cell_total", "repeats_of_earlier_launch_cell_total",
              "below_200ns_within_launch_repeats", "below_200ns_earlier_launch_repeats",
              "below_200ns_not_repeated", "below_200ns_not_repeated_upper_half",
              "below_200ns_not_repeated_max_mib_below_top", "not_repeated_reads_in_that_top_window", "min_repeated",
              "min_not_repeated", "median_within_launch_repeats", "median_earlier_launch_repeats",
              "median_not_repeated",
              "fast_repeat_max_distance", "slow_repeat_min_distance", "reference_finals_equal", "value", "basis")


def latency_rows(r):
    rows = read_csv(os.path.join(r.path, "results.csv"))
    launches = read_csv(os.path.join(r.path, "launches.csv"))
    chk = latency.read_check(launches, rows)
    valid = chk["valid"]
    by_launch = {}
    for row in valid:
        by_launch.setdefault(row["launch"], {})[int(row["read_idx"])] = float(row["ns_net"])
    cells = {}
    for row in valid:
        cells.setdefault((row["route"], row["size_bytes"]), []).append(float(row["ns_net"]))
    seed = r.args.get("seed")
    W = int(r.line_bytes) // 8
    dkey = spec.data_key(seed)
    lr_by_cell = {}
    for lr in sorted(launches, key=lambda x: int(x["launch"])):
        lr_by_cell.setdefault((lr["route"], lr["size_bytes"]), []).append(lr)
    desc = {k: stats.describe(v) for k, v in cells.items()}
    out = []
    for (route, size), vals in sorted(cells.items(), key=lambda kv: (int(kv[0][1]), kv[0][0])):
        d = desc[(route, size)]
        lrs = lr_by_cell[(route, size)]
        M = int(lrs[0]["lines_M"])
        lists, finals_ok, exp_in, exp_any, prior = [], True, 0.0, 0.0, 0
        for lr in lrs:
            nw, nr = int(lr["n_warm"]), int(lr["n_reads"])
            addrs, final = chain_addresses(dkey, M, W, int(lr["nonce"], 16), nw + nr)
            finals_ok = finals_ok and ("%016x" % final == lr["final"])
            lists.append((addrs, nw))
            exp_in += expected_repeats(M, nw, nr)
            exp_any += expected_repeats(M, prior + nw, nr)
            prior += nw + nr
        kinds = classify_reads(lists)
        cnt = {"launch": 0, "earlier": 0}
        low = {"launch": 0, "earlier": 0, "none": 0, "none_upper": 0}
        fast_max, slow_min, min_rep, min_new = None, None, None, None
        top_new = []
        by_kind = {"launch": [], "earlier": [], "none": []}
        but_fast_first = []
        for lr, (addrs, nw), ks in zip(lrs, lists, kinds):
            ns = by_launch.get(lr["launch"], {})
            for i, (kind, dist) in enumerate(ks):
                v = ns.get(i)
                if v is None:
                    continue
                by_kind[kind].append(v)
                if not (kind == "none" and v < LOW_NS[0]):
                    but_fast_first.append(v)
                if kind in cnt:
                    cnt[kind] += 1
                    min_rep = v if min_rep is None else min(min_rep, v)
                else:
                    min_new = v if min_new is None else min(min_new, v)
                    top_new.append((M - 1 - addrs[nw + i], v < LOW_NS[0]))
                if v < LOW_NS[0]:
                    low[kind] += 1
                    if kind == "none" and addrs[nw + i] >= M / 2.0:
                        low["none_upper"] += 1
                if kind == "launch":
                    if v < LOW_NS[0]:
                        fast_max = dist if fast_max is None else max(fast_max, dist)
                    else:
                        slow_min = dist if slow_min is None else min(slow_min, dist)
        if sum(len(x) for x in by_kind.values()) != len(vals):
            raise SystemExit("latency %s %s %s: %d accepted reads, %d classified; the read classification does not "
                             "cover the cell" % (r.run_id, route, size, len(vals),
                                                 sum(len(x) for x in by_kind.values())))
        h = desc.get(("hbm", size))
        rest = [v for v in vals if v >= LOW_NS[0]]
        fast_b = [b for b, fast in top_new if fast]
        deep = max(fast_b) if fast_b else None
        out.append({
            "bundle": r.bundle, "job": r.job, "run_id": r.run_id, "line_bytes": int(r.line_bytes), "route": route,
            "size_bytes": int(size), "lines_M": M, "launches": len(lrs), "n": d["n"], "min_ns_net": d["min"],
            "p1_ns_net": d["p1"], "median_ns_net": d["median"], "p99_ns_net": d["p99"], "p99_9_ns_net": d["p99_9"],
            "max_ns_net": d["max"],
            "t_slow_median_ns_net": d["median"] - h["median"] if (h and route != "hbm") else None,
            "t_slow_p99_ns_net": d["p99"] - h["p99"] if (h and route != "hbm") else None,
            "hbm_median_ns_net": h["median"] if h else None, "hbm_p99_ns_net": h["p99"] if h else None,
            "n_below_200ns": sum(1 for v in vals if v < LOW_NS[0]),
            "n_below_300ns": sum(1 for v in vals if v < LOW_NS[1]),
            "median_ns_net_without_all_below_200": median_of(rest) if rest else None,
            "median_ns_net_without_first_time_below_200": median_of(but_fast_first) if but_fast_first else None,
            "expected_repeats_within_launch_cell_total": exp_in,
            "expected_repeats_any_earlier_read_cell_total": exp_any,
            "repeats_within_launch_cell_total": cnt["launch"], "repeats_of_earlier_launch_cell_total": cnt["earlier"],
            "below_200ns_within_launch_repeats": low["launch"], "below_200ns_earlier_launch_repeats": low["earlier"],
            "below_200ns_not_repeated": low["none"], "below_200ns_not_repeated_upper_half": low["none_upper"],
            "below_200ns_not_repeated_max_mib_below_top": ((deep + 1) * int(r.line_bytes) / 1048576.0)
            if deep is not None else None,
            "not_repeated_reads_in_that_top_window": sum(1 for b, _ in top_new if b <= deep)
            if deep is not None else None,
            "min_repeated": min_rep, "min_not_repeated": min_new,
            "median_within_launch_repeats": median_of(by_kind["launch"]) if by_kind["launch"] else None,
            "median_earlier_launch_repeats": median_of(by_kind["earlier"]) if by_kind["earlier"] else None,
            "median_not_repeated": median_of(by_kind["none"]) if by_kind["none"] else None,
            "fast_repeat_max_distance": fast_max, "slow_repeat_min_distance": slow_min,
            "reference_finals_equal": finals_ok, "value": "ns_net", "basis": LATENCY_BASIS})
    return out


TP_FIELDS = ("bundle", "job", "run_id", "route", "line_bytes", "size_bytes", "offered_parallelism", "chains",
             "group", "threads", "fanout", "rounds", "n", "min_lines_per_s", "median_lines_per_s", "max_lines_per_s",
             "median_logical_bytes_per_s", "n_hold_failures_excluded", "best_observed", "rate_interval", "note",
             "scope")


def throughput_rows(r):
    rows = read_csv(os.path.join(r.path, "results.csv"))
    checks = r.meta.get("checks") or {}
    keys = ("route", "size_bytes", "line_bytes", "offered_parallelism", "chains", "group", "fanout", "rounds",
            "rate_interval")
    groups, fails = {}, {}
    for row in rows:
        k = tuple(row[x] for x in keys)
        if throughput.eligible(row, checks):
            groups.setdefault(k, []).append(row)
        elif row["warmup"] == "0" and row["route"] != "cpu" and row.get("hold_ok") != "1":
            fails[k] = fails.get(k, 0) + 1
    scope = ((r.meta.get("cpu_placement") or {}).get("scope")) or ""
    out = []
    for k, grp in groups.items():
        d = stats.describe([float(x["logical_lines_per_s"]) for x in grp])
        lb = int(k[2])
        out.append({"bundle": r.bundle, "job": r.job, "run_id": r.run_id, "route": k[0], "line_bytes": lb,
                    "size_bytes": int(k[1]), "offered_parallelism": int(k[3]), "chains": int(k[4]),
                    "group": int(k[5]) if k[5] else None, "threads": int(grp[0]["threads"]) if grp[0].get("threads")
                    else None, "fanout": int(k[6]), "rounds": int(k[7]), "n": d["n"], "min_lines_per_s": d["min"],
                    "median_lines_per_s": d["median"], "max_lines_per_s": d["max"],
                    "median_logical_bytes_per_s": d["median"] * lb, "n_hold_failures_excluded": fails.get(k, 0),
                    "rate_interval": k[8], "note": THROUGHPUT_NOTE, "scope": scope if k[0] == "cpu" else ""})
    out.sort(key=lambda x: (x["route"], x["size_bytes"], x["offered_parallelism"], x["group"] or 0))
    best = {}
    for x in out:
        b = best.get((x["route"], x["size_bytes"]))
        if b is None or x["median_lines_per_s"] > b["median_lines_per_s"]:
            best[(x["route"], x["size_bytes"])] = x
    for x in out:
        x["best_observed"] = best[(x["route"], x["size_bytes"])] is x
        x["note"] = THROUGHPUT_NOTE if x["best_observed"] else THROUGHPUT_CELL_NOTE
    return out


def cpu_route_cells(r):
    from . import cpu_route
    rows = [x for x in read_csv(os.path.join(r.path, "results.csv")) if cpu_route.valid_row(x)]
    groups = {}
    for x in rows:
        groups.setdefault((x["chains"], x["rounds"], x["fanout"], x["group"], x["threads"], x.get("prefetch")),
                          []).append(x)
    return groups


def cpu_route_rates(r):
    out = []
    for k, grp in sorted(cpu_route_cells(r).items()):
        med = median_of([float(x["seconds"]) for x in grp])
        kk = int(grp[0]["k_lines"])
        out.append({"rate": kk / med, "offered_parallelism": int(k[4]) * int(k[3]) * int(k[2]), "group": int(k[3]),
                    "n": len(grp)})
    return out


CPU_ROUTE_TABLES = ("cpu_route.csv",)
CPU_ROUTE_BASIS = ("rho_cpu_lines_per_s_at_median = k_lines / median(seconds) over this cell's measured launches (the "
                   "warm-up launches and rows that fail cpu_route.valid_row are not counted): a wall-clock rate of THIS "
                   "implementation on THIS placement (see the placement columns), not a rate of the CPU route in "
                   "general; best_at_line_bytes marks the largest median rate of the run, which is " + BEST_LABEL)
CPU_ROUTE_FIELDS = ("bundle", "job", "run_id", "line_bytes", "chains", "rounds", "fanout", "group", "threads",
                    "prefetch", "k_lines", "lines_M", "n", "min_seconds", "p1_seconds", "median_seconds",
                    "p99_seconds", "max_seconds", "rho_cpu_lines_per_s_at_median", "best_at_line_bytes",
                    "cpu_coverage", "allowed_logical_cpus", "node_online_logical_cpus", "sockets_allowed",
                    "workers", "workers_pinned", "mempolicy", "memory_nodes", "region_placement", "placement_scope",
                    "rate_basis")


def cpu_route_rows(r):
    cpl = r.meta.get("cpu_placement") or {}
    soc = cpl.get("sockets") or {}
    out = []
    for k, grp in cpu_route_cells(r).items():
        d = stats.describe([float(x["seconds"]) for x in grp])
        kk = int(grp[0]["k_lines"])
        out.append({"bundle": r.bundle, "job": r.job, "run_id": r.run_id, "line_bytes": int(grp[0]["line_bytes"]),
                    "chains": int(k[0]), "rounds": int(k[1]), "fanout": int(k[2]), "group": int(k[3]),
                    "threads": int(k[4]), "prefetch": k[5], "k_lines": kk, "lines_M": int(grp[0]["lines_M"]),
                    "n": d["n"], "min_seconds": d["min"], "p1_seconds": d["p1"], "median_seconds": d["median"],
                    "p99_seconds": d["p99"], "max_seconds": d["max"],
                    "rho_cpu_lines_per_s_at_median": kk / d["median"],
                    "cpu_coverage": cpl.get("coverage"),
                    "allowed_logical_cpus": "%s of %s (%s)" % (cpl.get("allowed_cpu_count"),
                                                              cpl.get("node_online_cpu_count"),
                                                              cpl.get("allowed_cpus")),
                    "node_online_logical_cpus": cpl.get("node_online_cpu_count"),
                    "sockets_allowed": "; ".join("socket %s: %s of %s" % (s, soc[s].get("allowed"),
                                                                           soc[s].get("online"))
                                                 for s in sorted(soc)),
                    "workers": cpl.get("workers"),
                    "workers_pinned": "yes" if cpl.get("workers_pinned") else (
                        "no (not pinned)" if cpl.get("workers_pinned") is False else None),
                    "mempolicy": cpl.get("mempolicy"), "memory_nodes": cpl.get("mems_allowed_list"),
                    "region_placement": cpl.get("region_placement"),
                    "placement_scope": cpl.get("scope") or "CPU placement not recorded",
                    "rate_basis": CPU_ROUTE_BASIS})
    out.sort(key=lambda x: (x["chains"], x["fanout"], x["group"], x["threads"], str(x["prefetch"])))
    top = max((x["rho_cpu_lines_per_s_at_median"] for x in out), default=None)
    for x in out:
        x["best_at_line_bytes"] = int(x["rho_cpu_lines_per_s_at_median"] == top)
    return out


CH_FIELDS = ("bundle", "job", "run_id", "mode", "chains", "rounds", "fanout", "line_bytes", "k_lines", "timing",
             "n", "n_hold_failures_excluded", "median_ms", "p1_ms", "p99_ms", "spread_p99_minus_p1_ms",
             "spread_share_of_median", "k_over_median_lines_per_s", "time_basis", "rate_basis")


def time_rows(r, keys):
    rows = [x for x in read_csv(os.path.join(r.path, "results.csv")) if x["warmup"] == "0"]
    cells, fails = {}, {}
    for x in rows:
        k = tuple(x[f] for f in keys)
        if common.valid_service(x):
            cells.setdefault(k + ("service",), []).append(x)
        elif common.is_response(x):
            cells.setdefault(k + ("response",), []).append(x)
        elif x.get("timing") == "service" and x.get("hold_ok") != "1":
            fails[k] = fails.get(k, 0) + 1
    return cells, fails


def chase_rows(r):
    keys = ("mode", "chains", "rounds", "fanout", "line_bytes")
    cells, fails = time_rows(r, keys)
    out = []
    for k, grp in cells.items():
        timing = k[-1]
        d = stats.describe([float(x[TIME_COL[timing]]) for x in grp])
        kl = int(grp[0]["k_lines"])
        spread = d["p99"] - d["p1"]
        out.append({"bundle": r.bundle, "job": r.job, "run_id": r.run_id, "mode": k[0], "chains": int(k[1]),
                    "rounds": int(k[2]), "fanout": int(k[3]), "line_bytes": int(k[4]), "k_lines": kl,
                    "timing": timing, "n": d["n"],
                    "n_hold_failures_excluded": fails.get(k[:-1], 0) if timing == "service" else None,
                    "median_ms": d["median"], "p1_ms": d["p1"], "p99_ms": d["p99"], "spread_p99_minus_p1_ms": spread,
                    "spread_share_of_median": spread / d["median"], "k_over_median_lines_per_s": kl / (d["median"] / 1e3),
                    "time_basis": TIME_BASIS[timing], "rate_basis": RATE_BASIS[timing]})
    out.sort(key=lambda x: (x["line_bytes"], x["mode"], x["chains"], x["fanout"], x["rounds"], x["timing"]))
    return out


DET_FIELDS = ("bundle", "job", "run_id", "line_bytes", "fanout", "mode", "chains", "rounds", "k_lines", "lines_M",
              "p", "timing", "n", "n_hold_failures_excluded", "median_ms", "p1_ms", "p99_ms", "median_p0_ms",
              "ratio_to_p0", "extra_ms", "slow_reads_median", "slow_reads_mean", "slow_lines_L", "k_p", "mu_L",
              "rho_host_lines_per_s", "rho_bundle", "rho_job", "rho_run_id", "rho_size_bytes",
              "rho_at_offered_parallelism", "reference_mu_over_rho_obs_ms", "extra_over_reference",
              "share_below_reference", "mu_L_over_extra_median_per_s", "k_p_over_extra_median_per_s",
              "share_above_p0_max", "auc_vs_p0", "time_basis", "p_basis", "reference_basis", "quotient_basis",
              "separation_basis", "rho_note")


def detect_cells(r):
    keys = ("p", "mode", "chains", "rounds", "fanout", "line_bytes")
    cells, fails = time_rows(r, keys)
    return cells, fails


def detect_rows(r, rho_sources, route="host"):
    cells, fails = detect_cells(r)
    realised = r.meta.get("realised_slow_lines") or {}
    out = []
    p_basis = P_BASIS
    if route == "peer":
        p_basis = PEER_P_BASIS if peer_observation(r)["supported"] else PEER_P_BASIS_QUALIFIED
    elif route == REGEN_ROUTE:
        p_basis = REGEN_P_BASIS
    for timing in ("service", "response"):
        base_k = [k for k in cells if k[-1] == timing and float(k[0]) == 0.0]
        if len(base_k) != 1:
            continue
        base = [float(x[TIME_COL[timing]]) for x in cells[base_k[0]]]
        bd = stats.describe(base)
        for k in sorted((k for k in cells if k[-1] == timing), key=lambda k: float(k[0])):
            grp = cells[k]
            vals = [float(x[TIME_COL[timing]]) for x in grp]
            d = stats.describe(vals)
            slow = [float(x["slow_reads_total"]) for x in grp]
            kl, M = int(grp[0]["k_lines"]), int(grp[0]["lines_M"])
            L = (realised.get(k[0]) or {}).get("slow_lines")
            mu = mu_L(L, M, kl) if isinstance(L, int) else None
            extra = d["median"] - bd["median"]
            srcs = rho_sources.get(int(k[5])) or [None]
            for src in srcs:
                rho = src["median_lines_per_s"] if src else None
                ref = (mu / rho * 1e3) if (mu is not None and rho) else None
                cn = (cross_bundle_note(r.bundle, src.get("bundle")) if (src and not src.get("borrowed")) else None)
                out.append({
                    "bundle": r.bundle, "job": r.job, "run_id": r.run_id, "line_bytes": int(k[5]),
                    "fanout": int(k[4]), "mode": k[1], "chains": int(k[2]), "rounds": int(k[3]), "k_lines": kl,
                    "lines_M": M, "p": k[0], "timing": timing, "n": d["n"],
                    "n_hold_failures_excluded": fails.get(k[:-1], 0) if timing == "service" else None,
                    "median_ms": d["median"], "p1_ms": d["p1"], "p99_ms": d["p99"], "median_p0_ms": bd["median"],
                    "ratio_to_p0": d["median"] / bd["median"], "extra_ms": extra,
                    "slow_reads_median": median_of(slow), "slow_reads_mean": sum(slow) / len(slow),
                    "slow_lines_L": L, "k_p": kl * float(k[0]), "mu_L": mu,
                    "rho_host_lines_per_s": rho, "rho_bundle": src.get("bundle") if src else None,
                    "rho_job": src["job"] if src else None, "rho_run_id": src["run_id"] if src else None,
                    "rho_size_bytes": src.get("size_bytes") if src else None,
                    "rho_at_offered_parallelism": src["offered_parallelism"] if src else None,
                    "reference_mu_over_rho_obs_ms": ref, "extra_over_reference": ratio(extra, ref),
                    "share_below_reference": (sum(1 for v in vals if v < ref) / float(len(vals)))
                    if ref is not None else None,
                    "mu_L_over_extra_median_per_s": (mu / (extra / 1e3)) if (mu and extra > 0) else None,
                    "k_p_over_extra_median_per_s": (kl * float(k[0]) / (extra / 1e3)) if (float(k[0]) > 0
                                                                                          and extra > 0) else None,
                    "share_above_p0_max": share_above(vals, bd["max"]), "auc_vs_p0": auc(vals, base),
                    "time_basis": TIME_BASIS[timing], "p_basis": p_basis,
                    "reference_basis": (REFERENCE_BASIS if route == "host" else (
                        PEER_REFERENCE_BASIS_BORROWED if src.get("borrowed") else PEER_REFERENCE_BASIS))
                    if ref is not None else None,
                    "quotient_basis": quotient_basis(timing),
                    "separation_basis": separation_basis(timing, len(vals), len(base)),
                    "rho_note": ("rho_obs: %s route, best observed median logical rate at this line size (%s); %s%s%s"
                                 % ("host" if route == "host" else "peer GPU", src["rate_interval"],
                                    THROUGHPUT_NOTE, (("; " + src["borrowed"]) if src.get("borrowed") else ""),
                                    ("; " + cn) if cn else "")
                                 ) if src else (
                        "no throughput run given" if route == "host" else REGEN_RHO_NOTE if route == REGEN_ROUTE else
                        "no peer-route throughput run in this bundle (%s) at this line size: no rate, reference or "
                        "floor; the separation columns are this run's own" % r.bundle)})
    return out


def peer_observation(r):
    from . import peerobs
    rec = (r.meta.get("slow_route") or {}).get("peer_gpu_otherwise_idle") if isinstance(r.meta.get("slow_route"), dict) \
        else None
    return peerobs.idle_observation(rec)


PEER_FIELDS = tuple({"rho_host_lines_per_s": "rho_peer_lines_per_s",
                     "reference_mu_over_rho_obs_ms": "reference_mu_over_rho_peer_obs_ms"}.get(f, f)
                    for f in DET_FIELDS) + ("slow_route", "realised_slow_read_share", "rho_H_stand_in_lines_per_s",
                                            "plug_in_floor_rho_peer_over_rho_H", "plug_in_floor_basis",
                                            "peer_gpu_observation", "peer_gpu_best_case_supported")


def detect_peer_rows(r, rho_peer):
    out = []
    for x in detect_rows(r, rho_peer, route="peer"):
        y = dict(x)
        y["rho_peer_lines_per_s"] = y.pop("rho_host_lines_per_s")
        y["reference_mu_over_rho_peer_obs_ms"] = y.pop("reference_mu_over_rho_obs_ms")
        rho_h = x["k_lines"] / (x["median_p0_ms"] / 1e3)
        y["slow_route"] = "peer"
        y["realised_slow_read_share"] = x["slow_reads_mean"] / float(x["k_lines"])
        y["rho_H_stand_in_lines_per_s"] = rho_h
        y["plug_in_floor_rho_peer_over_rho_H"] = (y["rho_peer_lines_per_s"] / rho_h
                                                  if y["rho_peer_lines_per_s"] else None)
        y["plug_in_floor_basis"] = (PLUG_IN_FLOOR_BASIS % TIME_NAME[x["timing"]]) if y["rho_peer_lines_per_s"] else None
        obs = peer_observation(r)
        y["peer_gpu_observation"] = obs["text"]
        y["peer_gpu_best_case_supported"] = int(obs["supported"])
        out.append(y)
    return out


REGEN_P_BASIS = ("p = nominal fraction of REBUILT lines (the placement hash's threshold): the region is in GPU memory "
                 "in full and holds an all-zero filler XORed with a Philox-4x32-10 pad keyed by the seed (line i = "
                 "G(K, i), meta.json slow_route.generator); the kernel does not read the lines of the hidden share, it "
                 "computes them from the key (the cheater's rebuild route); the other lines are read from HBM; no "
                 "GPU memory is freed")
REGEN_RHO_NOTE = ("regen-pad route: no fetch route, so no rho, no model reference and no plug-in floor; the "
                  "separation columns (extra_ms, ratio_to_p0, share_above_p0_max, auc_vs_p0) are this run's own; a "
                  "negative extra_ms is a rebuild FASTER than the honest read; a POSITIVE extra_ms is an upper bound "
                  "from THIS implementation (mcl_round_acc_regen: a per-lane branch, so a warp with one rebuilt line in "
                  "a batch may wait for the rebuild as well as for its loads, at large p too), not a rebuild cost and "
                  "not evidence that a deadline detects the pad cheater; the claim the data can carry is the "
                  "one-sided one: where extra_ms <= 0 this cheater is not slower")
REGEN_PEER_NA = "not applicable: the regen-pad route uses the measuring GPU alone"


def detect_regen_rows(r):
    out = []
    for x in detect_rows(r, {}, route=REGEN_ROUTE):
        y = dict(x)
        y["rho_peer_lines_per_s"] = y.pop("rho_host_lines_per_s")
        y["reference_mu_over_rho_peer_obs_ms"] = y.pop("reference_mu_over_rho_obs_ms")
        y["slow_route"] = REGEN_ROUTE
        y["realised_slow_read_share"] = x["slow_reads_mean"] / float(x["k_lines"])
        y["rho_H_stand_in_lines_per_s"] = x["k_lines"] / (x["median_p0_ms"] / 1e3)
        y["plug_in_floor_rho_peer_over_rho_H"] = None
        y["plug_in_floor_basis"] = None
        y["peer_gpu_observation"] = REGEN_PEER_NA
        y["peer_gpu_best_case_supported"] = None
        out.append(y)
    return out


LIM_FIELDS = ("source", "bundle", "job", "run_id", "mode", "chains", "rounds", "fanout", "line_bytes", "k_lines",
              "timing", "median_ms", "rho_H_stand_in_lines_per_s", "route", "rho_bundle", "rho_job", "rho_run_id",
              "rho_size_bytes", "rho_lines_per_s", "rho_at_offered_parallelism", "rho_over_rho_H", "denominator",
              "ratio_basis", "rho_label", "rate_basis")

ROUTE_NAME = {"host": "host (PCIe, GPU loads)", "peer": "peer GPU (NVLink available; fabric not observed)",
              "cpu": "CPU"}


def best_rates(tp_rows, cpu_runs):
    out = {}
    for x in tp_rows:
        if x["best_observed"] and x["route"] in ROUTE_NAME:
            lab = THROUGHPUT_NOTE
            if x["route"] == "cpu":
                lab = "%s; %s" % (x["scope"] or "CPU placement not recorded", THROUGHPUT_NOTE)
            out.setdefault((x["route"], x["line_bytes"]), []).append(dict(x, label=lab))
    for r in cpu_runs:
        rates = cpu_route_rates(r)
        if rates:
            b = max(rates, key=lambda z: z["rate"])
            scope = ((r.meta.get("cpu_placement") or {}).get("scope")) or "CPU placement not recorded"
            out.setdefault(("cpu", int(r.line_bytes)), []).append({
                "bundle": r.bundle, "job": r.job, "run_id": r.run_id, "size_bytes": None,
                "median_lines_per_s": b["rate"],
                "offered_parallelism": b["offered_parallelism"],
                "label": "cpu_route k/median(seconds); %s; %s" % (scope, THROUGHPUT_NOTE)})
    return out


def limit_rows(chase, detect_p0, rates):
    out = []
    honest = [("chase", x) for x in chase] + [("detect p=0", x) for x in detect_p0]
    for src, x in honest:
        rho_h = x["k_lines"] / (x["median_ms"] / 1e3)
        for route in ("host", "peer", "cpu"):
            for s in rates.get((route, x["line_bytes"]), []):
                cn = cross_bundle_note(x["bundle"], s.get("bundle"))
                out.append({"source": src, "bundle": x["bundle"], "job": x["job"], "run_id": x["run_id"],
                            "mode": x["mode"], "chains": x["chains"], "rounds": x["rounds"], "fanout": x["fanout"],
                            "line_bytes": x["line_bytes"], "k_lines": x["k_lines"], "timing": x["timing"],
                            "median_ms": x["median_ms"], "rho_H_stand_in_lines_per_s": rho_h,
                            "route": ROUTE_NAME[route], "rho_bundle": s.get("bundle"), "rho_job": s["job"],
                            "rho_run_id": s["run_id"], "rho_size_bytes": s.get("size_bytes"),
                            "rho_lines_per_s": s["median_lines_per_s"],
                            "rho_at_offered_parallelism": s["offered_parallelism"],
                            "rho_over_rho_H": s["median_lines_per_s"] / rho_h,
                            "denominator": denominator_label(src, x), "ratio_basis": RATIO_BASIS,
                            "rho_label": s["label"] + (("; " + cn) if cn else ""),
                            "rate_basis": RATE_BASIS[x["timing"]]})
    return out


def honest_p0(det):
    out, seen = [], set()
    for x in det:
        if float(x["p"]) == 0.0 and (x["bundle"], x["run_id"], x["timing"]) not in seen:
            seen.add((x["bundle"], x["run_id"], x["timing"]))
            out.append({k: x[k] for k in ("bundle", "job", "run_id", "mode", "chains", "rounds", "fanout",
                                          "line_bytes", "k_lines", "timing", "median_ms")})
    return out


SERIES_ID = ("bundle", "job", "run_id", "line_bytes", "fanout", "mode", "chains", "rounds", "k_lines", "timing",
             "rho_bundle", "rho_job", "rho_run_id", "rho_size_bytes", "rho_at_offered_parallelism")
SERIES_FIELDS = ("series",) + SERIES_ID + ("rho_host_lines_per_s", "ratio_basis", "reference_basis",
                                           "illustration_basis")


def costlaw_table(det):
    def ident(x):
        return tuple(x.get(f) for f in SERIES_ID)

    def order(t):
        return tuple("" if v is None else str(v) for v in t)

    groups = {}
    for x in det:
        groups.setdefault("b%d_nu%d_%s" % (x["line_bytes"], x["fanout"], x["timing"]), set()).add(ident(x))
    names = {}
    for base, ids in groups.items():
        ids = sorted(ids, key=order)
        for i, t in enumerate(ids):
            names[t] = base if len(ids) == 1 else "%s_s%d" % (base, i + 1)
    cols = sorted(set(names.values()))
    ps = sorted({x["p"] for x in det}, key=float)
    cell, first = {}, {}
    for x in det:
        n = names[ident(x)]
        if (x["p"], n) in cell:
            raise SystemExit("REFUSED: costlaw.csv: two detect rows with one identity at p = %s (%s); the same runs "
                             "given twice? Give each runs directory once" % (
                                 x["p"], ", ".join("%s=%s" % kv for kv in zip(SERIES_ID, ident(x)))))
        first.setdefault(n, x)
        rr = ratio(x["reference_mu_over_rho_obs_ms"], x["median_p0_ms"])
        cell[(x["p"], n)] = (x["ratio_to_p0"], rr, (1.0 + rr) if rr is not None else None)
    fields = ["p", "p_percent"]
    for n in cols:
        fields += ["ratio_" + n, "reference_ratio_" + n, "additive_no_overlap_illustration_" + n]
    rows = []
    for p in ps:
        row = {"p": p, "p_percent": float(p) * 100.0}
        for n in cols:
            v = cell.get((p, n))
            if v:
                row["ratio_" + n], row["reference_ratio_" + n], row["additive_no_overlap_illustration_" + n] = v
        rows.append(row)
    key = []
    for n in cols:
        x = first[n]
        cn = cross_bundle_note(x.get("bundle"), x.get("rho_bundle"))
        key.append(dict({f: x.get(f) for f in SERIES_ID}, series=n, rho_host_lines_per_s=x["rho_host_lines_per_s"],
                        ratio_basis="median at this p / median at p = 0 of the same run directory, %s; measured"
                        % TIME_NAME[x["timing"]],
                        reference_basis=("reference_mu_over_rho_obs_ms / median at p = 0; " + REFERENCE_BASIS
                                         + ("; " + cn if cn else ""))
                        if x["rho_host_lines_per_s"] else "no throughput run given: no reference",
                        illustration_basis=ILLUSTRATION_BASIS if x["rho_host_lines_per_s"] else None))
    return fields, rows, key


def parse_ranges(rows):
    return sorted((int(a), int(b), who) for a, b, who in rows)


def overlaps(ranges):
    out = []
    rs = sorted(ranges)
    for i in range(1, len(rs)):
        for j in range(i):
            if rs[j][1] >= rs[i][0] and rs[i][1] >= rs[j][0]:
                out.append((rs[j][2], rs[i][2]))
    return out


def temperature_scopes(g):
    def rng(sel):
        t = [float(x[w + "_temp_c"]) for x in sel for w in ("start", "end") if x.get(w + "_temp_c")]
        return "%s-%s C" % (fnum(min(t)), fnum(max(t))) if t else "none recorded"
    return "all runs, both GPUs %s; production runs, both GPUs %s; measuring GPU, all runs %s; peer GPU, all runs " \
           "%s" % (rng(g), rng([x for x in g if x.get("role") == "production"]),
                   rng([x for x in g if x.get("gpu_role") == "measuring"]),
                   rng([x for x in g if x.get("gpu_role") == "peer"]))


def placement_summary(runs):
    groups = {}
    for r in runs:
        cp = r.meta.get("cpu_placement") or {}
        if not cp.get("coverage"):
            continue
        n = r.meta.get("numa") or {}
        t = "%s; CPUs %s; memory %s; memory policy %s; memory nodes %s; region: %s" % (
            cp.get("coverage"), cp.get("allowed_cpus"),
            "bound (policy) to node %s" % n.get("target_node") if n.get("numa_bound") is True else "not bound",
            cp.get("mempolicy"), cp.get("mems_allowed_list"), cp.get("region_placement"))
        groups.setdefault(t, []).append(r.run_id)
    return sorted(groups.items())


def check_rows(runs, runs_dirs, env, lat, n_table=None):
    out = []

    def add(cid, what, ok, detail):
        out.append({"id": cid, "check": what, "result": ("PASS" if ok else "FAIL") if ok is not None else "INFO",
                    "detail": detail})

    for root in runs_dirs:
        lst = os.path.normpath(root) + ".sha256"
        name = os.path.basename(os.path.normpath(root))
        if not os.path.isfile(lst):
            add("C01", "raw files of %s equal the import's list" % name, None, "no %s: not checked"
                % os.path.basename(lst))
            continue
        want = {}
        with open(lst) as f:
            for line in f:
                h, rel = line.rstrip("\n").split("  ", 1)
                want[rel] = h
        have = {}
        for dp, dn, fn in os.walk(root):
            dn.sort()
            for x in sorted(fn):
                p = os.path.join(dp, x)
                have[os.path.relpath(p, root).replace(os.sep, "/")] = evidence.sha256_file(p)
        diff = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
        add("C01", "raw files of %s equal the import's list (%s)" % (name, os.path.basename(lst)), not diff,
            "%d files listed, %d on disk, %d differ%s" % (len(want), len(have), len(diff),
                                                       (": " + ", ".join(diff[:5])) if diff else ""))
    bad = [r for r in runs if r.problems]
    add("C02", "every run directory is complete evidence (evidence.run_problems; production thresholds for "
        "production runs)", not bad, "%d run directories, %d with problems%s" % (
            len(runs), len(bad), (": " + "; ".join("%s: %s" % (r.run_id, "; ".join(r.problems)) for r in bad[:5]))
            if bad else ""))
    for root in runs_dirs:
        for path, cluster, smoke, jobs in manifests(root):
            lines_all, ok_all = [], True
            for name, job in jobs:
                lines, ok = evidence.job_problems(root, name, job, cluster=cluster, smoke_job=smoke)
                ok_all = ok_all and ok
                lines_all.append("%s %s: %s" % (name, job, "OK" if ok else "; ".join(
                    x for x in lines if x.startswith("PROBLEM"))))
            add("C03", "every job of %s has a complete run of every variant (evidence.job_problems)" % path, ok_all,
                " | ".join(lines_all))
            if smoke:
                digest = manifest_gate_digests(root).get(path)
                groot, rpath, rep, probs = gate_report_for(runs_dirs, smoke, cluster, digest, home=root)
                if rep is not None:
                    probs = probs + evidence.report_problems(rep, smoke) + evidence.report_file_problems(groot, rep)
                    prod = [r for r in runs if r.root == root and r.role == "production"
                            and r.job in {j for _, j in jobs}]
                    probs += run_gate_problems(prod, rep)
                where = "" if (groot is None or groot == root) else " (in %s, the bundle of the smoke job)" % \
                    os.path.basename(os.path.normpath(groot))
                more = ""
                if rep is not None and not probs:
                    if digest:
                        more += "; sha256 %s equals the manifest's printed digest" % (digest[:8] + "…")
                    gp = sorted({evidence.program_of(r.meta) for r in runs if r.root == root
                                 and r.role == "production" and r.job in {j for _, j in jobs}
                                 and evidence.GATE_KINDS.get(evidence.program_of(r.meta))})
                    if gp:
                        more += "; gate items of %s present and PASS" % ", ".join(gp)
                add("C04", "smoke report of job %s: a full pass on unchanged files (evidence.report_problems, "
                    "report_file_problems)" % smoke, not probs,
                    "; ".join(probs) if probs else "%s: format %s, verdict %s, %d items, %d files%s%s"
                    % (os.path.basename(rpath), rep.get("format"), rep.get("verdict"), len(rep.get("items") or []),
                       len(rep.get("files") or {}), where, more))
    lost, items, short = 0, 0, []
    for r in runs:
        sup = r.meta.get("support") or {}
        for lab, it in sorted((sup.get("items") or {}).items()):
            items += 1
            lost += int(it.get("lost") or 0)
            if it.get("valid") != it.get("planned"):
                short.append("%s %s: %s of %s" % (r.run_id, lab, it.get("valid"), it.get("planned")))
    add("C06", "every requested item has its planned number of valid samples (meta.json support)", not short,
        "%d items in %d runs, %d samples lost%s" % (items, len(runs), lost, (": " + "; ".join(short[:8])) if short
                                                     else ""))
    if n_table is not None:
        cells, probs = n_table[0], n_table[1]
        nb = n_table[2] if len(n_table) > 2 else 0
        add("C06b", "every table cell's n equals what its run's arguments plan (latency: reps x reads; chase, detect, "
            "throughput%s: reps)" % (" (link.csv, detect_batched.csv: %d rows, reps)" % nb if nb else ""), not probs, "%d table rows checked%s" % (cells, (": " + "; ".join(probs[:8]))
                                                                         if probs else ""))
    hf, hw, ns, by_csv = 0, 0, 0, set()
    has_db = any(r.program == "detect_batched" for r in runs)
    for r in runs:
        p = os.path.join(r.path, "results.csv")
        if r.program not in ("chase", "detect", "throughput", "detect_batched") or not os.path.isfile(p):
            continue
        by_csv.add(r.key())
        for x in read_csv(p):
            if x.get("timing") == "service":
                ns += 1
                if x.get("hold_ok") != "1":
                    if x.get("warmup") == "0":
                        hf += 1
                    else:
                        hw += 1
    add("C07", "device-service launches whose hold failed (hold_ok != 1), in the results.csv files of the chase, "
        "detect%s and throughput runs (warm-up launches included)" % (", detect_batched (its honest service rows)"
                                                                       if has_db else ""), hf == 0,
        "%d of %d service launches in results.csv files (measured: %d, warm-up: %d)" % (hf + hw, ns, hf, hw))
    held = [(r, (r.meta.get("hold") or {})) for r in runs if r.key() not in by_csv
            and isinstance((r.meta.get("hold") or {}).get("service_launches"), int)]
    mf = sum(int(h.get("hold_failures") or 0) for _, h in held)
    mn = sum(h["service_launches"] for _, h in held)
    add("C07b", "device-service launches whose hold failed, from the hold counters in meta.json of the runs that have "
        "no results.csv counted in C07 (selfcheck)", (mf == 0) if held else None,
        ("%d of %d service launches (%s); with C07's: %d of %d" % (
            mf, mn, "; ".join("%s: %s of %s" % (r.run_id, h.get("hold_failures"), h["service_launches"])
                              for r, h in held), hf + hw + mf, ns + mn)) if held else "no such run")
    for b in sorted({x["bundle"] for x in env}):
        eb = [x for x in env if x["bundle"] == b]
        meas = sorted({x["gpu_uuid"] for x in eb if x.get("gpu_role") == "measuring"})
        peer = sorted({x["gpu_uuid"] for x in eb if x.get("gpu_role") == "peer"})
        nogpu = all(str(x.get("gpu_role") or "").startswith("none") for x in eb)
        add("C08", "one measuring GPU and one peer GPU across all runs of %s" % b,
            None if nogpu else (len(meas) == 1 and len(peer) <= 1),
            ("no run of this bundle used a GPU (%s); nodes: %s" % (
                ", ".join(sorted({str(x["program"]) for x in eb})), ", ".join(sorted({str(x["host"]) for x in eb}))))
            if nogpu else "measuring: %s; peer: %s; nodes: %s" % (
                ", ".join(meas), ", ".join(peer) or "none", ", ".join(sorted({str(x["host"]) for x in eb}))))
    g = [x for x in env if x.get("gpu_uuid")]
    bad = []
    for x in g:
        for t in ("start", "end"):
            if x.get(t + "_pstate") != "P0" or x.get(t + "_sm_mhz") != x.get("sm_max_mhz") or \
                    x.get(t + "_throttle_reasons_hex") not in ("0x0000000000000000", "0x0") or \
                    x.get(t + "_throttle_reasons_active") != "none":
                bad.append("%s %s %s" % (x["run_id"], x["gpu_uuid"][-6:], t))
        if x.get("start_sw_power_cap_us") != x.get("end_sw_power_cap_us"):
            bad.append("%s %s SW power capping counter %s -> %s" % (x["run_id"], x["gpu_uuid"][-6:],
                                                                   x.get("start_sw_power_cap_us"),
                                                                   x.get("end_sw_power_cap_us")))
    add("C09a", "nvidia-smi at the start and the end of every run (sampled times, not continuous monitoring): P0, SM "
        "clock at its maximum, no clock-event reason active, SW power-capping counter unchanged", not bad,
        "%d GPU records; SM clocks %s MHz (max %s); temperature at those times: %s%s" % (
            len(g), ",".join(sorted({x.get("start_sm_mhz") for x in g} | {x.get("end_sm_mhz") for x in g})),
            ",".join(sorted({str(x.get("sm_max_mhz")) for x in g})), temperature_scopes(g),
            (": " + "; ".join(bad[:8])) if bad else ""))
    s = [x for x in g if x.get("launches_sampled") and x.get("gpu_role") == "measuring"]
    nz = sum(int(x["sample_clock_reasons_nonzero"]) for x in s)
    smin = min(float(x["sample_sm_mhz_min"]) for x in s) if s else None
    smax = max(float(x["sample_sm_mhz_max"]) for x in s) if s else None
    ecov = endpoint_rows(runs, env)
    inc_m = [(x, c) for x, c in ecov if x["gpu_role"] == "measuring" and not c["complete"]]
    from . import peerobs
    exp_n = sum(c["endpoints_expected"] for x, c in ecov if x["gpu_role"] == "measuring")
    got_n = sum(c["endpoints_complete"] for x, c in ecov if x["gpu_role"] == "measuring")
    gpu_runs = [r for r in runs if r.program in ("latency", "chase", "detect", "throughput") + BATCHED_TABULATED
                and r.has_rows]
    denom_ok = exp_n > 0 and bool(s) and got_n > 0
    c09b_ok = (nz == 0 and smin == smax and not inc_m and denom_ok)
    if not denom_ok and not gpu_runs:
        c09b_ok = None
    add("C09b", "NVML samples of the measuring GPU before and after every launch (sampled times): SM clock and "
        "clock-event reasons", c09b_ok,
        "%d runs, %d launches sampled; SM clock %s-%s MHz; %d samples with a non-zero reason; temperature %s-%s C "
        "(measuring GPU, at the sampled launches, all runs); power up to %s W%s" % (
            len(s), sum(int(x["launches_sampled"]) for x in s), fnum(smin), fnum(smax), nz,
            fnum(min(float(x["sample_temp_c_min"]) for x in s)) if s else "?",
            fnum(max(float(x["sample_temp_c_max"]) for x in s)) if s else "?",
            fnum(max(float(x["sample_power_w_max"]) for x in s)) if s else "?",
            (("; ENDPOINT COVERAGE INCOMPLETE in %d run(s) (endpoint_coverage.csv): %s" % (
                len(inc_m), " | ".join("%s (bundle %s): %s" % (x["run_id"], x["bundle"], peerobs.coverage_text(c))
                                       for x, c in inc_m[:3]))) if inc_m else "") +
             ("" if denom_ok else "; EMPTY DENOMINATOR: %d endpoints expected, %d usable, %d runs with samples (never a "
                                  "pass%s)" % (exp_n, got_n, len(s), "; no GPU launch rows: not applicable"
                                               if not gpu_runs else ""))))
    pruns = [r for r in runs if is_peer(r) and r.has_rows]
    if pruns:
        pcov = {(x["bundle"], x["run_id"]): (x, c) for x, c in ecov if x["gpu_role"] == "peer"}

        def no_sample(key):
            return key not in pcov or not any(pcov[key][1]["fields"][k][w] for k in peerobs.SAMPLE_KEYS
                                              for w in ("before", "after"))
        nosample = [r.run_id for r in pruns if no_sample(r.key())]
        agg = {k: sum(c[k] for _, c in pcov.values()) for k in ("launch_rows", "endpoints_expected",
                                                                "endpoints_complete", "missing", "idle", "adverse",
                                                                "sm_below_max")}
        sms = [v for _, c in pcov.values() for v in c["sm"]]
        mems = [v for _, c in pcov.values() for v in c["mem"]]
        temps = [v for _, c in pcov.values() for v in c["temp"]]
        pows = [v for _, c in pcov.values() for v in c["power"]]
        bad_clock = [k[1] for k, (_, c) in pcov.items() if c["sm"] and min(c["sm"]) != max(c["sm"])]
        clean = (len(pcov) == len(pruns) and not nosample and agg["missing"] == 0 and agg["idle"] == 0
                 and agg["adverse"] == 0 and agg["sm_below_max"] == 0 and not bad_clock
                 and all(c["complete"] for _, c in pcov.values()))
        why = []
        for key, (x, c) in sorted(pcov.items()):
            if not c["complete"] or c["idle"] or c["adverse"] or c["sm_below_max"]:
                why.append("%s: %s" % (key[1], peerobs.coverage_text(c)))
        add("C09c", "NVML samples of the PEER GPU before and after every launch of the peer-route detect runs "
            "(sampled times): SM clock constant and at its maximum, clock-event reasons", clean,
            "%d peer-route runs, %d launch rows, %d endpoints expected (before + after every launch), %d with all five "
            "fields; missing observations: %d endpoint(s); idle-SM behaviour (GpuIdle reason only; a passive peer "
            "serving loads need not execute SM work): %d endpoint(s); SM clock below the GPU's maximum: %d "
            "endpoint(s); adverse clock/power events (any other reason): %d endpoint(s); SM clock %s-%s MHz; "
            "memory clock %s-%s MHz; temperature %s-%s C; power up to %s W%s%s%s" % (
                len(pruns), agg["launch_rows"], agg["endpoints_expected"], agg["endpoints_complete"], agg["missing"],
                agg["idle"], agg["sm_below_max"], agg["adverse"], fnum(min(sms)) if sms else "?",
                fnum(max(sms)) if sms else "?", fnum(min(mems)) if mems else "?", fnum(max(mems)) if mems else "?",
                fnum(min(temps)) if temps else "?", fnum(max(temps)) if temps else "?",
                fnum(max(pows)) if pows else "?",
                ("; SM clock not constant: " + ", ".join(bad_clock)) if bad_clock else "",
                ("; no peer sample at all: " + ", ".join(nosample)) if nosample else "",
                ("; per run: " + " | ".join(why[:4])) if why else ""))
    ranges, probs, seen, nrows = [], [], {}, 0
    for r in runs:
        nr = r.meta.get("nonce_range") or {}
        if not nr:
            continue
        lo, hi = int(nr["first"]), int(nr["last_usable"])
        ranges.append((lo, hi, r.run_id))
        seed = r.args.get("seed")
        for fn in ("results.csv", "launches.csv"):
            p = os.path.join(r.path, fn)
            if not os.path.isfile(p) or (r.program == "latency" and fn == "results.csv"):
                continue
            for x in read_csv(p):
                if not x.get("nonce_index"):
                    continue
                i = int(x["nonce_index"])
                nrows += 1
                if not lo <= i <= hi:
                    probs.append("%s row nonce_index %d outside [%d, %d]" % (r.run_id, i, lo, hi))
                if x.get("nonce") and x["nonce"] != "%016x" % spec.nonce(seed, i):
                    probs.append("%s nonce of index %d is not nonce(seed, index)" % (r.run_id, i))
                if i in seen:
                    probs.append("nonce_index %d used by %s and %s" % (i, seen[i], r.run_id))
                seen[i] = r.run_id
    for root in runs_dirs:
        d = os.path.join(root, "nonce-ranges")
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            with open(os.path.join(d, fn)) as f:
                rec = json.load(f)
            match = [x for x in ranges if x[2] == rec.get("run_id")]
            if not match or (match[0][0], match[0][1]) != (int(rec.get("first")), int(rec.get("last_usable"))):
                probs.append("reservation %s does not match its run's meta.json nonce_range" % fn)
    ov = overlaps(ranges)
    add("C10", "nonce ranges disjoint; every launch with a reserved nonce index (a row of results.csv or launches.csv "
        "with a nonce_index) inside its run's range, its nonce equal to nonce(seed, index), no index used twice; the "
        "untimed checks' fixed check nonce (spec.CHECK_NONCE_INDEX, the same in every run) is not such a launch",
        not ov and not probs, "%d runs with a range, %d launches with reserved indices; %d overlapping pairs%s" % (
            len(ranges), nrows, len(ov), (": " + "; ".join(probs[:5] + ["%s/%s" % o for o in ov[:5]]))
            if (probs or ov) else ""))
    det = [r for r in runs if r.program == "detect" and not r.not_measured()]
    dbad = []
    for r in det:
        c = r.meta.get("checks") or {}
        ps = [p for p in (r.args.get("p") or [])]
        for p in ps:
            x = c.get(p) or {}
            if not (x.get("ok") is True and x.get("answer_kernel_ok") is True and not x.get("chain_mismatches")):
                dbad.append("%s p=%s" % (r.run_id, p))
        if c.get("answer_independent_of_p") is not True:
            dbad.append("%s answer depends on p" % r.run_id)
    add("C11a", "detect: for every p the GPU answer (check nonce) equals the answer from its per-chain values, the "
        "checked chains (finals and slow-read counts) equal the Python reference, and the answer is the same for "
        "every p (meta.json checks)", not dbad, "%d detect runs, %d p values checked%s" % (
            len(det), sum(len(r.args.get("p") or []) for r in det), (": " + "; ".join(dbad)) if dbad else ""))
    measured = [r for r in runs if not r.not_measured()]
    nok = [r.run_id for r in measured if r.meta.get("checks_ok") is not True]
    add("C11b", "every run's correctness checks passed (checks_ok, checks_status)", not nok,
        "%d runs; levels: %s%s" % (len(measured), ", ".join(sorted({"%s=%s" % (r.program, r.meta.get("checks_level") or
                                                                               r.meta.get("checks_status"))
                                                                   for r in measured})), (": " + ", ".join(nok))
                                  if nok else ""))
    fe = [x for x in lat if x.get("reference_finals_equal") is not True]
    add("C11c", "latency: every launch's final chain value equals the Python reference (recomputed here for every "
        "launch, not only the first per route and size)", (not fe) if lat else None,
        ("%d cells, %d launches%s" % (len(lat), sum(int(x["launches"]) for x in lat),
                                      (": " + ", ".join("%s %s %s" % (x["run_id"], x["route"], x["size_bytes"])
                                                        for x in fe)) if fe else "")) if lat else
        "not applicable: 0 cells, 0 launches: no production latency measurement is tabulated in this report (a smoke "
        "job's latency launches are not tabulated and were not replayed here)")
    nb = []
    for r in runs:
        n = r.meta.get("numa") or {}
        if n.get("program_binds"):
            if not (n.get("numa_bound") is True and n.get("binding_verified") is True
                    and n.get("target_node") == n.get("gpu_numa_node")):
                nb.append(r.run_id)
    binders = [r for r in runs if (r.meta.get("numa") or {}).get("program_binds")]
    progs = {}
    for r in binders:
        progs[r.program] = progs.get(r.program, 0) + 1
    eff = sorted({str(effective_cpus(r.meta.get("numa") or {})[0]) for r in runs})
    alloc = sorted({str((r.meta.get("numa") or {}).get("allowed_cpus")) for r in runs})
    add("C12", "every run whose program binds host memory (meta.json numa.program_binds) has its memory policy "
        "bound to its GPU's NUMA node, and the binding verified (a memory policy; where the pages are was not "
        "observed)", not nb,
        "%d binding runs (%s); nodes %s; CPU masks of all runs %s%s%s" % (
            len(binders), ", ".join("%s %d" % kv for kv in sorted(progs.items())),
            ",".join(sorted({str((r.meta.get("numa") or {}).get("target_node")) for r in binders})),
            ",".join(eff),
            ("; allocated to the jobs before the bind: %s" % ",".join(alloc)) if alloc != eff else "",
            (": " + ", ".join(nb)) if nb else ""))
    for b in sorted({r.bundle for r in runs}):
        rb = [r for r in runs if r.bundle == b]
        trees = sorted({str(r.meta.get("code_tree_sha256")) for r in rb})
        commits = sorted({str((r.meta.get("git") or {}).get("commit")) for r in rb})
        dirty = [r.run_id for r in rb if (r.meta.get("git") or {}).get("code_dir_dirty") is not False]
        add("C13", "one code tree and one commit for every run of %s, the code directory clean" % b,
            len(trees) == 1 and len(commits) == 1 and not dirty,
            "code tree %s; commit %s%s" % (", ".join(trees), ", ".join(commits),
                                           ("; dirty: " + ", ".join(dirty)) if dirty else ""))
    iv = sorted((r.meta.get("start_time") or "", r.meta.get("end_time") or "", r.job, r.run_id) for r in runs)
    clash = [(a[3], b[3]) for i, a in enumerate(iv) for b in iv[i + 1:] if a[2] != b[2] and b[0] < a[1]]
    add("C14", "runs of different jobs do not overlap in time (meta.json start_time, end_time)", not clash,
        "%d runs from %s to %s%s" % (len(iv), iv[0][0] if iv else "?", max(x[1] for x in iv) if iv else "?",
                                     (": " + "; ".join("%s / %s" % c for c in clash[:5])) if clash else ""))
    add("C15", "CPU placement of the CPU-route runs, as recorded (meta.json cpu_placement: coverage, CPU mask, memory "
        "policy, memory nodes, region placement; numa: whether host memory was bound)", None,
        " | ".join("%s: %s" % (", ".join(ids), t) for t, ids in placement_summary(runs)) or "no CPU-route run")
    zs, skipped = [], []
    for r in det:
        if not r.has_rows:
            continue
        cells, _ = detect_cells(r)
        real = r.meta.get("realised_slow_lines") or {}
        for k, grp in sorted(cells.items()):
            L = (real.get(k[0]) or {}).get("slow_lines")
            try:
                kl, M = int(grp[0]["k_lines"]), int(grp[0]["lines_M"])
            except (TypeError, ValueError):
                skipped.append(r.run_id)
                continue
            if not isinstance(L, int) or not L:
                continue
            counts = [fl(x["slow_reads_total"]) for x in grp]
            if None in counts or not 0 < L < M:
                skipped.append(r.run_id)
                continue
            f = L / float(M)
            mean = sum(counts) / len(grp)
            se = math.sqrt(kl * f * (1 - f) / len(grp))
            zs.append(((mean - kl * f) / se, r.run_id, k[0], k[-1]))
    worst = max(zs, key=lambda z: abs(z[0])) if zs else None
    add("C16", "detect: mean realised slow reads per launch against k L/M (binomial standard error)", None,
        "%d cells with p > 0; |z| > 2 in %d, |z| > 3 in %d; largest |z| %s (%s p=%s %s)%s" % (
            len(zs), sum(1 for z in zs if abs(z[0]) > 2), sum(1 for z in zs if abs(z[0]) > 3),
            fnum(abs(worst[0])) if worst else "?", worst[1] if worst else "", worst[2] if worst else "",
            worst[3] if worst else "",
            ("; %d cell(s) of %s skipped: non-numeric or impossible counts" % (
                len(skipped), ", ".join(sorted(set(skipped))))) if skipped else ""))
    nm = [(r, r.not_measured()) for r in runs if r.not_measured()]
    nr = [r for r in runs if r.program in ("chase", "detect", "throughput") and not r.has_rows
          and not r.not_measured()]
    if nm or nr:
        add("C19", "run directories that measured nothing (stopped before measuring, or no results.csv): inventoried in "
            "runs.csv, left out of every table and of the measurement checks; the other runs are reported", False,
            "%d not measured: %s%s" % (len(nm), "; ".join("%s (%s): exit status %s: %s" % (
                r.run_id, r.bundle, s[0], s[1]) for r, s in nm[:4]),
                ("; %d without results.csv: %s" % (len(nr), ", ".join("%s (status %s)" % (
                    r.run_id, r.meta.get("status")) for r in nr[:4]))) if nr else ""))
    gate, why = [], {}
    mdig = {}
    for root in runs_dirs:
        dg = manifest_gate_digests(root)
        for path, cluster, smoke, jobs in manifests(root):
            for _, j in jobs:
                mdig[(root, j)] = dg.get(path)
    for r in runs:
        if r.role != "production":
            continue
        camp = r.meta.get("campaign") or {}
        prob = []
        sha = camp.get("report_sha256")
        if not sha:
            rep, rp = None, ["the run records no smoke report digest (campaign.report_sha256)"]
        else:
            groot, rpath, rep, rp = gate_report_for(runs_dirs, r.smoke_job, r.env.get("SLURM_CLUSTER_NAME"), sha,
                                                    home=r.root)
        if rep is None:
            prob += rp
        else:
            if camp.get("code_tree_sha256") != r.meta.get("code_tree_sha256"):
                prob.append("campaign code tree is not the run's")
            if mdig.get((r.root, r.job)) not in (None, sha):
                prob.append("the manifest prints another report digest (%s)" % mdig[(r.root, r.job)][:8])
            prob += run_gate_problems([r], rep)
        if prob:
            gate.append(r.run_id)
            why[r.run_id] = "; ".join(prob)
    add("C17", "every production run was gated by the smoke report in the bundle (meta.json campaign.report_sha256 "
        "= the report file's sha256; campaign code tree = the run's)", not gate,
        "%d production runs; smoke jobs %s%s" % (sum(1 for r in runs if r.role == "production"),
                                                 ",".join(sorted({r.smoke_job for r in runs if r.smoke_job})),
                                                 (": not: " + ", ".join("%s (%s)" % (g, why[g]) for g in gate))
                                                 if gate else ""))
    cont = [r for r in runs if r.program == "detect" and r.route is None]
    if cont:
        add("C18", "detect runs whose records name different slow routes (host or peer): withheld from every table",
            False, "%d run(s): %s" % (len(cont), " | ".join("%s (%s): %s" % (r.run_id, r.bundle, "; ".join(
                evidence.route_identity(r.meta, evidence.read_rows(os.path.join(r.path, "results.csv"))[0] or None)[1]))
                for r in cont[:3])))
    return out


def table_n_problems(r, kind, rows):
    a = r.args
    want = a.get("reps") * a.get("reads") if kind == "latency" else a.get("reps")
    return ["%s %s: n %s, the run's arguments plan %s" % (r.run_id, "/".join(str(x.get(k)) for k in (
        "route", "size_bytes", "mode", "chains", "fanout", "p", "timing", "offered_parallelism", "group") if x.get(k)
        is not None), x["n"], want) for x in rows if x["n"] != want]


SCOPE_COLS = ("cpu_allowed_logical", "cpu_node_logical", "cpu_coverage", "cpu_scope")
LINK_FIELDS = (("bundle", "job", "run_id", "kind", "line_bytes", "lines", "threads_requested", "chunk_bytes", "streams",
                "direction", "bytes", "rate", "n", "median", "p1", "p99", "min", "max", "best_observed", "label",
                "workers_allowed", "workers_used", "pieces", "max_worker_lines", "grows_4_to_all", "growth_4_to_all",
                "median_lines_per_s_at_4_workers", "median_lines_per_s_at_all_workers") + SCOPE_COLS +
               ("rate_basis", "growth_note", "note"))
LINK_RATE_BASIS = {"lines_per_s": "lines/s of one verified delivery: N x 1e9 / host_ns (host clock, the C call), "
                                  "rebuilt from the raw times; gathered on the host, copied to GPU memory",
                   "bytes_per_s_event": "bytes / CUDA event time of one verified bulk transfer"}


def link_rows(r):
    from . import link
    rows = read_csv(os.path.join(r.path, "results.csv"))
    summ, best = link.summaries(rows, r.meta)
    top = set()
    for b in best:
        if b["kind"] == "gather":
            top.add(("gather", str(b["line_bytes"]), str(b["lines"]), str(b["at_threads_requested"]),
                     str(b["at_chunk_bytes"]), str(b["at_streams"])))
        else:
            top.add(("bulk", str(b["direction"]), str(b["bytes"]), str(b["at_streams"])))
    out = []
    for s in summ:
        if s["value"] not in LINK_RATE_BASIS:
            continue
        g = s["kind"] == "gather"
        key = (("gather", str(s["line_bytes"]), str(s["lines"]), str(s["threads_requested"]), str(s["chunk_bytes"]),
                str(s["streams"])) if g else ("bulk", str(s["direction"]), str(s["bytes"]), str(s["streams"])))
        row = {"bundle": r.bundle, "job": r.job, "run_id": r.run_id, "kind": s["kind"], "rate": s["value"],
               "streams": int(s["streams"]), "n": s["n"], "median": s["median"], "p1": s["p1"], "p99": s["p99"],
               "min": s["min"], "max": s["max"], "best_observed": int(key in top),
               "label": BEST_LABEL if key in top else "the distribution of one configuration's samples; not a bound",
               "rate_basis": LINK_RATE_BASIS[s["value"]], "note": s.get("note")}
        if g:
            row.update({"line_bytes": int(s["line_bytes"]), "lines": int(s["lines"]),
                        "threads_requested": int(s["threads_requested"]), "chunk_bytes": int(s["chunk_bytes"])})
            for k in ("workers_allowed", "workers_used", "pieces", "max_worker_lines", "grows_4_to_all",
                      "growth_4_to_all", "median_lines_per_s_at_4_workers", "median_lines_per_s_at_all_workers",
                      "growth_note") + SCOPE_COLS:
                row[k] = s.get(k)
        else:
            row.update({"direction": s["direction"], "bytes": int(s["bytes"])})
        out.append(row)
    out.sort(key=lambda x: (x["kind"], x.get("line_bytes") or 0, x.get("direction") or "", x.get("lines") or 0,
                            x.get("bytes") or 0, x.get("threads_requested") or 0, x.get("chunk_bytes") or 0,
                            x["streams"]))
    return out


DB_FIELDS = (("bundle", "job", "run_id", "line_bytes", "fanout", "chains", "rounds", "geometry", "mode", "launch_path",
              "p", "timing", "n", "median_ms", "p1_ms", "p99_ms", "label", "own_path_p0_median_ms",
              "own_path_excess_median_ms", "path_difference_ms", "path_difference_p25_ms", "path_difference_p75_ms",
              "gpuload_cycle_median_ms", "gpuload_cycle_own_path_excess_median_ms", "ratio_to_gpuload_cycle",
              "excess_ratio_to_gpuload_cycle",
              "excess_median_response_ms", "ratio_to_honest", "gpuload_median_ms", "ratio_to_gpuload",
              "slow_visits_median", "staged_visits_median", "direct_visits_median", "cycles_median", "batches_median",
              "worker_batches_median", "worker_batches_per_batch_median", "piece_batches_median",
              "workers_allowed_median", "workers_used_max_median",
              "max_batch_lines_median", "c_ns_deliver_per_cycle", "c_ns_wait_gpu_per_cycle",
              "realised_slow_line_fraction") + SCOPE_COLS +
             ("p_meaning", "own_path_note", "path_difference_note", "vs_gpuload_cycle_note", "old_columns_note",
              "per_cycle_note", "comparators_note", "note"))


def detect_batched_rows(r):
    from . import detect_batched
    rows = read_csv(os.path.join(r.path, "results.csv"))
    out = []
    for s in detect_batched.summarize(rows, r.meta):
        row = {k: s.get(k) for k in DB_FIELDS}
        row.update({"bundle": r.bundle, "job": r.job, "run_id": r.run_id, "line_bytes": int(s["line_bytes"]),
                    "fanout": int(s["fanout"]), "chains": int(s["chains"]), "rounds": int(s["rounds"]),
                    "median_ms": s["median"], "p1_ms": s["p1"], "p99_ms": s["p99"], "label": DB_LABEL})
        out.append(row)
    out.sort(key=lambda x: (x["line_bytes"], x["chains"], -x["fanout"], x["timing"], x["mode"], float(x["p"])))
    return out


RUN_FIELDS = ("bundle", "run_id", "program", "job", "job_name", "role", "run_tag", "line_bytes", "fanout", "routes",
              "status", "checks_status", "evidence", "tabulated")


def gpu_pair(r):
    meas, peers = None, []
    for g in r.meta.get("gpus") or []:
        if g.get("device_index") == r.args.get("device", 0):
            meas = g.get("uuid")
        else:
            peers.append(g.get("uuid"))
    return meas, tuple(sorted(peers))


def run_node(r):
    return (r.meta.get("host") or {}).get("hostname")


def pair_identity(a, b):
    ga, gb = gpu_pair(a), gpu_pair(b)

    def known_peer(g):
        return bool(g[1]) and all(g[1]) and g[0] not in g[1]

    def cmp(x, y, ok_x, ok_y):
        return "UNKNOWN" if not (ok_x and ok_y) else ("SAME" if x == y else "DIFFERENT")
    return (cmp(run_node(a), run_node(b), bool(run_node(a)), bool(run_node(b))),
            cmp(ga[0], gb[0], bool(ga[0]), bool(gb[0])),
            cmp(ga[1], gb[1], known_peer(ga), known_peer(gb)))


def borrowed_note(runs, r, s):
    ref = [x for x in runs if x.bundle == s.get("bundle") and x.run_id == s.get("run_id")]
    if not ref:
        return "BORROWED rate: its run is not among the given runs"
    a, b = gpu_pair(ref[0]), gpu_pair(r)
    host_a, host_b = run_node(ref[0]), run_node(r)
    node, meas, peer = pair_identity(ref[0], r)
    return ("BORROWED from bundle %s, job %s, run %s (this run's bundle %s has no peer-route throughput job; the "
            "caller named the bundle explicitly): the rate was measured on %s, GPUs measuring %s / peer %s, started "
            "%s; this run on %s, GPUs measuring %s / peer %s, started %s; node %s, measuring GPU %s, peer GPU %s" % (
                s.get("bundle"), s.get("job"), s.get("run_id"), r.bundle, host_a, a[0], ", ".join(map(str, a[1])) or "none",
                ref[0].meta.get("start_time"), host_b, b[0], ", ".join(map(str, b[1])) or "none",
                r.meta.get("start_time"), node, meas, peer))


def peer_reference_check(runs, borrowed):
    pairs = sorted({(r.bundle, r.run_id, s["bundle"], s["job"], s["run_id"]) for r, s in borrowed})
    bad, lines = [], []
    for rb, rid, sb, sj, srid in pairs:
        a = [x for x in runs if x.bundle == sb and x.run_id == srid][0]
        b = [x for x in runs if x.bundle == rb and x.run_id == rid][0]
        st = pair_identity(a, b)
        if all(v == "SAME" for v in st):
            what = "same node, measuring GPU and peer GPU"
        elif "DIFFERENT" in st:
            what = "NOT the same node or GPUs (node %s, measuring GPU %s, peer GPU %s)" % st
        else:
            what = "NOT VERIFIED: an identity is missing in a record (node %s, measuring GPU %s, peer GPU %s)" % st
        lines.append("%s/%s <- %s job %s %s: %s" % (rb, rid, sb, sj, srid, what))
        if not all(v == "SAME" for v in st):
            bad.append(rid)
    return {"id": "C20", "check": "a peer reference rate borrowed from another bundle (explicit option): the run that "
            "measured it and the run that uses it have the same node, measuring GPU and peer GPU (by UUID)",
            "result": "FAIL" if bad else "PASS", "detail": "%d pairs: %s" % (len(pairs), " | ".join(lines))}


def tables(runs_dirs, out_dir, peer_reference_bundle=None):
    names = [os.path.basename(os.path.normpath(root)) for root in runs_dirs]
    if peer_reference_bundle is not None and peer_reference_bundle not in names:
        raise SystemExit("REFUSED: --peer-reference-bundle %s is not one of the given runs directories (%s)" % (
            peer_reference_bundle, ", ".join(names)))
    if len(set(names)) != len(names):
        raise SystemExit("REFUSED: two runs directories with the same name (%s): a bundle is named by its runs "
                         "directory; give each once, under distinct names" % ", ".join(
                             sorted({n for n in names if names.count(n) > 1})))
    os.makedirs(out_dir, exist_ok=True)
    stale = [n for n in TABLES + BATCHED_TABLES + PEER_TABLES + REGEN_TABLES + ENDPOINT_TABLES + CPU_ROUTE_TABLES
             if os.path.lexists(os.path.join(out_dir, n))]
    for n in stale:
        os.remove(os.path.join(out_dir, n))
    if stale:
        print("note: %d table file(s) of an earlier report removed from %s before this one is written (%s)" % (
            len(stale), out_dir, ", ".join(stale)))
    runs = discover(runs_dirs)
    use = [r for r in runs if usable(r)]
    inv = []
    for r in runs:
        nm = r.not_measured()
        why = "yes" if usable(r) or usable_batched(r) else (
            "no: not a measurement: stopped before measuring (exit status %s): %s" % nm if nm else
            "no: no results.csv (the run ended before its timing loop; status %s)" % r.meta.get("status")
            if r.program in ("chase", "detect", "throughput") and not r.has_rows else
            "no: %s" % ("not complete evidence" if r.problems else
                        "smoke job or not bound to a smoke job" if r.role != "production"
                        else "program not tabulated by this version"))
        inv.append({"bundle": r.bundle, "run_id": r.run_id, "program": r.program, "job": r.job,
                    "job_name": r.job_name, "role": r.role, "run_tag": r.args.get("run_tag"),
                    "line_bytes": r.line_bytes, "fanout": r.args.get("fanout") if r.program in ("detect", "detect_batched") else None,
                    "routes": ";".join(r.args.get("routes") or []) if r.program in ("latency", "throughput") else None,
                    "status": r.meta.get("status"), "checks_status": r.meta.get("checks_status"),
                    "evidence": "complete" if not r.problems else "; ".join(r.problems), "tabulated": why})
    env = environment_rows(runs)
    nprob, ncells = [], 0
    lat, tp, ch, det = [], [], [], []
    for r in use:
        if r.program in ("latency", "throughput", "chase"):
            x = {"latency": latency_rows, "throughput": throughput_rows, "chase": chase_rows}[r.program](r)
            {"latency": lat, "throughput": tp, "chase": ch}[r.program].extend(x)
            nprob += table_n_problems(r, r.program, x)
            ncells += len(x)
    tp.sort(key=lambda x: (x["bundle"], x["route"], x["line_bytes"], x["job"], x["run_id"], x["offered_parallelism"],
                           x["group"] or 0))
    rates = best_rates(tp, [r for r in use if r.program == "cpu_route"])
    rho_host = {lb: v for (route, lb), v in rates.items() if route == "host"}
    rho_peer = {lb: v for (route, lb), v in rates.items() if route == "peer"}
    dpeer, borrowed, cpr, dregen = [], [], [], []
    for r in use:
        if r.program == "cpu_route":
            x = cpu_route_rows(r)
            cpr.extend(x)
            nprob += table_n_problems(r, "cpu_route", x)
            ncells += len(x)
        if r.program == "detect" and is_peer(r):
            own = {lb: [s for s in v if s.get("bundle") == r.bundle] for lb, v in rho_peer.items()}
            if peer_reference_bundle:
                for lb, v in rho_peer.items():
                    if not own[lb] and lb == int(r.line_bytes):
                        own[lb] = [dict(s, borrowed=borrowed_note(runs, r, s)) for s in v
                                   if s.get("bundle") == peer_reference_bundle]
                        borrowed.extend((r, s) for s in own[lb])
            x = detect_peer_rows(r, own)
            dpeer.extend(x)
            nprob += table_n_problems(r, "detect", x)
            ncells += len(x)
        elif r.program == "detect" and r.route == REGEN_ROUTE:
            x = detect_regen_rows(r)
            dregen.extend(x)
            nprob += table_n_problems(r, "detect", x)
            ncells += len(x)
        elif r.program == "detect" and r.route == "host":
            x = detect_rows(r, rho_host)
            det.extend(x)
            nprob += table_n_problems(r, "detect", x)
            ncells += len(x)
    det.sort(key=lambda x: (x["line_bytes"], -x["fanout"], x["timing"], float(x["p"]), x["bundle"], x["job"],
                            x["run_id"], str(x["rho_bundle"]), str(x["rho_job"]), str(x["rho_run_id"]),
                            str(x["rho_size_bytes"]), str(x["rho_at_offered_parallelism"])))
    dpeer.sort(key=lambda x: (x["line_bytes"], -x["fanout"], x["timing"], float(x["p"]), x["bundle"], x["job"],
                              x["run_id"], str(x["rho_bundle"]), str(x["rho_job"]), str(x["rho_run_id"]),
                              str(x["rho_size_bytes"]), str(x["rho_at_offered_parallelism"])))
    dregen.sort(key=lambda x: (x["line_bytes"], -x["fanout"], x["timing"], float(x["p"]), x["bundle"], x["job"],
                               x["run_id"]))
    lim = limit_rows(ch, honest_p0(det), rates)
    cl_fields, cl_rows, cl_series = costlaw_table(det)
    lk, dbt, nbatched = [], [], 0
    for r in sorted([r for r in runs if usable_batched(r)], key=lambda r: (r.bundle, r.job, r.run_id)):
        x = link_rows(r) if r.program == "link" else detect_batched_rows(r)
        (lk if r.program == "link" else dbt).extend(x)
        nprob += table_n_problems(r, r.program, x)
        ncells += len(x)
        nbatched += len(x)
    chk = check_rows(runs, runs_dirs, env, lat, (ncells, nprob, nbatched))
    if borrowed:
        chk.append(peer_reference_check(runs, borrowed))
    src = []
    for r in runs:
        for fn in ("meta.json", "results.csv", "launches.csv"):
            p = os.path.join(r.path, fn)
            if os.path.isfile(p):
                src.append({"bundle": r.bundle, "path": "%s/%s" % (r.run_id, fn), "sha256": evidence.sha256_file(p)})
    for root in runs_dirs:
        b = os.path.basename(os.path.normpath(root))
        for path, _, _, _ in manifests(root):
            src.append({"bundle": b, "path": path, "sha256": evidence.sha256_file(os.path.join(root, path))})
        for name in sorted(os.listdir(root)):
            if name.startswith("smoke-report-j") or name == "nonce-ranges":
                ps = [name] if name.endswith(".json") else ["nonce-ranges/" + x for x in
                                                            sorted(os.listdir(os.path.join(root, name)))]
                for p in ps:
                    src.append({"bundle": b, "path": p, "sha256": evidence.sha256_file(os.path.join(root, p))})
    write_table(os.path.join(out_dir, "runs.csv"), RUN_FIELDS, inv)
    write_table(os.path.join(out_dir, "environment.csv"), env_fields(env), env)
    write_table(os.path.join(out_dir, "latency.csv"), LAT_FIELDS, lat)
    write_table(os.path.join(out_dir, "throughput.csv"), TP_FIELDS, tp)
    write_table(os.path.join(out_dir, "chase.csv"), CH_FIELDS, ch)
    write_table(os.path.join(out_dir, "detect.csv"), DET_FIELDS, det)
    write_table(os.path.join(out_dir, "limits.csv"), LIM_FIELDS, lim)
    write_table(os.path.join(out_dir, "costlaw.csv"), cl_fields, cl_rows)
    write_table(os.path.join(out_dir, "costlaw_series.csv"), SERIES_FIELDS, cl_series)
    write_table(os.path.join(out_dir, "checks.csv"), ("id", "check", "result", "detail"), chk)
    write_table(os.path.join(out_dir, "sources.csv"), ("bundle", "path", "sha256"), src)
    write_table(os.path.join(out_dir, "link.csv"), LINK_FIELDS, lk)
    write_table(os.path.join(out_dir, "detect_batched.csv"), DB_FIELDS, dbt)
    write_table(os.path.join(out_dir, "detect_peer.csv"), PEER_FIELDS, dpeer)
    if dregen:
        write_table(os.path.join(out_dir, "detect_regen.csv"), PEER_FIELDS, dregen)
    write_table(os.path.join(out_dir, "cpu_route.csv"), CPU_ROUTE_FIELDS, cpr)
    write_table(os.path.join(out_dir, "endpoint_coverage.csv"), ENDPOINT_FIELDS, [x for x, _ in endpoint_rows(runs, env)])
    fails = [x for x in chk if x["result"] == "FAIL"]
    for x in chk:
        print("%-5s %-4s %s" % (x["id"], x["result"], x["check"]))
    print("tables written to %s (%d runs, %d tabulated, %d of the batched route)" % (
        out_dir, len(runs), len(use), sum(1 for r in runs if usable_batched(r))))
    return 1 if fails else 0


def _safe_members(tf):
    mem, probs = [], []
    for m in tf.getmembers():
        n = m.name
        parts = n.split("/")
        if m.isdir() and not n.startswith("/") and BUNDLE_PREFIX.startswith(n.rstrip("/") + "/"):
            continue
        if n.startswith("/") or ".." in parts or not n.startswith(BUNDLE_PREFIX) or n.rstrip("/") + "/" == \
                BUNDLE_PREFIX:
            probs.append("member %r is not a relative path under %s" % (n, BUNDLE_PREFIX))
        elif not (m.isfile() or m.isdir()):
            probs.append("member %r is not a regular file or a directory" % n)
        else:
            mem.append(m)
    return mem, probs


def import_bundle(bundle, dest, cotenancy=None, sha_file=None):
    sha_file = sha_file or bundle + ".sha256"
    with open(sha_file) as f:
        recorded_text = f.read()
    recorded = recorded_text.split()[0] if recorded_text.split() else ""
    with open(bundle, "rb") as f:
        data = f.read()
    got = sha256_bytes(data)
    if got != recorded:
        raise SystemExit("REFUSED: %s has sha256 %s, %s says %s; nothing extracted" % (bundle, got, sha_file,
                                                                                         recorded))
    if os.path.lexists(dest):
        raise SystemExit("REFUSED: %s exists; nothing extracted" % dest)
    tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")
    mem, probs = _safe_members(tf)
    if probs:
        raise SystemExit("REFUSED: %s; nothing extracted" % "; ".join(probs[:5]))
    os.makedirs(dest)
    files = []
    for m in mem:
        rel = m.name[len(BUNDLE_PREFIX):].rstrip("/")
        if not rel:
            continue
        p = os.path.join(dest, *rel.split("/"))
        if m.isdir():
            os.makedirs(p, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        b = tf.extractfile(m).read()
        with open(p, "xb") as f:
            f.write(b)
        if sha256_bytes(b) != evidence.sha256_file(p):
            raise SystemExit("extracted %s differs from its archive member" % rel)
        files.append((rel, sha256_bytes(b), len(b), m.name))
    files.sort()
    with open(os.path.normpath(dest) + ".sha256", "x") as f:
        for rel, h, _, _ in files:
            f.write("%s  %s\n" % (h, rel))
    with open(os.path.normpath(dest) + ".provenance.md", "x") as f:
        f.write(provenance_text(bundle, dest, got, recorded_text, len(data), files, cotenancy))
    print("imported %d files into %s; %s.sha256 and %s.provenance.md written" % (len(files), dest,
                                                                                 os.path.normpath(dest),
                                                                                 os.path.normpath(dest)))
    return 0


def provenance_text(bundle, dest, digest, recorded_text, size, files, cotenancy):
    runs = []
    for name in sorted(os.listdir(dest)):
        d = os.path.join(dest, name)
        if os.path.isfile(os.path.join(d, "meta.json")):
            meta, _ = evidence.read_meta(d)
            runs.append(Run("", dest, name, meta or {}))
    L = ["# Provenance of %s" % os.path.basename(os.path.normpath(dest)), "",
         "Written by `python -m mcl.report --import-bundle` (code/measure-cost-law/mcl/report.py). The files under",
         "`%s/` are the bundle's members, byte for byte, with the archive's leading `%s` removed;" % (
             os.path.basename(os.path.normpath(dest)), BUNDLE_PREFIX),
         "nothing was added, renamed or changed. `%s.sha256` lists every file (verify with" % os.path.basename(
             os.path.normpath(dest)),
         "`cd %s && shasum -a 256 -c ../%s.sha256`)." % (os.path.basename(os.path.normpath(dest)),
                                                       os.path.basename(os.path.normpath(dest))), "",
         "## Bundle", "",
         "- file: `%s` (%d bytes), kept where it is" % (os.path.basename(bundle), size),
         "- sha256 (computed): `%s`" % digest,
         "- its `.sha256` file, verbatim: `%s`" % recorded_text.strip(),
         "- members: %d files" % len(files), ""]
    trees = sorted({str(r.meta.get("code_tree_sha256")) for r in runs})
    commits = sorted({str((r.meta.get("git") or {}).get("commit")) for r in runs})
    clusters = sorted({str(r.env.get("SLURM_CLUSTER_NAME")) for r in runs})
    nodes = sorted({str((r.meta.get("host") or {}).get("hostname")) for r in runs})
    gpus = sorted({"%s (%s)" % (g.get("uuid"), g.get("pci_bus_id")) for r in runs for g in (r.meta.get("gpus") or [])})
    L += ["## Code, cluster, node (from every run's meta.json)", "",
          "- git commit: %s" % ", ".join("`%s`" % c for c in commits),
          "- code tree sha256 (mcl.runlog.code_tree_sha256): %s" % ", ".join("`%s`" % t for t in trees),
          "- cluster: %s; node: %s" % (", ".join(clusters), ", ".join(nodes)),
          "- GPUs recorded: %s" % "; ".join(gpus), "", "## Runs", "",
          "| run directory | program | job | job name | start (UTC) | end (UTC) | status |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        L.append("| `%s` | %s | %s | %s | %s | %s | %s |" % (r.run_id, r.program, r.job, r.job_name,
                                                            r.meta.get("start_time"), r.meta.get("end_time"),
                                                            r.meta.get("status")))
    L.append("")
    reports = sorted(rel for rel, _, _, _ in files if rel.endswith("/collect-report.txt"))
    for rel in reports:
        with open(os.path.join(dest, *rel.split("/"))) as f:
            L += ["## The collect report (`%s`), verbatim" % rel, "", "```", f.read().rstrip("\n"), "```", ""]
    for rel in sorted(rel for rel, _, _, _ in files if rel.startswith("slurm-logs/submitted-")):
        with open(os.path.join(dest, *rel.split("/"))) as f:
            L += ["## The submission manifest (`%s`), verbatim" % rel, "", "```", f.read().rstrip("\n"), "```", ""]
    if cotenancy:
        with open(cotenancy) as f:
            L += ["## Co-tenancy on the node, verbatim", "", f.read().rstrip("\n"), ""]
    L += ["## Files (sha256, bytes, path)", "", "```"]
    for rel, h, n, _ in files:
        L.append("%s %10d %s" % (h, n, rel))
    L += ["```", ""]
    return "\n".join(L)


SMOKE_REPORT_FIELDS = ("format", "job", "runs", "full", "programs_required", "required_not_pass", "fatal", "verdict",
                       "binding", "attempt", "files", "optional_steps")


def smoke_report_diffs(rep, rec):
    diffs = [k for k in SMOKE_REPORT_FIELDS if rec.get(k) != rep.get(k)]

    def sig(r):
        return [(i.get("kind"), i.get("what"), i.get("result"), i.get("required"), i.get("gates"))
                for i in r.get("items") or []]
    if sig(rep) != sig(rec):
        diffs.append("items (kind, what, result, required, gates)")
    return diffs


def recheck(runs_dir, out_dir, commit, git_dir=None):
    git_dir = git_dir or params.REPO_ROOT
    os.makedirs(out_dir, exist_ok=True)
    lines, ok = [], True
    runs = discover([runs_dir])
    trees = sorted({str(r.meta.get("code_tree_sha256")) for r in runs})
    with tempfile.TemporaryDirectory(prefix="mcl-recheck-") as tmp:
        arch = subprocess.run(["git", "-C", git_dir, "archive", "--format=tar", commit, "code/measure-cost-law"],
                              stdout=subprocess.PIPE, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(arch)) as tf:
            for m in tf.getmembers():
                if m.isfile() or m.isdir():
                    tf.extract(m, tmp)
        code = os.path.join(tmp, "code", "measure-cost-law")
        from .runlog import code_tree_sha256
        digest = code_tree_sha256(code)
        same = trees == [digest]
        ok = ok and same
        lines += ["# mcl.report --recheck: the harness's own checks, with the harness code of commit %s" % commit, "",
                  "code tree sha256 of `git archive %s code/measure-cost-law`: %s" % (commit, digest),
                  "code tree sha256 recorded by the runs: %s -> %s" % (", ".join(trees), "EQUAL" if same else
                                                                       "DIFFERENT"), ""]
        copy = os.path.join(tmp, "runs")
        shutil.copytree(runs_dir, copy)
        py = [sys.executable, "-E", "-s", "-B"]

        def run(args, title):
            p = subprocess.run(py + args, cwd=code, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               universal_newlines=True)
            lines.extend(["## %s" % title, "$ python %s" % " ".join(a if not a.startswith(tmp) else
                                                                    "<copy>" + a[len(copy):] for a in args),
                          p.stdout.rstrip("\n").replace(copy, "<copy>"), "exit %d" % p.returncode, ""])
            return p.returncode
        for path, cluster, smoke, jobs in manifests(runs_dir):
            for name, job in jobs:
                ok = run(["-m", "mcl.evidence", "--out-root", copy, "--job-name", name, "--job", job, "--cluster",
                          cluster, "--smoke-job", smoke], "mcl.evidence, job %s %s" % (name, job)) == 0 and ok
            if evidence.load_report(runs_dir, smoke)[0] is None and not any(n == "smoke" for n, _ in jobs):
                lines += ["## smoke report of job %s" % smoke,
                          "not in this bundle: the manifest's gate line names smoke job %s as already passed; its "
                          "report is in the bundle of that job, where --recheck covers it" % smoke, ""]
                continue
            ok = run(["-m", "mcl.evidence", "--out-root", copy, "--smoke-report", smoke],
                     "mcl.evidence, smoke report of job %s" % smoke) == 0 and ok
            before = set(os.listdir(copy))
            rc = run(["-m", "mcl.smoke_report", "--job", smoke, "--out-root", copy],
                     "mcl.smoke_report recomputed for job %s (on the copy)" % smoke)
            new = sorted(set(os.listdir(copy)) - before)
            rep, rep_path, rep_err = evidence.load_report(runs_dir, smoke)
            if rep is None:
                ok = False
                lines.append("the recorded smoke report cannot be read (%s)\n" % rep_err)
                continue
            if rc == 0 and len(new) == 1:
                with open(os.path.join(copy, new[0])) as f:
                    rec = json.load(f)
                diffs = smoke_report_diffs(rep, rec)
                det = [i["kind"] for i, j in zip(rep.get("items") or [], rec.get("items") or [])
                       if i.get("detail") != j.get("detail")]
                lines += ["recomputed report %s against the recorded %s: %s" % (
                    new[0], os.path.basename(rep_path), "the same in every field compared (format, job, "
                    "runs, full, programs_required, required_not_pass, fatal, verdict, binding, attempt, files, "
                    "optional_steps, and every item's kind, what, result, required, gates)" if not diffs
                    else "DIFFERENT in " + ", ".join(diffs)),
                    "items whose free-text detail differs: %s" % (", ".join(det) or "none"),
                    "fields not compared: made_on (the host that made the report)", ""]
                ok = ok and not diffs
            else:
                ok = False
                lines.append("smoke_report did not write exactly one new report (%s)\n" % ", ".join(new))
        dirs = [os.path.join(copy, r.run_id) for r in runs]
        derived = {}
        for d in dirs:
            for fn in ("summary.csv", "tslow.csv", "best_observed.csv"):
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    derived[(d, fn)] = evidence.sha256_file(p)
        run(["-m", "mcl.summarize"] + dirs, "mcl.summarize on every run directory (on the copy)")
        diff, shown = [], []
        import difflib
        for (d, fn), h in sorted(derived.items()):
            p = os.path.join(d, fn)
            if not os.path.isfile(p) or evidence.sha256_file(p) != h:
                rel = "%s/%s" % (os.path.basename(d), fn)
                diff.append(rel)
                with open(os.path.join(runs_dir, os.path.basename(d), fn), newline="") as f:
                    a_lines = f.read().splitlines()
                b_lines = []
                if os.path.isfile(p):
                    with open(p, newline="") as f:
                        b_lines = f.read().splitlines()
                shown += list(difflib.unified_diff(a_lines, b_lines, "bundle/" + rel, "recomputed/" + rel, n=0,
                                                   lineterm=""))
        ok = ok and not diff
        pys = sorted({str((r.meta.get("host") or {}).get("python", "")).split(" ")[0] for r in runs})
        lines += ["derived tables in the bundle (summary.csv, tslow.csv, best_observed.csv): %d files; recomputed by "
                  "mcl.summarize byte for byte: %s" % (len(derived), "all equal" if not diff else
                                                       "%d DIFFERENT: %s" % (len(diff), ", ".join(diff))),
                  "Python of the runs (meta.json host.python): %s; Python of this recheck: %s" % (
                      ", ".join(pys), sys.version.split(" ")[0])]
        if shown:
            lines += ["the differing lines (unified diff, no context):"] + shown
        lines.append("")
    lines.append("RESULT: %s" % ("every check passed" if ok else "SOMETHING DIFFERS (see above)"))
    with open(os.path.join(out_dir, "recheck-python%d.%d.txt" % sys.version_info[:2]), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


def detect_reference(job):
    if len(job) == 10:
        seed, M, W, nonce_v, c, rounds, nu, pkey, thr, content = job
        assert content == "pad"
        pk = spec.pad_key(seed)
        ans, tot, mx = 0, 0, 0
        for i in range(c):
            v, ns = spec.chain_final(pk, M, W, nonce_v, i, rounds, nu, pkey=pkey, thr=thr, content="pad")
            ans ^= spec.out_term(v, i)
            tot += ns
            mx = max(mx, ns)
        return ans, tot, mx
    seed, M, W, nonce_v, c, rounds, nu, pkey, thr = job
    dkey = spec.data_key(seed)
    mix, mask, gold, ka, ks = spec.mix, spec.MASK, spec.GOLDEN, spec.K_ADDR, spec.K_SLOT
    ans, tot, mx = 0, 0, 0
    for i in range(c):
        v = spec.chain_init(nonce_v, i)
        ns = 0
        for _ in range(rounds):
            acc = 0
            for s in range(nu):
                a = mix(v ^ (((s + 1) * ka) & mask)) % M
                if mix(a ^ pkey) < thr:
                    ns += 1
                d = 0
                g = a * W + 1
                for j in range(W):
                    d = mix(d ^ mix((dkey + (g + j) * gold) & mask))
                acc ^= mix(d ^ (((s + 1) * ks) & mask))
            v = mix(v ^ acc)
        ans ^= spec.out_term(v, i)
        tot += ns
        mx = max(mx, ns)
    return ans, tot, mx


ANS_FIELDS = ("bundle", "run_id", "launch", "p", "timing", "nonce_index", "nonce", "answer_recorded",
              "answer_reference", "answer_equal", "slow_reads_total_recorded", "slow_reads_total_reference",
              "slow_reads_max_chain_recorded", "slow_reads_max_chain_reference", "slow_counts_equal")


def verify_answers(runs_dirs, out_dir, per_cell=1, workers=None):
    import multiprocessing
    os.makedirs(out_dir, exist_ok=True)
    runs = [r for r in discover(runs_dirs) if r.program == "detect" and r.role == "production" and not r.problems]
    todo = []
    for r in runs:
        pkey = spec.place_key(r.args.get("placement_seed"))
        thr = {k: int(v) for k, v in ((r.meta.get("plan") or {}).get("thresholds") or {}).items()}
        rows = [x for x in read_csv(os.path.join(r.path, "results.csv"))
                if x["warmup"] == "0" and (common.valid_service(x) or common.is_response(x))]
        taken = {}
        for x in sorted(rows, key=lambda x: int(x["launch"])):
            key = (x["p"], x["timing"])
            if taken.get(key, 0) >= per_cell:
                continue
            taken[key] = taken.get(key, 0) + 1
            nv = int(x["nonce"], 16)
            if nv != spec.nonce(r.args.get("seed"), int(x["nonce_index"])):
                raise SystemExit("%s launch %s: recorded nonce is not nonce(seed, index)" % (r.run_id, x["launch"]))
            job = (r.args.get("seed"), int(x["lines_M"]), int(x["line_bytes"]) // 8, nv,
                   int(x["chains"]), int(x["rounds"]), int(x["fanout"]), pkey, thr[x["p"]])
            if r.args.get("slow_route") == REGEN_ROUTE:
                job = job + ("pad",)
            todo.append((r, x, job))
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers or os.cpu_count() or 1) as pool:
        res = pool.map(detect_reference, [t[2] for t in todo], chunksize=1)
    out, bad = [], 0
    for (r, x, _), (ans, tot, mx) in zip(todo, res):
        eq = x["answer"] == "%016x" % ans
        se = int(x["slow_reads_total"]) == tot and int(x["slow_reads_max_chain"]) == mx
        bad += (not eq) + (not se)
        out.append({"bundle": r.bundle, "run_id": r.run_id, "launch": int(x["launch"]), "p": x["p"],
                    "timing": x["timing"], "nonce_index": x["nonce_index"], "nonce": x["nonce"],
                    "answer_recorded": x["answer"], "answer_reference": "%016x" % ans, "answer_equal": eq,
                    "slow_reads_total_recorded": int(x["slow_reads_total"]), "slow_reads_total_reference": tot,
                    "slow_reads_max_chain_recorded": int(x["slow_reads_max_chain"]),
                    "slow_reads_max_chain_reference": mx, "slow_counts_equal": se})
    out.sort(key=lambda z: (z["bundle"], z["run_id"], z["launch"]))
    write_table(os.path.join(out_dir, "answers.csv"), ANS_FIELDS, out)
    print("%d timed detect launches recomputed: %d answers equal, %d slow counts equal" % (
        len(out), sum(1 for z in out if z["answer_equal"]), sum(1 for z in out if z["slow_counts_equal"])))
    return 1 if bad else 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mcl.report", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--import-bundle", metavar="TAR_GZ")
    p.add_argument("--dest", metavar="RUNS_DIR")
    p.add_argument("--sha256", metavar="FILE", help="the bundle's .sha256 (default: TAR_GZ.sha256)")
    p.add_argument("--cotenancy", metavar="FILE", help="text recorded verbatim in the provenance file")
    p.add_argument("--recheck", action="store_true")
    p.add_argument("--harness-commit", metavar="COMMIT")
    p.add_argument("--verify-answers", action="store_true")
    p.add_argument("--peer-reference-bundle", metavar="NAME",
                   help="tables: a peer-route detect run whose own bundle has no peer-route throughput job takes the "
                   "peer rate of the runs directory NAME (one of the given ones; labelled BORROWED; check C20)")
    p.add_argument("--per-cell", type=int, default=1)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("paths", nargs="*", metavar="RUNS_DIR ... OUT_DIR")
    a = p.parse_args(argv)
    if a.import_bundle:
        if not a.dest or a.paths:
            p.error("--import-bundle needs --dest and no other path")
        return import_bundle(a.import_bundle, a.dest, a.cotenancy, a.sha256)
    if len(a.paths) < 2:
        p.error("give RUNS_DIR [RUNS_DIR ...] OUT_DIR")
    runs_dirs, out_dir = a.paths[:-1], a.paths[-1]
    for d in runs_dirs:
        if not os.path.isdir(d):
            p.error("%s is not a directory" % d)
    if a.recheck:
        if not a.harness_commit or len(runs_dirs) != 1:
            p.error("--recheck needs --harness-commit and one RUNS_DIR")
        return recheck(runs_dirs[0], out_dir, a.harness_commit)
    if a.verify_answers:
        return verify_answers(runs_dirs, out_dir, a.per_cell, a.workers)
    return tables(runs_dirs, out_dir, a.peer_reference_bundle)


if __name__ == "__main__":
    sys.exit(main())
