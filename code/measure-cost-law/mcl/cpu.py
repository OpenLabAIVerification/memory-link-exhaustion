import os
import platform
import signal
import socket
import subprocess
import threading

from . import params
from .runlog import run_cmd

SRC = os.path.join(params.CODE_DIR, "cpu", "mcl_cpu.c")

ROW_FIELDS = ("config_idx", "rep", "warmup", "nonce_index", "nonce", "chains", "rounds",
              "fanout", "group", "threads", "prefetch", "seconds", "host_seconds", "answer")

STOP_WAIT = 5.0

COVERAGE_VALUES = ("whole-server", "partial", "unknown")


def _read_text(path):
    with open(path) as f:
        return f.read().strip()


def node_topology(sysfs=None):
    from . import numa
    root = os.path.join(sysfs or numa.sysfs_root(), "devices", "system", "cpu")
    rec = {"online": None, "socket_of": {}, "siblings_of": {}, "smt_active": None}
    try:
        rec["online"] = numa.parse_cpulist(_read_text(os.path.join(root, "online")))
    except (OSError, ValueError) as e:
        return rec, "cannot read %s: %s" % (os.path.join(root, "online"), type(e).__name__)
    if not rec["online"]:
        return rec, "%s lists no CPU" % os.path.join(root, "online")
    try:
        rec["smt_active"] = _read_text(os.path.join(root, "smt", "active"))
    except OSError:
        rec["smt_active"] = None
    missing = []
    for c in rec["online"]:
        topo = os.path.join(root, "cpu%d" % c, "topology")
        try:
            rec["socket_of"][c] = int(_read_text(os.path.join(topo, "physical_package_id")))
        except (OSError, ValueError):
            missing.append("cpu%d/topology/physical_package_id" % c)
        sib = None
        for name in ("thread_siblings_list", "core_cpus_list"):
            try:
                sib = numa.parse_cpulist(_read_text(os.path.join(topo, name)))
                break
            except (OSError, ValueError):
                continue
        if sib:
            rec["siblings_of"][c] = sib
        else:
            missing.append("cpu%d/topology/thread_siblings_list" % c)
    if missing:
        return rec, "unreadable under %s: %s%s" % (root, ", ".join(missing[:4]), " ..." if len(missing) > 4 else "")
    return rec, None


def coverage(allowed, workers, prefix=None, sysfs=None):
    from . import numa
    topo, why = node_topology(sysfs)
    online = topo["online"]
    rec = {"node_online_cpus": numa.format_cpulist(online) if online else None,
           "node_online_cpu_count": len(online) if online else None,
           "sockets": None, "threads_per_core": None, "smt_active": topo["smt_active"],
           "cores": None, "cores_fully_allowed": None, "cores_partly_allowed": None,
           "coverage": "unknown", "coverage_reason": None, "coverage_rule": (
               "whole-server: every online logical CPU of the node (both sockets, SMT siblings included) is in this "
               "process's mask, the C program has at least that many workers and inherits the mask; partial: not; "
               "unknown: not established. Observed before measuring")}
    allowed = sorted(set(allowed)) if allowed is not None else None
    if online and topo["socket_of"]:
        socks = {}
        for c in online:
            s = topo["socket_of"].get(c)
            if s is None:
                continue
            d = socks.setdefault(str(s), {"online": [], "allowed": []})
            d["online"].append(c)
            if allowed is not None and c in allowed:
                d["allowed"].append(c)
        rec["sockets"] = {s: {"online_cpus": numa.format_cpulist(d["online"]), "online": len(d["online"]),
                              "allowed_cpus": numa.format_cpulist(d["allowed"]) if allowed is not None else None,
                              "allowed": len(d["allowed"]) if allowed is not None else None}
                          for s, d in sorted(socks.items(), key=lambda kv: int(kv[0]))}
    if topo["siblings_of"]:
        cores = {tuple(v) for v in topo["siblings_of"].values()}
        rec["cores"] = len(cores)
        rec["threads_per_core"] = max(len(c) for c in cores)
        if allowed is not None:
            a = set(allowed)
            rec["cores_fully_allowed"] = sum(1 for c in cores if set(c) <= a)
            rec["cores_partly_allowed"] = sum(1 for c in cores if set(c) & a and not set(c) <= a)
    if why is not None and not online:
        rec["coverage_reason"] = "the node's online CPUs are not known (%s)" % why
        return rec
    if allowed is None:
        rec["coverage_reason"] = "this process's CPU mask is not known (os.sched_getaffinity unavailable)"
        return rec
    missing = [c for c in online if c not in allowed]
    per_socket = "; ".join("socket %s: %d of %d allowed" % (s, d["allowed"], d["online"])
                           for s, d in (rec["sockets"] or {}).items())
    if missing or (workers is not None and workers < len(online)):
        rec["coverage"] = "partial"
        rec["coverage_reason"] = ("%d of the node's %d online logical CPUs in this process's mask%s, %s workers"
                                  % (len(online) - len(missing), len(online),
                                     " (%s)" % per_socket if per_socket else "", workers))
    elif prefix:
        rec["coverage"] = "unknown"
        rec["coverage_reason"] = ("this process may use all %d online logical CPUs, but mcl_cpu was started through "
                                  "the prefix %r, which may change its CPU mask: the worker process's coverage is not "
                                  "observed" % (len(online), prefix))
    elif why is not None:
        rec["coverage"] = "unknown"
        rec["coverage_reason"] = ("every online logical CPU is in this process's mask, but the node's sockets or SMT "
                                  "siblings could not be read (%s)" % why)
    else:
        rec["coverage"] = "whole-server"
        rec["coverage_reason"] = ("all %d online logical CPUs of the node in this process's mask (%s), %s workers"
                                  % (len(online), per_socket or "sockets not listed", workers))
    return rec


def placement(threads, numactl=None):
    from . import numa
    cpus = numa.allowed_cpus()
    pol, why = numa.mempolicy_now()
    mems = numa.mems_allowed_list()
    prefix = " ".join(numactl) if isinstance(numactl, (list, tuple)) else (numactl or None)
    rec = {"allowed_cpus": numa.format_cpulist(cpus) if cpus else None,
           "allowed_cpu_count": len(cpus) if cpus else None, "workers": threads,
           "workers_pinned": False, "mems_allowed_list": mems, "mempolicy": pol, "mempolicy_reason": why,
           "numactl_prefix": prefix,
           "region_placement": "first touch by the workers in the untimed fill (contiguous ranges, one per worker); "
                               "then every worker reads random lines of the whole region",
           "worker_scratch": "allocated once per worker before the fill, reused by every launch (no allocation "
                             "inside a timed interval)"}
    rec["observed_in"] = "the Python process that starts mcl_cpu, before any prefix"
    rec.update(coverage(cpus, threads, prefix))
    verdict = "CPU placement %s (%s): " % (rec["coverage"], rec["coverage_reason"])
    if prefix:
        rec["fields_are"] = "parent-only"
        rec["worker_process_scope"] = ("NOT OBSERVED: mcl_cpu was started through the prefix %r, which may change its "
                                       "CPU mask and memory policy; requested by the prefix, not verified" % prefix)
        rec["scope"] = verdict + (
            "parent-only observation (the worker process was started through the prefix %r: its CPU mask "
            "and memory policy are not observed, only requested): %s worker threads, not pinned; the "
            "parent's allowed logical CPUs %s (%s), memory nodes %s, memory policy %s; first-touch fill; "
            "not verified to be all physical cores, not an all-core ceiling"
            % (prefix, threads, rec["allowed_cpu_count"] if rec["allowed_cpu_count"] is not None else "?",
               rec["allowed_cpus"] or "unknown", mems or "unknown", pol or "unknown"))
        return rec
    rec["fields_are"] = "the worker process's (inherited unchanged: started without a prefix)"
    rec["worker_process_scope"] = "inherited: the parent's CPU mask, memory nodes and memory policy, unchanged"
    rec["scope"] = verdict + (
        "observed allocation: %s worker threads, not pinned, on the job's %s allowed logical CPUs (%s; SMT "
        "siblings not told apart), memory nodes %s, memory policy %s, first-touch fill; not verified "
        "to be all physical cores, not an all-core ceiling"
        % (threads, rec["allowed_cpu_count"] if rec["allowed_cpu_count"] is not None else "?",
           rec["allowed_cpus"] or "unknown", mems or "unknown", pol or "unknown"))
    return rec


def build(build_root=None, defines=()):
    host = socket.gethostname().split(".")[0]
    out_dir = os.path.join(build_root or os.path.join(params.CODE_DIR, "build"), host)
    os.makedirs(out_dir, exist_ok=True)
    exe = os.path.join(out_dir, "mcl_cpu" + "".join("-" + d for d in defines))
    tmp = "%s.tmp-%d" % (exe, os.getpid())
    cc = os.environ.get("CC", "cc")
    flags = ["-O2", "-std=c11", "-pthread"] + ["-D" + d for d in defines]
    if platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64"):
        flags.append("-march=native")
    cmd = [cc] + flags + ["-o", tmp, SRC]
    r = run_cmd(cmd, timeout=300)
    rec = {"cmd": " ".join(cmd), "rc": r["rc"], "output": r["out"],
           "cc_version": run_cmd([cc, "--version"])["out"]}
    if r["rc"] != 0:
        raise SystemExit("building the CPU route failed:\n%s\n%s" % (rec["cmd"], r["out"]))
    os.replace(tmp, exe)
    with open(exe, "rb") as f:
        import hashlib
        rec["exe_sha256"] = hashlib.sha256(f.read()).hexdigest()
    rec["exe"] = exe
    return exe, rec


def _drain(stream, sink):
    try:
        for line in stream:
            sink.append(line)
    except (OSError, ValueError):
        pass


def _close(f):
    try:
        f.close()
    except (OSError, ValueError):
        pass


def _stop(p, wait=STOP_WAIT):
    if p.poll() is not None:
        return "exited"
    try:
        p.terminate()
    except OSError:
        pass
    try:
        p.wait(timeout=wait)
        return "terminated"
    except subprocess.TimeoutExpired:
        pass
    try:
        p.kill()
    except OSError:
        pass
    try:
        p.wait(timeout=wait)
        return "killed"
    except subprocess.TimeoutExpired:
        return "not reaped"


class _HeldSignals(object):
    def __enter__(self):
        self.held, self.old = [], {}
        try:
            for s in (signal.SIGTERM, signal.SIGINT):
                self.old[s] = signal.signal(s, lambda n, f: self.held.append(n))
        except ValueError:
            pass
        return self

    def __exit__(self, *exc):
        for s, h in self.old.items():
            try:
                signal.signal(s, h if h is not None else signal.SIG_DFL)
            except (ValueError, TypeError):
                pass
        if self.held:
            os.kill(os.getpid(), self.held[0])
        return False


def run(exe, M, W, seed, configs, threads=0, prefetch=1, reps=1, warmup=0, nonce_base=0,
        check=False, dump_finals=False, on_row=None, numactl=None):
    cmd = list(numactl or []) + [exe, "--lines", str(M), "--words", str(W), "--seed", str(seed),
                                 "--threads", str(threads), "--prefetch", str(int(prefetch)),
                                 "--reps", str(reps), "--warmup", str(warmup),
                                 "--nonce-base", str(nonce_base)]
    if check:
        cmd.append("--check")
    if dump_finals:
        cmd.append("--dump-finals")
    for c, l, nu, g in configs:
        cmd += ["--config", "%d:%d:%d:%d" % (c, l, nu, g)]
    out = {"cmd": " ".join(cmd), "meta": {}, "checks": {}, "finals": {}, "rows": [], "stderr": ""}
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, bufsize=1)
    err_lines = []
    t = threading.Thread(target=_drain, args=(p.stderr, err_lines), name="mcl_cpu-stderr", daemon=True)
    finished = False
    try:
        t.start()
        for line in p.stdout:
            line = line.rstrip("\n")
            if line.startswith("#"):
                k, _, v = line[1:].strip().partition("=")
                out["meta"][k] = v
            elif line.startswith("check,"):
                _, k, a = line.split(",")
                out["checks"][int(k)] = a
            elif line.startswith("final,"):
                _, k, i, v = line.split(",")
                out["finals"].setdefault(int(k), {})[int(i)] = int(v, 16)
            elif line.startswith("row,"):
                vals = line.split(",")[1:]
                row = dict(zip(ROW_FIELDS, vals))
                out["rows"].append(row)
                if on_row:
                    on_row(row)
            elif line:
                out.setdefault("other", []).append(line)
        p.wait()
        finished = True
    finally:
        if not finished:
            with _HeldSignals():
                _stop(p)
                _close(p.stdout)
                if t.ident is not None:
                    t.join(STOP_WAIT)
                if not t.is_alive():
                    _close(p.stderr)
    t.join()
    p.stdout.close()
    p.stderr.close()
    out["returncode"] = p.returncode
    out["stderr"] = "".join(err_lines)
    if p.returncode != 0:
        raise RuntimeError("mcl_cpu failed (rc %s): %s\n%s" % (p.returncode, out["cmd"], out["stderr"]))
    return out


def verify(out, configs, M, W, seed, chains=None):
    from . import spec
    nonce_c = spec.nonce(seed, spec.CHECK_NONCE_INDEX)
    dkey = spec.data_key(seed)
    ok, recs = True, []
    for k, (c, l, nu, g) in enumerate(configs):
        finals_d = out["finals"].get(k, {})
        finals = [finals_d.get(i) for i in range(c)]
        rec = {"config": [c, l, nu, g], "answer_cpu": out["checks"].get(k)}
        if None in finals:
            rec["ok"] = False
            rec["error"] = "missing per-chain values"
        else:
            rec["answer_from_finals"] = "%016x" % spec.answer_from_finals(finals)
            bad = []
            for i in (chains or sorted({0, c - 1})):
                ref_v, _ = spec.chain_final(dkey, M, W, nonce_c, i, l, nu)
                if ref_v != finals[i]:
                    bad.append({"chain": i, "cpu": "%016x" % finals[i], "ref": "%016x" % ref_v})
            rec["chain_mismatches"] = bad
            rec["ok"] = (rec["answer_from_finals"] == rec["answer_cpu"]) and not bad
        ok = ok and rec["ok"]
        recs.append(rec)
    return ok, recs
