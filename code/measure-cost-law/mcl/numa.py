import argparse
import base64
import binascii
import json
import os
import re
import runpy
import select
import shutil
import signal
import subprocess
import sys
import time

CHILD_FLAG = "--bound-child"
NOACK_STATUS = 70
GO_TIMEOUT = 60.0
ACK_POLL = 0.05
CANCEL_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_BOUND_PLAN = None
MODES = ("near", "far", "none")
REFUSED_STATUS = 7
REFUSED_PREFIX = "mcl.numa: numa record (not measured): "
DISABLED_REASON = "disabled by option (--numa-node none): not bound, on purpose"

RECORD_KEYS = (
    "numa_bound", "numa_bound_reason", "mode", "program_binds",
    "gpu_pci_bus_id", "gpu_numa_node", "gpu_numa_node_reason",
    "allowed_cpus", "allowed_cpu_count", "mems_allowed_list",
    "allowed_cpus_now", "mems_allowed_list_now", "mempolicy_now", "mempolicy_now_reason",
    "target_node", "node_cpus", "bind_cpus", "numactl", "bind_prefix",
    "reexec_under_numactl", "binding_verified", "binding_verified_reason")

PLACEMENT_KEYS = ("placement", "target_node", "basis", "reason", "buffer", "snapshots")
SNAPSHOT_FILE = "host_numa_snapshots.json"
SNAPSHOT_LABEL = (
    "DIAGNOSTIC ONLY: two non-atomic snapshots, /proc/self/maps and then /proc/self/numa_maps, read "
    "one after the other; the kernel can change, split or merge mappings between the two reads and during each. "
    "The lines are kept as read, for later inspection; the programs derive nothing from them (no buffer-wide node, "
    "no page total) and the placement in meta.json does not depend on them. maps: the lines whose range intersects "
    "the buffer. numa_maps (which gives no end address): the lines chosen by their start address alone, every line "
    "that starts before the buffer's end and whose next line (in address order) starts after the buffer's start. "
    "each file is read as bytes and cut into complete LF-delimited records (a line is everything up "
    "to its LF; bytes after the last LF form no record and are only counted, unterminated_bytes). records_base64: "
    "the exact bytes of each chosen record (without its LF), in base64; lines: the same records as text for reading "
    "(UTF-8, a byte that is not UTF-8 shown as \\xNN, so exact only for a UTF-8 record). error: why a file could "
    "not be read or its records not chosen or encoded; such a failure never changes the measurement.")

NO_GPU_YET = "no GPU opened by this run (cpu_route uses none; a GPU program fills this in when it opens the GPU)"
NOT_A_BINDER = ("this program does not bind (only detect, latency with the host route and throughput with the host "
                "route and without the cpu route do)")

_CURRENT = {}
_RUN_DIR = [None]
_SNAPSHOTS = []


def sysfs_root():
    return os.environ.get("MCL_SYSFS_ROOT") or "/sys"


def proc_root():
    return os.environ.get("MCL_PROC_ROOT") or "/proc"


def parse_cpulist(text):
    out = set()
    for part in (text or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)(?:-(\d+))?$", part)
        if not m:
            raise ValueError("bad CPU list %r" % text)
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if hi < lo:
            raise ValueError("bad CPU list %r" % text)
        out.update(range(lo, hi + 1))
    return sorted(out)


_LIST_ITEM = re.compile(r"(0|[1-9][0-9]*)(?:-(0|[1-9][0-9]*))?")


def parse_kernel_list(text):
    if not isinstance(text, str) or text == "":
        raise ValueError("empty list")
    out = []
    for item in text.split(","):
        m = _LIST_ITEM.fullmatch(item)
        if m is None:
            raise ValueError("item %r is not N or N-M" % item)
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        if hi < lo:
            raise ValueError("item %r has N > M" % item)
        out.append((lo, hi))
    return out


def in_ranges(n, ranges):
    return any(lo <= n <= hi for lo, hi in ranges)


def format_cpulist(cpus):
    cpus = sorted(set(cpus))
    parts, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        parts.append(str(cpus[i]) if i == j else "%d-%d" % (cpus[i], cpus[j]))
        i = j + 1
    return ",".join(parts)


def _read(path):
    with open(path) as f:
        return f.read().strip()


def allowed_cpus():
    forced = os.environ.get("MCL_TEST_ALLOWED_CPUS")
    if forced:
        return parse_cpulist(forced)
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


MEMS_NAME = b"Mems_allowed_list:"
MEMS_SEPARATOR = b"\t"


def mems_allowed(proc=None):
    path = os.path.join(proc or proc_root(), "self", "status")
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        return None, None, "cannot read %s: %s" % (path, type(e).__name__)
    records = data.split(b"\n")
    tail = records.pop()
    found = [(r, True) for r in records if r.startswith(MEMS_NAME)]
    if tail.startswith(MEMS_NAME):
        found.append((tail, False))
    if not found:
        return None, None, "%s has no Mems_allowed_list field" % path
    rec, terminated = found[0]
    after = rec[len(MEMS_NAME):]
    separated = after.startswith(MEMS_SEPARATOR)
    value = after[len(MEMS_SEPARATOR):] if separated else after
    raw = value.decode("ascii", "backslashreplace")
    if len(found) > 1:
        return raw, None, "%s has %d Mems_allowed_list fields (malformed)" % (path, len(found))
    if not terminated:
        return raw, None, "the Mems_allowed_list field of %s is not terminated by a line feed (malformed)" % path
    if not separated:
        return raw, None, ("the Mems_allowed_list field of %s is malformed: its value does not follow the kernel's "
                           "separator (one TAB after the colon): %r" % (path, raw))
    if value == b"":
        return raw, None, "Mems_allowed_list in %s is empty" % path
    try:
        ranges = parse_kernel_list(value.decode("ascii"))
    except (UnicodeDecodeError, ValueError) as e:
        return raw, None, ("Mems_allowed_list %r in %s is malformed: the whole value up to its line feed is not "
                           "exactly the kernel's list syntax (comma-separated non-empty items N or N-M, N <= M): %s"
                           % (raw, path, type(e).__name__ if isinstance(e, UnicodeDecodeError) else e))
    return raw, ranges, None


def mems_allowed_list(proc=None):
    return mems_allowed(proc)[0]


def mempolicy_now(proc=None):
    path = os.path.join(proc or proc_root(), "self", "numa_maps")
    try:
        with open(path, "rb") as f:
            records = _records(f.read())[0]
    except OSError as e:
        return None, "cannot read %s: %s" % (path, type(e).__name__)
    for rec in records:
        w = rec.split()
        if len(w) > 2 and b"stack" in w[2:]:
            try:
                return w[1].decode("ascii"), None
            except UnicodeDecodeError:
                return None, "the stack mapping's policy in %s is not ASCII" % path
    return None, "no stack mapping in %s" % path


def gpu_numa_node(pci, sysfs=None):
    if not pci:
        return None, "no PCI bus id for the GPU"
    path = os.path.join(sysfs or sysfs_root(), "bus", "pci", "devices", str(pci).lower(), "numa_node")
    try:
        v = int(_read(path))
    except (OSError, ValueError) as e:
        return None, "cannot read %s: %s" % (path, type(e).__name__)
    if v < 0:
        return None, "the kernel reports numa_node %d (no node affinity) in %s" % (v, path)
    return v, None


def node_cpus(node, sysfs=None):
    try:
        return parse_cpulist(_read(os.path.join(sysfs or sysfs_root(), "devices", "system", "node",
                                                "node%d" % node, "cpulist")))
    except (OSError, ValueError):
        return None


def all_nodes(sysfs=None):
    d = os.path.join(sysfs or sysfs_root(), "devices", "system", "node")
    try:
        return sorted(int(n[4:]) for n in os.listdir(d) if re.match(r"^node\d+$", n))
    except OSError:
        return None


def find_numactl():
    return os.environ.get("MCL_NUMACTL") or shutil.which("numactl")


def _blank():
    return {k: None for k in RECORD_KEYS}


def plan(pci, mode="near", uses_host=True, sysfs=None, proc=None, allowed=None, numactl=None, unbound_reason=None,
         pci_reason=None):
    allowed = allowed_cpus() if allowed is None else sorted(allowed)
    ml, mems, mems_why = mems_allowed(proc)
    rec = _blank()
    rec.update({"mode": mode, "program_binds": True, "gpu_pci_bus_id": pci,
                "allowed_cpus": format_cpulist(allowed) if allowed is not None else None,
                "allowed_cpu_count": len(allowed) if allowed is not None else None,
                "mems_allowed_list": ml, "numa_bound": False, "reexec_under_numactl": False})
    if pci:
        rec["gpu_numa_node"], rec["gpu_numa_node_reason"] = gpu_numa_node(pci, sysfs)
    else:
        rec["gpu_numa_node_reason"] = pci_reason or "no PCI bus id for the GPU"

    def unbound(why):
        rec["numa_bound"] = False
        rec["numa_bound_reason"] = why
        return rec

    if unbound_reason:
        rec["program_binds"] = False
        return unbound(unbound_reason)
    if not uses_host:
        rec["program_binds"] = False
        return unbound("this program does not use host memory as the slow tier: not bound")
    if mode == "none":
        return unbound(DISABLED_REASON)
    node = rec["gpu_numa_node"]
    if node is None:
        return unbound("the GPU's NUMA node is unknown (%s)" % rec["gpu_numa_node_reason"])
    if mems is None:
        return unbound("the memory nodes this job may use (Mems_allowed_list) cannot be established (%s): no binding "
                       "is requested, near or far" % mems_why)
    target = node
    if mode == "far":
        nodes = all_nodes(sysfs)
        others = [n for n in (nodes or []) if n != node]
        if not others:
            return unbound("--numa-node=far: no other NUMA node found under %s" % (sysfs or sysfs_root()))
        eligible = [n for n in others if in_ranges(n, mems)]
        if not eligible:
            return unbound("--numa-node=far: no other NUMA node is in Mems_allowed_list (%s); nodes %s are not "
                           "allowed to this job" % (ml, format_cpulist(others)))
        target = eligible[0]
    elif not in_ranges(target, mems):
        return unbound("node %d is not in Mems_allowed_list (%s)" % (target, ml))
    rec["target_node"] = target
    cpus = node_cpus(node, sysfs)
    rec["node_cpus"] = format_cpulist(cpus) if cpus is not None else None
    if not cpus:
        return unbound("the CPU list of node %d is unreadable" % node)
    if allowed is None:
        return unbound("the allowed CPU list is unknown (os.sched_getaffinity unavailable)")
    use = sorted(set(cpus) & set(allowed))
    if not use:
        return unbound("no CPU of node %d (%s) is allowed to this job (%s): binding would leave the allocation"
                       % (node, format_cpulist(cpus), format_cpulist(allowed)))
    rec["bind_cpus"] = format_cpulist(use)
    nc = numactl if numactl is not None else find_numactl()
    if not nc:
        return unbound("numactl is not available (no such program on PATH)")
    rec["numactl"] = nc
    rec["bind_prefix"] = [nc, "--physcpubind=%s" % format_cpulist(use), "--membind=%d" % target]
    rec["numa_bound"] = True
    return rec


def pci_of(device):
    try:
        from . import nvrtc
        nvrtc.preload()
        import cupy as cp
        return cp.cuda.Device(device).pci_bus_id
    except Exception:
        return None


def lookup_pci(device, timeout=120):
    cmd = [sys.executable, "-m", "mcl.numa", "--pci-bus-id", str(device)]
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return None, "the PCI bus id lookup could not run (%s)" % type(e).__name__
    v = (p.stdout or "").strip()
    if p.returncode != 0 or not v:
        return None, "the PCI bus id lookup gave none (exit status %s)" % p.returncode
    return v, None


def _noack(why):
    sys.stderr.write("mcl.numa: the bound child could not complete the start-up handshake (%s): it exits with status "
                     "%d and runs nothing\n" % (why, NOACK_STATUS))
    sys.stderr.flush()
    return NOACK_STATUS


def _close(fd):
    try:
        os.close(fd)
    except OSError:
        pass


def _bound_child(spec, module, args):
    global _BOUND_PLAN
    m = re.match(r"^(\d+),(\d+),([0-9a-f]{32})$", spec or "")
    if not m or not re.match(r"^mcl\.\w+$", module or ""):
        return _noack("malformed arguments")
    ack_fd, go_fd, token = int(m.group(1)), int(m.group(2)), m.group(3).encode()
    ack = b"S" + token
    try:
        n = os.write(ack_fd, ack)
    except OSError as e:
        _close(ack_fd)
        _close(go_fd)
        return _noack("cannot write the start acknowledgement: %s" % type(e).__name__)
    _close(ack_fd)
    if n != len(ack):
        _close(go_fd)
        return _noack("short write of the start acknowledgement")
    data, deadline = b"", time.monotonic() + GO_TIMEOUT
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return _noack("no go from the parent within %d s" % GO_TIMEOUT)
            ready, _, _ = select.select([go_fd], [], [], left)
            if not ready:
                continue
            chunk = os.read(go_fd, 65536)
            if not chunk:
                break
            data += chunk
            if len(data) > (1 << 20):
                return _noack("the go message is too long")
    except (OSError, ValueError) as e:
        return _noack("cannot read the go: %s" % type(e).__name__)
    finally:
        _close(go_fd)
    head = b"G" + token + b"\n"
    if not data.startswith(head):
        return _noack("no go from the parent (end of file, or a message without this child's token)")
    try:
        rec = json.loads(data[len(head):].decode("utf-8"))
    except ValueError:
        return _noack("the plan in the go message is not JSON")
    if not isinstance(rec, dict):
        return _noack("the plan in the go message is not an object")
    _BOUND_PLAN = rec
    sys.argv = [module] + list(args)
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    return 0


def _child_record(rec):
    full = _blank()
    full.update({k: v for k, v in (rec if isinstance(rec, dict) else {}).items() if k in RECORD_KEYS})
    full["reexec_under_numactl"] = True
    full["numa_bound"] = True
    full["numa_bound_reason"] = None
    _verify(full)
    return full


def _observe():
    return allowed_cpus(), mempolicy_now()


def _verify(rec, obs=None):
    now, (pol, why) = obs if obs is not None else _observe()
    rec["allowed_cpus_now"] = format_cpulist(now) if now is not None else None
    rec["mempolicy_now"], rec["mempolicy_now_reason"] = pol, why
    want_pol = "bind:%s" % rec.get("target_node")
    probs, unknown = [], []
    if now is None:
        unknown.append("the CPU mask cannot be read")
    elif rec["allowed_cpus_now"] != rec.get("bind_cpus"):
        probs.append("CPU mask %s, not %s" % (rec["allowed_cpus_now"], rec.get("bind_cpus")))
    if pol is None:
        unknown.append("the memory policy cannot be read (%s)" % why)
    elif pol != want_pol:
        probs.append("memory policy %s, not %s" % (pol, want_pol))
    if probs:
        rec["binding_verified"], rec["binding_verified_reason"] = False, "; ".join(probs + unknown)
    elif unknown:
        rec["binding_verified"], rec["binding_verified_reason"] = None, "; ".join(unknown)
    else:
        rec["binding_verified"], rec["binding_verified_reason"] = True, None


def _pending_cancel():
    try:
        pend = signal.sigpending()
    except (AttributeError, OSError):
        return None
    for s in CANCEL_SIGNALS:
        if s in pend:
            return s
    return None


class _Cancellation(object):
    def __init__(self):
        self.signals, self.child = [], None
        for s in CANCEL_SIGNALS:
            signal.signal(s, self._on)

    def _on(self, sig, frame):
        self.signals.append(sig)
        c = self.child
        if c is not None:
            try:
                c.send_signal(sig)
            except OSError:
                pass

    def first(self):
        return self.signals[0] if self.signals else _pending_cancel()


def _send_go(fd, data):
    try:
        os.set_blocking(fd, False)
        while data:
            n = os.write(fd, data)
            data = data[n:]
    except OSError:
        return False
    return True


def _run_bound(rec, module, argv, cancel):
    hold = set(CANCEL_SIGNALS)
    token = binascii.hexlify(os.urandom(16))
    went, status, why_not, got, want = False, None, None, b"", b"S" + token
    fds = {}

    def close(name):
        fd = fds.pop(name, None)
        if fd is not None:
            _close(fd)

    try:
        if cancel.first() is None:
            fds["ack_r"], fds["ack_w"] = os.pipe()
            fds["go_r"], fds["go_w"] = os.pipe()
            cmd = (list(rec["bind_prefix"]) + [sys.executable, "-m", "mcl.numa", CHILD_FLAG,
                                               "%d,%d,%s" % (fds["ack_w"], fds["go_r"], token.decode()), module]
                   + list(argv))
            sys.stdout.flush()
            sys.stderr.flush()
            try:
                cancel.child = subprocess.Popen(cmd, pass_fds=(fds["ack_w"], fds["go_r"]))
            except OSError as e:
                why_not = "numactl could not be started (%s: %s)" % (type(e).__name__, e)
            close("ack_w")
            close("go_r")
        if cancel.child is not None:
            if cancel.signals:
                try:
                    cancel.child.send_signal(cancel.signals[0])
                except OSError:
                    pass
            try:
                while len(got) < len(want):
                    gone = cancel.child.poll() is not None
                    ready = select.select([fds["ack_r"]], [], [], 0 if gone else ACK_POLL)[0]
                    chunk = os.read(fds["ack_r"], len(want) - len(got)) if ready else None
                    if chunk == b"" or (chunk is None and gone):
                        break
                    got += chunk or b""
            except OSError:
                pass
            close("ack_r")
            go = b"G" + token + b"\n" + json.dumps(rec, sort_keys=True).encode("utf-8")
            prev = signal.pthread_sigmask(signal.SIG_BLOCK, hold)
            try:
                if got == want and cancel.first() is None:
                    went = _send_go(fds["go_w"], go)  # the go is written here
                close("go_w")
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev)
            status = cancel.child.wait()
            if not went:
                if got != want and status == NOACK_STATUS:
                    why_not = ("the bound child (%s) exited with status %d: it could not complete the start-up "
                               "handshake (its message is in this job's stderr) and ran nothing"
                               % (" ".join(rec["bind_prefix"]), status))
                elif got != want:
                    why_not = ("numactl (%s) exited with status %s before the program started (no start-up "
                               "handshake): numactl refused the binding, or the program failed before its first "
                               "step; its own message, if any, is in this job's stderr just above"
                               % (" ".join(rec["bind_prefix"]), status))
                else:
                    why_not = ("the go could not be written to the bound child (%s), which ended with status %s and "
                               "ran nothing" % (" ".join(rec["bind_prefix"]), status))
    finally:
        for name in list(fds):
            close(name)
        signal.pthread_sigmask(signal.SIG_BLOCK, hold)
    return status, went, why_not, cancel.first()


def _refuse(module, rec, why, attempt=None, under_numactl=False):
    out = _blank()
    out.update({k: v for k, v in rec.items() if k in RECORD_KEYS})
    out.update(numa_bound=False, numa_bound_reason=why, reexec_under_numactl=bool(under_numactl))
    if attempt is not None:
        out["bind_attempt"] = attempt
    sys.stdout.flush()
    sys.stderr.write(
        "mcl.numa: NOT MEASURED (%s, exit status %d): NUMA binding was requested (--numa-node %s) and is not in "
        "effect: %s. Nothing was measured, and nothing is measured unbound instead. To measure "
        "without the binding, run again with binding off: --numa-node none (a campaign: run_all.sh --numa-node none; "
        "README, 'NUMA placement').\n" % (module, REFUSED_STATUS, rec.get("mode"), why))
    sys.stderr.write(REFUSED_PREFIX + json.dumps(out, sort_keys=True) + "\n")
    sys.stderr.flush()
    raise SystemExit(REFUSED_STATUS)


def maybe_bind(args, module, argv=None, uses_host=True, unbound_reason=None):
    global _CURRENT
    if _BOUND_PLAN is not None:
        _CURRENT = _child_record(_BOUND_PLAN)
        if _CURRENT.get("binding_verified") is False:
            _refuse(module, _CURRENT, "the bound child's own placement check contradicts the requested binding (%s)"
                    % _CURRENT.get("binding_verified_reason"), under_numactl=True)
        return dict(_CURRENT)
    mode = getattr(args, "numa_node", "near")
    pci, why = None, None
    if uses_host and mode != "none" and not unbound_reason:
        pci, why = lookup_pci(getattr(args, "device", 0))
    rec = plan(pci, mode, uses_host, unbound_reason=unbound_reason, pci_reason=why)
    if not rec["numa_bound"]:
        if rec["program_binds"] and mode != "none":
            _refuse(module, rec, rec["numa_bound_reason"])
        _CURRENT = rec
        return dict(rec)
    argv = sys.argv[1:] if argv is None else list(argv)
    cancel = _Cancellation()
    status, went, why_not, sig = _run_bound(rec, module, argv, cancel)
    if sig is not None:
        if went:
            note = ("after the go: the measurement (the bound child) was passed the signal and ended with status %s"
                    % status)
        else:
            note = "before the go: nothing was measured, and nothing is measured unbound instead"
        sys.stderr.write("mcl.numa: cancelled by signal %d %s: exit status %d\n"
                         % (sig, note, 128 + sig))
        sys.stderr.flush()
        raise SystemExit(128 + sig)
    if went:
        raise SystemExit(status if status >= 0 else 128 - status)
    _refuse(module, rec, why_not, {"command": list(rec["bind_prefix"]), "exit_status": status, "started": False})


def record(run, rec=None):
    global _CURRENT
    d = getattr(run, "dir", None)
    if d != _RUN_DIR[0]:
        _RUN_DIR[0] = d
        del _SNAPSHOTS[:]
    base = dict(rec) if rec else (dict(_CURRENT) if _CURRENT else {})
    full = _blank()
    full.update({k: v for k, v in base.items() if k in RECORD_KEYS})
    obs = _observe()
    now, (pol, pol_why) = obs
    full["allowed_cpus_now"] = format_cpulist(now) if now is not None else None
    full["mems_allowed_list_now"] = mems_allowed_list()
    full["mempolicy_now"], full["mempolicy_now_reason"] = pol, pol_why
    if full["numa_bound"] is None:
        full["numa_bound"] = False
        full["numa_bound_reason"] = NOT_A_BINDER
        full["program_binds"] = False
        full["reexec_under_numactl"] = False
    if not full["reexec_under_numactl"]:
        if full["allowed_cpus"] is None and now is not None:
            full["allowed_cpus"] = full["allowed_cpus_now"]
            full["allowed_cpu_count"] = len(now)
        if full["mems_allowed_list"] is None:
            full["mems_allowed_list"] = full["mems_allowed_list_now"]
        full["binding_verified"] = None
        full["binding_verified_reason"] = "not bound"
    else:
        _verify(full, obs)
    if full["gpu_numa_node"] is None and not full["gpu_numa_node_reason"]:
        full["gpu_numa_node_reason"] = NO_GPU_YET
    if full["reexec_under_numactl"] and full["binding_verified"] is False:
        why = ("the bound child's placement check at run set-up contradicts the requested binding (%s)"
               % full["binding_verified_reason"])
        refused = dict(full, numa_bound=False, numa_bound_reason=why)
        run.meta["numa"] = refused
        _CURRENT = refused
        _refuse("mcl.%s" % getattr(run, "program", "?"), full, why, under_numactl=True)
    run.meta["numa"] = full
    _CURRENT = full


def record_gpu(run, pci):
    n = run.meta.get("numa")
    if not isinstance(n, dict):
        record(run)
        n = run.meta["numa"]
    node, why = gpu_numa_node(pci)
    n["gpu_pci_bus_id"] = pci
    n["gpu_numa_node"] = node
    n["gpu_numa_node_reason"] = why


def _records(data):
    recs = data.split(b"\n")
    tail = recs.pop()
    return recs, len(tail)


def _snapshot(path, pick):
    out = {"path": path, "records_base64": None, "lines": None, "unterminated_bytes": None, "error": None}
    try:
        with open(path, "rb") as f:
            data = f.read()
    except Exception as e:
        out["error"] = "cannot read: %s" % type(e).__name__
        return out
    try:
        recs, tail = _records(data)
        picked = pick(recs)
        b64 = [base64.b64encode(r).decode("ascii") for r in picked]
        text = [r.decode("utf-8", "backslashreplace") for r in picked]
    except Exception as e:
        out["error"] = "cannot select or encode the records: %s" % type(e).__name__
        return out
    out.update(records_base64=b64, lines=text, unterminated_bytes=tail)
    return out


_MAPS_RANGE = re.compile(br"^([0-9a-fA-F]+)-([0-9a-fA-F]+)\s")


def _maps_lines(records, lo, hi):
    out = []
    for line in records:
        m = _MAPS_RANGE.match(line)
        if m and int(m.group(1), 16) < hi and int(m.group(2), 16) > lo:
            out.append(line)
    return out


def _numa_maps_lines(records, lo, hi):
    starts = []
    for line in records:
        w = line.split(None, 1)
        try:
            starts.append((int(w[0], 16), line))
        except (IndexError, ValueError):
            continue
    starts.sort(key=lambda x: x[0])
    out = []
    for i, (s, line) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else None
        if s < hi and (nxt is None or nxt > lo):
            out.append(line)
    return out


def _keep_snapshot(run_dir, entry):
    if run_dir != _RUN_DIR[0]:
        _RUN_DIR[0] = run_dir
        del _SNAPSHOTS[:]
    _SNAPSHOTS.append(entry)
    path = os.path.join(run_dir, SNAPSHOT_FILE)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump({"label": SNAPSHOT_LABEL, "entries": _SNAPSHOTS}, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    except Exception as e:
        return {"file": None, "entry": None, "error": "not written: %s" % type(e).__name__}
    return {"file": SNAPSHOT_FILE, "entry": len(_SNAPSHOTS) - 1,
            "label": "diagnostic only: two non-atomic snapshots, not evidence of the placement"}


def buffer_placement(addr, nbytes, proc=None, binding=None, run_dir=None):
    proc = proc or proc_root()
    b = _CURRENT if binding is None else (binding or {})
    lo, hi = int(addr), int(addr) + int(nbytes)
    out = {k: None for k in PLACEMENT_KEYS}
    out["buffer"] = {"start": "0x%x" % lo, "bytes": int(nbytes)}
    tgt = b.get("target_node") if b else None
    if b and b.get("numa_bound") is True and b.get("reexec_under_numactl") is True and tgt is not None:
        out.update(placement="bound", target_node=int(tgt),
                   basis="the binding requested for this run and accepted: numactl --membind=%d set the memory "
                         "policy before the program started, so before this buffer was allocated. This states the "
                         "binding, not an observation of where the buffer's pages are; no page is counted" % int(tgt))
    else:
        why = (b or {}).get("numa_bound_reason") or "no binding record"
        out.update(placement="unknown",
                   reason="no binding was requested and accepted for this run (%s); the buffer's nodes are not derived "
                          "from /proc snapshots" % why)
    try:
        entry = {"buffer": dict(out["buffer"]),
                 "maps": _snapshot(os.path.join(proc, "self", "maps"), lambda ls: _maps_lines(ls, lo, hi)),
                 "numa_maps": _snapshot(os.path.join(proc, "self", "numa_maps"),
                                        lambda ls: _numa_maps_lines(ls, lo, hi))}
        d = run_dir if run_dir is not None else _RUN_DIR[0]
        if d:
            out["snapshots"] = _keep_snapshot(d, entry)
    except Exception as e:
        out["snapshots"] = {"file": None, "entry": None, "error": "not taken: %s" % type(e).__name__}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == [CHILD_FLAG]:
        from mcl import numa as the_module
        if len(argv) < 3:
            return the_module._noack("malformed arguments")
        return the_module._bound_child(argv[1], argv[2], argv[3:])
    p = argparse.ArgumentParser(prog="python -m mcl.numa", description="PCI bus id of a CUDA device (used by "
                                "maybe_bind in a short-lived child process)")
    p.add_argument("--pci-bus-id", type=int, metavar="DEVICE", required=True)
    a = p.parse_args(argv)
    v = pci_of(a.pci_bus_id)
    if not v:
        return 1
    print(v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
