import csv
import errno
import hmac
import json
import os
import platform
import random
import re
import signal
import socket
import struct
import subprocess
import sys
import time

if hasattr(time, "monotonic_ns"):
    mono_ns = time.monotonic_ns
else:
    def mono_ns():
        return int(time.monotonic() * 1e9)

if hasattr(time, "time_ns"):
    wall_ns = time.time_ns
else:
    def wall_ns():
        return int(time.time() * 1e9)


def utc_iso(ns=None):
    t = (wall_ns() if ns is None else ns) / 1e9
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + ".%06dZ" % (int(t * 1e6) % 1000000)


HEADER = struct.Struct("!IQH")
MIN_SIZE = HEADER.size
MAX_SIZE = 65000
END_SEQ = 0xFFFFFFFF
PAD_BYTE = b"\xa5"

PORT_LO, PORT_HI = 20000, 29999
ENDPOINT_NAME = "endpoint.txt"
CSV_FIELDS = ("seq", "nonce", "size", "t_send_ns", "t_recv_ns", "rtt_ns", "ok")
ECHO_LOG_FIELDS = ("seq", "size", "t_recv_mono_ns", "t_recv_wall_ns")

EXIT_OK = 0
EXIT_BAD_ECHO = 3
EXIT_INCOMPLETE = 5
EXIT_REFUSED = 6


class NetError(Exception):
    def __init__(self, code, msg):
        Exception.__init__(self, msg)
        self.code = code
        self.msg = msg


class Terminated(BaseException):
    def __init__(self, signum):
        BaseException.__init__(self, signum)
        self.signum = signum


def _raise_terminated(signum, frame):
    raise Terminated(signum)


def install_signal_handlers():
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _raise_terminated)


def ignore_signals():
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, signal.SIG_IGN)


def make_message(seq, nonce, size):
    if size < MIN_SIZE or size > MAX_SIZE:
        raise ValueError("message size %d outside %d..%d" % (size, MIN_SIZE, MAX_SIZE))
    return HEADER.pack(seq, nonce, size) + PAD_BYTE * (size - MIN_SIZE)


def parse_header(buf):
    return HEADER.unpack_from(buf)


def parse_hostport(s):
    m = re.match(r"^(.*):([0-9]+)$", s or "")
    if not m or int(m.group(2)) > 65535:
        raise ValueError("expected HOST:PORT, got %r" % (s,))
    return m.group(1), int(m.group(2))


def parse_range(s):
    m = re.match(r"^([0-9]+)-([0-9]+)$", s or "")
    if not m or not (1 <= int(m.group(1)) <= int(m.group(2)) <= 65535):
        raise ValueError("expected LO-HI, got %r" % (s,))
    return int(m.group(1)), int(m.group(2))


def write_json_atomic(path, obj):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.rename(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def ensure_dir(path):
    os.makedirs(path, mode=0o700, exist_ok=True)


def node_name(facts):
    n = facts.get("slurmd_nodename") or facts.get("hostname") or "unknown"
    return n.split(".")[0] if not re.match(r"^[0-9.]+$", n) else n


def endpoint_path(run_dir):
    return os.path.join(run_dir, ENDPOINT_NAME)


def write_endpoint(run_dir, host, port):
    ensure_dir(run_dir)
    path = endpoint_path(run_dir)
    if os.path.exists(path):
        raise NetError(EXIT_REFUSED, "%s already exists (a run directory is used once; use a new one, or remove "
                                     "the stale file if you know no run is using it)" % path)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, ("%s %d\n" % (host, port)).encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(tmp, path)
    return path


def wait_endpoint(run_dir, timeout, who="the other side", poll=0.25):
    path = endpoint_path(run_dir)
    t_end = time.monotonic() + timeout
    while True:
        try:
            with open(path) as f:
                words = f.read().split()
            if len(words) != 2 or not words[1].isdigit():
                raise NetError(EXIT_INCOMPLETE, "%s is not 'HOST PORT': %r" % (path, " ".join(words)[:80]))
            return words[0], int(words[1])
        except IOError as e:
            if e.errno != errno.ENOENT:
                raise NetError(EXIT_INCOMPLETE, "cannot read %s: %s" % (path, e))
        left = t_end - time.monotonic()
        if left <= 0:
            raise NetError(EXIT_INCOMPLETE,
                           "%s did not appear: no %s in %.0f s. Is %s running (squeue), on the same shared "
                           "directory, and did it start?" % (who, path, timeout, who))
        time.sleep(min(poll, left))


def listen_in_range(bind_host, lo, hi, proto, tries=200):
    kind = socket.SOCK_STREAM if proto == "tcp" else socket.SOCK_DGRAM
    ports = random.SystemRandom().sample(range(lo, hi + 1), min(tries, hi - lo + 1))
    last = None
    for p in ports:
        s = socket.socket(socket.AF_INET, kind)
        try:
            if proto == "tcp":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((bind_host, p))
            if proto == "tcp":
                s.listen(1)
            return s, p
        except OSError as e:
            s.close()
            last = e
            if e.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise NetError(EXIT_REFUSED, "cannot bind %s:%d: %s" % (bind_host, p, e))
    raise NetError(EXIT_REFUSED, "no free port in %d-%d after %d tries (last error: %s)" % (lo, hi, len(ports), last))


def listen_at(host, port, proto):
    kind = socket.SOCK_STREAM if proto == "tcp" else socket.SOCK_DGRAM
    s = socket.socket(socket.AF_INET, kind)
    try:
        if proto == "tcp":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        if proto == "tcp":
            s.listen(1)
    except OSError as e:
        s.close()
        raise NetError(EXIT_REFUSED, "cannot listen on %s:%d: %s" % (host, port, e))
    return s, s.getsockname()[1]


def resolve(host, port, proto):
    kind = socket.SOCK_STREAM if proto == "tcp" else socket.SOCK_DGRAM
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, kind)
    except socket.gaierror as e:
        raise NetError(EXIT_INCOMPLETE, "cannot resolve host %r: %s" % (host, e))
    return infos[0][4]


def set_nodelay(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return bool(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))


def connect_tcp(host, port, timeout=10.0, tries=3, pause=2.0):
    addr = resolve(host, port, "tcp")
    last = None
    for k in range(tries):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(addr)
            return s
        except (socket.timeout, OSError) as e:
            s.close()
            last = e
            if k + 1 < tries:
                time.sleep(pause)
    raise NetError(EXIT_INCOMPLETE,
                   "cannot connect to %s:%d (%s): %s. A firewall between the two nodes, a dead peer or a wrong "
                   "node would do this." % (host, port, addr[0], last))


def accept_one(listener, timeout, who="the peer", token=None, stats=None):
    t_end = time.monotonic() + timeout
    if stats is not None:
        stats.setdefault("rejected", 0)
    while True:
        left = t_end - time.monotonic()
        if left <= 0:
            extra = ""
            if stats and stats.get("rejected"):
                extra = " (%d connection(s) without the run's token were closed)" % stats["rejected"]
            raise NetError(EXIT_INCOMPLETE, "%s did not connect within %.0f s%s" % (who, timeout, extra))
        listener.settimeout(left)
        try:
            conn, addr = listener.accept()
        except socket.timeout:
            continue
        if token is None:
            return conn, addr
        got = read_exact(conn, TOKEN_LEN, min(TOKEN_READ_TIMEOUT, max(t_end - time.monotonic(), 0.1)))
        if got is not None and token_ok(got, token):
            return conn, addr
        try:
            conn.close()
        except OSError:
            pass
        if stats is not None:
            stats["rejected"] += 1


TOKEN_LEN = 32
TOKEN_NAME = "token.txt"
TOKEN_READ_TIMEOUT = 5.0
HEX = "0123456789abcdef"


def read_token(path):
    try:
        with open(path) as f:
            t = f.read().strip()
    except (IOError, OSError) as e:
        raise NetError(EXIT_REFUSED, "cannot read the token file %s: %s" % (path, e))
    if len(t) != TOKEN_LEN or any(c not in HEX for c in t):
        raise NetError(EXIT_REFUSED, "%s does not hold a token (%d lower-case hex characters)" % (path, TOKEN_LEN))
    return t


def find_token(token_file, rendezvous, listening_host=None, wait_s=10):
    path = token_file or (os.path.join(rendezvous, TOKEN_NAME) if rendezvous else None)
    token = None
    if path and not token_file and not os.path.exists(path) and listening_host is not None \
            and not is_loopback(listening_host):
        for _ in range(wait_s):
            time.sleep(1.0)
            if os.path.exists(path):
                break
    if path and (token_file or os.path.exists(path)):
        token = read_token(path)
    if token is None and listening_host is not None and not is_loopback(listening_host):
        raise NetError(EXIT_REFUSED,
                       "no token: a listener on %s would serve any peer. Give --token-file, or a run directory "
                       "with %s (net/run.sh makes it)" % (listening_host, TOKEN_NAME))
    return token


def is_loopback(host):
    return host in ("localhost", "::1") or host.startswith("127.")


def token_ok(got, token):
    return hmac.compare_digest(bytes(got), token.encode())


def send_token(sock, token):
    if token is not None:
        sock.sendall(token.encode())


def read_exact(conn, n, timeout):
    t_end = time.monotonic() + timeout
    buf = b""
    try:
        while len(buf) < n:
            left = t_end - time.monotonic()
            if left <= 0:
                return None
            conn.settimeout(left)
            d = conn.recv(n - len(buf))
            if not d:
                return None
            buf += d
    except (socket.timeout, OSError):
        return None
    return buf


def _read_first_line(path):
    try:
        with open(path) as f:
            return f.readline().strip()
    except (IOError, OSError):
        return None


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (IOError, OSError):
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                          stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5)
            if out.strip():
                return out.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "unknown"


def _git_commit(here):
    try:
        out = subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                      universal_newlines=True, timeout=10)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def host_facts():
    clk = "/sys/devices/system/clocksource/clocksource0/current_clocksource"
    cs = _read_first_line(clk)
    info = time.get_clock_info("monotonic")
    ip = None
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        pass
    env = os.environ
    return {
        "hostname": socket.gethostname(),
        "fqdn": socket.getfqdn(),
        "hostname_resolves_to": ip,
        "slurmd_nodename": env.get("SLURMD_NODENAME"),
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "slurm_job_nodelist": env.get("SLURM_JOB_NODELIST"),
        "slurm_job_partition": env.get("SLURM_JOB_PARTITION"),
        "slurm_cpus_on_node": env.get("SLURM_CPUS_ON_NODE"),
        "cpu_model": _cpu_model(),
        "kernel": platform.release(),
        "kernel_version": platform.version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "python": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "clocksource": cs if cs is not None else "unavailable (%s not readable)" % clk,
        "monotonic_clock": {"implementation": info.implementation, "resolution_s": info.resolution,
                            "adjustable": info.adjustable},
        "git_commit": _git_commit(os.path.dirname(os.path.abspath(__file__))),
    }


def write_csv(path, fields, rows):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])
    os.rename(tmp, path)


def read_rtt_csv(path):
    rows = []
    with open(path, newline="") as f:
        rd = csv.reader(f)
        head = next(rd, None)
        if tuple(head or ()) != CSV_FIELDS:
            raise ValueError("%s: header %r is not %r" % (path, head, CSV_FIELDS))
        for i, r in enumerate(rd, start=2):
            if len(r) != len(CSV_FIELDS):
                raise ValueError("%s line %d: %d fields, expected %d" % (path, i, len(r), len(CSV_FIELDS)))
            rows.append(dict((k, (int(v) if v != "" else None)) for k, v in zip(CSV_FIELDS, r)))
    return rows


PERCENTILES = (("min", None), ("p1", (1, 100)), ("median", (1, 2)), ("p99", (99, 100)), ("p99.9", (999, 1000)),
               ("max", None))


def nearest_rank(sorted_vals, p):
    n = len(sorted_vals)
    rank = max(1, (n * p[0] + p[1] - 1) // p[1])
    return sorted_vals[rank - 1]


def percentile_row(vals):
    s = sorted(vals)
    out = {"n": len(s)}
    if not s:
        return out
    for name, p in PERCENTILES:
        out[name] = s[0] if name == "min" else s[-1] if name == "max" else nearest_rank(s, p)
    return out


def summarize(rows, window=1000):
    good = [r for r in rows if r["ok"] == 1 and r["rtt_ns"] is not None]
    sizes = sorted(set(r["size"] for r in rows))
    per = dict((str(s), percentile_row([r["rtt_ns"] for r in good if r["size"] == s])) for s in sizes)
    per["all"] = percentile_row([r["rtt_ns"] for r in good])
    n_lost = sum(1 for r in rows if r["rtt_ns"] is None)
    wins = []
    if rows:
        top = max(r["seq"] for r in rows) // window
        for w in range(top + 1):
            gw = [r for r in good if r["seq"] // window == w]
            d = {"window": w, "first_seq": w * window, "per_payload": {}}
            for s in sizes:
                v = sorted(r["rtt_ns"] for r in gw if r["size"] == s)
                d["per_payload"][str(s)] = {"n": len(v), "median": nearest_rank(v, (1, 2)) if v else None}
            v = sorted(r["rtt_ns"] for r in gw)
            d["all"] = {"n": len(v), "median": nearest_rank(v, (1, 2)) if v else None}
            wins.append(d)
    return {
        "percentile_method": "nearest rank: sorted sample, rank ceil(n*p), at least 1; median = rank ceil(n/2)",
        "n_rows": len(rows),
        "n_ok": len(good),
        "n_bad": sum(1 for r in rows if r["ok"] != 1 and r["rtt_ns"] is not None),
        "n_lost": n_lost,
        "rtt_ns": per,
        "drift": {"window_messages": window, "windows": wins},
    }


def deadline_numbers(rtts):
    n = len(rtts)
    out = {"n": n}
    if n == 0:
        return out
    s = sorted(rtts)
    h = n // 2
    first, second = rtts[:h], rtts[h:]
    out["min_ns"] = s[0]
    p999 = nearest_rank(s, (999, 1000))
    out["delta_ns"] = p999 - s[0]
    for name, p in (("p99", (99, 100)), ("p99.9", (999, 1000))):
        tau = nearest_rank(s, p)
        d = {"tau_ns": tau, "in_sample": [sum(1 for v in rtts if v > tau), n]}
        if len(first) >= 1 and len(second) >= 1:
            t1 = nearest_rank(sorted(first), p)
            t2 = nearest_rank(sorted(second), p)
            d["first_to_second"] = {"tau_ns": t1, "false_alarms": [sum(1 for v in second if v > t1), len(second)]}
            d["second_to_first"] = {"tau_ns": t2, "false_alarms": [sum(1 for v in first if v > t2), len(first)]}
        out[name] = d
    return out
