#!/usr/bin/env python3
"""auditor: an outside auditor that sends challenges over TCP and times the answers.

One file, Python 3.7 or later, standard library only. It runs on any machine that reaches the GPU job. It chooses
every nonce, sends it, and timestamps the send and the receipt of the answer on its own clock.

One session, one connection: a hello, pings of two payload sizes at random gaps (the network delay), then blocks of
challenges, each block with a share p of the lines in the job's host mirror, and a goodbye. Times are
time.monotonic_ns() intervals. Output: a session directory with meta.json, pings.csv, challenges.csv, blocks.csv,
summary.json and summary.txt.

Exit status: 0 complete; 2 bad arguments; 3 could not connect or accept; 4 session ended early (data kept); 5 protocol
error; 130 Ctrl-C; 143 SIGTERM.

Example:  python3 auditor.py --connect HOST:PORT --out-dir ./out --nonce-seed 20261201 --schedule-seed 7 --tag try1
"""
import argparse
import csv
import errno
import hashlib
import hmac
import json
import math
import os
import platform
import random
import select
import signal
import socket
import struct
import sys
import time

try:
    import resource
except ImportError:
    resource = None

PROTO = 1
MAGIC = "MCL-REMOTE"
MAX_PAYLOAD = 1 << 20

HELLO, HELLO_ACK, PING, PONG, BLOCK, BLOCK_ACK, CHALLENGE, ANSWER, BYE, BYE_ACK, ERROR = range(1, 12)
TYPE_NAMES = {HELLO: "HELLO", HELLO_ACK: "HELLO_ACK", PING: "PING", PONG: "PONG", BLOCK: "BLOCK",
              BLOCK_ACK: "BLOCK_ACK", CHALLENGE: "CHALLENGE", ANSWER: "ANSWER", BYE: "BYE", BYE_ACK: "BYE_ACK",
              ERROR: "ERROR"}
_HDR = struct.Struct("!BI")
_CHAL = struct.Struct("!QQII")
_ANS = struct.Struct("!QQQII")
ANSWER_PAYLOAD = _ANS.size
PING_SIZES_DEFAULT = (16, ANSWER_PAYLOAD)

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
EXIT_OK, EXIT_ARGS, EXIT_CONNECT, EXIT_EARLY, EXIT_PROTOCOL, EXIT_INT = 0, 2, 3, 4, 5, 130
EXIT_TERM = 143
ENV_ALLOWLIST = ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURMD_NODENAME",
                 "SLURM_CLUSTER_NAME", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE",
                 "SLURM_RESTART_COUNT", "SLURM_JOB_RESERVATION", "SLURM_JOB_CONSTRAINTS", "MCL_CONSTRAINT",
                 "MCL_SMOKE_JOB", "MCL_REMOTE_GPU_JOB")
PORT_RANGE = (20000, 29999)
PORT_TRIES = 64
CLOCKSOURCE_DIR = "/sys/devices/system/clocksource/clocksource0"
CPUINFO = "/proc/cpuinfo"


class Terminated(Exception):
    """SIGTERM (Slurm's time limit or scancel): handled as Ctrl-C is, with the data so far kept."""


class ProtocolError(Exception):
    pass


class Early(Exception):
    """The session ended before its plan was done (dropped connection, timeout)."""


def mix64(z):
    z &= M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def nonce_of(seed, i):
    return mix64(mix64((seed ^ 0x2545F4914F6CDD1D) & M64) + ((i + 1) * GOLDEN & M64))


def frame(typ, payload=b""):
    if len(payload) > MAX_PAYLOAD:
        raise ProtocolError("payload too large")
    return _HDR.pack(typ, len(payload)) + payload


def jframe(typ, obj):
    return frame(typ, json.dumps(obj, sort_keys=True).encode("utf-8"))


class Conn(object):
    def __init__(self, sock, timeout, spin=False):
        self.sock = sock
        self.buf = bytearray()
        self.timeout = timeout
        self.spin = bool(spin)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout)

    def send(self, data):
        self.sock.sendall(data)

    def recv_frame(self, timeout=None):
        if self.spin:
            return self._recv_frame_spin(timeout)
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        t_ns = None
        while True:
            if len(self.buf) >= _HDR.size:
                typ, n = _HDR.unpack_from(self.buf, 0)
                if n > MAX_PAYLOAD:
                    raise ProtocolError("frame of %d bytes" % n)
                if len(self.buf) >= _HDR.size + n:
                    payload = bytes(self.buf[_HDR.size:_HDR.size + n])
                    del self.buf[:_HDR.size + n]
                    return typ, payload, (t_ns if t_ns is not None else time.monotonic_ns())
            left = deadline - time.monotonic()
            if left <= 0:
                raise socket.timeout("no complete frame within the timeout")
            self.sock.settimeout(left)
            chunk = self.sock.recv(65536)
            t_ns = time.monotonic_ns()
            if not chunk:
                raise Early("connection closed by the peer")
            self.buf += chunk

    def _recv_frame_spin(self, timeout):
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        t_ns = None
        sock = self.sock
        try:
            sock.settimeout(0.0)
            while True:
                if len(self.buf) >= _HDR.size:
                    typ, n = _HDR.unpack_from(self.buf, 0)
                    if n > MAX_PAYLOAD:
                        raise ProtocolError("frame of %d bytes" % n)
                    if len(self.buf) >= _HDR.size + n:
                        payload = bytes(self.buf[_HDR.size:_HDR.size + n])
                        del self.buf[:_HDR.size + n]
                        return typ, payload, (t_ns if t_ns is not None else time.monotonic_ns())
                try:
                    chunk = sock.recv(65536)
                except (BlockingIOError, InterruptedError):
                    if time.monotonic() >= deadline:
                        raise socket.timeout("no complete frame within the timeout")
                    continue
                t_ns = time.monotonic_ns()
                if not chunk:
                    raise Early("connection closed by the peer")
                self.buf += chunk
        finally:
            try:
                sock.settimeout(self.timeout)
            except OSError:
                pass

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    k = max(1, int(math.ceil(q * len(sorted_vals))))
    return sorted_vals[min(k, len(sorted_vals)) - 1]


def describe(vals):
    s = sorted(vals)
    if not s:
        return {"n": 0}
    return {"n": len(s), "min": s[0], "median": pct(s, 0.5), "p99": pct(s, 0.99), "p99.9": pct(s, 0.999),
            "max": s[-1], "mean": sum(s) / float(len(s))}


def drift(times_ns, vals):
    n = len(vals)
    if n < 20:
        return {"n": n, "note": "fewer than 20 values: no drift estimate"}
    k = max(5, n // 10)
    first, last = sorted(vals[:k]), sorted(vals[-k:])
    t0 = times_ns[0]
    xs = [(t - t0) / 6e10 for t in times_ns]
    mx, my = sum(xs) / n, sum(vals) / float(n)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / sxx if sxx > 0 else 0.0
    return {"n": n, "first_tenth_median": pct(first, 0.5), "last_tenth_median": pct(last, 0.5),
            "last_minus_first_median": pct(last, 0.5) - pct(first, 0.5), "slope_per_minute": slope}


def parse_hostport(text, what):
    host, sep, port = text.rpartition(":")
    if not sep or not host or not port.isdigit() or not (1 <= int(port) <= 65535):
        raise ValueError("%s must be HOST:PORT (got %r)" % (what, text))
    return host.strip("[]"), int(port)


def parse_p_grid(text):
    out = []
    for x in text.split(","):
        x = x.strip()
        try:
            v = float(x)
        except ValueError:
            raise ValueError("bad share %r in --p-grid" % x)
        if not (0 <= v < 1):
            raise ValueError("every share in --p-grid must satisfy 0 <= p < 1 (got %r)" % x)
        out.append(x)
    if not out or len(set(out)) != len(out):
        raise ValueError("--p-grid needs distinct shares")
    return out


def plan_blocks(p_grid, blocks_per_p, rng):
    items = [(p, r) for p in p_grid for r in range(blocks_per_p)]
    rng.shuffle(items)
    return [(b, p, r) for b, (p, r) in enumerate(items)]


def exp_gap(rng, mean_ms):
    return -math.log(1.0 - rng.random()) * mean_ms / 1e3


class Writer(object):
    def __init__(self, path, fields):
        self.f = open(path, "x", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(fields)
        self.n = 0

    def row(self, vals):
        self.w.writerow(vals)
        self.n += 1
        if self.n % 200 == 0:
            self.f.flush()

    def close(self):
        self.f.flush()
        self.f.close()


def make_session_dir(out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID")
    name = "auditor-%s-%s%s" % (time.strftime("%Y%m%dT%H%M%S", time.gmtime()), socket.gethostname().split(".")[0],
                                ("-j" + job) if job else "")
    if tag:
        name += "-" + "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
    base, n = os.path.join(out_dir, name), 1
    path = base
    while True:
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1
            path = "%s-%d" % (base, n)


def _read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, UnicodeDecodeError):
        return None


def cpu_model():
    txt = _read_text(CPUINFO)
    if txt:
        for key in ("model name", "Model", "Hardware", "cpu model"):
            for line in txt.splitlines():
                k, sep, v = line.partition(":")
                if sep and k.strip() == key and v.strip():
                    return v.strip()
    return platform.processor() or None


def clock_record():
    rec = {}
    for name in ("monotonic", "perf_counter", "time"):
        try:
            i = time.get_clock_info(name)
            rec[name] = {"implementation": i.implementation, "resolution_s": i.resolution, "monotonic": i.monotonic,
                         "adjustable": i.adjustable}
        except (ValueError, OSError):
            rec[name] = None
    rec["kernel_clocksource"] = _read_text(os.path.join(CLOCKSOURCE_DIR, "current_clocksource"))
    rec["kernel_clocksources_available"] = _read_text(os.path.join(CLOCKSOURCE_DIR, "available_clocksource"))
    rec["note"] = ("every interval is time.monotonic_ns() (CLOCK_MONOTONIC on Linux, driven by the kernel clock "
                   "source named here); the wall clock is a label only")
    return rec


def host_record():
    allowed = None
    if hasattr(os, "sched_getaffinity"):
        try:
            allowed = sorted(getattr(os, "sched_getaffinity")(0))
        except OSError:
            allowed = None
    rec = {"hostname": socket.gethostname(), "node": socket.gethostname().split(".")[0],
           "platform": platform.platform(), "machine": platform.machine(), "cpu_model": cpu_model(),
           "python": sys.version, "python_executable": sys.executable, "cpu_count_os": os.cpu_count(),
           "cpus_allowed": allowed, "cpu_count_allowed": len(allowed) if allowed is not None else None,
           "clock": clock_record(),
           "env": {k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ},
           "env_policy": "allowlist (ENV_ALLOWLIST in this file); no other variable is recorded"}
    return rec


def file_sha256():
    try:
        with open(os.path.abspath(__file__), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def cpu_record(t0_cpu, t0_wall_ns):
    wall = (time.monotonic_ns() - t0_wall_ns) / 1e9
    cpu = time.process_time() - t0_cpu
    rec = {"process_cpu_seconds": cpu, "wall_seconds": wall, "cpu_share_of_one_core": (cpu / wall) if wall > 0 else None,
           "note": "user + system CPU time of this process over the whole session, as a share of one core"}
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        rec["max_rss_kib_or_bytes"] = ru.ru_maxrss
        rec["max_rss_note"] = "ru_maxrss: kibibytes on Linux, bytes on macOS"
    return rec


class Auditor(object):
    def __init__(self, args, out):
        self.a = args
        self.dir = out
        self.rng = random.Random(args.schedule_seed)
        self.counts = {"pings_sent": 0, "pongs_received": 0, "challenges_sent": 0, "answers_received": 0,
                       "blocks_planned": 0, "blocks_done": 0}
        self.pings = []
        self.chals = []
        self.block_rows = []
        self.problems = []
        self.hello = None
        self.status = "running"
        self.seq = 0
        self.nonce_i = 0

    def _gap(self, mean_ms):
        g = exp_gap(self.rng, mean_ms)
        end = time.monotonic() + g
        if getattr(self.a, "spin", False):
            while time.monotonic() < end:
                pass
            return g
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return g
            time.sleep(min(left, 0.25))

    def ping(self, conn, size, w):
        self.seq += 1
        seq = self.seq
        payload = struct.pack("!Q", seq) + b"\0" * (size - 8)
        data = frame(PING, payload)
        t_send = time.monotonic_ns()
        conn.send(data)
        self.counts["pings_sent"] += 1
        try:
            typ, back, t_recv = conn.recv_frame(self.a.reply_timeout_s)
        except socket.timeout:
            raise Early("no PONG for ping %d within %.1f s" % (seq, self.a.reply_timeout_s))
        if typ == ERROR:
            raise ProtocolError("job error: %s" % back[:200].decode("utf-8", "replace"))
        if typ != PONG or back != payload:
            raise ProtocolError("expected the echo of ping %d, got frame type %s" % (seq, TYPE_NAMES.get(typ, typ)))
        self.counts["pongs_received"] += 1
        self.pings.append((seq, size, t_send, t_recv))
        w.row([seq, size, t_send, t_recv, t_recv - t_send])

    def ping_phase(self, conn, n, sizes, w, mean_ms, label):
        order = [s for s in sizes for _ in range(n)]
        self.rng.shuffle(order)
        for i, size in enumerate(order):
            self._gap(mean_ms)
            self.ping(conn, size, w)
            if (i + 1) % 2000 == 0:
                print("%s: %d/%d pings" % (label, i + 1, len(order)), flush=True)

    def block(self, conn, blk, p, rep, w, wb):
        a = self.a
        t0 = time.monotonic_ns()
        conn.send(jframe(BLOCK, {"block": blk, "p": p, "n": a.challenges_per_block}))
        try:
            typ, back, t_ack = conn.recv_frame(a.reply_timeout_s)
        except socket.timeout:
            raise Early("no BLOCK_ACK for block %d" % blk)
        if typ == ERROR:
            raise ProtocolError("job error: %s" % back[:200].decode("utf-8", "replace"))
        ack = json.loads(back.decode("utf-8")) if typ == BLOCK_ACK else None
        if not ack or ack.get("block") != blk or ack.get("p") != p:
            raise ProtocolError("bad BLOCK_ACK for block %d: %r" % (blk, back[:200]))
        n_ok = 0
        for _ in range(a.challenges_per_block):
            self._gap(a.gap_ms)
            self.seq += 1
            seq = self.seq
            nonce = nonce_of(a.nonce_seed, self.nonce_i)
            self.nonce_i += 1
            data = frame(CHALLENGE, _CHAL.pack(seq, nonce, blk, 0))
            t_send = time.monotonic_ns()
            conn.send(data)
            self.counts["challenges_sent"] += 1
            try:
                typ, back, t_recv = conn.recv_frame(a.reply_timeout_s)
            except socket.timeout:
                raise Early("no ANSWER for challenge %d (block %d) within %.1f s" % (seq, blk, a.reply_timeout_s))
            if typ == ERROR:
                raise ProtocolError("job error: %s" % back[:200].decode("utf-8", "replace"))
            if typ != ANSWER or len(back) != _ANS.size:
                raise ProtocolError("expected an ANSWER, got frame type %s" % TYPE_NAMES.get(typ, typ))
            rseq, rnonce, answer, rblk, status = _ANS.unpack(back)
            if (rseq, rnonce, rblk) != (seq, nonce, blk):
                raise ProtocolError("ANSWER does not match challenge %d (seq %d, nonce %016x, block %d)"
                                    % (seq, rseq, rnonce, rblk))
            self.counts["answers_received"] += 1
            self.chals.append((seq, blk, p, nonce, t_send, t_recv, answer, status))
            w.row([seq, blk, p, "%016x" % nonce, t_send, t_recv, t_recv - t_send, "%016x" % answer, status])
            n_ok += 1
        self.counts["blocks_done"] += 1
        wb.row([blk, p, rep, a.challenges_per_block, n_ok, t0, t_ack, time.monotonic_ns()])

    def run(self, conn):
        a = self.a
        d = self.dir
        wp = Writer(os.path.join(d, "pings.csv"), ["seq", "size", "t_send_ns", "t_recv_ns", "rtt_ns"])
        wc = Writer(os.path.join(d, "challenges.csv"),
                    ["seq", "block", "p", "nonce", "t_send_ns", "t_recv_ns", "arrival_ns", "answer", "job_status"])
        wb = Writer(os.path.join(d, "blocks.csv"),
                    ["block", "p", "repeat", "planned", "answered", "t_start_ns", "t_ack_ns", "t_end_ns"])
        try:
            conn.send(jframe(HELLO, {"magic": MAGIC, "proto": PROTO, "session": a.session,
                                     "plan": {"pings": a.pings, "pings_after": a.pings_after,
                                              "ping_sizes": list(a.ping_sizes), "p_grid": a.p_grid,
                                              "blocks_per_p": a.blocks_per_p,
                                              "challenges_per_block": a.challenges_per_block}}))
            typ, back, _ = conn.recv_frame(a.hello_timeout_s)
            if typ != HELLO_ACK:
                raise ProtocolError("expected HELLO_ACK, got %s" % TYPE_NAMES.get(typ, typ))
            self.hello = json.loads(back.decode("utf-8"))
            if self.hello.get("magic") != MAGIC or self.hello.get("proto") != PROTO:
                raise ProtocolError("the peer does not speak this protocol: %r" % (self.hello,))
            print("job: %s" % json.dumps({k: self.hello.get(k) for k in ("hostname", "line_bytes", "fanout", "chains",
                                                                           "rounds", "lines_M", "run_id")}), flush=True)
            schedule = plan_blocks(a.p_grid, a.blocks_per_p, self.rng)
            self.counts["blocks_planned"] = len(schedule)
            self.schedule = schedule
            if a.pings:
                self.ping_phase(conn, a.pings, a.ping_sizes, wp, a.ping_gap_ms, "pings")
            for i, (blk, p, rep) in enumerate(schedule):
                self.block(conn, blk, p, rep, wc, wb)
                if (i + 1) % 4 == 0 or i + 1 == len(schedule):
                    print("blocks: %d/%d" % (i + 1, len(schedule)), flush=True)
            if a.pings_after:
                self.ping_phase(conn, a.pings_after, a.ping_sizes, wp, a.ping_gap_ms, "pings-after")
            conn.send(jframe(BYE, {"counts": self.counts}))
            try:
                typ, back, _ = conn.recv_frame(a.reply_timeout_s)
                if typ == BYE_ACK:
                    self.bye = json.loads(back.decode("utf-8"))
            except (socket.timeout, Early):
                self.problems.append("no BYE_ACK (the job may have closed first)")
            self.status = "ok"
        finally:
            for w in (wp, wc, wb):
                w.close()


def summarise(au, cpu):
    ping_rows = [(t_send, (t_recv - t_send) / 1e3, size) for (_s, size, t_send, t_recv) in au.pings]
    out = {"pings": {}, "challenges": {}, "cpu": cpu, "counts": au.counts, "units": "microseconds (pings), "
           "milliseconds (challenge arrival times)", "spin": bool(getattr(au.a, "spin", False))}
    for size in sorted({r[2] for r in ping_rows}):
        sel = [r for r in ping_rows if r[2] == size]
        out["pings"]["size_%d" % size] = dict(describe([r[1] for r in sel]),
                                              drift_us=drift([r[0] for r in sel], [r[1] for r in sel]))
    if ping_rows:
        out["pings"]["all"] = dict(describe([r[1] for r in ping_rows]),
                                   drift_us=drift([r[0] for r in ping_rows], [r[1] for r in ping_rows]))
    for p in sorted({c[2] for c in au.chals}, key=float):
        out["challenges"]["p=%s" % p] = describe([(c[5] - c[4]) / 1e6 for c in au.chals if c[2] == p])
    return out


def summary_text(meta, s):
    lines = ["auditor session %s: %s" % (meta.get("session"), meta.get("status"))]
    for k, v in sorted(s["pings"].items()):
        if v.get("n"):
            lines.append("ping RTT %-8s n=%d min=%.1f median=%.1f p99=%.1f p99.9=%.1f max=%.1f us; drift (last-first tenth "
                         "median) %s us" % (k, v["n"], v["min"], v["median"], v["p99"], v["p99.9"], v["max"],
                                            ("%.1f" % v["drift_us"]["last_minus_first_median"])
                                            if "last_minus_first_median" in v.get("drift_us", {}) else "n/a"))
    for k, v in sorted(s["challenges"].items(), key=lambda kv: float(kv[0][2:])):
        lines.append("arrival %-9s n=%d min=%.4f median=%.4f p99=%.4f max=%.4f ms" % (
            k, v["n"], v["min"], v["median"], v["p99"], v["max"]))
    c = s["cpu"]
    lines.append("this process used %.3f CPU seconds in %.1f s of wall time (%.2f%% of one core)"
                 % (c["process_cpu_seconds"], c["wall_seconds"], 100.0 * (c["cpu_share_of_one_core"] or 0.0)))
    return "\n".join(lines) + "\n"


def write_outputs(au, meta, cpu):
    s = summarise(au, cpu)
    with open(os.path.join(au.dir, "summary.json"), "w") as f:
        json.dump(s, f, indent=2, sort_keys=True)
        f.write("\n")
    txt = summary_text(meta, s)
    with open(os.path.join(au.dir, "summary.txt"), "w") as f:
        f.write(txt)
    tmp = os.path.join(au.dir, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    os.replace(tmp, os.path.join(au.dir, "meta.json"))
    return txt


def connect_to(host, port, timeout_s):
    deadline = time.monotonic() + timeout_s
    last = None
    while True:
        try:
            return socket.create_connection((host, port), timeout=5.0)
        except OSError as e:
            last = e
        if time.monotonic() >= deadline:
            raise OSError("cannot connect to %s:%d within %.0f s: %s" % (host, port, timeout_s, last))
        time.sleep(1.0)


class PeerGone(OSError):
    """The other side's rendezvous file says it closed its listener (it gave up waiting, or its session is over)."""


def parse_port(text, what, allow_zero=False):
    if text == "auto":
        return "auto"
    if not text.isdigit() or not ((0 if allow_zero else 1) <= int(text) <= 65535):
        raise ValueError("%s: the port must be a number or 'auto' (got %r)" % (what, text))
    return int(text)


def split_hostport(text, what):
    host, sep, port = text.rpartition(":")
    if not sep or not host:
        raise ValueError("%s must be HOST:PORT (got %r)" % (what, text))
    return host.strip("[]"), parse_port(port, what, allow_zero=True)


def bind_listener(host, port, port_range=PORT_RANGE, tries=PORT_TRIES):
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    if port != "auto":
        srv = socket.socket(fam, socket.SOCK_STREAM)
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            srv.listen(1)
        except OSError:
            srv.close()
            raise
        return srv, srv.getsockname()[1], 1
    rng = random.SystemRandom()
    lo, hi = port_range
    seen = set()
    last = None
    while len(seen) < min(tries, hi - lo + 1):
        p = rng.randint(lo, hi)
        if p in seen:
            continue
        seen.add(p)
        srv = socket.socket(fam, socket.SOCK_STREAM)
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, p))
            srv.listen(1)
            return srv, p, len(seen)
        except OSError as e:
            srv.close()
            last = e
            if e.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
    raise OSError("no free port in %d-%d on %s after %d tries (last: %s)" % (lo, hi, host, len(seen), last))


def write_rendezvous(path, rec):
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(rec, f, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def _read_rendezvous_once(path):
    try:
        with open(path) as f:
            text = f.read()
        words = text.split()
        if len(words) == 2 and words[1].isdigit() and not text.lstrip().startswith("{"):
            return {"state": "listening", "host": words[0], "port": int(words[1]), "format": "net-delay text"}
        rec = json.loads(text)
        if not isinstance(rec, dict):
            return None
        if rec.get("state") == "closed":
            return rec
        str(rec["host"])
        int(rec["port"])
        return rec
    except (OSError, ValueError, KeyError, TypeError):
        return None


def connect_via_rendezvous(path, timeout_s):
    deadline = time.monotonic() + timeout_s
    last = None
    while True:
        rec = _read_rendezvous_once(path)
        if rec is not None and rec.get("state") == "closed":
            raise PeerGone("the other side closed its listener (rendezvous %s: %s)" % (
                path, rec.get("why") or "no reason given"))
        if rec is not None:
            try:
                return socket.create_connection((str(rec["host"]), int(rec["port"])), timeout=5.0), rec
            except OSError as e:
                last = e
        if time.monotonic() >= deadline:
            if rec is None:
                raise OSError("no usable rendezvous file %s within %.0f s" % (path, timeout_s))
            raise OSError("cannot connect to %s:%s (rendezvous %s) within %.0f s: %s" % (
                rec.get("host"), rec.get("port"), path, timeout_s, last))
        time.sleep(1.0)


TOKEN_LEN = 32
TOKEN_READ_TIMEOUT = 5.0
_HEX = "0123456789abcdef"


def is_loopback(host):
    return host in ("localhost", "::1") or host.startswith("127.")


def read_token(path):
    try:
        with open(path) as f:
            t = f.read().strip()
    except OSError as e:
        raise OSError("cannot read the token file %s: %s" % (path, e))
    if len(t) != TOKEN_LEN or any(c not in _HEX for c in t):
        raise OSError("%s does not hold a token (%d lower-case hex characters)" % (path, TOKEN_LEN))
    return t


def wait_token(path, timeout_s):
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return read_token(path)
        except OSError:
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(1.0, left))


def send_token(sock, token):
    if token:
        sock.sendall(token.encode("ascii"))


def _read_exact(c, n, timeout_s):
    end = time.monotonic() + timeout_s
    buf = b""
    try:
        while len(buf) < n:
            left = end - time.monotonic()
            if left <= 0:
                return None
            c.settimeout(left)
            d = c.recv(n - len(buf))
            if not d:
                return None
            buf += d
    except OSError:
        return None
    return buf


def wait_accept(srv, timeout_s, accept_from, token=None, stats=None):
    deadline = time.monotonic() + timeout_s
    if stats is not None:
        stats.setdefault("rejected_connections", 0)
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return None, None
        r, _, _ = select.select([srv], [], [], min(left, 1.0))
        if not r:
            continue
        c, peer = srv.accept()
        if accept_from and peer[0] not in accept_from:
            c.close()
            if stats is not None:
                stats["rejected_connections"] += 1
            print("refused a connection from %s (not in --accept-from)" % peer[0], flush=True)
            continue
        if token:
            got = _read_exact(c, TOKEN_LEN, min(TOKEN_READ_TIMEOUT, max(deadline - time.monotonic(), 0.1)))
            if got is None or not hmac.compare_digest(got, token.encode("ascii")):
                c.close()
                if stats is not None:
                    stats["rejected_connections"] += 1
                print("closed a connection from %s (it did not send the run's token)" % peer[0], flush=True)
                continue
        c.settimeout(None)
        return c, peer


def accept_one(addr, port, timeout_s, accept_from, rendezvous_out=None, info=None, token=None):
    srv, lport, tried = bind_listener(addr, port)
    connected = False
    if info is not None:
        info.update({"listening": "%s:%d" % (addr, lport), "port": lport, "port_choice": "auto" if port == "auto"
                     else "given", "ports_tried": tried})
    try:
        print("listening on %s:%d" % (addr, lport), flush=True)
        if rendezvous_out:
            write_rendezvous(rendezvous_out, {"state": "listening", "host": addr, "port": lport, "side": "auditor",
                                              "pid": os.getpid(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        c, peer = wait_accept(srv, timeout_s, accept_from, token, info)
        if c is None:
            raise OSError("nobody connected within %.0f s%s" % (timeout_s, (
                " (%d connection(s) without the run's token were closed)" % info["rejected_connections"])
                if info and info.get("rejected_connections") else ""))
        connected = True
        return c, peer
    finally:
        srv.close()
        if rendezvous_out:
            try:
                write_rendezvous(rendezvous_out, {"state": "closed", "side": "auditor", "connected": connected,
                                                  "why": "connected: the listener is closed" if connected
                                                  else "nobody connected within %.0f s" % timeout_s,
                                                  "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            except OSError:
                pass


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("where (exactly one)")
    g.add_argument("--connect", metavar="HOST:PORT", help="connect to the job, which listens")
    g.add_argument("--listen", metavar="ADDR:PORT", help="listen here for the job to connect; ADDR explicit; PORT a "
                   "number or auto (a free port of 20000-29999, chosen at start and recorded)")
    g.add_argument("--rendezvous", metavar="FILE", help="wait for the job to write host and port here, then connect "
                   "(refused at once when the file says the job closed its listener)")
    p.add_argument("--rendezvous-out", metavar="FILE", default="",
                   help="with --listen: write this auditor's address and port here (for a job that connects)")
    p.add_argument("--any-interface", action="store_true", help="allow --listen on 0.0.0.0 / :: (refused otherwise)")
    p.add_argument("--accept-from", default="", help="with --listen: comma-separated peer addresses that may connect")
    p.add_argument("--token-file", default="", metavar="FILE",
                   help="the run's pairing token (32 hex characters, written by the GPU job, mode 600): sent first when "
                        "this auditor connects; required of the job when this auditor listens (--listen on a "
                        "non-loopback address is refused without it)")
    p.add_argument("--out-dir", default="", help="where the session directory is made (this or --session-dir)")
    p.add_argument("--session-dir", default="", help="use exactly this NEW directory (must not exist) instead of --out-dir")
    p.add_argument("--nonce-seed", type=int, required=True, help="seed of the nonce stream (64-bit nonces)")
    p.add_argument("--schedule-seed", type=int, required=True, help="seed of the block order, gaps and ping order")
    p.add_argument("--tag", default="session", help="text added to the directory name")
    p.add_argument("--pings", type=int, default=10000, help="pings per size before the challenges (default 10000)")
    p.add_argument("--pings-after", type=int, default=0, help="pings per size after the challenges (default 0)")
    p.add_argument("--ping-sizes", default="16,32", help="payload bytes of the pings, comma-separated (default 16,32)")
    p.add_argument("--ping-gap-ms", type=float, default=10.0, help="mean exponential gap between pings (default 10)")
    p.add_argument("--p-grid", default="0,0.001,0.003,0.01,0.03,0.1", help="shares of lines in the host mirror")
    p.add_argument("--blocks-per-p", type=int, default=4, help="blocks of each p, in shuffled order (default 4)")
    p.add_argument("--challenges-per-block", type=int, default=100, help="challenges per block (default 100)")
    p.add_argument("--gap-ms", type=float, default=50.0, help="mean exponential gap before each challenge (default 50)")
    p.add_argument("--connect-timeout-s", type=float, default=600.0, help="how long to wait for the connection")
    p.add_argument("--hello-timeout-s", type=float, default=300.0, help="how long the job may take to say HELLO_ACK")
    p.add_argument("--reply-timeout-s", type=float, default=10.0, help="how long a reply may take (default 10)")
    p.add_argument("--spin", action="store_true",
                   help="never sleep: wait for the next send time by spinning on the monotonic clock, and for each "
                        "reply by polling a non-blocking socket in a loop (same timeouts, same schedule, same records; "
                        "uses about one core). Default off: the waits are time.sleep and a blocking recv")
    return p


def check_args(a):
    modes = [x for x in (a.connect, a.listen, a.rendezvous) if x]
    if len(modes) != 1:
        raise ValueError("give exactly one of --connect, --listen, --rendezvous")
    if bool(a.out_dir) == bool(a.session_dir):
        raise ValueError("give exactly one of --out-dir, --session-dir")
    a.ping_sizes = tuple(int(x) for x in a.ping_sizes.split(",") if x.strip())
    if not a.ping_sizes or any(s < 16 or s > 4096 for s in a.ping_sizes):
        raise ValueError("--ping-sizes: each between 16 and 4096 bytes")
    a.p_grid = parse_p_grid(a.p_grid)
    for name, lo in (("pings", 0), ("pings_after", 0), ("blocks_per_p", 1), ("challenges_per_block", 1)):
        if getattr(a, name) < lo or getattr(a, name) > 10 ** 7:
            raise ValueError("--%s out of range" % name.replace("_", "-"))
    for name in ("ping_gap_ms", "gap_ms"):
        if not (0 <= getattr(a, name) <= 60000):
            raise ValueError("--%s must be between 0 and 60000" % name.replace("_", "-"))
    for name in ("connect_timeout_s", "hello_timeout_s", "reply_timeout_s"):
        if not (0 < getattr(a, name) <= 86400):
            raise ValueError("--%s must be positive" % name.replace("_", "-"))
    if a.rendezvous_out and not a.listen:
        raise ValueError("--rendezvous-out goes with --listen only")
    if a.listen:
        host, port = split_hostport(a.listen, "--listen")
        if host in ("0.0.0.0", "::", "*", "") and not a.any_interface:
            raise ValueError("--listen on all interfaces is refused: give the address of one interface "
                             "(or --any-interface, on purpose)")
        a.listen_addr = (host, port)
        if not a.token_file and not is_loopback(host):
            raise ValueError("--listen on %s needs --token-file: a listener without the run's token would serve any "
                             "peer that connects" % host)
    if a.connect:
        a.connect_addr = parse_hostport(a.connect, "--connect")
    a.accept_from_set = set(x.strip() for x in a.accept_from.split(",") if x.strip())
    a.session = "%016x" % int.from_bytes(os.urandom(8), "big")


def _on_term(signum, frame):
    raise Terminated()


def _install_term_handler():
    try:
        return signal.signal(signal.SIGTERM, _on_term)
    except (ValueError, OSError):
        return None


def _restore_term_handler(old):
    if old is not None:
        try:
            signal.signal(signal.SIGTERM, old)
        except (ValueError, OSError):
            pass


def main(argv=None):
    if sys.version_info < (3, 7):
        sys.stderr.write("auditor.py: needs Python 3.7 or later (time.monotonic_ns); this is %s\n" % sys.version.split()[0])
        return EXIT_ARGS
    ap = build_parser()
    if argv is None and len(sys.argv) == 1:
        ap.print_usage(sys.stderr)
        sys.stderr.write("auditor.py: refusing to run without explicit arguments (address, seeds, output directory)\n")
        return EXIT_ARGS
    try:
        a = ap.parse_args(argv)
        check_args(a)
    except ValueError as e:
        sys.stderr.write("auditor.py: %s\n" % e)
        return EXIT_ARGS
    t0_cpu, t0_mono, t0_wall = time.process_time(), time.monotonic_ns(), time.time_ns()
    if a.session_dir:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(a.session_dir)), exist_ok=True)
            os.mkdir(a.session_dir)
        except OSError as e:
            sys.stderr.write("auditor.py: cannot make --session-dir: %s\n" % e)
            return EXIT_ARGS
        d = a.session_dir
    else:
        d = make_session_dir(a.out_dir, a.tag)
    meta = {"program": "auditor", "status": "running", "session": a.session, "proto": PROTO,
            "argv": sys.argv if argv is None else list(argv), "args": {k: v for k, v in vars(a).items()
                                                                       if not k.endswith("_set") and k != "session"},
            "host": host_record(), "auditor_file_sha256": file_sha256(),
            "started": {"wall_ns": t0_wall, "monotonic_ns": t0_mono,
                        "wall_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "note": "wall time is a label only; every interval here is monotonic"},
            "python_version": list(sys.version_info[:3]),
            "spin": bool(a.spin)}
    au = Auditor(a, d)
    code = EXIT_OK
    conn = None
    old_term = _install_term_handler()
    try:
        try:
            token = wait_token(a.token_file, a.connect_timeout_s if not a.listen else 0) if a.token_file else None
            meta["token_used"] = token is not None
            if a.connect:
                sock = connect_to(a.connect_addr[0], a.connect_addr[1], a.connect_timeout_s)
                send_token(sock, token)
                peer = sock.getpeername()
            elif a.rendezvous:
                sock, rec = connect_via_rendezvous(a.rendezvous, a.connect_timeout_s)
                meta["rendezvous"] = {"file": a.rendezvous, "record": rec}
                send_token(sock, token)
                peer = sock.getpeername()
            else:
                meta["listener"] = {}
                sock, peer = accept_one(a.listen_addr[0], a.listen_addr[1], a.connect_timeout_s, a.accept_from_set,
                                        a.rendezvous_out or None, meta["listener"], token)
        except OSError as e:
            au.status = "failed"
            au.problems.append("connection: %s" % e)
            code = EXIT_CONNECT
            raise
        meta["peer"] = {"address": peer[0], "port": peer[1], "local": list(sock.getsockname()[:2])}
        conn = Conn(sock, a.reply_timeout_s, spin=a.spin)
        meta["connected_mono_ns"] = time.monotonic_ns()
        au.run(conn)
    except KeyboardInterrupt:
        au.status, code = "interrupted", EXIT_INT
        au.problems.append("interrupted (Ctrl-C): the data so far are kept")
    except Terminated:
        au.status, code = "terminated", EXIT_TERM
        au.problems.append("terminated (SIGTERM: a time limit or scancel): the data so far are kept")
    except (Early, socket.timeout, ConnectionError) as e:
        au.status, code = "incomplete", EXIT_EARLY
        au.problems.append("session ended early: %s" % e)
    except ProtocolError as e:
        au.status, code = "incomplete", EXIT_PROTOCOL
        au.problems.append("protocol error: %s" % e)
    except OSError as e:
        if code != EXIT_CONNECT:
            au.status, code = "incomplete", EXIT_EARLY
            au.problems.append("socket error: %s" % e)
    finally:
        if conn is not None:
            conn.close()
        meta["status"] = au.status
        meta["problems"] = au.problems
        meta["counts"] = au.counts
        meta["job_hello"] = au.hello
        meta["job_bye"] = getattr(au, "bye", None)
        meta["schedule"] = [{"block": b, "p": p, "repeat": r} for (b, p, r) in getattr(au, "schedule", [])]
        meta["ended"] = {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
                         "wall_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if old_term is not None:
            _restore_term_handler(signal.SIG_IGN)
        hello = au.hello or {}
        meta["same_node_as_job"] = (str(hello.get("hostname")).split(".")[0] == meta["host"]["node"]
                                    if hello.get("hostname") else None)
        meta["args"]["line_bytes"] = hello.get("line_bytes")
        meta["args"]["fanout"] = hello.get("fanout")
        done = (au.status == "ok" and au.counts["pongs_received"] == au.counts["pings_sent"]
                and au.counts["answers_received"] == au.counts["challenges_sent"]
                and au.counts["blocks_done"] == au.counts["blocks_planned"])
        meta["checks_ok"] = bool(done)
        meta["checks_status"] = "passed" if done else "failed"
        meta["checks"] = {"every_ping_answered": au.counts["pongs_received"] == au.counts["pings_sent"],
                          "every_challenge_answered": au.counts["answers_received"] == au.counts["challenges_sent"],
                          "every_block_done": au.counts["blocks_done"] == au.counts["blocks_planned"]}
        cpu = cpu_record(t0_cpu, t0_mono)
        meta["cpu"] = cpu
        txt = write_outputs(au, meta, cpu)
        sys.stdout.write(txt)
        for p in au.problems:
            sys.stderr.write("auditor.py: %s\n" % p)
        print("session directory: %s (status %s)" % (d, au.status))
        _restore_term_handler(old_term)
    return code


if __name__ == "__main__":
    sys.exit(main())
