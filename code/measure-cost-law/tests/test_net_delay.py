import ast
import errno
import importlib.util
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from fractions import Fraction

import helpers

NET = os.path.join(helpers.CODE_DIR, "net")
sys.path.insert(0, NET)
import netlib as nl


def load_module(name):
    spec = importlib.util.spec_from_file_location("net_" + name, os.path.join(NET, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


net_report = load_module("report")

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
for _k in [k for k in ENV if k.startswith("PYTHON") and k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED")]:
    del ENV[_k]


class Prog(object):
    def __init__(self, tmp, name, args, script=None, env=None):
        self.out_path = os.path.join(tmp, name + ".out")
        self.err_path = os.path.join(tmp, name + ".err")
        self.fo = open(self.out_path, "w")
        self.fe = open(self.err_path, "w")
        self.p = subprocess.Popen(args if script is None else [sys.executable, os.path.join(NET, script)] + args,
                                  stdout=self.fo, stderr=self.fe, env=env or ENV, cwd=tmp)

    def wait(self, timeout=60):
        try:
            rc = self.p.wait(timeout)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            self.close()
            raise AssertionError("timed out; stdout:\n%s\nstderr:\n%s" % (self.out, self.err))
        self.close()
        return rc

    def close(self):
        for f in (self.fo, self.fe):
            if not f.closed:
                f.close()

    def kill(self):
        self.p.kill()

    def signal(self, sig):
        self.p.send_signal(sig)

    @property
    def out(self):
        with open(self.out_path) as f:
            return f.read()

    @property
    def err(self):
        with open(self.err_path) as f:
            return f.read()


def wait_for(path, timeout=15.0):
    t_end = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > t_end:
            raise AssertionError("%s did not appear" % path)
        time.sleep(0.02)


def port_closed(port):
    s = socket.socket()
    s.settimeout(2)
    try:
        s.connect(("127.0.0.1", port))
    except ConnectionRefusedError:
        return True
    except OSError as e:
        return e.errno == errno.ECONNREFUSED
    finally:
        s.close()
    return False


def port_rebindable(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _lsof(port):
    r = subprocess.run(["lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN"], stdout=subprocess.PIPE,
                       stderr=subprocess.DEVNULL, universal_newlines=True)
    return [l for l in r.stdout.splitlines()[1:] if l.strip()]


_LSOF_WORKS = None


def listeners_on(port):
    global _LSOF_WORKS
    if shutil.which("lsof") is None:
        return None
    if _LSOF_WORKS is None:
        child = subprocess.Popen([sys.executable, "-c", "import socket,sys,time\ns=socket.socket()\n"
                                  "s.bind(('127.0.0.1',0))\ns.listen(1)\nprint(s.getsockname()[1],flush=True)\n"
                                  "time.sleep(30)"], stdout=subprocess.PIPE, universal_newlines=True,
                                 env=ENV)
        try:
            p = int(child.stdout.readline())
            _LSOF_WORKS = len(_lsof(p)) == 1
        finally:
            child.kill()
            child.wait()
            child.stdout.close()
    return _lsof(port) if _LSOF_WORKS else None


def read_json(p):
    with open(p) as f:
        return json.load(f)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="net-delay-", dir=os.environ.get("MCL_TEST_TMP") or None)
        self.run_dir = os.path.join(self.tmp, "run")
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.p.poll() is None:
                p.p.kill()
                p.p.wait()
            p.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def start(self, name, args, script):
        p = Prog(self.tmp, name, args, script)
        self.procs.append(p)
        return p

    def echo(self, extra=(), name="echo"):
        return self.start(name, ["--rendezvous", self.run_dir, "--bind", "127.0.0.1", "--advertise", "127.0.0.1",
                                 "--mode", "test"] + list(extra), "echo.py")

    def auditor(self, extra=(), name="auditor"):
        return self.start(name, ["--rendezvous", self.run_dir, "--mode", "test"] + list(extra), "auditor.py")

    def endpoint_port(self):
        wait_for(os.path.join(self.run_dir, "endpoint.txt"))
        with open(os.path.join(self.run_dir, "endpoint.txt")) as f:
            host, port = f.read().split()
        return host, int(port)

    def rows(self):
        return nl.read_rtt_csv(os.path.join(self.run_dir, "rtt.csv"))


class TestTcpRun(Base):
    def test_rendezvous_run_checks_everything(self):
        n, block = 240, 40
        e = self.echo()
        a = self.auditor(["--n", str(n), "--block", str(block), "--mean-gap-ms", "0", "--seed", "7"])
        self.assertEqual(a.wait(), 0, a.err + a.out)
        self.assertEqual(e.wait(), 0, e.err + e.out)
        host, port = self.endpoint_port()
        self.assertEqual(host, "127.0.0.1")
        self.assertTrue(20000 <= port <= 29999)
        st = os.stat(os.path.join(self.run_dir, "endpoint.txt"))
        self.assertEqual(st.st_mode & 0o777, 0o600)
        self.assertEqual([f for f in os.listdir(self.run_dir) if ".tmp." in f], [])
        rows = self.rows()
        self.assertEqual(len(rows), n)
        self.assertEqual([r["seq"] for r in rows], list(range(n)))
        for r in rows:
            self.assertEqual(r["size"], (16, 64)[(r["seq"] // block) % 2])
            self.assertEqual(r["ok"], 1)
            self.assertEqual(r["rtt_ns"], r["t_recv_ns"] - r["t_send_ns"])
            self.assertGreater(r["rtt_ns"], 0)
            self.assertTrue(0 <= r["nonce"] < 2 ** 64)
        self.assertEqual(len(set(r["nonce"] for r in rows)), n)
        self.assertEqual([r["nonce"] for r in rows][:3], self.nonces(7, 3))
        meta = read_json(os.path.join(self.run_dir, "meta.json"))
        for k in ("hosts", "auditor_node", "port", "direction", "seed", "n_sent", "n_ok", "start_utc", "end_utc",
                  "tcp_nodelay", "proto", "status"):
            self.assertIn(k, meta)
        for k in ("hostname", "cpu_model", "kernel", "python", "clocksource", "slurm_job_id"):
            self.assertIn(k, meta["hosts"]["auditor"])
        self.assertEqual((meta["port"], meta["direction"], meta["seed"], meta["status"]), (port, "a2e", 7, "complete"))
        self.assertIs(meta["tcp_nodelay"], True)
        self.assertEqual((meta["n_sent"], meta["n_ok"], meta["n_bad"], meta["n_lost"]), (n, n, 0, 0))
        em = read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertIs(em["tcp_nodelay"], True)
        self.assertEqual(em["messages_echoed"], n)
        self.assertEqual(em["stop_reason"], "peer closed the connection")
        log = nl_read_echo_log(os.path.join(self.run_dir, "echo-log.csv"))
        self.assertEqual([r[0] for r in log], list(range(n)))
        self.assertTrue(all(b[2] >= a_[2] for a_, b in zip(log, log[1:])))
        self.assertTrue(all(r[3] > 1.5e18 for r in log))
        self.assertEqual(read_json(os.path.join(self.run_dir, "summary.json")), nl.summarize(rows, 1000))
        self.assertTrue(port_closed(port))
        self.assertTrue(port_rebindable(port))
        lst = listeners_on(port)
        self.assertTrue(lst is None or lst == [], lst)

    @staticmethod
    def nonces(seed, k):
        rng = random.Random(seed ^ 0x5DEECE66D)
        return [rng.getrandbits(64) for _ in range(k)]

    def test_same_seed_same_nonces_other_seed_other_nonces(self):
        out = []
        for i, seed in enumerate((3, 3, 4)):
            self.run_dir = os.path.join(self.tmp, "run%d" % i)
            e = self.echo(name="echo%d" % i)
            a = self.auditor(["--n", "20", "--mean-gap-ms", "0", "--seed", str(seed)], name="aud%d" % i)
            self.assertEqual((a.wait(), e.wait()), (0, 0), a.err)
            out.append([r["nonce"] for r in self.rows()])
        self.assertEqual(out[0], out[1])
        self.assertNotEqual(out[0], out[2])

    def test_gaps_follow_the_seed(self):
        n, mean_ms, seed = 20, 2.0, 11
        e = self.echo()
        a = self.auditor(["--n", str(n), "--mean-gap-ms", str(mean_ms), "--seed", str(seed), "--block", "5"])
        self.assertEqual((a.wait(), e.wait()), (0, 0), a.err)
        rows = self.rows()
        rng = random.Random(seed)
        cum = 0
        for r in rows[1:]:
            cum += int(rng.expovariate(1.0 / mean_ms) * 1e6)
            self.assertGreaterEqual(r["t_send_ns"] - rows[0]["t_send_ns"], cum - 50000, r["seq"])

    def test_exactly_one_connection(self):
        e = self.echo()
        a = self.auditor(["--n", "300000", "--mean-gap-ms", "0"])
        host, port = self.endpoint_port()
        time.sleep(1.0)
        self.assertIsNone(a.p.poll(), a.err)
        self.assertTrue(port_closed(port), "the listening socket is still open during the run")
        lst = listeners_on(port)
        self.assertTrue(lst is None or lst == [], lst)
        a.signal(signal.SIGTERM)
        self.assertEqual(a.wait(), 128 + signal.SIGTERM)
        self.assertIn(e.wait(10), (0, nl.EXIT_INCOMPLETE), e.err)

    def test_reverse_direction_echo_connects_out(self):
        e = self.start("echo", ["--rendezvous", self.run_dir, "--direction", "e2a", "--mode", "test"], "echo.py")
        a = self.start("auditor", ["--rendezvous", self.run_dir, "--direction", "e2a", "--bind", "127.0.0.1",
                                   "--advertise", "127.0.0.1", "--n", "60", "--mean-gap-ms", "0"], "auditor.py")
        self.assertEqual((a.wait(), e.wait()), (0, 0), a.err + e.err)
        meta = read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertEqual(meta["direction"], "e2a")
        self.assertEqual(len(self.rows()), 60)
        self.assertTrue(all(r["ok"] == 1 for r in self.rows()))
        self.assertTrue(port_closed(meta["port"]))

    def test_listen_and_connect_without_rendezvous(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        out = os.path.join(self.tmp, "out")
        e = self.start("echo", ["--listen", "127.0.0.1:%d" % port, "--out", out], "echo.py")
        for _ in range(200):
            if "listening" in e.out:
                break
            time.sleep(0.05)
        a = self.start("auditor", ["--connect", "127.0.0.1:%d" % port, "--out", out, "--n", "30",
                                   "--mean-gap-ms", "0"], "auditor.py")
        self.assertEqual((a.wait(), e.wait()), (0, 0), a.err + e.err)
        self.assertEqual(len(nl.read_rtt_csv(os.path.join(out, "rtt.csv"))), 30)

    def test_echo_stops_after_count_and_idle(self):
        e = self.echo(["--count", "25"])
        a = self.auditor(["--n", "25", "--mean-gap-ms", "0"])
        self.assertEqual((a.wait(), e.wait()), (0, 0), a.err + e.err)
        self.assertEqual(read_json(os.path.join(self.run_dir, "echo-meta.json"))["stop_reason"], "count")
        self.run_dir = os.path.join(self.tmp, "run-idle")
        e = self.echo(["--idle", "1"], name="echo-idle")
        host, port = self.endpoint_port()
        c = socket.create_connection((host, port))
        c.sendall(nl.make_message(0, 5, 16))
        self.assertEqual(len(c.recv(16)), 16)
        self.assertEqual(e.wait(), 0, e.err)
        c.close()
        self.assertEqual(read_json(os.path.join(self.run_dir, "echo-meta.json"))["stop_reason"], "idle")

    def test_echo_stops_at_duration(self):
        e = self.echo(["--duration", "1"])
        host, port = self.endpoint_port()
        c = socket.create_connection((host, port))
        c.sendall(nl.make_message(0, 5, 16))
        c.recv(16)
        self.assertEqual(e.wait(), 0, e.err)
        c.close()
        self.assertEqual(read_json(os.path.join(self.run_dir, "echo-meta.json"))["stop_reason"], "duration")


def nl_read_echo_log(path):
    import csv
    with open(path, newline="") as f:
        rd = csv.reader(f)
        assert tuple(next(rd)) == nl.ECHO_LOG_FIELDS
        return [tuple(int(x) for x in r) for r in rd]


class TestUdp(Base):
    def test_udp_run_same_schema(self):
        e = self.echo(["--proto", "udp", "--idle", "10"])
        a = self.auditor(["--proto", "udp", "--n", "120", "--block", "30", "--mean-gap-ms", "0"])
        self.assertEqual(a.wait(), 0, a.err + a.out)
        self.assertEqual(e.wait(), 0, e.err + e.out)
        rows = self.rows()
        self.assertEqual(len(rows), 120)
        self.assertTrue(all(r["ok"] == 1 for r in rows))
        self.assertEqual({r["size"] for r in rows}, {16, 64})
        meta = read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertEqual(meta["proto"], "udp")
        em = read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertEqual((em["stop_reason"], em["messages_echoed"]), ("end marker", 120))

    def test_udp_without_echo_is_incomplete_not_a_hang(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        out = os.path.join(self.tmp, "out")
        a = self.start("auditor", ["--connect", "127.0.0.1:%d" % port, "--proto", "udp", "--out", out, "--n", "100",
                                   "--mean-gap-ms", "0", "--reply-timeout", "0.2", "--max-consecutive-lost", "3"],
                       "auditor.py")
        self.assertEqual(a.wait(), nl.EXIT_INCOMPLETE, a.err)
        self.assertIn("echo side", a.err)
        self.assertEqual(read_json(os.path.join(out, "meta.json"))["exit_code"], nl.EXIT_INCOMPLETE)


class TestRendezvous(Base):
    def test_file_appears_late(self):
        a = self.auditor(["--n", "40", "--mean-gap-ms", "0", "--wait", "30"])
        time.sleep(1.5)
        self.assertIsNone(a.p.poll())
        e = self.echo()
        self.assertEqual((a.wait(), e.wait()), (0, 0), a.err + e.err)
        self.assertEqual(len(self.rows()), 40)

    def test_file_never_appears_auditor_refuses(self):
        a = self.auditor(["--n", "40", "--wait", "1"])
        t0 = time.time()
        self.assertEqual(a.wait(), nl.EXIT_INCOMPLETE)
        self.assertLess(time.time() - t0, 10)
        self.assertIn("did not appear", a.err)
        meta = read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertTrue(meta["status"].startswith("incomplete"))
        self.assertEqual(self.rows(), [])

    def test_nobody_connects_echo_refuses_and_leaves_no_listener(self):
        e = self.echo(["--wait", "1"])
        host, port = self.endpoint_port()
        self.assertEqual(e.wait(), nl.EXIT_INCOMPLETE)
        self.assertIn("did not connect", e.err)
        self.assertTrue(port_closed(port))
        em = read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertEqual(em["messages_echoed"], 0)

    def test_stale_endpoint_file_is_refused(self):
        os.makedirs(self.run_dir)
        with open(os.path.join(self.run_dir, "endpoint.txt"), "w") as f:
            f.write("127.0.0.1 1\n")
        e = self.echo()
        self.assertEqual(e.wait(), nl.EXIT_REFUSED)
        self.assertIn("already exists", e.err)
        with open(os.path.join(self.run_dir, "endpoint.txt")) as f:
            self.assertEqual(f.read(), "127.0.0.1 1\n")

    def test_connect_refused_says_what_it_may_be(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        os.makedirs(self.run_dir)
        with open(os.path.join(self.run_dir, "endpoint.txt"), "w") as f:
            f.write("127.0.0.1 %d\n" % port)
        a = self.auditor(["--n", "10", "--wait", "5"])
        self.assertEqual(a.wait(), nl.EXIT_INCOMPLETE)
        self.assertIn("cannot connect", a.err)
        self.assertIn("firewall", a.err)

    def test_write_endpoint_and_port_range(self):
        d = os.path.join(self.tmp, "d")
        p = nl.write_endpoint(d, "somehost", 23456)
        with open(p) as fh:
            self.assertEqual(fh.read(), "somehost 23456\n")
        self.assertEqual(os.stat(p).st_mode & 0o777, 0o600)
        self.assertEqual(nl.wait_endpoint(d, 1), ("somehost", 23456))
        with self.assertRaises(nl.NetError):
            nl.write_endpoint(d, "other", 1)
        s1, p1 = nl.listen_in_range("127.0.0.1", 20000, 29999, "tcp")
        try:
            with self.assertRaises(nl.NetError) as cm:
                nl.listen_in_range("127.0.0.1", p1, p1, "tcp")
            self.assertEqual(cm.exception.code, nl.EXIT_REFUSED)
            s2, p2 = nl.listen_in_range("127.0.0.1", p1, p1 + 1, "tcp")
            self.assertEqual(p2, p1 + 1)
            s2.close()
        finally:
            s1.close()

    def test_two_echoes_pick_different_ports(self):
        ports = set()
        socks = []
        try:
            for _ in range(5):
                s, p = nl.listen_in_range("127.0.0.1", 20000, 29999, "tcp")
                socks.append(s)
                ports.add(p)
        finally:
            for s in socks:
                s.close()
        self.assertEqual(len(ports), 5)
        self.assertTrue(all(20000 <= p <= 29999 for p in ports))


class TestFailures(Base):
    def test_killed_echo_side(self):
        e = self.echo()
        a = self.auditor(["--n", "2000000", "--mean-gap-ms", "0"])
        host, port = self.endpoint_port()
        time.sleep(1.0)
        self.assertIsNone(a.p.poll(), a.err)
        e.kill()
        self.assertEqual(a.wait(30), nl.EXIT_INCOMPLETE, a.err)
        self.assertRegex(a.err, "echo side")
        rows = self.rows()
        self.assertGreater(len(rows), 10)
        self.assertEqual(rows[-1]["ok"], 0)
        self.assertIsNone(rows[-1]["rtt_ns"])
        meta = read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertTrue(meta["status"].startswith("incomplete"))
        self.assertEqual(meta["n_lost"], 1)
        self.assertEqual(meta["n_ok"], len(rows) - 1)
        self.assertTrue(port_closed(port))

    def test_sigterm_while_waiting_leaves_no_listener(self):
        e = self.echo()
        host, port = self.endpoint_port()
        wait_for(os.path.join(self.tmp, "echo.out"))
        for _ in range(100):
            if "listening" in e.out:
                break
            time.sleep(0.05)
        self.assertIn("listening", e.out)
        self.assertFalse(port_rebindable(port))
        lst = listeners_on(port)
        self.assertTrue(lst is None or len(lst) == 1, lst)
        e.signal(signal.SIGTERM)
        self.assertEqual(e.wait(10), 128 + signal.SIGTERM)
        self.assertTrue(port_closed(port))
        self.assertTrue(port_rebindable(port))
        lst = listeners_on(port)
        self.assertTrue(lst is None or lst == [], lst)
        em = read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertEqual(em["stop_reason"], "signal %d" % signal.SIGTERM)

    def test_sigterm_in_the_middle_of_a_run_keeps_the_log(self):
        e = self.echo()
        a = self.auditor(["--n", "2000000", "--mean-gap-ms", "0"])
        host, port = self.endpoint_port()
        time.sleep(1.0)
        self.assertIsNone(e.p.poll())
        e.signal(signal.SIGTERM)
        self.assertEqual(e.wait(10), 128 + signal.SIGTERM)
        self.assertEqual(a.wait(30), nl.EXIT_INCOMPLETE, a.err)
        em = read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertGreater(em["messages_echoed"], 10)
        self.assertEqual(len(nl_read_echo_log(os.path.join(self.run_dir, "echo-log.csv"))), em["messages_echoed"])
        self.assertTrue(port_closed(port))

    def test_sigterm_of_the_auditor_keeps_partial_data(self):
        e = self.echo()
        a = self.auditor(["--n", "2000000", "--mean-gap-ms", "0"])
        self.endpoint_port()
        time.sleep(1.0)
        a.signal(signal.SIGTERM)
        self.assertEqual(a.wait(10), 128 + signal.SIGTERM)
        self.assertIn(e.wait(10), (0, nl.EXIT_INCOMPLETE), e.err)
        self.assertRegex(read_json(os.path.join(self.run_dir, "echo-meta.json"))["stop_reason"],
                         "peer (closed|reset) the connection")
        rows = self.rows()
        self.assertGreater(len(rows), 10)
        self.assertTrue(all(r["ok"] == 1 for r in rows))
        meta = read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertEqual(meta["status"], "incomplete: signal 15")

    def test_same_node_refused_when_asked(self):
        e = self.echo()
        a = self.auditor(["--n", "10", "--require-different-node", "--wait", "10"])
        self.assertEqual(a.wait(), nl.EXIT_REFUSED, a.err)
        self.assertIn("loopback", a.err)
        e.signal(signal.SIGTERM)
        e.wait(10)

    def test_second_run_in_the_same_directory_is_refused(self):
        e = self.echo()
        a = self.auditor(["--n", "10", "--mean-gap-ms", "0"])
        self.assertEqual((a.wait(), e.wait()), (0, 0))
        a2 = self.auditor(["--n", "10"], name="aud2")
        self.assertEqual(a2.wait(), nl.EXIT_REFUSED)
        self.assertIn("rtt.csv exists", a2.err)


class FakeEcho(threading.Thread):
    def __init__(self, corrupt=None, stall_at=None):
        threading.Thread.__init__(self)
        self.daemon = True
        self.corrupt = corrupt or {}
        self.stall_at = stall_at
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]

    def run(self):
        conn, _ = self.sock.accept()
        self.sock.close()
        buf = b""
        try:
            while True:
                d = conn.recv(4096)
                if not d:
                    break
                buf += d
                while len(buf) >= nl.MIN_SIZE:
                    seq, nonce, size = nl.parse_header(buf)
                    if len(buf) < size:
                        break
                    msg, buf = buf[:size], buf[size:]
                    if seq == self.stall_at:
                        time.sleep(3)
                        continue
                    kind = self.corrupt.get(seq)
                    if kind == "nonce":
                        msg = nl.make_message(seq, nonce ^ 1, size)
                    elif kind == "seq":
                        msg = nl.make_message(seq + 1000, nonce, size)
                    elif kind == "payload":
                        msg = msg[:-1] + b"\x00"
                    conn.sendall(msg)
        except OSError:
            pass
        finally:
            conn.close()


class TestVerification(Base):
    def test_mismatches_are_detected_and_excluded(self):
        n = 50
        fake = FakeEcho({10: "nonce", 20: "seq", 30: "payload"})
        fake.start()
        os.makedirs(self.run_dir)
        nl.write_endpoint(self.run_dir, "127.0.0.1", fake.port)
        a = self.auditor(["--n", str(n), "--mean-gap-ms", "0"])
        self.assertEqual(a.wait(), nl.EXIT_BAD_ECHO, a.err + a.out)
        rows = self.rows()
        self.assertEqual([r["seq"] for r in rows if r["ok"] == 0], [10, 20, 30])
        self.assertTrue(all(r["rtt_ns"] is not None for r in rows))
        meta = read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertEqual(meta["bad_echoes"], {"nonce": 1, "seq": 1, "payload": 1})
        self.assertEqual((meta["n_ok"], meta["n_bad"], meta["n_lost"]), (n - 3, 3, 0))
        self.assertIn("nonce mismatch", " ".join(meta["first_bad_echoes"]))
        summ = read_json(os.path.join(self.run_dir, "summary.json"))
        self.assertEqual(summ["rtt_ns"]["all"]["n"], n - 3)
        self.assertEqual(summ["n_bad"], 3)

    def test_an_echo_that_never_comes_is_reported(self):
        fake = FakeEcho(stall_at=5)
        fake.start()
        os.makedirs(self.run_dir)
        nl.write_endpoint(self.run_dir, "127.0.0.1", fake.port)
        a = self.auditor(["--n", "20", "--mean-gap-ms", "0", "--reply-timeout", "0.5"])
        self.assertEqual(a.wait(), nl.EXIT_INCOMPLETE, a.err)
        self.assertIn("no echo for message 5", a.err)
        rows = self.rows()
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1]["ok"], 0)


class TestStatistics(unittest.TestCase):
    @staticmethod
    def naive_rank(vals, p):
        s = sorted(vals)
        n = len(s)
        k = 1
        while Fraction(k, n) < p:
            k += 1
        return s[k - 1]

    def test_nearest_rank_against_an_independent_computation(self):
        rng = random.Random(5)
        for n in (1, 2, 3, 10, 99, 100, 101, 999, 1000, 1001, 4999):
            vals = [rng.randrange(10 ** 6) for _ in range(n)]
            row = nl.percentile_row(vals)
            self.assertEqual(row["min"], min(vals))
            self.assertEqual(row["max"], max(vals))
            for name, p in (("p1", Fraction(1, 100)), ("median", Fraction(1, 2)), ("p99", Fraction(99, 100)),
                            ("p99.9", Fraction(999, 1000))):
                self.assertEqual(row[name], self.naive_rank(vals, p), (n, name))

    def test_known_values(self):
        vals = list(range(1, 1001))
        random.Random(1).shuffle(vals)
        r = nl.percentile_row(vals)
        self.assertEqual((r["min"], r["p1"], r["median"], r["p99"], r["p99.9"], r["max"]), (1, 10, 500, 990, 999, 1000))
        self.assertEqual(nl.percentile_row([7])["p99.9"], 7)
        self.assertEqual(nl.percentile_row([]), {"n": 0})

    def test_summary_drift_windows_and_exclusions(self):
        rows = []
        for seq in range(2500):
            size = (16, 64)[(seq // 100) % 2]
            rows.append({"seq": seq, "nonce": seq, "size": size, "t_send_ns": 0, "t_recv_ns": 1,
                         "rtt_ns": 1000 + seq // 1000 * 100, "ok": 1})
        rows[5].update(ok=0)
        rows[6].update(ok=0, t_recv_ns=None, rtt_ns=None)
        s = nl.summarize(rows, 1000)
        self.assertEqual((s["n_rows"], s["n_ok"], s["n_bad"], s["n_lost"]), (2500, 2498, 1, 1))
        w = s["drift"]["windows"]
        self.assertEqual([x["all"]["median"] for x in w], [1000, 1100, 1200])
        self.assertEqual([x["all"]["n"] for x in w], [998, 1000, 500])
        self.assertEqual(w[1]["per_payload"]["16"]["median"], 1100)
        self.assertEqual(s["rtt_ns"]["16"]["n"] + s["rtt_ns"]["64"]["n"], s["rtt_ns"]["all"]["n"])

    def test_deadline_numbers(self):
        rtts = list(range(1, 1001))
        d = nl.deadline_numbers(rtts)
        self.assertEqual((d["n"], d["min_ns"], d["delta_ns"]), (1000, 1, 998))
        self.assertEqual(d["p99"]["tau_ns"], 990)
        self.assertEqual(d["p99"]["in_sample"], [10, 1000])
        self.assertEqual(d["p99.9"]["in_sample"], [1, 1000])
        self.assertEqual(d["p99"]["first_to_second"], {"tau_ns": 495, "false_alarms": [500, 500]})
        self.assertEqual(d["p99"]["second_to_first"], {"tau_ns": 995, "false_alarms": [0, 500]})
        self.assertEqual(nl.deadline_numbers([]), {"n": 0})


class TestReport(Base):
    def make_run(self, name, rtts, auditor="nodeA", echo="nodeB", mode="cluster", with_summary=True, ok=None):
        d = os.path.join(self.tmp, name)
        os.makedirs(d)
        rows = []
        for i, r in enumerate(rtts):
            rows.append((i, 1000 + i, (16, 64)[(i // 10) % 2], 100 * i, 100 * i + r, r,
                         1 if ok is None or ok[i] else 0))
        nl.write_csv(os.path.join(d, "rtt.csv"), nl.CSV_FIELDS, rows)
        dicts = nl.read_rtt_csv(os.path.join(d, "rtt.csv"))
        meta = {"mode": mode, "auditor_node": auditor, "endpoint_host": echo, "proto": "tcp", "direction": "a2e",
                "n_rows": len(rows), "n_sent": len(rows), "window": 1000, "status": "complete", "seed": 1}
        nl.write_json_atomic(os.path.join(d, "meta.json"), meta)
        nl.write_json_atomic(os.path.join(d, "echo-meta.json"), {"host": {"hostname": echo}, "messages_echoed": len(rows)})
        if with_summary:
            nl.write_json_atomic(os.path.join(d, "summary.json"), nl.summarize(dicts, 1000))
        return d

    def test_report_recomputes_the_summary_exactly(self):
        e = self.echo()
        a = self.auditor(["--n", "400", "--mean-gap-ms", "0", "--block", "50"])
        self.assertEqual((a.wait(), e.wait()), (0, 0))
        run = net_report.load_run(self.run_dir)
        self.assertEqual(run["stored_summary_check"], "identical")
        self.assertEqual(run["summary"], read_json(os.path.join(self.run_dir, "summary.json")))
        for size in (16, 64):
            vals = [r["rtt_ns"] for r in self.rows() if r["size"] == size]
            row = run["summary"]["rtt_ns"][str(size)]
            self.assertEqual(row["n"], len(vals))
            for name, p in (("p1", Fraction(1, 100)), ("median", Fraction(1, 2)), ("p99", Fraction(99, 100)),
                            ("p99.9", Fraction(999, 1000))):
                self.assertEqual(row[name], TestStatistics.naive_rank(vals, p))
        self.assertEqual(run["notes"], ["auditor and echo on the SAME node"])
        out = os.path.join(self.tmp, "out")
        r = subprocess.run([sys.executable, os.path.join(NET, "report.py"), self.run_dir, "--out", out], env=ENV,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| 16 B | 200 |", r.stdout)
        self.assertIn("stored summary identical", r.stdout)
        self.assertEqual(open(os.path.join(out, "report.md")).read(), r.stdout)
        js = read_json(os.path.join(out, "report.json"))
        self.assertEqual(js["pairs"][0]["runs"][0]["summary"], run["summary"])
        r2 = subprocess.run([sys.executable, os.path.join(NET, "report.py"), self.run_dir, "--out", out], env=ENV,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(r2.returncode, 2)
        self.assertIn("not overwritten", r2.stderr)

    def test_a_changed_csv_is_flagged(self):
        d = self.make_run("r1", [1000 + 7 * i for i in range(100)])
        self.assertEqual(net_report.load_run(d)["stored_summary_check"], "identical")
        p = os.path.join(d, "rtt.csv")
        rows = nl.read_rtt_csv(p)
        big = max(range(len(rows)), key=lambda i: rows[i]["rtt_ns"])
        rows[big]["rtt_ns"] += 1
        rows[big]["t_recv_ns"] += 1
        nl.write_csv(p, nl.CSV_FIELDS, [[r[k] for k in nl.CSV_FIELDS] for r in rows])
        self.assertEqual(net_report.load_run(d)["stored_summary_check"], "DIFFERS")
        r = subprocess.run([sys.executable, os.path.join(NET, "report.py"), d], env=ENV, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("DIFFERS", r.stdout)

    def test_tables_per_pair_and_deadline_numbers(self):
        rtts = [500 + (i * 37) % 200 for i in range(1000)]
        for i in range(100, 112):
            rtts[i] = 5000
        self.make_run("a1", rtts, auditor="login1", echo="gpu1", mode="login")
        self.make_run("a2", rtts, auditor="rtx1", echo="gpu1", mode="cluster")
        self.make_run("a3", rtts, auditor="gpu1", echo="gpu1", mode="loopback")
        runs = [net_report.load_run(os.path.join(self.tmp, n)) for n in ("a1", "a2", "a3")]
        md, js = net_report.render(runs)
        self.assertEqual(len(js["pairs"]), 3)
        self.assertEqual(md.count("\n## "), 3)
        self.assertIn("login: auditor on login1, echo on gpu1", md)
        self.assertIn("loopback: auditor on gpu1, echo on gpu1", md)
        dl = js["pairs"][0]["runs"][0]["deadline_test"]["all"]
        vals = sorted(rtts)
        self.assertEqual(dl["min_ns"], 500)
        self.assertEqual(dl["delta_ns"], TestStatistics.naive_rank(vals, Fraction(999, 1000)) - 500)
        tau = TestStatistics.naive_rank(vals, Fraction(99, 100))
        self.assertEqual(dl["p99"]["tau_ns"], tau)
        self.assertEqual(dl["p99"]["in_sample"], [sum(1 for v in rtts if v > tau), 1000])
        self.assertEqual(dl["p99"]["first_to_second"]["false_alarms"][0], 0)
        self.assertIn("| a1 | all | 1000 |", md)
        self.assertIn("| a1 | 16 B | 500 |", md)

    def test_notes_for_missing_or_inconsistent_pieces(self):
        d = self.make_run("r2", [1000] * 50, with_summary=False)
        os.remove(os.path.join(d, "echo-meta.json"))
        run = net_report.load_run(d)
        self.assertEqual(run["stored_summary_check"], "no summary.json")
        self.assertIn("no echo-meta.json", run["notes"])
        d = self.make_run("r3", [1000] * 50)
        nl.write_json_atomic(os.path.join(d, "echo-meta.json"), {"host": {"hostname": "nodeB"}, "messages_echoed": 49})
        self.assertIn("auditor sent 50, echo logged 49", net_report.load_run(d)["notes"])

    def test_directory_of_runs(self):
        self.make_run("s1", [1000] * 20)
        self.make_run("s2", [2000] * 20)
        self.assertEqual(len(net_report.find_runs([self.tmp])), 2)


class TestSource(unittest.TestCase):
    FILES = ("netlib.py", "echo.py", "auditor.py", "report.py")

    def test_python_36_syntax_and_apis(self):
        for f in self.FILES:
            with open(os.path.join(NET, f)) as fh:
                src = fh.read()
            try:
                ast.parse(src, f, feature_version=(3, 6))
            except TypeError:
                ast.parse(src, f)
            for bad in ("capture_output", "text=True", "fromisoformat", "dataclass", "from __future__ import annotations",
                        ":=", "removeprefix", "removesuffix", "math.prod"):
                self.assertNotIn(bad, src, "%s uses %s (Python 3.7+)" % (f, bad))
            if f != "netlib.py":
                for node in ast.walk(ast.parse(src)):
                    if isinstance(node, ast.Attribute):
                        self.assertNotIn(node.attr, ("monotonic_ns", "time_ns"), f)

    def test_standard_library_only(self):
        stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else None
        for f in self.FILES:
            with open(os.path.join(NET, f)) as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.split(".")[0]]
                for n in names:
                    if n == "netlib":
                        continue
                    if stdlib is not None:
                        self.assertIn(n, stdlib, "%s imports %s" % (f, n))


if __name__ == "__main__":
    unittest.main()
