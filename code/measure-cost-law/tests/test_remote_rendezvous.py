import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import helpers

from mcl import spec
from pi import auditor as A
from test_gpu_paths import FakeGpuBase, load, py
import test_emu

AUDITOR = os.path.join(helpers.CODE_DIR, "pi", "auditor.py")
BASE = ["mcl.remote", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8", "--p", "0,0.3",
        "--warmup", "1", "--numa-node", "none"]
SMALL = ["--nonce-seed", "4", "--schedule-seed", "5", "--pings", "3", "--p-grid", "0,0.3", "--blocks-per-p", "1",
         "--challenges-per-block", "2", "--ping-gap-ms", "0.1", "--gap-ms", "0.1"]


def wait_file(path, secs=60):
    for _ in range(int(secs * 10)):
        if os.path.exists(path):
            return True
        time.sleep(0.1)
    return False


def read_json(path):
    with open(path) as f:
        return json.load(f)


def listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        return True
    except OSError:
        return False


def can_bind(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


class TestPorts(unittest.TestCase):
    def test_auto_port_is_in_the_range_and_recorded(self):
        srv, port, tried = A.bind_listener("127.0.0.1", "auto")
        try:
            self.assertTrue(20000 <= port <= 29999, port)
            self.assertEqual(srv.getsockname(), ("127.0.0.1", port))
            self.assertGreaterEqual(tried, 1)
        finally:
            srv.close()
        self.assertTrue(can_bind(port))

    def test_a_busy_port_is_skipped(self):
        busy, port, _ = A.bind_listener("127.0.0.1", "auto")
        try:
            other = port + 1 if port < 29999 else port - 1
            lo, hi = min(port, other), max(port, other)
            for _ in range(10):
                srv, got, tried = A.bind_listener("127.0.0.1", "auto", port_range=(lo, hi))
                srv.close()
                self.assertEqual(got, other)
            with self.assertRaises(OSError) as cm:
                A.bind_listener("127.0.0.1", "auto", port_range=(port, port))
            self.assertIn("no free port", str(cm.exception))
        finally:
            busy.close()

    def test_port_syntax(self):
        self.assertEqual(A.split_hostport("192.0.2.5:auto", "x"), ("192.0.2.5", "auto"))
        self.assertEqual(A.split_hostport("192.0.2.5:24601", "x"), ("192.0.2.5", 24601))
        for bad in ("192.0.2.5", "192.0.2.5:", "192.0.2.5:99999", "192.0.2.5:x"):
            with self.assertRaises(ValueError):
                A.split_hostport(bad, "x")


class TestRendezvous(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="rv-", dir=helpers.build_dir())
        self.rv = os.path.join(self.dir, "rv.json")

    def test_a_late_file_is_waited_for(self):
        srv, port, _ = A.bind_listener("127.0.0.1", "auto")

        def later():
            time.sleep(1.5)
            A.write_rendezvous(self.rv, {"state": "listening", "host": "127.0.0.1", "port": port})
        t = threading.Thread(target=later)
        t.start()
        try:
            sock, rec = A.connect_via_rendezvous(self.rv, 30)
            sock.close()
            self.assertEqual(rec["port"], port)
        finally:
            t.join()
            srv.close()

    def test_a_closed_file_is_refused_at_once(self):
        A.write_rendezvous(self.rv, {"state": "closed", "connected": False, "why": "nobody connected within 600 s"})
        t0 = time.monotonic()
        with self.assertRaises(A.PeerGone) as cm:
            A.connect_via_rendezvous(self.rv, 300)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertIn("nobody connected", str(cm.exception))
        out = os.path.join(self.dir, "out")
        t0 = time.monotonic()
        p = subprocess.run([sys.executable, AUDITOR, "--rendezvous", self.rv, "--out-dir", out] + SMALL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
        self.assertEqual(p.returncode, A.EXIT_CONNECT, p.stderr)
        self.assertLess(time.monotonic() - t0, 20.0)
        (d,) = os.listdir(out)
        meta = read_json(os.path.join(out, d, "meta.json"))
        self.assertEqual(meta["status"], "failed")
        self.assertIn("closed its listener", " ".join(meta["problems"]))

    def test_no_file_is_a_bounded_wait(self):
        out = os.path.join(self.dir, "out")
        t0 = time.monotonic()
        p = subprocess.run([sys.executable, AUDITOR, "--rendezvous", self.rv, "--out-dir", out,
                            "--connect-timeout-s", "2"] + SMALL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
        self.assertEqual(p.returncode, A.EXIT_CONNECT)
        self.assertLess(time.monotonic() - t0, 15.0)
        self.assertIn("no usable rendezvous file", p.stderr)

    def test_net_delay_text_form_is_read(self):
        with open(self.rv, "w") as f:
            f.write("192.0.2.123 24617\n")
        rec = A._read_rendezvous_once(self.rv)
        self.assertEqual((rec["state"], rec["host"], rec["port"]), ("listening", "192.0.2.123", 24617))
        with open(self.rv, "w") as f:
            f.write("{\"host\": \"192.0.2.123\"")
        self.assertIsNone(A._read_rendezvous_once(self.rv))


class TestJobWithRendezvous(FakeGpuBase):
    def rvpath(self):
        rv = os.path.join(helpers.build_dir(), "rv-%s.json" % self._testMethodName)
        if os.path.exists(rv):
            os.remove(rv)
        return rv

    def test_auto_port_session_and_nothing_left_listening(self):
        rv = self.rvpath()
        job = py(BASE + ["--listen", "127.0.0.1:auto", "--rendezvous-file", rv, "--accept-timeout-s", "60"], self.out,
                 popen=True)
        self.assertTrue(wait_file(rv))
        rec = read_json(rv)
        self.assertEqual(rec["state"], "listening")
        port = rec["port"]
        self.assertTrue(20000 <= port <= 29999)
        aud_out = self.out + "-aud"
        a = subprocess.run([sys.executable, AUDITOR, "--rendezvous", rv, "--out-dir", aud_out] + SMALL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
        out, err = job.communicate(timeout=120)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(job.returncode, 0, err[-2000:])
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["session"]["port"], port)
        self.assertEqual(meta["session"]["port_choice"], "auto")
        self.assertIn("kernel_clocksource", meta["session"]["clock"])
        self.assertEqual(len(res), 4)
        closed = read_json(rv)
        self.assertEqual((closed["state"], closed["connected"]), ("closed", True))
        self.assertFalse(listening(port))
        (ad,) = os.listdir(aud_out)
        ameta = read_json(os.path.join(aud_out, ad, "meta.json"))
        self.assertEqual(ameta["rendezvous"]["record"]["port"], port)
        self.assertEqual(ameta["same_node_as_job"], True)

    def test_nobody_connects_then_a_late_auditor_refuses_at_once(self):
        rv = self.rvpath()
        p = py(BASE + ["--listen", "127.0.0.1:auto", "--rendezvous-file", rv, "--accept-timeout-s", "1.5"], self.out)
        self.assertEqual(p.returncode, 5, p.stderr[-2000:])
        rec = read_json(rv)
        self.assertEqual((rec["state"], rec["connected"]), ("closed", False))
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertTrue(meta["session"]["nobody_connected"])
        self.assertTrue(can_bind(meta["session"]["port"]))
        t0 = time.monotonic()
        a = subprocess.run([sys.executable, AUDITOR, "--rendezvous", rv, "--out-dir", self.out + "-aud"] + SMALL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
        self.assertEqual(a.returncode, A.EXIT_CONNECT)
        self.assertLess(time.monotonic() - t0, 20.0)

    def test_the_job_connects_through_the_auditors_rendezvous_file(self):
        rv = self.rvpath()
        aud_out = self.out + "-aud"
        aud = subprocess.Popen([sys.executable, AUDITOR, "--listen", "127.0.0.1:auto", "--rendezvous-out", rv,
                                "--out-dir", aud_out, "--connect-timeout-s", "60"] + SMALL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        p = py(BASE + ["--connect-rendezvous", rv, "--accept-timeout-s", "60"], self.out)
        aout, aerr = aud.communicate(timeout=120)
        self.ok(p)
        self.assertEqual(aud.returncode, 0, aerr)
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(len(res), 4)
        port = meta["session"]["rendezvous"]["record"]["port"]
        self.assertTrue(20000 <= port <= 29999)
        (ad,) = os.listdir(aud_out)
        ameta = read_json(os.path.join(aud_out, ad, "meta.json"))
        self.assertEqual(ameta["listener"]["port"], port)
        self.assertEqual(read_json(rv)["state"], "closed")
        self.assertFalse(listening(port))

    def test_refusals(self):
        for args, why in ((["--listen", "192.0.2.5:0"], "only allowed on a loopback"),
                          (["--connect", "192.0.2.5:auto"], "needs a port number"),
                          (["--connect-rendezvous", "x", "--rendezvous-file", "y"], "goes with --listen"),
                          (["--listen", "127.0.0.1:auto", "--connect-rendezvous", "x"], "exactly one of")):
            p = py(BASE + args, self.out)
            self.assertNotEqual(p.returncode, 0, args)
            self.assertIn(why, p.stderr, args)
        self.assertEqual(self.runs(), [])


class TestTerm(unittest.TestCase):
    def test_sigterm_keeps_the_data(self):
        srv, port, _ = A.bind_listener("127.0.0.1", "auto")
        stop = threading.Event()

        def echo():
            c, _ = srv.accept()
            conn = A.Conn(c, 30)
            try:
                while not stop.is_set():
                    typ, payload, _ = conn.recv_frame(30)
                    if typ == A.HELLO:
                        conn.send(A.jframe(A.HELLO_ACK, {"magic": A.MAGIC, "proto": A.PROTO, "hostname": "x",
                                                         "line_bytes": 64, "fanout": 8}))
                    elif typ == A.PING:
                        conn.send(A.frame(A.PONG, payload))
            except Exception:
                pass
            finally:
                c.close()
        t = threading.Thread(target=echo)
        t.start()
        out = tempfile.mkdtemp(prefix="term-", dir=helpers.build_dir())
        aud = subprocess.Popen([sys.executable, AUDITOR, "--connect", "127.0.0.1:%d" % port, "--out-dir", out,
                                "--nonce-seed", "1", "--schedule-seed", "2", "--pings", "100000", "--ping-gap-ms", "1"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        time.sleep(2.5)
        aud.send_signal(signal.SIGTERM)
        aout, aerr = aud.communicate(timeout=60)
        stop.set()
        srv.close()
        t.join(30)
        self.assertEqual(aud.returncode, A.EXIT_TERM, aerr)
        (d,) = os.listdir(out)
        meta = read_json(os.path.join(out, d, "meta.json"))
        self.assertEqual(meta["status"], "terminated")
        with open(os.path.join(out, d, "pings.csv")) as f:
            n = len(f.read().splitlines()) - 1
        self.assertGreater(n, 0)
        self.assertEqual(n, meta["counts"]["pongs_received"])


class TestHostRecord(unittest.TestCase):
    def test_cpu_model_and_clock_source(self):
        d = tempfile.mkdtemp(prefix="host-", dir=helpers.build_dir())
        cpuinfo = os.path.join(d, "cpuinfo")
        with open(cpuinfo, "w") as f:
            f.write("processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 9454 48-Core Processor\n")
        cs = os.path.join(d, "clocksource0")
        os.makedirs(cs)
        with open(os.path.join(cs, "current_clocksource"), "w") as f:
            f.write("tsc\n")
        with open(os.path.join(cs, "available_clocksource"), "w") as f:
            f.write("tsc hpet acpi_pm \n")
        old = (A.CPUINFO, A.CLOCKSOURCE_DIR)
        A.CPUINFO, A.CLOCKSOURCE_DIR = cpuinfo, cs
        try:
            rec = A.host_record()
        finally:
            A.CPUINFO, A.CLOCKSOURCE_DIR = old
        self.assertEqual(rec["cpu_model"], "AMD EPYC 9454 48-Core Processor")
        self.assertEqual(rec["clock"]["kernel_clocksource"], "tsc")
        self.assertEqual(rec["clock"]["kernel_clocksources_available"], "tsc hpet acpi_pm")
        self.assertTrue(rec["clock"]["monotonic"]["monotonic"])
        self.assertEqual(rec["node"], socket.gethostname().split(".")[0])
        rec = A.host_record()
        if not os.path.exists("/sys/devices/system/clocksource"):
            self.assertIsNone(rec["clock"]["kernel_clocksource"])


class TestSmokeSwitch(unittest.TestCase):
    def test_the_loopback_step_runs_only_when_asked(self):
        import test_batched_exit as exit_tests
        rc, runs, log = exit_tests.whole_smoke(exit_tests.STUB, {})
        self.assertEqual(rc, 0, log[-2000:])
        names = [n for n, _, _ in runs]
        self.assertNotIn("remote", names)
        rc, runs, log = exit_tests.whole_smoke(exit_tests.STUB, {"MCL_SMOKE_REMOTE": "1"})
        self.assertEqual(rc, 0, log[-2000:])
        names2 = [n for n, _, _ in runs]
        self.assertEqual(names2, names[:-1] + ["remote"] * 4 + ["smoke_report"])


class TestKernelsAnswerTheAuditorsNonces(unittest.TestCase):
    def test_emulated_detect_kernels_equal_the_reference_for_auditor_nonces(self):
        seed, M, c, rounds = 3, 2003, 7, 3
        dkey, pkey = spec.data_key(seed), spec.place_key(7)
        nonces = [A.nonce_of(20261202, i) for i in range(40)]
        high = [n for n in nonces if n >= 1 << 63][:2]
        low = [n for n in nonces if n < 1 << 63][:1]
        self.assertEqual(len(high), 2)
        for nonce in high + low:
            seq, back, blk, _ = A._CHAL.unpack(A._CHAL.pack(1, nonce, 2, 0))
            self.assertEqual(back, nonce)
            for W, nu in ((8, 8), (16, 64)):
                ans, _ = spec.challenge(seed, M, W, nonce, c, rounds, nu)
                for p in ("0", "0.001", "0.1"):
                    thr = spec.threshold(p)
                    for mode in ("warp", "thread"):
                        r = test_emu.chase(W, True, mode, M, dkey, nonce, c, rounds, nu, pkey=pkey, thr=thr)
                        self.assertEqual(r["answer"], ans, (hex(nonce), W, nu, p, mode))


if __name__ == "__main__":
    unittest.main()
