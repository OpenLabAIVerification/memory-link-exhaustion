import csv
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import helpers

import test_net_delay as TND
import test_net_run as TNR
from test_gpu_paths import FakeGpuBase, load, py

from mcl import remote, remote_report
from pi import auditor as A

nl = TND.nl
NET = TND.NET
AUDITOR = os.path.join(helpers.CODE_DIR, "pi", "auditor.py")
GOOD = "0123456789abcdef0123456789abcdef"
OTHER = "fedcba9876543210fedcba9876543210"


def closed_without_service(sock, sent=None, timeout=8.0):
    sock.settimeout(timeout)
    try:
        data = sock.recv(4096)
    except (ConnectionResetError, BrokenPipeError):
        return True
    except socket.timeout:
        return False
    return data == b""


class TestNetListenerServesOnlyThePairedJob(TND.Base):
    def token(self, value=GOOD):
        os.makedirs(self.run_dir, exist_ok=True)
        path = os.path.join(self.run_dir, "token.txt")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, (value + "\n").encode())
        os.close(fd)
        return path

    def test_tcp_strangers_get_no_echo_and_cannot_consume_the_session(self):
        self.token()
        e = self.echo(["--idle", "30"])
        host, port = self.endpoint_port()
        s1 = socket.create_connection((host, port))
        s1.sendall(nl.make_message(0, 7, 64))
        self.assertTrue(closed_without_service(s1), "the echo served a connection without the token")
        s2 = socket.create_connection((host, port))
        s2.sendall(OTHER.encode() + nl.make_message(1, 8, 16))
        self.assertTrue(closed_without_service(s2), "the echo served a connection with the wrong token")
        s1.close()
        s2.close()
        a = self.auditor(["--n", "40", "--mean-gap-ms", "0"])
        self.assertEqual((a.wait(), e.wait()), (0, 0), a.err + e.err)
        self.assertEqual(len(self.rows()), 40)
        self.assertTrue(all(r["ok"] == 1 for r in self.rows()))
        em = TND.read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertEqual(em["rejected_connections"], 2)
        self.assertTrue(em["token_required"])
        self.assertEqual(em["messages_echoed"], 40)
        am = TND.read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertTrue(am["token_used"])
        self.assertTrue(TND.port_closed(em["port"]))

    def test_the_token_is_checked_first_the_session_starts_only_after_it(self):
        self.token()
        e = self.echo(["--idle", "30", "--count", "1"])
        host, port = self.endpoint_port()
        c = socket.create_connection((host, port))
        c.sendall(GOOD.encode() + nl.make_message(0, 5, 16))
        c.settimeout(10)
        got = b""
        while len(got) < 16:
            d = c.recv(16 - len(got))
            if not d:
                break
            got += d
        self.assertEqual(got, nl.make_message(0, 5, 16))
        self.assertEqual(e.wait(), 0, e.err)
        c.close()

    def test_stranger_is_counted_and_the_original_wait_is_kept(self):
        self.token()
        e = self.echo(["--wait", "3"])
        host, port = self.endpoint_port()
        t0 = time.monotonic()
        socks = []
        while time.monotonic() - t0 < 2.0:
            try:
                s = socket.create_connection((host, port), timeout=1)
                s.sendall(b"x" * 40)
                socks.append(s)
            except OSError:
                break
            time.sleep(0.3)
        self.assertEqual(e.wait(), nl.EXIT_INCOMPLETE, e.err)
        self.assertLess(time.monotonic() - t0, 3.0 + 4.0)
        self.assertIn("did not connect within 3 s", e.err)
        self.assertIn("without the run's token were closed", e.err)
        em = TND.read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertGreaterEqual(em["rejected_connections"], 3)
        self.assertEqual(em["messages_echoed"], 0)
        for s in socks:
            s.close()

    def test_udp_only_the_token_holder_is_served(self):
        self.token()
        e = self.echo(["--proto", "udp", "--idle", "20", "--wait", "30"])
        host, port = self.endpoint_port()
        stranger = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        stranger.settimeout(1.0)
        stranger.sendto(nl.make_message(0, 5, 64), (host, port))
        stranger.sendto(OTHER.encode(), (host, port))
        with self.assertRaises(socket.timeout):
            stranger.recvfrom(4096)
        a = self.auditor(["--proto", "udp", "--n", "60", "--block", "30", "--mean-gap-ms", "0"])
        self.assertEqual(a.wait(), 0, a.err + a.out)
        stranger.sendto(nl.make_message(1, 6, 64), (host, port))
        try:
            stranger.recvfrom(4096)
            served_late = True
        except socket.timeout:
            served_late = False
        self.assertFalse(served_late)
        self.assertEqual(e.wait(), 0, e.err + e.out)
        rows = self.rows()
        self.assertEqual((len(rows), all(r["ok"] == 1 for r in rows)), (60, True))
        em = TND.read_json(os.path.join(self.run_dir, "echo-meta.json"))
        self.assertGreaterEqual(em["rejected_connections"], 2)
        self.assertEqual((em["stop_reason"], em["messages_echoed"]), ("end marker", 60))
        stranger.close()

    def test_reverse_direction_the_listening_auditor_serves_only_the_echo_with_the_token(self):
        self.token()
        a = self.auditor(["--direction", "e2a", "--bind", "127.0.0.1", "--advertise", "127.0.0.1", "--n", "40",
                          "--mean-gap-ms", "0"])
        host, port = self.endpoint_port()
        s = socket.create_connection((host, port))
        s.sendall(b"y" * 40)
        self.assertTrue(closed_without_service(s))
        s.close()
        e = self.start("echo", ["--rendezvous", self.run_dir, "--direction", "e2a", "--mode", "test"], "echo.py")
        self.assertEqual((a.wait(), e.wait()), (0, 0), a.err + e.err)
        self.assertEqual(len(self.rows()), 40)
        am = TND.read_json(os.path.join(self.run_dir, "meta.json"))
        self.assertEqual(am["rejected_connections"], 1)

    def test_a_listener_that_would_serve_anyone_is_refused(self):
        out = os.path.join(self.tmp, "out")
        e = self.start("echo", ["--listen", "0.0.0.0:%d" % 24999, "--out", out], "echo.py")
        self.assertEqual(e.wait(10), nl.EXIT_REFUSED, e.err)
        self.assertIn("token", e.err)
        a = self.start("auditor", ["--listen", "0.0.0.0:24998", "--direction", "e2a", "--out", out], "auditor.py")
        self.assertEqual(a.wait(10), nl.EXIT_REFUSED, a.err)
        self.assertIn("token", a.err)
        with self.assertRaises(nl.NetError):
            nl.find_token(None, None, "192.0.2.123", wait_s=0)
        self.assertIsNone(nl.find_token(None, None, "127.0.0.1", wait_s=0))
        bad = os.path.join(self.tmp, "bad.txt")
        with open(bad, "w") as f:
            f.write("not a token\n")
        with self.assertRaises(nl.NetError):
            nl.find_token(bad, None, "127.0.0.1", wait_s=0)

    def test_accept_one_in_process_silent_and_chatty_strangers_do_not_consume_the_session(self):
        lst = socket.socket()
        lst.bind(("127.0.0.1", 0))
        lst.listen(5)
        port = lst.getsockname()[1]
        old = nl.TOKEN_READ_TIMEOUT
        nl.TOKEN_READ_TIMEOUT = 0.3
        try:
            silent = socket.create_connection(("127.0.0.1", port))
            chatty = socket.create_connection(("127.0.0.1", port))
            chatty.sendall(b"z" * 5)
            intended = socket.create_connection(("127.0.0.1", port))
            intended.sendall(GOOD.encode())
            stats = {}
            conn, _ = nl.accept_one(lst, 10, "the test peer", GOOD, stats)
            self.assertEqual(stats["rejected"], 2)
            conn.settimeout(5)
            intended.sendall(b"hi")
            self.assertEqual(conn.recv(2), b"hi")
            for s in (conn, silent, chatty, intended):
                s.close()
            stranger = socket.create_connection(("127.0.0.1", port))
            t0 = time.monotonic()
            with self.assertRaises(nl.NetError) as cm:
                nl.accept_one(lst, 1.0, "the test peer", GOOD, {})
            self.assertLess(time.monotonic() - t0, 2.5)
            self.assertEqual(cm.exception.code, nl.EXIT_INCOMPLETE)
            stranger.close()
        finally:
            nl.TOKEN_READ_TIMEOUT = old
            lst.close()


class TestRunShToken(TNR.RunBase):
    def test_a_fresh_private_token_per_run_not_on_any_command_line(self):
        tokens = []
        for k in range(2):
            rd = os.path.join(self.tmp, "run%d" % k)
            r = self.run_sh(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", rd])
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            p = os.path.join(rd, "token.txt")
            self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
            with open(p) as f:
                t = f.read().strip()
            self.assertRegex(t, r"^[0-9a-f]{32}$")
            tokens.append(t)
        self.assertNotEqual(tokens[0], tokens[1])
        with open(os.path.join(self.fake, "calls")) as f:
            calls = f.read()
        for t in tokens:
            self.assertNotIn(t, calls)
        r = self.run_sh(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", os.path.join(self.tmp, "run0")])
        self.assertEqual(r.returncode, 2)
        self.assertIn("already holds a run", r.stderr)

    def test_loopback_here_uses_the_token_on_both_sides(self):
        r = self.run_sh(["loopback", "--here", "--run-dir", self.run_dir, "--n", "50", "--mean-gap-ms", "0"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(self.run_dir, "token.txt")) as f:
            self.assertRegex(f.read().strip(), r"^[0-9a-f]{32}$")
        em = json.load(open(os.path.join(self.run_dir, "echo-meta.json")))
        am = json.load(open(os.path.join(self.run_dir, "meta.json")))
        self.assertTrue(em["token_required"])
        self.assertTrue(am["token_used"])
        self.assertEqual((em["rejected_connections"], am["n_ok"]), (0, 50))


class TestEchoJobCancellationIsChecked(TNR.RunBase):
    def fast_sleep(self):
        d = os.path.join(self.tmp, "fastbin")
        os.makedirs(d)
        with open(os.path.join(d, "sleep"), "w") as f:
            f.write("#!/bin/bash\nexit 0\n")
        os.chmod(os.path.join(d, "sleep"), 0o755)
        return d + os.pathsep + self.env["PATH"]

    def failing_second_submission(self, **env):
        env = dict(env, FAKE_FAIL_ON="2", PATH=self.fast_sleep())
        return self.run_sh(["cluster", "--auditor-constraint", "nosuchfeature", "--run-dir", self.run_dir], env=env)

    def test_cancelled_and_gone_is_said_only_after_the_check(self):
        r = self.failing_second_submission()
        self.assertEqual(r.returncode, 1)
        self.assertIn("The echo job 1001 was cancelled and squeue confirms it is gone", r.stderr)
        self.assertIn("nothing is running", r.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.fake, "squeue.log")))

    def test_both_the_second_submission_and_the_cancellation_fail(self):
        r = self.failing_second_submission(FAKE_SCANCEL_FAIL="1", FAKE_SQUEUE_STATE="PENDING")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("nothing is running", r.stderr)
        self.assertNotIn("was cancelled", r.stderr)
        self.assertIn("echo job 1001 MAY STILL BE QUEUED OR RUNNING", r.stderr)
        self.assertIn("scancel 1001", r.stderr)
        self.assertIn("squeue -j 1001", r.stderr)

    def test_cancellation_accepted_but_the_job_is_still_listed_running(self):
        r = self.failing_second_submission(FAKE_SQUEUE_STATE="RUNNING")
        self.assertEqual(r.returncode, 1)
        self.assertIn("MAY STILL BE QUEUED OR RUNNING", r.stderr)
        self.assertNotIn("nothing is running", r.stderr)
        self.assertIn("RUNNING", r.stderr)

    def test_squeue_unreadable_nothing_is_known(self):
        r = self.failing_second_submission(FAKE_SQUEUE_FAIL="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("MAY STILL BE QUEUED OR RUNNING", r.stderr)
        self.assertIn("could not be read", r.stderr)
        self.assertNotIn("nothing is running", r.stderr)

    def test_scancel_failed_but_the_job_is_not_listed_any_more(self):
        r = self.failing_second_submission(FAKE_SCANCEL_FAIL="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("is gone although scancel failed", r.stderr)


PS = ["0", "0.1", "0.5"]


class PiJob(object):
    def __init__(self, token, accept_s=30):
        self.dir = tempfile.mkdtemp(prefix="pijob-", dir=helpers.build_dir())
        self.srv = remote.open_listener("127.0.0.1", 0)
        self.port = self.srv.getsockname()[1]
        self.token, self.accept_s = token, accept_s
        self.stats = {"rejected_connections": 0}
        self.sock = None
        self.res = remote.SessionResult()
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def run(self):
        from mcl import spec
        backend = remote.ReferenceBackend(5, 64, 8, 3, 2, 4, spec.place_key(7))
        geometry = {"hostname": "test", "run_id": "t", "line_bytes": 64, "fanout": 4, "chains": 3, "rounds": 2,
                    "lines_M": 64}
        out = {"results": remote.CsvOut(os.path.join(self.dir, "results.csv"), remote.RESULT_FIELDS),
               "pings": remote.CsvOut(os.path.join(self.dir, "pings.csv"), remote.PING_FIELDS),
               "blocks": remote.CsvOut(os.path.join(self.dir, "blocks.csv"), remote.BLOCK_FIELDS)}
        try:
            self.sock, _ = remote.wait_for_peer(self.srv, self.accept_s, None, self.token, self.stats)
            self.srv.close()
            if self.sock is not None:
                conn = A.Conn(self.sock, 30.0)
                remote.serve_connection(conn, backend, geometry, PS, out, time.monotonic() + 60, self.res)
                conn.close()
        finally:
            for o in out.values():
                o.close()
            self.srv.close()

    def join(self):
        self.thread.join(90)
        return self


def write_token_file(d, value=GOOD):
    p = os.path.join(d, "t.token")
    with open(p, "w") as f:
        f.write(value + "\n")
    os.chmod(p, 0o600)
    return p


class TestPiAuditorListenerServesOnlyThePairedJob(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="pi-aud-", dir=helpers.build_dir())
        self.tokfile = write_token_file(self.out)

    def auditor_argv(self, port, **kw):
        a = ["--connect", "127.0.0.1:%d" % port, "--out-dir", os.path.join(self.out, "o"), "--nonce-seed", "99",
             "--schedule-seed", "3", "--pings", "10", "--ping-gap-ms", "0.5", "--p-grid", ",".join(PS),
             "--blocks-per-p", "1", "--challenges-per-block", "3", "--gap-ms", "0.5", "--reply-timeout-s", "20"]
        for k, v in kw.items():
            a += ["--" + k.replace("_", "-"), str(v)]
        return a

    def test_strangers_are_closed_unserved_and_the_paired_auditor_completes(self):
        job = PiJob(GOOD)
        hello = A.jframe(A.HELLO, {"magic": A.MAGIC, "proto": A.PROTO, "session": "x", "plan": {}})
        s1 = socket.create_connection(("127.0.0.1", job.port))
        s1.sendall(hello)
        self.assertTrue(closed_without_service(s1), "the job served a connection without the token")
        s2 = socket.create_connection(("127.0.0.1", job.port))
        s2.sendall(OTHER.encode() + hello)
        self.assertTrue(closed_without_service(s2), "the job served a connection with the wrong token")
        s1.close()
        s2.close()
        code = A.main(self.auditor_argv(job.port, token_file=self.tokfile))
        job.join()
        self.assertEqual(code, 0)
        self.assertEqual(job.res.status, "ok")
        self.assertEqual(job.stats["rejected_connections"], 2)
        (d,) = [os.path.join(self.out, "o", x) for x in os.listdir(os.path.join(self.out, "o"))]
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.assertEqual((meta["status"], meta["token_used"]), ("ok", True))
        self.assertEqual(meta["checks_status"], "passed")

    def test_the_wait_is_not_extended_by_strangers(self):
        job = PiJob(GOOD, accept_s=2)
        t0 = time.monotonic()
        socks = []
        while time.monotonic() - t0 < 3.0:
            try:
                s = socket.create_connection(("127.0.0.1", job.port), timeout=1)
                s.sendall(b"q" * 40)
                socks.append(s)
            except OSError:
                pass
            time.sleep(0.3)
        job.join()
        self.assertIsNone(job.sock)
        self.assertGreaterEqual(job.stats["rejected_connections"], 3)
        for s in socks:
            s.close()

    def test_an_auditor_without_the_token_is_not_served_and_says_so(self):
        job = PiJob(GOOD, accept_s=3)
        code = A.main(self.auditor_argv(job.port, connect_timeout_s=5, hello_timeout_s=5))
        job.join()
        self.assertNotEqual(code, 0)
        self.assertIsNone(job.sock)
        self.assertGreaterEqual(job.stats["rejected_connections"], 1)
        self.assertEqual(job.res.counts.get("challenges", 0), 0)

    def test_a_listener_on_a_non_loopback_address_needs_the_token(self):
        ap = A.build_parser()
        a = ap.parse_args(["--listen", "192.0.2.123:24000", "--out-dir", "x", "--nonce-seed", "1", "--schedule-seed", "2"])
        with self.assertRaises(ValueError) as cm:
            A.check_args(a)
        self.assertIn("--token-file", str(cm.exception))
        a = ap.parse_args(["--listen", "192.0.2.123:24000", "--token-file", self.tokfile, "--out-dir", "x",
                           "--nonce-seed", "1", "--schedule-seed", "2"])
        A.check_args(a)
        a = ap.parse_args(["--listen", "127.0.0.1:24000", "--out-dir", "x", "--nonce-seed", "1", "--schedule-seed", "2"])
        A.check_args(a)

    def test_the_listening_auditor_serves_only_a_job_with_the_token(self):
        port = None
        stats = {}
        box = {}

        def listen():
            try:
                box["sock"], box["peer"] = A.accept_one("127.0.0.1", "auto", 20, set(), None, stats, GOOD)
            except OSError as e:
                box["err"] = e
        t = threading.Thread(target=listen)
        t.start()
        for _ in range(100):
            if stats.get("port"):
                break
            time.sleep(0.05)
        port = stats["port"]
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(b"w" * 40)
        self.assertTrue(closed_without_service(s))
        s.close()
        j = socket.create_connection(("127.0.0.1", port))
        A.send_token(j, GOOD)
        t.join(20)
        self.assertIn("sock", box)
        self.assertEqual(stats["rejected_connections"], 1)
        box["sock"].close()
        j.close()


class TestRemoteJobTokenEndToEnd(FakeGpuBase):
    BASE = ["mcl.remote", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8", "--p", "0,0.3",
            "--warmup", "1", "--numa-node", "none"]
    SMALL = ["--nonce-seed", "4", "--schedule-seed", "5", "--pings", "3", "--p-grid", "0,0.3", "--blocks-per-p", "1",
             "--challenges-per-block", "2", "--ping-gap-ms", "0.1", "--gap-ms", "0.1"]

    def rv(self):
        rv = os.path.join(helpers.build_dir(), "rv-%s.json" % self._testMethodName)
        if os.path.exists(rv):
            os.remove(rv)
        return rv

    def wait_file(self, path, secs=60):
        for _ in range(int(secs * 10)):
            if os.path.exists(path):
                return True
            time.sleep(0.1)
        return False

    def test_a_stranger_cannot_take_the_job_and_the_paired_auditor_still_finishes(self):
        rv = self.rv()
        tokfile = write_token_file(os.path.dirname(rv), GOOD)
        job = py(self.BASE + ["--listen", "127.0.0.1:auto", "--rendezvous-file", rv, "--token-file", tokfile,
                              "--accept-timeout-s", "90"], self.out, popen=True)
        self.assertTrue(self.wait_file(rv))
        port = json.load(open(rv))["port"]
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(A.jframe(A.HELLO, {"magic": A.MAGIC, "proto": A.PROTO, "session": "x", "plan": {}}))
        self.assertTrue(closed_without_service(s))
        s.close()
        aud_out = self.out + "-aud"
        a = subprocess.run([sys.executable, AUDITOR, "--rendezvous", rv, "--token-file", tokfile, "--out-dir", aud_out]
                           + self.SMALL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           timeout=180)
        out, err = job.communicate(timeout=180)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(job.returncode, 0, err[-2000:])
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["session"]["status"], "ok")
        self.assertTrue(meta["session"]["token_required"])
        self.assertEqual(meta["session"]["rejected_connections"], 1)
        self.assertEqual(len(res), 4)
        self.assertEqual(json.load(open(rv))["state"], "closed")

    def test_the_job_refuses_a_non_loopback_listener_without_a_token_and_a_bad_token_file(self):
        p = py(self.BASE + ["--listen", "192.0.2.123:auto"], self.out)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--token-file", p.stderr)
        self.assertEqual(self.runs(), [])
        bad = os.path.join(helpers.build_dir(), "badtoken-%s" % self._testMethodName)
        with open(bad, "w") as f:
            f.write("nope\n")
        p = py(self.BASE + ["--listen", "127.0.0.1:auto", "--token-file", bad], self.out)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("does not hold a token", p.stderr)
        self.assertEqual(self.runs(), [])

    def test_the_loopback_smoke_pairs_with_a_token_of_its_own_and_leaves_none(self):
        p = py(self.BASE + ["--loopback", "--loopback-pings", "4", "--loopback-blocks-per-p", "1",
                            "--loopback-challenges", "2"], self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["session"]["token_required"])
        self.assertEqual(meta["session"]["rejected_connections"], 0)
        self.assertIn("--token-file", meta["session"]["loopback_auditor_cmd"])
        self.assertFalse(os.path.exists(os.path.join(d, "loopback.token")))
        ameta = json.load(open(os.path.join(d, "auditor", "meta.json")))
        self.assertTrue(ameta["token_used"])


class TestSbatchScriptsUseTheToken(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(helpers.CODE_DIR, "slurm", name)) as f:
            return f.read()

    def test_remote_job_writes_a_private_token_before_any_listener_and_passes_it(self):
        s = self.read("remote.sbatch")
        self.assertLess(s.index("umask 077"), s.index("/dev/urandom"))
        self.assertLess(s.index("/dev/urandom"), s.index("mcl remote"))
        self.assertIn('--token-file "$TOKF"', s)
        self.assertIn("j${SLURM_JOB_ID:-0}.token", s)
        self.assertNotIn("--any-interface", s)

    def test_remote_job_runs_with_a_private_token_file_given_to_every_variant(self):
        d = os.path.join(helpers.build_dir(), "tok-script")
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "slurm"), exist_ok=True)
        bindir = os.path.join(d, "bin")
        os.makedirs(bindir, exist_ok=True)
        log = os.path.join(d, "calls.log")
        if os.path.exists(log):
            os.remove(log)
        with open(os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh"), "w") as f:
            f.write('MCL_NUMA_NODE=near; MCL_HOST_SIZE=60GiB\nmcl() { echo "$*" >> "%s"; }\nmcl_finish() { exit 0; }\n' % log)
        with open(os.path.join(bindir, "getent"), "w") as f:
            f.write('#!/bin/sh\necho "192.0.2.123  STREAM gpu-server"\n')
        os.chmod(os.path.join(bindir, "getent"), 0o755)
        env = dict(os.environ, MCL_ROOT=d, SLURM_JOB_ID="4243", PATH=bindir + os.pathsep + os.environ["PATH"])
        env.pop("MCL_REMOTE_BIND", None)
        env.pop("MCL_REMOTE_PORT", None)
        tokfile = os.path.join(d, "experiments", "measure-cost-law", "remote-rendezvous", "j4243.token")
        seen = []
        for _ in range(2):
            p = subprocess.run(["bash", os.path.join(helpers.CODE_DIR, "slurm", "remote.sbatch")], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            with open(log) as f:
                calls = [c.split() for c in f.read().splitlines()]
            self.assertEqual(len(calls), 4)
            for w in calls:
                self.assertEqual(w[w.index("--token-file") + 1], tokfile)
            self.assertEqual(stat.S_IMODE(os.stat(tokfile).st_mode), 0o600)
            with open(tokfile) as f:
                t = f.read().strip()
            self.assertRegex(t, r"^[0-9a-f]{32}$")
            seen.append(t)
            os.remove(log)
        self.assertNotEqual(seen[0], seen[1])
        self.assertNotIn(seen[0], p.stdout + p.stderr)

    def test_remote_auditor_job_passes_the_same_file(self):
        s = self.read("remote_auditor.sbatch")
        self.assertIn('--token-file "$RV/j$MCL_REMOTE_GPU_JOB.token"', s)

    def test_the_net_job_scripts_read_the_token_from_the_run_directory_by_default(self):
        for name in ("echo.sbatch", "auditor.sbatch", "loopback.sbatch"):
            with open(os.path.join(NET, name)) as f:
                s = f.read()
            self.assertIn('--rendezvous "$NET_RUN_DIR"', s)
            self.assertNotIn("token", s.lower().replace("token.txt", ""))
        with open(os.path.join(NET, "run.sh")) as f:
            r = f.read()
        self.assertNotRegex(r, r'EXPORT="[^"]*TOKEN')


class TestPingRange(unittest.TestCase):
    def test_range_is_max_minus_min_not_last_minus_first(self):
        pts = [(1000, 8.0), (2000, 10.0), (3000, 2.0)]
        row = remote_report._ping_row("size_16", pts)
        self.assertEqual(row["span_min_to_max_us"], 8.0)
        self.assertEqual((row["rtt_min_us"], row["rtt_max_us"]), (2.0, 10.0))

    def test_per_size_and_pooled_rows_of_the_table(self):
        aud = [{"size": "16", "t_send_ns": str(i * 1000), "rtt_ns": str(v * 1000)}
               for i, v in enumerate([8, 10, 2])]
        aud += [{"size": "32", "t_send_ns": str(5000 + i * 1000), "rtt_ns": str(v * 1000)}
                for i, v in enumerate([20, 3, 4, 1])]
        rows = {r["size"]: r for r in remote_report.ping_table(aud)}
        self.assertEqual(rows["size_16"]["span_min_to_max_us"], 8.0)
        self.assertEqual(rows["size_32"]["span_min_to_max_us"], 19.0)
        self.assertEqual(rows["all"]["span_min_to_max_us"], 19.0)
        self.assertEqual(remote_report._ping_row("x", [])["span_min_to_max_us"], "")


def joined_rows(honest_cal, honest_held, cheat):
    out, seq = [], 0
    for blk, (p, vals) in enumerate([("0", honest_cal), ("0", honest_held), ("0.1", cheat)]):
        for v in vals:
            seq += 1
            out.append({"seq": seq, "block": blk, "p": p, "nonce": "%016x" % seq, "answer": "0", "arrival_ms": v,
                        "job_residence_ms": v * 0.5, "job_compute_ms": v * 0.4, "gpu_span_ms": v * 0.3,
                        "network_stack_ms": v * 0.5, "t_send_ns": seq * 1000})
    return out


class TestNoWrongSeparabilityVerdict(unittest.TestCase):
    def test_a_perfectly_separated_pair_is_never_called_unseparable(self):
        j = joined_rows([1.0] * 50, [1.0] * 50, [2.0] * 50)
        rows, info = remote_report.deadline_table(j, None)
        r = {x["deadline_rule"]: x for x in rows}["q=0.99 of the calibration p=0 arrival times"]
        self.assertEqual(r["deadline_ms"], 1.0)
        self.assertEqual(r["false_alarms_held_out"], "0/50")
        self.assertEqual(r["catches_p=0.1"], "50/50")
        self.assertEqual((r["false_alarm_held_out_p0"], r["catch_p=0.1"]), (0.0, 1.0))
        arr = [{"p": "0", "arrival_median_ms": 1.0}, {"p": "0.1", "arrival_median_ms": 2.0}]
        pings = [{"size": "size_32", "rtt_median_us": 100.0, "rtt_p99_9_us": 3000.0}]
        cmp_ = remote_report.ping_comparison(arr, pings)
        self.assertAlmostEqual(cmp_[0]["ping_p99_9_minus_median_ms"], 2.9)
        text = json.dumps(cmp_)
        self.assertNotIn("cannot separate", text)
        self.assertNotIn("separable", text)
        self.assertNotIn("NO:", text)
        self.assertEqual(cmp_[0]["median_shift_vs_ping_spread"], "not larger")
        self.assertIn("not a deadline verdict", cmp_[0]["note"])
        self.assertFalse(hasattr(remote_report, "separable"))

    def test_the_report_text_has_no_verdict_and_names_what_the_comparison_is(self):
        res = {"geometry": {"line_bytes": 64, "fanout": 8, "chains": 3, "rounds": 2}, "verification": {
            "answers": 0, "verified": 0, "mismatches": 0, "all_verified": False, "how": "24"}, "session": "s",
            "job_run": "/x/j", "auditor_dir": "/x/a", "job_host": "h", "auditor_host": "g", "loopback": False,
            "problems": [], "pings": [], "arrivals": [], "deadline": [], "network_share": [], "ping_comparison": [],
            "machines": {}}
        md = remote_report.markdown(res)
        self.assertNotIn("cannot separate", md)
        self.assertNotIn("Separability", md)
        self.assertIn("NOT a deadline verdict", md)
        self.assertIn("no claim is made", md)
        self.assertNotIn("NOT EVIDENCE", md)


class RemotePair(FakeGpuBase):
    LOOP = ["mcl.remote", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8", "--p", "0,0.3,0.5",
            "--warmup", "2", "--numa-node", "none", "--loopback", "--loopback-pings", "20",
            "--loopback-blocks-per-p", "4", "--loopback-challenges", "3"]

    def make(self):
        p = py(self.LOOP, self.out)
        self.ok(p)
        (self.d,) = self.runs()
        self.aud = os.path.join(self.d, "auditor")

    def edit_json(self, path, fn):
        with open(path) as f:
            m = json.load(f)
        fn(m)
        with open(path, "w") as f:
            json.dump(m, f)

    def drop_last_block(self):
        with open(os.path.join(self.aud, "blocks.csv"), newline="") as f:
            last = list(csv.DictReader(f))[-1]["block"]
        for path, key in ((os.path.join(self.d, "results.csv"), "block"),
                          (os.path.join(self.aud, "challenges.csv"), "block")):
            with open(path, newline="") as f:
                rd = csv.DictReader(f)
                fields, rows = rd.fieldnames, [r for r in rd if r[key] != last]
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fields, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)

    def report_cli(self, out, *extra):
        return subprocess.run([sys.executable, "-m", "mcl.remote_report", "--job-run", self.d, "--out", out,
                               "--verify", "all"] + list(extra), cwd=helpers.CODE_DIR, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


class TestIncompletePairIsNotEvidence(RemotePair):
    def test_the_complete_pair_still_passes_and_says_nothing_against_itself(self):
        self.make()
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertEqual(res["problems"], [])
        self.assertTrue(res["evidence"])
        out = os.path.join(self.out, "rep-ok")
        r = self.report_cli(out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("problems: none", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(out, "remote_NOT_EVIDENCE.txt")))
        with open(os.path.join(out, "remote_report.md")) as f:
            self.assertNotIn("NOT EVIDENCE", f.read())
        self.assertTrue(os.path.exists(os.path.join(out, "remote_ping_comparison.csv")))
        self.assertFalse(os.path.exists(os.path.join(out, "remote_separable.csv")))

    def test_a_prefix_both_sides_agree_on_is_not_evidence_when_the_session_was_incomplete(self):
        self.make()
        self.drop_last_block()
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m["session"].update(status="incomplete"))
        self.edit_json(os.path.join(self.aud, "meta.json"), lambda m: m.update(status="incomplete"))
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m.update(status="incomplete"))
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        joined_ok = not [p for p in res["problems"] if "nonce" in p]
        self.assertTrue(joined_ok, res["problems"])
        self.assertTrue(res["problems"])
        self.assertFalse(res["evidence"])
        self.assertTrue(any("incomplete" in p for p in res["problems"]), res["problems"])
        self.assertTrue(res["arrivals"])
        out = os.path.join(self.out, "rep-bad")
        r = self.report_cli(out)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("NOT EVIDENCE", r.stdout)
        self.assertNotIn("problems: none", r.stdout)
        with open(os.path.join(out, "remote_report.md")) as f:
            md = f.read()
        self.assertTrue(md.startswith("# NOT EVIDENCE"))
        with open(os.path.join(out, "remote_NOT_EVIDENCE.txt")) as f:
            self.assertIn("incomplete", f.read())
        self.assertTrue(os.path.exists(os.path.join(out, "remote_arrivals.csv")))

    def test_the_sessions_counts_alone_fail_a_shared_prefix_with_ok_statuses(self):
        self.make()
        self.drop_last_block()
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertFalse(res["evidence"], res["problems"])
        self.assertTrue(any("differ from the auditor's plan" in p for p in res["problems"]), res["problems"])
        self.assertTrue(any("its session recorded" in p for p in res["problems"]), res["problems"])

    def test_a_check_failed_gpu_run_is_not_evidence_although_complete(self):
        self.make()
        self.edit_json(os.path.join(self.d, "meta.json"),
                       lambda m: m.update(status="check_failed", checks_ok=False, checks_status="failed"))
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertFalse(res["evidence"])
        self.assertTrue(any("check_failed" in p for p in res["problems"]), res["problems"])
        r = self.report_cli(os.path.join(self.out, "rep-cf"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("NOT EVIDENCE", r.stdout)

    def test_a_production_pair_whose_auditor_shared_the_node_is_not_evidence(self):
        self.make()
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m["args"].update(loopback=False))
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertTrue(any("another node" in p for p in res["problems"]), res["problems"])
        self.assertFalse(res["evidence"])


if __name__ == "__main__":
    unittest.main()
