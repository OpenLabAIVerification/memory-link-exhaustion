import ast
import csv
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

from mcl import remote, spec
from pi import auditor as A

AUDITOR = os.path.join(helpers.CODE_DIR, "pi", "auditor.py")
SEED, M, W, C, R, NU = 5, 64, 8, 3, 2, 4
PS = ["0", "0.1", "0.5"]


def read(d, name):
    with open(os.path.join(d, name), newline="") as f:
        return list(csv.DictReader(f))


def session_dir(out):
    (d,) = [os.path.join(out, x) for x in os.listdir(out) if x.startswith("auditor-")]
    return d


def auditor_args(port, out, **kw):
    a = ["--connect", "127.0.0.1:%d" % port, "--out-dir", out, "--nonce-seed", "99", "--schedule-seed", "3",
         "--pings", "20", "--pings-after", "6", "--ping-gap-ms", "0.5", "--p-grid", ",".join(PS),
         "--blocks-per-p", "2", "--challenges-per-block", "4", "--gap-ms", "0.5", "--reply-timeout-s", "20"]
    for k, v in kw.items():
        a += ["--" + k.replace("_", "-"), str(v)]
    return a


class Job(object):
    def __init__(self, backend=None, allowed=PS, max_s=60):
        self.dir = tempfile.mkdtemp(prefix="job-", dir=helpers.build_dir())
        self.srv = remote.open_listener("127.0.0.1", 0)
        self.port = self.srv.getsockname()[1]
        self.backend = backend or remote.ReferenceBackend(SEED, M, W, C, R, NU, spec.place_key(7))
        self.geometry = {"hostname": "test", "run_id": "t", "line_bytes": 64, "fanout": NU, "chains": C,
                         "rounds": R, "lines_M": M}
        self.res = remote.SessionResult()
        self.out = {"results": remote.CsvOut(os.path.join(self.dir, "results.csv"), remote.RESULT_FIELDS),
                    "pings": remote.CsvOut(os.path.join(self.dir, "pings.csv"), remote.PING_FIELDS),
                    "blocks": remote.CsvOut(os.path.join(self.dir, "blocks.csv"), remote.BLOCK_FIELDS)}
        self.allowed, self.max_s = allowed, max_s
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def run(self):
        try:
            sock, _ = remote.wait_for_peer(self.srv, 30, None)
            conn = A.Conn(sock, 30.0)
            remote.serve_connection(conn, self.backend, self.geometry, self.allowed, self.out,
                                    time.monotonic() + self.max_s, self.res)
            conn.close()
        finally:
            for o in self.out.values():
                o.close()
            self.srv.close()

    def join(self):
        self.thread.join(60)
        return self


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="aud-", dir=helpers.build_dir())

    def test_a_full_session(self):
        job = Job()
        code = A.main(auditor_args(job.port, self.out))
        job.join()
        self.assertEqual(code, 0)
        self.assertEqual(job.res.status, "ok")
        d = session_dir(self.out)
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(meta["args"]["line_bytes"], 64)
        self.assertEqual(meta["args"]["fanout"], NU)
        pings = read(d, "pings.csv")
        self.assertEqual(len(pings), 2 * (20 + 6))
        self.assertEqual({r["size"] for r in pings}, {"16", "32"})
        self.assertTrue(all(int(r["rtt_ns"]) == int(r["t_recv_ns"]) - int(r["t_send_ns"]) > 0 for r in pings))
        chal = read(d, "challenges.csv")
        self.assertEqual(len(chal), 3 * 2 * 4)
        want = ["%016x" % A.nonce_of(99, i) for i in range(len(chal))]
        self.assertEqual([r["nonce"] for r in chal], want)
        self.assertEqual(len(set(want)), len(want))
        for r in chal:
            ans, _ = spec.challenge(SEED, M, W, int(r["nonce"], 16), C, R, NU)
            self.assertEqual(r["answer"], "%016x" % ans)
        jres = read(job.dir, "results.csv")
        self.assertEqual([(r["seq"], r["nonce"], r["answer"], r["block"], r["p"]) for r in jres],
                         [(r["seq"], r["nonce"], r["answer"], r["block"], r["p"]) for r in chal])
        for r in jres:
            self.assertLess(int(r["t_recv_ns"]), int(r["t_launch_ns"]))
            self.assertLessEqual(int(r["t_launch_ns"]), int(r["t_done_ns"]))
            self.assertLessEqual(int(r["t_done_ns"]), int(r["t_sent_ns"]))
        ablocks, jblocks = read(d, "blocks.csv"), read(job.dir, "blocks.csv")
        self.assertEqual([(b["block"], b["p"]) for b in ablocks], [(b["block"], b["p"]) for b in jblocks])
        self.assertEqual(sorted((b["p"], b["repeat"]) for b in ablocks),
                         sorted((p, str(r)) for p in PS for r in range(2)))
        self.assertEqual([m["block"] for m in meta["schedule"]], list(range(6)))
        for b in jblocks:
            self.assertEqual(b["thr"], str(spec.threshold(b["p"])))
        by_block = {b["block"]: b["p"] for b in ablocks}
        self.assertTrue(all(by_block[r["block"]] == r["p"] for r in chal))
        jp = read(job.dir, "pings.csv")
        self.assertEqual([(r["seq"], r["size"]) for r in jp], [(r["seq"], r["size"]) for r in pings])
        with open(os.path.join(d, "summary.json")) as f:
            s = json.load(f)
        self.assertEqual(s["pings"]["size_16"]["n"], 26)
        for k in ("min", "median", "p99", "p99.9", "max"):
            self.assertIn(k, s["pings"]["all"])
        self.assertIn("last_minus_first_median", s["pings"]["all"]["drift_us"])
        self.assertIn("cpu_share_of_one_core", s["cpu"])
        self.assertTrue(os.path.isfile(os.path.join(d, "summary.txt")))

    def test_same_seeds_same_schedule_other_seed_other_nonces(self):
        a = [A.nonce_of(1, i) for i in range(5)]
        self.assertEqual(a, [A.nonce_of(1, i) for i in range(5)])
        self.assertNotEqual(a, [A.nonce_of(2, i) for i in range(5)])
        import random
        s1 = A.plan_blocks(PS, 3, random.Random(4))
        self.assertEqual(s1, A.plan_blocks(PS, 3, random.Random(4)))
        self.assertNotEqual(s1, A.plan_blocks(PS, 3, random.Random(5)))
        self.assertEqual(sorted((p, r) for _, p, r in s1), sorted((p, r) for p in PS for r in range(3)))

    def test_job_refuses_unknown_share_and_wrong_block(self):
        job = Job(allowed=["0", "0.1"])
        code = A.main(auditor_args(job.port, self.out))
        job.join()
        self.assertEqual(code, A.EXIT_PROTOCOL)
        self.assertEqual(job.res.status, "incomplete")
        self.assertIn("not one of the shares", " ".join(job.res.problems))
        with open(os.path.join(session_dir(self.out), "meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta["status"], "incomplete")
        self.assertFalse(meta["checks_ok"])

    def test_job_refuses_a_challenge_outside_a_block(self):
        job = Job()
        s = socket.create_connection(("127.0.0.1", job.port))
        c = A.Conn(s, 10)
        c.send(A.jframe(A.HELLO, {"magic": A.MAGIC, "proto": A.PROTO, "session": "x", "plan": {}}))
        self.assertEqual(c.recv_frame()[0], A.HELLO_ACK)
        c.send(A.frame(A.CHALLENGE, A._CHAL.pack(1, 123, 0, 0)))
        typ, payload, _ = c.recv_frame()
        self.assertEqual(typ, A.ERROR)
        self.assertIn("block", payload.decode())
        c.close()
        job.join()
        self.assertEqual(job.res.status, "incomplete")

    def test_job_refuses_a_repeated_nonce(self):
        job = Job()
        c = A.Conn(socket.create_connection(("127.0.0.1", job.port)), 10)
        c.send(A.jframe(A.HELLO, {"magic": A.MAGIC, "proto": A.PROTO, "session": "x", "plan": {}}))
        c.recv_frame()
        c.send(A.jframe(A.BLOCK, {"block": 0, "p": "0", "n": 2}))
        self.assertEqual(c.recv_frame()[0], A.BLOCK_ACK)
        c.send(A.frame(A.CHALLENGE, A._CHAL.pack(1, 77, 0, 0)))
        self.assertEqual(c.recv_frame()[0], A.ANSWER)
        c.send(A.frame(A.CHALLENGE, A._CHAL.pack(2, 77, 0, 0)))
        self.assertEqual(c.recv_frame()[0], A.ERROR)
        c.close()
        job.join()

    def test_job_session_time_limit(self):
        job = Job(max_s=0)
        c = A.Conn(socket.create_connection(("127.0.0.1", job.port)), 10)
        c.send(A.jframe(A.HELLO, {"magic": A.MAGIC, "proto": A.PROTO, "session": "x", "plan": {}}))
        typ, payload, _ = c.recv_frame()
        self.assertEqual(typ, A.ERROR)
        c.close()
        job.join()
        self.assertIn("time limit", " ".join(job.res.problems))


class FakeJob(object):
    def __init__(self, behaviour):
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.behaviour = behaviour
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def run(self):
        s, _ = self.srv.accept()
        c = A.Conn(s, 30)
        try:
            self.behaviour(c)
        except Exception:
            pass
        finally:
            time.sleep(0.2)
            c.close()
            self.srv.close()

    def join(self):
        self.thread.join(30)


def hello_ack(c):
    typ, payload, _ = c.recv_frame()
    assert typ == A.HELLO
    c.send(A.jframe(A.HELLO_ACK, {"magic": A.MAGIC, "proto": A.PROTO, "line_bytes": 64, "fanout": NU, "chains": C,
                                  "rounds": R, "lines_M": M, "hostname": "fake", "run_id": "f"}))


class TestEarlyEnds(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="aud-", dir=helpers.build_dir())

    def meta(self):
        with open(os.path.join(session_dir(self.out), "meta.json")) as f:
            return json.load(f)

    def test_a_reply_that_never_comes(self):
        def behave(c):
            hello_ack(c)
            for _ in range(3):
                typ, payload, _ = c.recv_frame()
                c.send(A.frame(A.PONG, payload))
            time.sleep(5)
        job = FakeJob(behave)
        t0 = time.monotonic()
        code = A.main(auditor_args(job.port, self.out, reply_timeout_s=0.5))
        took = time.monotonic() - t0
        job.join()
        self.assertEqual(code, A.EXIT_EARLY)
        self.assertLess(took, 4)
        m = self.meta()
        self.assertEqual(m["status"], "incomplete")
        self.assertFalse(m["checks_ok"])
        self.assertEqual(m["counts"]["pongs_received"], 3)
        self.assertEqual(len(read(session_dir(self.out), "pings.csv")), 3)
        self.assertIn("no PONG", " ".join(m["problems"]))

    def test_a_dropped_connection(self):
        def behave(c):
            hello_ack(c)
            typ, payload, _ = c.recv_frame()
            c.send(A.frame(A.PONG, payload))
            c.close()
        job = FakeJob(behave)
        code = A.main(auditor_args(job.port, self.out))
        job.join()
        self.assertEqual(code, A.EXIT_EARLY)
        m = self.meta()
        self.assertEqual(m["status"], "incomplete")
        self.assertEqual(m["counts"]["pongs_received"], 1)
        self.assertTrue(os.path.isfile(os.path.join(session_dir(self.out), "summary.txt")))

    def test_a_wrong_echo_is_a_protocol_error(self):
        def behave(c):
            hello_ack(c)
            c.recv_frame()
            c.send(A.frame(A.PONG, b"\0" * 16))
        job = FakeJob(behave)
        code = A.main(auditor_args(job.port, self.out))
        job.join()
        self.assertEqual(code, A.EXIT_PROTOCOL)
        self.assertEqual(self.meta()["status"], "incomplete")

    def test_an_answer_for_another_nonce_is_a_protocol_error(self):
        def behave(c):
            hello_ack(c)
            c.recv_frame()
            c.send(A.jframe(A.BLOCK_ACK, {"block": json.loads(json.dumps(0)), "p": "0"}))
            typ, payload, _ = c.recv_frame()
            seq, nonce, blk, _r = A._CHAL.unpack(payload)
            c.send(A.frame(A.ANSWER, A._ANS.pack(seq, nonce ^ 1, 5, blk, 0)))
        job = FakeJob(behave)
        code = A.main(auditor_args(job.port, self.out, pings=0, pings_after=0, p_grid="0", blocks_per_p=1))
        job.join()
        self.assertEqual(code, A.EXIT_PROTOCOL)

    def test_nobody_listens(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        t0 = time.monotonic()
        code = A.main(auditor_args(port, self.out, connect_timeout_s=1.5))
        self.assertEqual(code, A.EXIT_CONNECT)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertEqual(self.meta()["status"], "failed")

    def test_ctrl_c_stops_cleanly(self):
        def behave(c):
            hello_ack(c)
            while True:
                typ, payload, _ = c.recv_frame()
                if typ == A.PING:
                    c.send(A.frame(A.PONG, payload))
                else:
                    return
        job = FakeJob(behave)
        p = subprocess.Popen([sys.executable, AUDITOR] + auditor_args(job.port, self.out, pings=100000,
                                                                       ping_gap_ms=5),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        d = None
        for _ in range(100):
            time.sleep(0.1)
            xs = [x for x in os.listdir(self.out)] if os.path.isdir(self.out) else []
            if xs and os.path.isfile(os.path.join(self.out, xs[0], "pings.csv")):
                d = os.path.join(self.out, xs[0])
                if os.path.getsize(os.path.join(d, "pings.csv")) > 400:
                    break
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=30)
        job.join()
        self.assertEqual(p.returncode, A.EXIT_INT, out + err)
        m = self.meta()
        self.assertEqual(m["status"], "interrupted")
        self.assertGreater(m["counts"]["pongs_received"], 0)
        self.assertEqual(len(read(session_dir(self.out), "pings.csv")), m["counts"]["pongs_received"])
        self.assertTrue(os.path.isfile(os.path.join(session_dir(self.out), "summary.json")))


class TestArguments(unittest.TestCase):
    def run_aud(self, *args):
        return subprocess.run([sys.executable, AUDITOR] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=60)

    def test_refuses_without_arguments(self):
        p = self.run_aud()
        self.assertEqual(p.returncode, A.EXIT_ARGS)
        self.assertIn("refusing to run without explicit arguments", p.stderr)

    def test_refuses_without_each_required_argument(self):
        base = ["--connect", "127.0.0.1:1", "--out-dir", "/nonexistent-x", "--nonce-seed", "1", "--schedule-seed", "2"]
        for drop in ("--connect", "--out-dir", "--nonce-seed", "--schedule-seed"):
            args = list(base)
            i = args.index(drop)
            del args[i:i + 2]
            p = self.run_aud(*args)
            self.assertNotEqual(p.returncode, 0, drop)
            self.assertFalse(os.path.exists("/nonexistent-x"))

    def test_never_listens_on_all_interfaces_by_default(self):
        out = tempfile.mkdtemp(prefix="aud-", dir=helpers.build_dir())
        for addr in ("0.0.0.0:24000", "[::]:24000", ":24000"):
            p = self.run_aud("--listen", addr, "--out-dir", out, "--nonce-seed", "1", "--schedule-seed", "2")
            self.assertEqual(p.returncode, A.EXIT_ARGS, addr + p.stderr)
            if addr != ":24000":
                self.assertIn("all interfaces", p.stderr)
        self.assertEqual(os.listdir(out), [])

    def test_exactly_one_way_to_connect(self):
        out = tempfile.mkdtemp(prefix="aud-", dir=helpers.build_dir())
        p = self.run_aud("--connect", "127.0.0.1:1", "--listen", "127.0.0.1:2", "--out-dir", out,
                         "--nonce-seed", "1", "--schedule-seed", "2")
        self.assertEqual(p.returncode, A.EXIT_ARGS)

    def test_listen_mode_job_connects_to_the_auditor(self):
        out = tempfile.mkdtemp(prefix="aud-", dir=helpers.build_dir())
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        res_box = {}

        def aud():
            res_box["code"] = A.main(["--listen", "127.0.0.1:%d" % port, "--out-dir", out, "--nonce-seed", "5",
                                      "--schedule-seed", "6", "--pings", "5", "--p-grid", "0,0.5",
                                      "--blocks-per-p", "1", "--challenges-per-block", "3", "--ping-gap-ms", "0.1",
                                      "--gap-ms", "0.1", "--connect-timeout-s", "20"])
        t = threading.Thread(target=aud)
        t.start()
        time.sleep(0.5)
        sock = None
        for _ in range(50):
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=5)
                break
            except OSError:
                time.sleep(0.1)
        self.assertIsNotNone(sock)
        be = remote.ReferenceBackend(SEED, M, W, C, R, NU, spec.place_key(7))
        res = remote.SessionResult()
        d = tempfile.mkdtemp(prefix="job-", dir=helpers.build_dir())
        outs = {"results": remote.CsvOut(os.path.join(d, "results.csv"), remote.RESULT_FIELDS),
                "pings": remote.CsvOut(os.path.join(d, "pings.csv"), remote.PING_FIELDS),
                "blocks": remote.CsvOut(os.path.join(d, "blocks.csv"), remote.BLOCK_FIELDS)}
        remote.serve_connection(A.Conn(sock, 10), be, {"hostname": "t", "run_id": "t", "line_bytes": 64, "fanout": NU,
                                                       "chains": C, "rounds": R, "lines_M": M},
                                ["0", "0.5"], outs, time.monotonic() + 60, res)
        for o in outs.values():
            o.close()
        t.join(30)
        self.assertEqual(res_box["code"], 0)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.counts["challenges"], 6)

    def test_the_job_never_listens_on_all_interfaces_by_default(self):
        ap = remote.build_parser()
        for argv in (["--listen", "0.0.0.0:24000"], ["--listen", ":24000"], []):
            a = ap.parse_args(argv)
            with self.assertRaises(SystemExit):
                remote.check_connection_args(a)
        a = ap.parse_args(["--listen", "192.0.2.123:24000"])
        with self.assertRaises(SystemExit):
            remote.check_connection_args(a)
        a = ap.parse_args(["--listen", "192.0.2.123:24000", "--token-file", "t.token"])
        self.assertEqual(remote.check_connection_args(a), ("192.0.2.123", 24000))
        a = ap.parse_args(["--listen", "192.0.2.123:0", "--token-file", "t.token"])
        with self.assertRaises(SystemExit):
            remote.check_connection_args(a)


class TestSourceRules(unittest.TestCase):
    def setUp(self):
        with open(AUDITOR) as f:
            self.src = f.read()

    def test_no_syntax_newer_than_python_3_7(self):
        ast.parse(self.src, filename=AUDITOR, feature_version=(3, 7))

    def test_standard_library_only_one_file(self):
        tree = ast.parse(self.src)
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods.update(x.name.split(".")[0] for x in n.names)
            elif isinstance(n, ast.ImportFrom):
                mods.add((n.module or "").split(".")[0])
        std = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else None
        if std is not None:
            self.assertEqual(mods - std, set())
        self.assertNotIn("mcl", mods)
        self.assertNotIn("pi", mods)

    def test_no_library_call_newer_than_3_7(self):
        for banned in ("math.prod", "removeprefix", "removesuffix", "statistics.quantiles", "math.dist",
                       "functools.cache", "math.isqrt", "zoneinfo", "importlib.metadata", "random.randbytes",
                       "int.bit_count", "str.isascii", "math.lcm"):
            self.assertNotIn(banned, self.src, banned)

    def test_no_connection_but_the_configured_peer_and_no_secrets(self):
        self.assertEqual(self.src.count("socket.create_connection("), 2)
        self.assertEqual(self.src.count(".bind("), 2)
        self.assertEqual(self.src.count("srv.bind((host, "), 2)
        for word in ("urllib", "http.client", "ftplib", "smtplib", "subprocess", "ssl"):
            self.assertNotIn("import " + word, self.src)
        env_lines = sorted(x.strip() for x in self.src.splitlines() if "os.environ" in x)
        self.assertEqual(len(env_lines), 2, env_lines)
        self.assertTrue(any('os.environ.get("SLURM_JOB_ID")' in x for x in env_lines))
        self.assertTrue(any("for k in ENV_ALLOWLIST" in x for x in env_lines))
        self.assertFalse([w for w in ("JWT", "PASSWORD", "CREDENTIAL") if w in self.src.upper()
                          .replace("ENV_ALLOWLIST", "")])
        import re as _re
        self.assertIsNone(_re.search(r"[\"'][0-9a-fA-F]{32,}[\"']", self.src), "a token-sized hexadecimal literal: a secret?")
        self.assertIn("def read_token(path):", self.src)
        self.assertNotIn("getenv", self.src)

    def test_runs_under_the_oldest_python_available(self):
        found = [p for p in ("/usr/bin/python3",) if os.path.exists(p)]
        for v in ("3.7", "3.8", "3.9", "3.10", "3.11", "3.12", "3.13", "3.14"):
            for d in ("/usr/bin", "/opt/homebrew/bin", "/usr/local/bin"):
                p = os.path.join(d, "python" + v)
                if os.path.exists(p):
                    found.append(p)
        found = found or [sys.executable]
        oldest = found[0]
        out = tempfile.mkdtemp(prefix="aud-", dir=helpers.build_dir())
        job = Job()
        p = subprocess.run([oldest, AUDITOR] + auditor_args(job.port, out), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
        job.join()
        self.assertEqual(p.returncode, 0, "%s: %s" % (oldest, p.stderr))
        self.assertIn("ping RTT", p.stdout)


if __name__ == "__main__":
    unittest.main()
