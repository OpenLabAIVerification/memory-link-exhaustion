import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import helpers

from mcl import common, evidence, remote, remote_report, spec
from pi import auditor as A
from test_gpu_paths import FakeGpuBase, load, py
from test_mcl_remote_evidence import LOOP, PROD, RUN, SLURM, RemoteBase, rows
from test_mcl_remote_protocol import PS, Job, auditor_args, session_dir
from test_mcl_remote_protocol import read as proto_read

PEER = ["--slow-route", "peer", "--peer-device", "1"]
GRID = "0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9"
HOST_RESULT_FIELDS = ("seq", "block", "p", "nonce", "answer", "line_bytes", "fanout", "chains", "rounds", "lines_M",
                      "t_recv_ns", "t_launch_ns", "t_done_ns", "t_sent_ns", "gpu_span_ms", "slow_reads_total", "status")
HOST_PLAN_KEYS = {"region", "host_pinned_bytes_max", "p", "thresholds", "placement_seed", "place_key", "chains", "rounds",
                  "fanout", "mode", "k_lines", "seed", "connection", "address", "warmup"}
HOST_BLOCK_FIELDS = ("block", "p", "thr", "planned", "t_ack_ns")
SAMPLES = ("sm_mhz_at_block_start", "mem_mhz_at_block_start", "temp_c_at_block_start", "power_w_at_block_start",
           "clock_reasons_at_block_start")


def with_env(base, **kw):
    e = dict(base)
    e.update(kw)
    return e


class TestArguments(unittest.TestCase):
    def test_defaults_are_the_host_route_without_spin(self):
        a = remote.build_parser().parse_args(["--loopback"])
        self.assertEqual((a.slow_route, a.peer_device, a.spin), ("host", 1, False))
        a = remote.build_parser().parse_args(["--loopback", "--slow-route", "peer", "--peer-device", "3", "--spin"])
        self.assertEqual((a.slow_route, a.peer_device, a.spin), ("peer", 3, True))

    def test_bad_route_is_refused(self):
        with self.assertRaises(SystemExit):
            remote.build_parser().parse_args(["--loopback", "--slow-route", "regen-pad"])
        with self.assertRaises(SystemExit):
            remote.build_parser().parse_args(["--loopback", "--peer-device", "64"])

    def test_the_auditor_flag(self):
        a = A.build_parser().parse_args(["--connect", "127.0.0.1:1", "--nonce-seed", "1", "--schedule-seed", "1"])
        self.assertFalse(a.spin)
        a = A.build_parser().parse_args(["--connect", "127.0.0.1:1", "--nonce-seed", "1", "--schedule-seed", "1", "--spin"])
        self.assertTrue(a.spin)


class TestRoutes(FakeGpuBase):
    def setUp(self):
        FakeGpuBase.setUp(self)
        self.log = os.path.join(helpers.build_dir(), "devlog-%s.json" % self._testMethodName)
        if os.path.exists(self.log):
            os.remove(self.log)

    def run_loop(self, extra=(), env=None, out=None):
        e = {"FAKE_DEVICE_LOG": self.log, "FAKE_DEVICE_STRICT": "1"}
        e.update(env or {})
        return py(LOOP + list(extra), out or self.out, extra_env=e)

    def test_the_host_route_is_the_earlier_run(self):
        self.ok(self.run_loop())
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(list(res[0]), list(HOST_RESULT_FIELDS))
        self.assertEqual(list(rows(os.path.join(d, "blocks.csv"))[0]), list(HOST_BLOCK_FIELDS))
        self.assertEqual(set(meta["plan"]), HOST_PLAN_KEYS | {"spin"})
        self.assertIs(meta["plan"]["spin"], False)
        self.assertEqual(meta["plan"]["host_pinned_bytes_max"], 64 * 1024)
        self.assertEqual(meta["plan"]["region"]["host_mirror_bytes"], 64 * 1024)
        self.assertNotIn("slow_route", meta)
        self.assertEqual([r["route"] for r in meta["regions"]], ["hbm", "host"])
        self.assertEqual(len(meta["gpus"]), 1)
        self.assertEqual((meta["args"]["slow_route"], meta["args"]["peer_device"], meta["args"]["spin"]), ("host", 1, False))
        self.assertIs(meta["spin"], False)
        self.assertIs(meta["session"]["spin"], False)
        ameta = json.load(open(os.path.join(d, "auditor", "meta.json")))
        self.assertIs(ameta["spin"], False)
        self.assertNotIn("--spin", meta["session"]["loopback_auditor_cmd"])
        self.assertEqual(ameta["job_hello"]["slow_route"], "host")
        self.assertIs(ameta["job_hello"]["spin"], False)
        self.assertNotIn("peer_device", ameta["job_hello"])
        self.assertEqual(evidence.run_problems(d, "remote"), [])
        self.assertEqual(evidence.route_identity(meta, res)[0], "host")
        ql = os.path.join(helpers.build_dir(), "query-%s.log" % self._testMethodName)
        if os.path.exists(ql):
            os.remove(ql)
        self.ok(self.run_loop(env={"FAKE_QUERY_LOG": ql}, out=self.out + "-q"))
        self.assertFalse(os.path.exists(ql))

    def test_the_peer_route_records_and_answers(self):
        self.ok(self.run_loop(PEER))
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(meta["plan"]["slow_route"], "peer")
        self.assertEqual(meta["plan"]["peer_device"], 1)
        self.assertEqual(meta["plan"]["host_pinned_bytes_max"], 0)
        self.assertEqual(meta["plan"]["region"]["host_mirror_bytes"], 0)
        self.assertEqual(meta["plan"]["region"]["peer_mirror_bytes"], 64 * 1024)
        self.assertEqual([r["route"] for r in meta["regions"]], ["hbm", "peer"])
        self.assertEqual(meta["regions"][1]["peer_device"], 1)
        self.assertEqual(meta["regions"][1]["filled_by_device"], 1)
        self.assertNotIn("pinned_bytes", meta["regions"][1])
        sr = meta["slow_route"]
        self.assertEqual(sr["route"], "peer")
        self.assertEqual({g["device_index"] for g in meta["gpus"]}, {0, 1})
        self.assertEqual((sr["measuring_uuid"], sr["peer_uuid"]), (meta["gpus"][0]["uuid"], meta["gpus"][1]["uuid"]))
        self.assertNotEqual(sr["measuring_uuid"], sr["peer_uuid"])
        self.assertTrue(sr["peer_access_enabled_before_any_launch"])
        self.assertFalse(sr["host_mirror_allocated"])
        for key in ("observed_at", "scope", "this_process_pid", "state", "best_case_supported", "claim_under_test"):
            self.assertIn(key, sr["peer_gpu_otherwise_idle"])
        self.assertIn("compute_apps_before_allocation", sr["peer_gpu_otherwise_idle"])
        self.assertIn("before its acknowledgement", sr["clock_samples"])
        with open(self.log) as f:
            calls = [json.loads(x)["call"] for x in f if x.strip()]
        self.assertEqual(calls.count("hostAlloc"), 1)
        self.assertEqual(list(res[0]), list(HOST_RESULT_FIELDS) + ["slow_route"])
        self.assertEqual(len(res), 18)
        self.assertTrue(all(r["slow_route"] == "peer" for r in res))
        blk = rows(os.path.join(d, "blocks.csv"))
        self.assertEqual(list(blk[0]), list(HOST_BLOCK_FIELDS) + list(SAMPLES) + ["peer_" + c for c in SAMPLES])
        self.assertEqual(len(blk), 6)
        for r in res:
            ans, _ = spec.challenge(1, 1024, 8, int(r["nonce"], 16), 3, 2, 8)
            self.assertEqual(r["answer"], "%016x" % ans)
        ameta = json.load(open(os.path.join(d, "auditor", "meta.json")))
        self.assertEqual(ameta["status"], "ok")
        self.assertEqual(ameta["job_hello"]["slow_route"], "peer")
        self.assertEqual(ameta["job_hello"]["peer_device"], 1)
        self.assertEqual(meta["session"]["slow_route"], "peer")
        achal = rows(os.path.join(d, "auditor", "challenges.csv"))
        self.assertEqual([(r["nonce"], r["answer"]) for r in achal], [(r["nonce"], r["answer"]) for r in res])
        self.assertEqual(evidence.run_problems(d, "remote"), [])
        self.assertEqual(evidence.route_identity(meta, res)[0], "peer")
        self.assertEqual(evidence.program_of(meta), "remote_peer")
        self.assertEqual(meta["args"]["slow_route"], "peer")

    def test_the_slow_pointer_is_the_peer_region_and_the_host_route_is_not(self):
        slow = os.path.join(helpers.build_dir(), "slow-%s.json" % self._testMethodName)
        if os.path.exists(slow):
            os.remove(slow)
        self.ok(self.run_loop(PEER, env={"FAKE_SLOW_LOG": slow}))
        with open(slow) as f:
            ev = [json.loads(x) for x in f if x.strip()]
        self.assertGreater(len(ev), 18)
        for e in ev:
            self.assertEqual((e["slow_kind"], e["slow_device"]), ("device", 1))
            self.assertEqual((e["region_kind"], e["region_device"], e["current"]), ("device", 0, 0))
        slow2 = slow + ".host"
        if os.path.exists(slow2):
            os.remove(slow2)
        self.ok(self.run_loop(env={"FAKE_SLOW_LOG": slow2}, out=self.out + "-h"))
        with open(slow2) as f:
            ev = [json.loads(x) for x in f if x.strip()]
        self.assertTrue(ev and all(e["slow_kind"] == "host" for e in ev))

    def check_not_measured(self, p, why, env_note=""):
        self.assertEqual(p.returncode, 10, p.stderr[-800:])
        self.assertIn("NOT MEASURED", p.stderr)
        self.assertIn(why, p.stderr)
        (d,) = self.runs()
        meta, rows_ = load(d)
        self.assertEqual(meta["status"], "not_measured")
        self.assertEqual(meta["stopped_before_measuring"]["exit_status"], 10)
        self.assertEqual(meta["stopped_before_measuring"]["slow_route"], "peer")
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
        self.assertNotIn("regions", meta)
        self.assertNotIn("session", meta)

    def test_a_missing_peer_is_exit_10_and_never_the_host_route(self):
        self.check_not_measured(self.run_loop(PEER, env={"FAKE_N_DEVICES": "1"}), "peer device 1 not visible")

    def test_the_peer_device_equal_to_the_measuring_device_is_not_a_peer(self):
        self.check_not_measured(self.run_loop(["--slow-route", "peer", "--peer-device", "0"]), "not visible")

    def test_refused_peer_access_is_exit_10(self):
        self.check_not_measured(self.run_loop(PEER, env={"FAKE_PEER_ACCESS": "0"}), "cannot be enabled")

    def test_an_unopenable_peer_is_exit_10(self):
        self.check_not_measured(self.run_loop(PEER, env={"FAKE_STREAM_FAIL_DEV": "1"}), "cannot be opened")

    def test_dry_run_plans(self):
        p = py(LOOP + ["--dry-run"], self.out)
        self.ok(p)
        self.assertNotIn("peer_mirror_bytes", p.stdout)
        p = py(LOOP + PEER + ["--dry-run"], self.out)
        self.ok(p)
        self.assertIn("peer_mirror_bytes", p.stdout)
        self.assertIn('"peer_device": 1', p.stdout)
        self.assertIn('"spin": false', p.stdout.lower())
        p = py(LOOP + PEER + ["--spin", "--dry-run"], self.out)
        self.assertIn('"spin": true', p.stdout.lower())
        self.assertEqual(self.runs(), [])


class TestSpinOnTheGpuSide(FakeGpuBase):
    def test_spin_is_recorded_on_both_sides_and_polls_the_stream(self):
        ql = os.path.join(helpers.build_dir(), "query-%s.log" % self._testMethodName)
        if os.path.exists(ql):
            os.remove(ql)
        p = py(LOOP + ["--spin"], self.out, extra_env={"FAKE_QUERY_LOG": ql})
        self.ok(p)
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertIs(meta["spin"], True)
        self.assertIs(meta["plan"]["spin"], True)
        self.assertIs(meta["session"]["spin"], True)
        self.assertIs(meta["args"]["spin"], True)
        self.assertIn("--spin", meta["session"]["loopback_auditor_cmd"])
        ameta = json.load(open(os.path.join(d, "auditor", "meta.json")))
        self.assertIs(ameta["spin"], True)
        self.assertIs(ameta["args"]["spin"], True)
        self.assertIs(ameta["job_hello"]["spin"], True)
        self.assertIs(json.load(open(os.path.join(d, "auditor", "summary.json")))["spin"], True)
        self.assertEqual(ameta["status"], "ok")
        with open(ql) as f:
            self.assertGreaterEqual(len(f.read().splitlines()), len(res))
        self.assertEqual(len(res), 18)
        for r in res:
            ans, _ = spec.challenge(1, 1024, 8, int(r["nonce"], 16), 3, 2, 8)
            self.assertEqual(r["answer"], "%016x" % ans)
        self.assertEqual(list(res[0]), list(HOST_RESULT_FIELDS))
        self.assertEqual(evidence.run_problems(d, "remote"), [])

    def test_spin_on_the_peer_route_too(self):
        self.ok(py(LOOP + PEER + ["--spin"], self.out))
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual((meta["status"], meta["spin"], meta["slow_route"]["route"]), ("ok", True, "peer"))
        self.assertEqual(evidence.run_problems(d, "remote"), [])


def tcp_pair():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    a = socket.create_connection(srv.getsockname())
    b, _ = srv.accept()
    srv.close()
    return a, b


class SleepRecorder(object):
    def __init__(self):
        self.calls = []
        self.real = time.sleep

    def __call__(self, s):
        self.calls.append(threading.current_thread().name)
        return self.real(s)

    def main_thread_calls(self):
        return [c for c in self.calls if c == "MainThread"]


class SpinJob(Job):
    def run(self):
        try:
            sock, _ = remote.wait_for_peer(self.srv, 30, None)
            conn = A.Conn(sock, 30.0, spin=True)
            remote.serve_connection(conn, self.backend, self.geometry, self.allowed, self.out,
                                    time.monotonic() + self.max_s, self.res)
            conn.close()
        finally:
            for o in self.out.values():
                o.close()
            self.srv.close()


class TestAuditorSpin(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="aud-", dir=helpers.build_dir())
        self.rec = SleepRecorder()
        self.real_sleep = time.sleep
        time.sleep = self.rec

    def tearDown(self):
        time.sleep = self.real_sleep

    def test_the_connection_polls_a_nonblocking_socket_and_keeps_its_timeouts(self):
        a, b = tcp_pair()
        try:
            c = A.Conn(a, 5.0, spin=True)
            frame = A.frame(A.PING, b"\x00" * 7 + b"\x01" + b"x" * 8)
            def two_pieces():
                self.real_sleep(0.05)
                b.sendall(frame[:3])
                self.real_sleep(0.05)
                b.sendall(frame[3:])
            threading.Thread(target=two_pieces).start()
            t0 = time.monotonic_ns()
            typ, payload, t_ns = c.recv_frame(3.0)
            self.assertEqual((typ, payload), (A.PING, frame[A._HDR.size:]))
            self.assertGreaterEqual(t_ns - t0, 90e6)
            self.assertEqual(a.gettimeout(), 5.0)
            self.assertEqual(self.rec.main_thread_calls(), [])
            t0 = time.monotonic()
            with self.assertRaises(socket.timeout):
                c.recv_frame(0.3)
            self.assertGreaterEqual(time.monotonic() - t0, 0.3)
            self.assertLess(time.monotonic() - t0, 2.0)
            self.assertEqual(a.gettimeout(), 5.0)
            b.close()
            with self.assertRaises(A.Early):
                c.recv_frame(3.0)
            self.assertEqual(self.rec.main_thread_calls(), [])
        finally:
            a.close()
            b.close()

    def test_the_wait_for_the_next_send_time_is_a_spin_on_the_clock(self):
        ns = type("NS", (), {})()
        ns.spin, ns.schedule_seed = True, 11
        au = A.Auditor(ns, self.out)
        t0 = time.monotonic()
        g = au._gap(20.0)
        self.assertGreaterEqual(time.monotonic() - t0, g)
        self.assertEqual(self.rec.main_thread_calls(), [])
        ns2 = type("NS", (), {})()
        ns2.spin, ns2.schedule_seed = False, 11
        au2 = A.Auditor(ns2, self.out)
        g2 = au2._gap(20.0)
        self.assertEqual(g, g2)
        self.assertGreaterEqual(len(self.rec.main_thread_calls()), 1)

    def session(self, spin, job_cls=Job):
        job = job_cls()
        code = A.main(auditor_args(job.port, self.out) + (["--spin"] if spin else []))
        job.join()
        self.assertEqual(code, 0)
        self.assertEqual(job.res.status, "ok")
        d = session_dir(self.out)
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        return job, d, meta

    def test_a_spinning_session_is_the_same_session_and_never_sleeps(self):
        job, d, meta = self.session(True, SpinJob)
        self.assertEqual(self.rec.main_thread_calls(), [])
        self.assertIs(meta["spin"], True)
        self.assertIs(meta["args"]["spin"], True)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks_ok"])
        self.assertIs(json.load(open(os.path.join(d, "summary.json")))["spin"], True)
        self.assertEqual(len(proto_read(d, "pings.csv")), 2 * (20 + 6))
        chal = proto_read(d, "challenges.csv")
        self.assertEqual(len(chal), 3 * 2 * 4)
        self.assertEqual([r["nonce"] for r in chal], ["%016x" % A.nonce_of(99, i) for i in range(len(chal))])
        for r in chal:
            ans, _ = spec.challenge(5, 64, 8, int(r["nonce"], 16), 3, 2, 4)
            self.assertEqual(r["answer"], "%016x" % ans)
        self.assertEqual(meta["counts"]["answers_received"], len(chal))
        self.assertIn("cpu", meta)

    def test_without_spin_nothing_changes(self):
        job, d, meta = self.session(False)
        self.assertGreater(len(self.rec.main_thread_calls()), 0)
        self.assertIs(meta["spin"], False)
        self.assertIs(meta["args"]["spin"], False)
        self.assertIs(json.load(open(os.path.join(d, "summary.json")))["spin"], False)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(list(proto_read(d, "challenges.csv")[0]),
                         ["seq", "block", "p", "nonce", "t_send_ns", "t_recv_ns", "arrival_ns", "answer", "job_status"])


class TestJobScripts(unittest.TestCase):
    def stub_repo(self, name):
        d = os.path.join(helpers.build_dir(), name)
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "slurm"), exist_ok=True)
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "pi"), exist_ok=True)
        with open(os.path.join(d, "code", "measure-cost-law", "pi", "auditor.py"), "w") as f:
            f.write("# stand-in\n")
        log = os.path.join(d, "calls.log")
        if os.path.exists(log):
            os.remove(log)
        with open(os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh"), "w") as f:
            f.write('MCL_NUMA_NODE=near; MCL_HOST_SIZE=60GiB\nmcl() { echo "wide=${MCL_JOB_WIDE_STOP:-0} $*" >> "%s"; }\n'
                    'mcl_finish() { exit 0; }\n' % log)
        bindir = os.path.join(d, "bin")
        os.makedirs(bindir, exist_ok=True)
        with open(os.path.join(bindir, "getent"), "w") as f:
            f.write('#!/bin/sh\necho "192.0.2.123  STREAM gpu-server"\n')
        os.chmod(os.path.join(bindir, "getent"), 0o755)
        with open(os.path.join(bindir, "python3"), "w") as f:
            f.write('#!/bin/sh\necho "$*" >> "%s"\nexit 0\n' % log)
        os.chmod(os.path.join(bindir, "python3"), 0o755)
        return d, log, bindir

    def gpu_job(self, name, **env_kw):
        d, log, bindir = self.stub_repo(name)
        env = dict(os.environ, MCL_ROOT=d, SLURM_JOB_ID="4242", PATH=bindir + os.pathsep + os.environ["PATH"])
        for k in ("MCL_REMOTE_BIND", "MCL_REMOTE_PORT", "MCL_REMOTE_ROUTE", "MCL_REMOTE_SPIN", "MCL_REMOTE_PGRID"):
            env.pop(k, None)
        env.update(env_kw)
        p = subprocess.run(["bash", os.path.join(SLURM, "remote.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        calls = []
        if os.path.exists(log):
            with open(log) as f:
                calls = [x.split() for x in f.read().splitlines()]
        return p, calls

    def test_the_gpu_job_defaults_are_the_host_route_without_spin(self):
        p, calls = self.gpu_job("rp-gpu-default")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(calls), 4)
        for w in calls:
            self.assertEqual(w[0], "wide=0")
            for opt in ("--slow-route", "--peer-device", "--spin", "--p"):
                self.assertNotIn(opt, w)
        self.assertEqual({w[w.index("--run-tag") + 1] for w in calls}, {"b64-nu64", "b64-nu8", "b128-nu64", "b128-nu8"})
        self.assertIn("remote route: host, spin: 0", p.stdout)

    def test_the_gpu_job_peer_route(self):
        p, calls = self.gpu_job("rp-gpu-peer", MCL_REMOTE_ROUTE="peer")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(calls), 4)
        for w in calls:
            self.assertEqual(w[0], "wide=1")
            self.assertEqual(w[w.index("--slow-route") + 1], "peer")
            self.assertEqual(w[w.index("--peer-device") + 1], "1")
            self.assertEqual(w[w.index("--p") + 1], GRID)
            self.assertNotIn("--spin", w)
            self.assertTrue(w[w.index("--run-tag") + 1].endswith("-peer"))
            self.assertEqual(w[w.index("--max-session-s") + 1], "600")
            self.assertNotIn("--loopback", w)
        self.assertEqual({w[w.index("--run-tag") + 1] for w in calls},
                         {"b64-nu64-peer", "b64-nu8-peer", "b128-nu64-peer", "b128-nu8-peer"})
        got = [("remote", {"line_bytes": int(w[w.index("--line-bytes") + 1]), "fanout": int(w[w.index("--fanout") + 1]),
                           "loopback": False, "slow_route": w[w.index("--slow-route") + 1]}) for w in calls]
        self.assertEqual(sorted(map(repr, got)), sorted(map(repr, evidence.JOB_VARIANTS["remote_peer"])))
        self.assertIn("remote route: peer, spin: 0", p.stdout)
        with open(os.path.join(SLURM, "detect_peer.sbatch")) as f:
            self.assertIn('P="%s"' % GRID, f.read())

    def test_the_gpu_job_spin_and_its_names(self):
        p, calls = self.gpu_job("rp-gpu-spin", MCL_REMOTE_SPIN="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        for w in calls:
            self.assertIn("--spin", w)
            self.assertNotIn("--slow-route", w)
            self.assertTrue(w[w.index("--run-tag") + 1].endswith("-spin"))
        p, calls = self.gpu_job("rp-gpu-peer-spin", MCL_REMOTE_ROUTE="peer", MCL_REMOTE_SPIN="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual({w[w.index("--run-tag") + 1] for w in calls},
                         {"b64-nu64-peer-spin", "b64-nu8-peer-spin", "b128-nu64-peer-spin", "b128-nu8-peer-spin"})
        for w in calls:
            self.assertIn("--spin", w)

    def test_the_gpu_job_refuses_other_values(self):
        for k, v in (("MCL_REMOTE_ROUTE", "regen-pad"), ("MCL_REMOTE_ROUTE", ""), ("MCL_REMOTE_SPIN", "yes"),
                     ("MCL_REMOTE_SPIN", "2")):
            p, calls = self.gpu_job("rp-gpu-bad", **{k: v})
            if v == "":
                self.assertEqual(p.returncode, 0)
                continue
            self.assertEqual(p.returncode, 2, (k, v, p.stderr))
            self.assertEqual(calls, [])

    def test_the_header_still_asks_for_one_gpu_and_thirty_minutes(self):
        with open(os.path.join(SLURM, "remote.sbatch")) as f:
            text = f.read()
        self.assertIn("#SBATCH --gpus=1\n", text)
        self.assertIn("#SBATCH --time=00:30:00\n", text)
        self.assertIn("#SBATCH --job-name=mcl-remote\n", text)

    def aud_job(self, name, **env_kw):
        d, log, bindir = self.stub_repo(name)
        env = dict(os.environ, MCL_ROOT=d, SLURM_JOB_ID="5000", MCL_REMOTE_GPU_JOB="4242", MCL_REMOTE_PORT="24600",
                   PATH=bindir + os.pathsep + os.environ["PATH"])
        for k in ("MCL_REMOTE_SPIN", "MCL_REMOTE_PGRID"):
            env.pop(k, None)
        env.update(env_kw)
        p = subprocess.run(["bash", os.path.join(SLURM, "remote_auditor.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        calls = []
        if os.path.exists(log):
            with open(log) as f:
                calls = [x.split() for x in f.read().splitlines() if "auditor.py" in x]
        return p, calls

    def test_the_auditor_job_is_unchanged_by_default(self):
        p, calls = self.aud_job("rp-aud-default")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual(len(calls), 4)
        for w in calls:
            for opt in ("--spin", "--p-grid"):
                self.assertNotIn(opt, w)
        self.assertEqual({w[w.index("--tag") + 1] for w in calls}, {"b64-nu64", "b64-nu8", "b128-nu64", "b128-nu8"})

    def test_the_auditor_job_spin_and_grid(self):
        p, calls = self.aud_job("rp-aud-spin", MCL_REMOTE_SPIN="1", MCL_REMOTE_PGRID=GRID)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        for w in calls:
            self.assertIn("--spin", w)
            self.assertEqual(w[w.index("--p-grid") + 1], GRID)
            self.assertTrue(w[w.index("--tag") + 1].endswith("-spin"))
            self.assertEqual(w[w.index("--blocks-per-p") + 1], "4")
            self.assertEqual(w[w.index("--challenges-per-block") + 1], "100")
            self.assertEqual(w[w.index("--gap-ms") + 1], "50")
        for k, v in (("MCL_REMOTE_SPIN", "x"), ("MCL_REMOTE_PGRID", "0,0.1;rm -rf /")):
            p, calls = self.aud_job("rp-aud-bad", **{k: v})
            self.assertEqual(p.returncode, 2, (k, p.stderr))
            self.assertEqual(calls, [])
        with open(os.path.join(SLURM, "remote.sbatch")) as f:
            self.assertIn('--p "%s"' % GRID, f.read())


class PeerBase(RemoteBase):
    def setUp(self):
        RemoteBase.setUp(self)
        self.env["FAKE_SINFO"] = "gpu,gpu-b,cpu-a,cpu-b"

    def smoke4(self, job, host=True, peer=True, report=True):
        self.smoke_evidence(job, report=False)
        steps = []
        if host:
            steps += [LOOP, LOOP + ["--spin"]]
        if peer:
            steps += [LOOP + PEER, LOOP + PEER + ["--spin"]]
        for i, s in enumerate(steps):
            p = self.run_py(s + ["--run-tag", "smoke-%d" % i], job)
            self.assertEqual(p.returncode, 0, (s, p.stdout[-1500:], p.stderr[-1500:]))
        if report:
            p = self.run_py(["mcl.smoke_report", "--job", job], job)
            self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))


class TestSmokeItems(PeerBase):
    def test_the_two_routes_are_gated_apart(self):
        self.smoke4("700")
        rep = self.report("700")
        self.assertEqual(rep["verdict"], "PASS")
        for prog, n in (("remote", 2), ("remote_peer", 2)):
            for kind in ("run/", "remote/", "attempt/"):
                its = self.items(rep, kind + prog)
                self.assertEqual(len(its), n if kind != "attempt/" else 1, (kind, prog))
                for it in its:
                    self.assertEqual(it["result"], "PASS", it)
                    self.assertEqual(it["gates"], [prog])
                    self.assertFalse(it["required"])
        details = " | ".join(i["detail"] for i in self.items(rep, "remote/remote_peer"))
        self.assertIn("peer route, spin off", details)
        self.assertIn("peer route, spin on", details)
        details = " | ".join(i["detail"] for i in self.items(rep, "remote/remote"))
        self.assertIn("host route, spin off", details)
        self.assertIn("host route, spin on", details)
        self.assertTrue(rep["optional_steps"]["remote_loopback_run"])
        self.assertTrue(rep["optional_steps"]["remote_peer_loopback_run"])
        for prog in ((), ("remote",), ("remote_peer",), ("remote", "remote_peer")):
            g = self.gate("700", *prog)
            self.assertEqual(g.returncode, 0, g.stdout)

    def test_a_host_only_smoke_does_not_open_the_peer_route(self):
        self.smoke4("701", peer=False)
        rep = self.report("701")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(self.gate("701", "remote").returncode, 0)
        g = self.gate("701", "remote_peer")
        self.assertEqual(g.returncode, 3, g.stdout)
        self.assertIn("no run/remote_peer item", g.stdout)
        self.assertNotIn("remote_peer_loopback_run", rep["optional_steps"])

    def test_a_peer_only_smoke_does_not_open_the_host_route(self):
        self.smoke4("702", host=False)
        self.assertEqual(self.gate("702", "remote_peer").returncode, 0)
        g = self.gate("702", "remote")
        self.assertEqual(g.returncode, 3, g.stdout)
        self.assertIn("no run/remote item", g.stdout)

    def test_a_peer_run_that_fell_back_to_the_host_mirror_is_not_evidence(self):
        self.smoke4("703", host=False, peer=True, report=False)
        peer_dirs = [os.path.join(self.exp, x) for x in sorted(os.listdir(self.exp)) if x.startswith("remote-")]
        self.assertEqual(len(peer_dirs), 2)
        d = peer_dirs[0]
        self.assertEqual(evidence.run_problems(d, "remote"), [])
        bad = os.path.join(self.base, "fellback")
        shutil.copytree(d, bad)
        mp = os.path.join(bad, "meta.json")
        meta = json.load(open(mp))
        meta["regions"][1] = {"route": "host", "lines": meta["regions"][1]["lines"], "pinned_bytes": 65536}
        json.dump(meta, open(mp, "w"))
        probs = evidence.run_problems(bad, "remote")
        self.assertTrue(any("route identity contradictory" in x for x in probs), probs)
        self.assertTrue(any("peer region" in x for x in probs), probs)
        bad2 = os.path.join(self.base, "rows")
        shutil.copytree(d, bad2)
        rp = os.path.join(bad2, "results.csv")
        rs = rows(rp)
        rs[3]["slow_route"] = "host"
        with open(rp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        self.assertTrue(any("not on the peer route" in x for x in evidence.run_problems(bad2, "remote")))
        bad3 = os.path.join(self.base, "cols")
        shutil.copytree(d, bad3)
        rp = os.path.join(bad3, "blocks.csv")
        rs = rows(rp)
        keep = [c for c in rs[0] if not c.startswith("peer_")]
        with open(rp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
            w.writeheader()
            w.writerows(rs)
        self.assertTrue(any("blocks.csv has no peer GPU NVML sample columns" in x
                            for x in evidence.run_problems(bad3, "remote")))
        bad4 = os.path.join(self.base, "uuid")
        shutil.copytree(d, bad4)
        mp = os.path.join(bad4, "meta.json")
        meta = json.load(open(mp))
        meta["slow_route"]["peer_uuid"] = meta["slow_route"]["measuring_uuid"]
        json.dump(meta, open(mp, "w"))
        self.assertTrue(any("two different GPUs" in x for x in evidence.run_problems(bad4, "remote")))

    def test_the_spin_of_the_two_sides_must_agree(self):
        self.smoke4("704", peer=False, report=False)
        d = sorted(os.path.join(self.exp, x) for x in os.listdir(self.exp) if x.startswith("remote-"))[-1]
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.assertIs(meta["args"]["spin"], True) if "-spin" in d else None
        copy = os.path.join(self.base, "spinmix")
        shutil.copytree(d, copy)
        mp = os.path.join(copy, "auditor", "meta.json")
        am = json.load(open(mp))
        am["spin"] = not am["spin"]
        json.dump(am, open(mp, "w"))
        self.assertTrue(any("spin" in x and "differ" in x for x in evidence.run_problems(copy, "remote")))


class TestRunAllPeer(PeerBase):
    LINE = RUN + " --only remote --smoke-passed 700 --host-size 64KiB"

    def test_options_and_the_two_jobs(self):
        self.smoke4("700")
        p = self.sh(self.LINE)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        gpu, aud = self.sbatch_calls()
        self.assertNotIn("--gpus", gpu)
        self.assertNotIn("--job-name", gpu)
        self.assertNotIn("--time", gpu)
        self.assertNotIn("--time", aud)
        for e in self.sbatch_envs():
            for k in ("MCL_REMOTE_ROUTE", "MCL_REMOTE_SPIN", "MCL_REMOTE_PGRID"):
                self.assertNotIn(k, e)
        (m1,) = self.manifests()
        t1 = self.read(m1)
        self.assertIn("# planned: remote remote_auditor", t1)
        self.assertIn("job remote 1001", t1)
        self.assertNotIn("remote options", t1)
        self.assertNotIn("remote_peer", t1)
        p = self.sh(self.LINE + " --remote-route peer")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        gpu, aud = self.sbatch_calls()[-2:]
        self.assertTrue(gpu.endswith("remote.sbatch"), gpu)
        self.assertIn("--gpus=2", gpu)
        self.assertIn("--job-name=mcl-remote-peer", gpu)
        self.assertIn("--time=00:40:00", gpu)
        self.assertTrue(aud.endswith("remote_auditor.sbatch"), aud)
        self.assertNotIn("--gpus", aud)
        self.assertNotIn("--job-name", aud)
        self.assertIn("--time=00:50:00", aud)
        self.assertIn("--dependency=after:1003", aud)
        genv, aenv = self.sbatch_envs()[-2:]
        self.assertEqual(genv["MCL_REMOTE_ROUTE"], "peer")
        self.assertNotIn("MCL_REMOTE_ROUTE", aenv)
        self.assertEqual(aenv["MCL_REMOTE_PGRID"], GRID)
        self.assertNotIn("MCL_REMOTE_PGRID", genv)
        self.assertNotIn("MCL_REMOTE_SPIN", genv)
        (m2,) = set(self.manifests()) - {m1}
        t2 = self.read(m2)
        self.assertIn("# planned: remote_peer remote_auditor", t2)
        self.assertIn("job remote_peer 1003", t2)
        self.assertIn("job remote_auditor 1004 after:1003", t2)
        self.assertIn("# remote options: route peer, spin 0", t2)
        self.assertEqual("mcl-" + "remote_peer".replace("_", "-"), "mcl-remote-peer")
        self.assertIn("remote_peer", evidence.JOB_VARIANTS)
        for extra, route in ((" --remote-spin", "host"), (" --remote-route peer --remote-spin", "peer")):
            n0 = len(self.sbatch_calls())
            p = self.sh(self.LINE + extra)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            genv, aenv = self.sbatch_envs()[n0:]
            self.assertEqual((genv["MCL_REMOTE_SPIN"], aenv["MCL_REMOTE_SPIN"]), ("1", "1"))
            self.assertEqual(genv.get("MCL_REMOTE_ROUTE"), "peer" if route == "peer" else None)
            gpu = self.sbatch_calls()[n0]
            self.assertEqual("--gpus=2" in gpu, route == "peer")
        n0 = len(self.sbatch_calls())
        p = self.sh(self.LINE + " --remote-route peer --remote-spin --dry-run")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--gpus=2", p.stdout)
        self.assertIn("--job-name=mcl-remote-peer", p.stdout)
        self.assertIn("MCL_REMOTE_ROUTE=peer", p.stdout)
        self.assertIn("MCL_REMOTE_SPIN=1", p.stdout)
        self.assertIn("MCL_REMOTE_PGRID=%s" % GRID, p.stdout)
        self.assertEqual(len(self.sbatch_calls()), n0)
        host_dry = self.sh(self.LINE + " --dry-run")
        self.assertNotIn("--gpus", host_dry.stdout)

    def test_refusals(self):
        self.smoke4("700")
        for line, why in ((self.LINE + " --remote-route cuda", "--remote-route must be host or peer"),
                          (self.LINE + " --remote-route", "--remote-route needs a value"),
                          (RUN + " --only chase --smoke-passed 700 --host-size 64KiB --remote-route peer", "only go with --only remote"),
                          (RUN + " --only chase --smoke-passed 700 --host-size 64KiB --remote-spin", "only go with --only remote")):
            p = self.sh(line)
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn(why, p.stderr, line)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh(self.LINE, MCL_REMOTE_ROUTE="peer", MCL_REMOTE_SPIN="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        for e in self.sbatch_envs():
            self.assertNotIn("MCL_REMOTE_ROUTE", e)
            self.assertNotIn("MCL_REMOTE_SPIN", e)
        self.assertNotIn("--gpus", self.sbatch_calls()[0])

    def test_the_peer_route_needs_its_own_smoke_pass(self):
        self.smoke4("701", peer=False)
        p = self.sh(self.LINE.replace("700", "701"))
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        n = len(self.sbatch_calls())
        p = self.sh(self.LINE.replace("700", "701") + " --remote-route peer")
        self.assertEqual(p.returncode, 3, p.stderr + p.stdout)
        self.assertEqual(len(self.sbatch_calls()), n)
        self.assertIn("remote_peer", p.stdout + p.stderr)

    def test_the_smoke_job_runs_the_four_steps(self):
        with open(os.path.join(SLURM, "smoke.sbatch")) as f:
            text = f.read()
        steps = [x for x in text.replace("\\\n", " ").splitlines() if "mcl_optional remote" in x]
        self.assertEqual(len(steps), 4)
        self.assertEqual(sum("--slow-route peer" in x for x in steps), 2)
        self.assertEqual(sum("--spin" in x for x in steps), 2)
        self.assertTrue(all("--loopback" in x for x in steps))
        tags = [x.split("--run-tag")[1].split()[0] for x in steps]
        self.assertEqual(len(set(tags)), 4)
        start = text.index('if [ "${MCL_SMOKE_REMOTE:-0}" = 1 ]')
        end = text.index("\nfi", start)
        self.assertEqual(text[start:end].count("mcl_optional remote"), 4)


class TestProductionLikePeerRuns(PeerBase):
    def variant(self, b, nu, gpu_job, aud_job, smoke, peer=True, spin=False):
        rv = os.path.join(self.exp, "remote-rendezvous", "j%s-b%d-nu%d.json" % (gpu_job, b, nu))
        os.makedirs(os.path.dirname(rv), exist_ok=True)
        sfx = ("-peer" if peer else "") + ("-spin" if spin else "")
        cmd = PROD + ["--line-bytes", str(b), "--fanout", str(nu), "--listen", "127.0.0.1:0", "--rendezvous-file", rv,
                      "--run-tag", "b%d-nu%d%s" % (b, nu, sfx), "--out-root", self.exp]
        if peer:
            cmd += PEER
        if spin:
            cmd += ["--spin"]
        job = subprocess.Popen([helpers.gpu_python(), "-m"] + cmd, cwd=self.code, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True, env=self.env_for(gpu_job, smoke))
        aud_env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "MCL_"))}
        aud_env.update(SLURM_JOB_ID=aud_job, SLURM_CLUSTER_NAME="fakecluster")
        aud = subprocess.run([sys.executable, os.path.join(self.code, "pi", "auditor.py"), "--rendezvous", rv,
                              "--out-dir", self.exp, "--nonce-seed", str(int(gpu_job) * 16 + nu), "--schedule-seed", "7",
                              "--tag", "b%d-nu%d%s" % (b, nu, "-spin" if spin else ""), "--pings", "40", "--pings-after", "10",
                              "--ping-gap-ms", "0.2", "--p-grid", "0,0.3,0.5", "--blocks-per-p", "2",
                              "--challenges-per-block", "3", "--gap-ms", "0.2", "--connect-timeout-s", "120"]
                             + (["--spin"] if spin else []),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=aud_env, timeout=300)
        out, err = job.communicate(timeout=300)
        self.assertEqual(aud.returncode, 0, aud.stderr + aud.stdout)
        self.assertEqual(job.returncode, 0, err[-2000:] + out[-1000:])

    def evid(self, *args):
        return subprocess.run([sys.executable, "-m", "mcl.evidence", "--out-root", self.exp] + list(args), cwd=self.code,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))

    def all_peer_variants(self, spin_on=((64, 8), (128, 64))):
        self.smoke4("800")
        for b in (64, 128):
            for nu in (64, 8):
                self.variant(b, nu, "801", "802", "800", peer=True, spin=(b, nu) in spin_on)
        for x in os.listdir(self.exp):
            if x.startswith("auditor-") and "loopback" not in x:
                mp = os.path.join(self.exp, x, "meta.json")
                m = json.load(open(mp))
                m["same_node_as_job"] = False
                json.dump(m, open(mp, "w"))

    def test_evidence_collect_files_and_the_report(self):
        self.all_peer_variants()
        p = self.evid("--job-name", "remote_peer", "--job", "801", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.count("OK remote"), 4, p.stdout)
        self.assertEqual(p.stdout.count("slow_route=peer"), 4, p.stdout)
        p = self.evid("--job-name", "remote_auditor", "--job", "802", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.count("OK auditor"), 4, p.stdout)
        p = self.evid("--job-name", "remote", "--job", "801", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(p.stdout.count("PROBLEM remote"), 4, p.stdout)
        p = self.evid("--job-files", "--job", "801", "--cluster", "fakecluster")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(sum(1 for x in p.stdout.splitlines() if x.startswith("remote-")), 4)
        pairs = remote_report.find_pairs(self.exp)
        prod = [x for x in pairs if "loopback" not in os.path.basename(x[0])]
        self.assertGreaterEqual(len(prod), 4)
        out = os.path.join(self.base, "report")
        r = subprocess.run([sys.executable, "-m", "mcl.remote_report", "--out-root", self.exp, "--out", out, "--verify", "all"],
                           cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        mds = []
        for x in sorted(os.listdir(out)):
            if x.startswith("pair-"):
                with open(os.path.join(out, x, "remote_report.md")) as f:
                    mds.append(f.read())
        mds = [m for m in mds if "LOOPBACK" not in m]
        self.assertEqual(len(mds), 4)
        self.assertEqual(sum("Slow lines: peer (peer device 1); spin: GPU job on, auditor on" in m for m in mds), 2)
        self.assertEqual(sum("Slow lines: peer (peer device 1); spin: GPU job off, auditor off" in m for m in mds), 2)
        d = [x for x in os.listdir(self.exp) if x.startswith("auditor-") and x.endswith("b64-nu8-spin")]
        self.assertEqual(len(d), 1)
        mp = os.path.join(self.exp, d[0], "meta.json")
        m = json.load(open(mp))
        m["spin"] = False
        json.dump(m, open(mp, "w"))
        p = self.evid("--job-name", "remote_peer", "--job", "801", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("differ", p.stdout)

    def test_host_runs_still_fill_the_host_variants_and_not_the_peer_ones(self):
        self.smoke4("810")
        for b in (64, 128):
            for nu in (64, 8):
                self.variant(b, nu, "811", "812", "810", peer=False, spin=False)
        for x in os.listdir(self.exp):
            if x.startswith("auditor-") and "loopback" not in x:
                mp = os.path.join(self.exp, x, "meta.json")
                m = json.load(open(mp))
                m["same_node_as_job"] = False
                json.dump(m, open(mp, "w"))
        p = self.evid("--job-name", "remote", "--job", "811", "--cluster", "fakecluster", "--smoke-job", "810")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.count("OK remote"), 4, p.stdout)
        p = self.evid("--job-name", "remote_peer", "--job", "811", "--cluster", "fakecluster", "--smoke-job", "810")
        self.assertEqual(p.returncode, 1, p.stdout)
        for x in os.listdir(self.exp):
            if x.startswith("remote-") and "j811" in x:
                mp = os.path.join(self.exp, x, "meta.json")
                m = json.load(open(mp))
                for k in ("slow_route", "peer_device", "spin"):
                    m["args"].pop(k, None)
                m.pop("spin", None)
                m["plan"].pop("spin", None)
                m["session"].pop("spin", None)
                json.dump(m, open(mp, "w"))
        p = self.evid("--job-name", "remote", "--job", "811", "--cluster", "fakecluster", "--smoke-job", "810")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
