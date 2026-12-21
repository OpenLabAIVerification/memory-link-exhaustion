import csv
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest

import helpers

from mcl import spec
from pi import auditor as A
from test_gpu_paths import CAMPAIGN_ENV, FakeGpuBase, load, py

SIZE = "64KiB"
LINES = 64 * 1024 // 64
BASE = ["mcl.remote", "--size", SIZE, "--chains", "3", "--rounds", "2", "--fanout", "8", "--p", "0,0.3,0.5",
        "--warmup", "2", "--numa-node", "none"]
LOOP = BASE + ["--loopback", "--loopback-pings", "6", "--loopback-blocks-per-p", "2", "--loopback-challenges", "3"]
AUDITOR = os.path.join(helpers.CODE_DIR, "pi", "auditor.py")


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class TestLoopback(FakeGpuBase):
    def test_loopback_session_through_the_fake_gpu(self):
        p = py(LOOP, self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["program"], "remote")
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(meta["session"]["status"], "ok")
        self.assertEqual(meta["session"]["direction"], "loopback")
        self.assertEqual(meta["session"]["loopback_auditor_exit_status"], 0)
        self.assertTrue(meta["session"]["listening"].startswith("127.0.0.1:"))
        self.assertEqual(meta["coverage"]["missing"], [])
        ad = os.path.join(d, "auditor")
        for fn in ("meta.json", "pings.csv", "challenges.csv", "blocks.csv", "summary.json"):
            self.assertTrue(os.path.isfile(os.path.join(ad, fn)), fn)
        with open(os.path.join(ad, "meta.json")) as f:
            ameta = json.load(f)
        self.assertEqual(ameta["status"], "ok")
        self.assertEqual(ameta["args"]["fanout"], 8)
        achal = rows(os.path.join(ad, "challenges.csv"))
        self.assertEqual(len(res), 18)
        self.assertEqual(len(achal), 18)
        for r in achal:
            ans, _ = spec.challenge(1, LINES, 8, int(r["nonce"], 16), 3, 2, 8)
            self.assertEqual(r["answer"], "%016x" % ans)
        want = ["%016x" % A.nonce_of(1 + 1000003, i) for i in range(18)]
        self.assertEqual([r["nonce"] for r in achal], want)
        self.assertEqual([(r["seq"], r["nonce"], r["answer"], r["block"], r["p"]) for r in res],
                         [(r["seq"], r["nonce"], r["answer"], r["block"], r["p"]) for r in achal])
        self.assertEqual(meta["session"]["per_p"], {"0": 6, "0.3": 6, "0.5": 6})
        self.assertEqual(meta["session"]["planned_per_p"], {"0": 6, "0.3": 6, "0.5": 6})
        self.assertEqual(len(rows(os.path.join(d, "pings.csv"))), 12)
        self.assertEqual(len(rows(os.path.join(d, "blocks.csv"))), 6)
        for ps in ("0", "0.3", "0.5"):
            self.assertTrue(meta["checks"][ps]["ok"])
        self.assertTrue(meta["checks"]["answer_independent_of_p"])
        self.assertTrue(all(m not in {r["nonce"] for r in res} for m in (meta["checks"]["0"]["nonce"],)))
        self.assertIn("nonce_range", meta)

    def test_the_job_does_not_listen_off_loopback_and_binds_only_what_it_was_given(self):
        p = py(BASE + ["--listen", "0.0.0.0:24999"], self.out)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("all interfaces", p.stderr)
        self.assertEqual(self.runs(), [])
        p = py(BASE, self.out)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("exactly one of", p.stderr)
        self.assertEqual(self.runs(), [])

    def test_nobody_connects(self):
        p = py(BASE + ["--listen", "127.0.0.1:0", "--accept-timeout-s", "1.5"], self.out)
        self.assertEqual(p.returncode, 5, p.stderr[-2000:])
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["status"], "incomplete")
        self.assertEqual(res, [])
        self.assertIn("nobody connected", " ".join(meta["session"]["problems"]))

    def test_the_auditor_dies_in_the_middle(self):
        rv = os.path.join(helpers.build_dir(), "rv-%s.json" % self._testMethodName)
        if os.path.exists(rv):
            os.remove(rv)
        job = py(BASE + ["--listen", "127.0.0.1:0", "--rendezvous-file", rv, "--accept-timeout-s", "60"], self.out,
                 popen=True)
        for _ in range(300):
            if os.path.exists(rv):
                break
            time.sleep(0.1)
        aud = subprocess.Popen([sys.executable, AUDITOR, "--rendezvous", rv, "--out-dir", self.out + "-aud",
                                "--nonce-seed", "4", "--schedule-seed", "5", "--pings", "50000", "--ping-gap-ms", "2",
                                "--p-grid", "0,0.3,0.5"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True)
        time.sleep(3)
        aud.kill()
        aud.communicate()
        out, err = job.communicate(timeout=120)
        self.assertEqual(job.returncode, 5, err[-2000:])
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["status"], "incomplete")
        self.assertEqual(meta["session"]["status"], "incomplete")
        self.assertGreater(len(rows(os.path.join(d, "pings.csv"))), 0)
        self.assertEqual(meta["session"]["counts"]["challenges"], 0)

    def test_the_job_connects_to_a_listening_auditor(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        box = {}

        def aud():
            box["code"] = A.main(["--listen", "127.0.0.1:%d" % port, "--out-dir", self.out + "-aud",
                                  "--nonce-seed", "8", "--schedule-seed", "9", "--pings", "4", "--p-grid", "0,0.5",
                                  "--blocks-per-p", "1", "--challenges-per-block", "2", "--ping-gap-ms", "0.1",
                                  "--gap-ms", "0.1", "--connect-timeout-s", "120"])
        t = threading.Thread(target=aud)
        t.start()
        time.sleep(1)
        p = py(BASE + ["--connect", "127.0.0.1:%d" % port], self.out)
        t.join(60)
        self.ok(p)
        self.assertEqual(box["code"], 0)
        (d,) = self.runs()
        meta, res = load(d)
        self.assertEqual(meta["session"]["direction"], "connect")
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(len(res), 4)
        for r in res:
            ans, _ = spec.challenge(1, LINES, 8, int(r["nonce"], 16), 3, 2, 8)
            self.assertEqual(r["answer"], "%016x" % ans)

    def test_a_share_the_job_did_not_check_ends_the_session(self):
        rv = os.path.join(helpers.build_dir(), "rv-%s.json" % self._testMethodName)
        if os.path.exists(rv):
            os.remove(rv)
        job = py(BASE + ["--listen", "127.0.0.1:0", "--rendezvous-file", rv, "--accept-timeout-s", "60"], self.out,
                 popen=True)
        for _ in range(300):
            if os.path.exists(rv):
                break
            time.sleep(0.1)
        aud = subprocess.run([sys.executable, AUDITOR, "--rendezvous", rv, "--out-dir", self.out + "-aud",
                              "--nonce-seed", "4", "--schedule-seed", "5", "--pings", "2", "--p-grid", "0,0.7",
                              "--blocks-per-p", "1", "--challenges-per-block", "1", "--ping-gap-ms", "0.1",
                              "--gap-ms", "0.1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True, timeout=120)
        job.communicate(timeout=120)
        self.assertEqual(aud.returncode, A.EXIT_PROTOCOL)
        self.assertEqual(job.returncode, 5)


class TestCampaignBinding(FakeGpuBase):
    def test_a_production_remote_run_needs_its_smoke_gate(self):
        env = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="12345")
        p = py(LOOP, self.out, extra_env=env)
        self.assertEqual(p.returncode, 6, p.stderr[-1500:])
        self.assertEqual(self.runs(), [])


if __name__ == "__main__":
    unittest.main()
