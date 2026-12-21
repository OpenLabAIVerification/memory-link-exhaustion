import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import helpers
import test_cpu_placement as placement_tests
import test_cpu_placement_binding as binding_tests
import test_slurm as TS
from test_gpu_paths import CAMPAIGN_ENV, RUN_DIR, SMOKE_STEPS, FakeGpuBase, load, py, run_smoke_job

from mcl import cpu, evidence, runlog

README = os.path.join(helpers.CODE_DIR, "README.md")


def read(path):
    with open(path) as f:
        return f.read()


class TestRestartedSmoke(FakeGpuBase):
    def attempt(self, job, restart=None, skip=(), step_env=None, expect=None, extra=None):
        env = dict(CAMPAIGN_ENV, **(extra or {}))
        if restart is not None:
            env["SLURM_RESTART_COUNT"] = str(restart)
        for s in SMOKE_STEPS:
            if s[0] in skip:
                continue
            p = py(s + ["--run-tag", "smoke"], self.out, job=job,
                   extra_env=dict(env, **(step_env or {}).get(s[0], {})))
            want = (expect or {}).get(s[0], 0)
            if want == "nonzero":
                self.assertNotEqual(p.returncode, 0, (s, p.stdout[-1500:], p.stderr[-1500:]))
            else:
                self.assertEqual(p.returncode, want, (s, p.stdout[-1500:], p.stderr[-1500:]))

    def report(self, job, restart=None):
        env = dict(CAMPAIGN_ENV)
        if restart is not None:
            env["SLURM_RESTART_COUNT"] = str(restart)
        p = py(["mcl.smoke_report", "--job", job], self.out, extra_env=env)
        path = evidence.load_report(self.out, job)[1]
        rep = json.loads(read(path)) if path else None
        return p, rep

    def items(self, rep, kind):
        return [i for i in rep["items"] if i["kind"] == kind]

    def test_the_reproduced_restart_attempt0_fails_pinprobe_attempt1_clean_passes(self):
        self.attempt("800", skip=("mcl.chase", "mcl.latency", "mcl.throughput", "mcl.cpu_route", "mcl.detect"),
                     step_env={"mcl.pinprobe": {"FAKE_PINNED_LIMIT": "1000"}}, expect={"mcl.pinprobe": "nonzero"})
        self.attempt("800", restart=1)
        p, rep = self.report("800", restart=1)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:])
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["attempt"]["selected"], 1)
        self.assertEqual(rep["binding"]["attempt_judged"], 1)
        self.assertEqual(sorted(rep["attempt"]["attempts"]), ["0", "1"])
        self.assertEqual(len(rep["attempt"]["attempts"]["0"]), 2)
        self.assertEqual(sorted(rep["runs"]), sorted(evidence.job_dirs(self.out, "800")))
        for d in rep["attempt"]["attempts"]["0"]:
            self.assertIn(d + "/meta.json", rep["files"])
        self.assertEqual(evidence.report_file_problems(self.out, rep), [])
        notes = [i for i in rep["items"] if i["kind"] == "earlier/pinprobe"]
        self.assertEqual(len(notes), 1, notes)
        self.assertFalse(notes[0]["required"])
        (pin,) = self.items(rep, "pinprobe")
        self.assertEqual(pin["result"], "PASS")
        self.assertIn("-j800-smoke", pin["what"])
        self.assertNotIn(pin["what"], rep["attempt"]["attempts"]["0"])
        g = py(["mcl.gate", "--smoke-passed", "800", "--constraint", "gpu", "--host-size", "64KiB",
                "--cluster", "fakecluster"], self.out)
        self.assertEqual(g.returncode, 0, g.stdout[-2000:])
        self.assertIn("GATE OPEN", g.stdout)
        q = py(["mcl.chase", "--size", "64KiB", "--chains", "2", "--rounds", "1", "--fanout", "1", "--modes", "thread",
                "--reps", "40", "--warmup", "0"], self.out, job="801", extra_env=dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="800"))
        self.assertEqual(q.returncode, 0, q.stderr[-2000:])
        lines, ok = evidence.job_problems(self.out, "smoke", "800", cluster="fakecluster")
        self.assertTrue(ok, lines)

    def test_attempt1_missing_a_step_fails_even_if_attempt0_had_it(self):
        self.attempt("810", step_env={"mcl.pinprobe": {"FAKE_PINNED_LIMIT": "1000"}},
                     expect={"mcl.pinprobe": "nonzero"})
        self.attempt("810", restart=1, skip=("mcl.detect",))
        p, rep = self.report("810", restart=1)
        self.assertEqual(p.returncode, 3, p.stdout[-3000:])
        self.assertEqual(rep["attempt"]["selected"], 1)
        (det,) = self.items(rep, "run/detect")
        self.assertEqual(det["result"], "MISSING")
        self.assertIn("in attempt 1", det["detail"])
        self.assertEqual(rep["verdict"], "FAIL: production jobs must not run")

    def test_attempt1_with_a_failed_check_fails(self):
        self.attempt("820", skip=("mcl.chase", "mcl.latency", "mcl.throughput", "mcl.cpu_route", "mcl.detect"),
                     step_env={"mcl.pinprobe": {"FAKE_PINNED_LIMIT": "1000"}}, expect={"mcl.pinprobe": "nonzero"})
        self.attempt("820", restart=1, step_env={"mcl.chase": {"FAKE_WRONG_CHAINS": "3"}},
                     expect={"mcl.chase": 3})
        p, rep = self.report("820", restart=1)
        self.assertEqual(p.returncode, 3, p.stdout[-3000:])
        self.assertEqual(rep["attempt"]["selected"], 1)
        (ch,) = self.items(rep, "run/chase")
        self.assertEqual(ch["result"], "FLAG")
        self.assertIn("check_failed", ch["detail"])

    def test_a_correctness_failure_in_an_earlier_attempt_fails(self):
        self.attempt("830", skip=("mcl.latency", "mcl.throughput", "mcl.cpu_route", "mcl.detect"),
                     step_env={"mcl.chase": {"FAKE_WRONG_CHAINS": "3"}}, expect={"mcl.chase": 3})
        self.attempt("830", restart=1)
        p, rep = self.report("830", restart=1)
        self.assertEqual(p.returncode, 3, p.stdout[-3000:])
        bad = [i for i in self.items(rep, "attempt") if i["what"] == "earlier attempts"]
        self.assertEqual([i["result"] for i in bad], ["FLAG"])
        self.assertIn("correctness check failed in an earlier attempt", bad[0]["detail"])

    def test_an_unattributable_directory_fails_closed(self):
        self.attempt("840", skip=("mcl.chase", "mcl.latency", "mcl.throughput", "mcl.cpu_route", "mcl.detect"),
                     extra={"SLURM_RESTART_COUNT": "x1"})
        self.attempt("840", restart=1)
        p, rep = self.report("840", restart=1)
        self.assertEqual(p.returncode, 3, p.stdout[-3000:])
        att = [i for i in self.items(rep, "attempt") if i["what"] == "attempt 1"]
        self.assertEqual([i["result"] for i in att], ["FLAG"])
        self.assertIn("not attributable", att[0]["detail"])
        self.assertEqual(len(rep["attempt"]["unattributed"]), 2)

    def test_incompatible_code_across_attempts_fails_closed(self):
        self.attempt("850", skip=("mcl.chase", "mcl.latency", "mcl.throughput", "mcl.cpu_route", "mcl.detect"))
        self.attempt("850", restart=1)
        (d,) = [x for x in self.runs() if os.path.basename(x).startswith("selfcheck-")
                and load(x)[0]["host"]["env"].get("SLURM_RESTART_COUNT") is None]
        path = os.path.join(d, "meta.json")
        meta = json.loads(read(path))
        meta["code_tree_sha256"] = "0" * 64
        with open(path, "w") as f:
            json.dump(meta, f)
        p, rep = self.report("850", restart=1)
        self.assertEqual(p.returncode, 3, p.stdout[-3000:])
        (code,) = self.items(rep, "binding/code")
        self.assertEqual(code["result"], "FLAG")

    def test_control_an_unrestarted_smoke_is_attempt_0(self):
        self.attempt("860")
        p, rep = self.report("860")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:])
        self.assertEqual(rep["format"], 4)
        self.assertEqual(rep["attempt"]["selected"], 0)
        self.assertEqual(rep["attempt"]["earlier_not_judged"], [])
        self.assertEqual([i["result"] for i in self.items(rep, "attempt")], ["PASS", "PASS"])
        self.assertIn("attempt 0 judged", p.stdout)

    def test_control_only_a_completed_selfcheck_left_by_attempt_0(self):
        self.attempt("870", skip=("mcl.pinprobe", "mcl.chase", "mcl.latency", "mcl.throughput", "mcl.cpu_route",
                                  "mcl.detect"))
        self.attempt("870", restart=1)
        p, rep = self.report("870", restart=1)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:])
        self.assertEqual(rep["attempt"]["selected"], 1)


FAKE_WORKER = r"""import os, sys, time
# a stand-in for mcl_cpu that never stops writing (its output is always pending); FAKE_WORKER_MODE=badline starts
# with a line the reader cannot parse
if os.environ.get("FAKE_WORKER_MODE") == "badline":
    sys.stdout.write("check,not-a-config-index\n")
sys.stdout.write("# threads=2\n")
sys.stdout.flush()
i = 0
while True:
    sys.stdout.write("final,0,%d,00\n" % i)
    i += 1
    if i % 200 == 0:
        sys.stdout.flush()
        time.sleep(0.001)
"""

DRIVER = r"""import os, signal, subprocess, sys
from mcl import cpu, runlog
mode, exe, pidfile = sys.argv[1:4]
signal.signal(signal.SIGTERM, runlog._sigterm)         # as RunContext installs it
real = subprocess.Popen


class Recorded(real):
    def __init__(self, *a, **k):
        real.__init__(self, *a, **k)
        with open(pidfile + ".tmp", "w") as f:
            f.write(str(self.pid))
        os.rename(pidfile + ".tmp", pidfile)


subprocess.Popen = Recorded
seen = [0]


def on_row(r):
    seen[0] += 1
    if mode == "term-on-row" and seen[0] == 1:
        os.kill(os.getpid(), signal.SIGTERM)            # TERM to this (Python) process alone, output pending


try:
    cpu.run(exe, 1024, 8, 1, [(16, 1, 1, 1)], threads=2, reps=5000, on_row=on_row)
    print("RETURNED")
except SystemExit as e:
    print("SYSTEMEXIT %s rows %d" % (e.code, seen[0]), flush=True)
    raise
"""


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class TestCpuReaderCleanup(unittest.TestCase):
    WAIT = 25

    @classmethod
    def setUpClass(cls):
        cls.exe, _ = cpu.build(build_root=os.path.join(helpers.build_dir(), "records-cpu"))
        cls.dir = tempfile.mkdtemp(prefix="cpu-reader-", dir=helpers.build_dir())
        fake = os.path.join(cls.dir, "fake_worker.py")
        with open(fake, "w") as f:
            f.write(FAKE_WORKER)
        cls.fake = os.path.join(cls.dir, "fake_worker")
        with open(cls.fake, "w") as f:
            f.write("#!/bin/sh\nexec '%s' '%s' \"$@\"\n" % (sys.executable, fake))
        os.chmod(cls.fake, 0o755)
        cls.driver = os.path.join(cls.dir, "driver.py")
        with open(cls.driver, "w") as f:
            f.write(DRIVER)

    def tracked(self):
        got = []
        real = subprocess.Popen

        class Tracked(real):
            def __init__(self, *a, **k):
                real.__init__(self, *a, **k)
                got.append(self)
        subprocess.Popen = Tracked
        return got, real

    def cleanup(self, got):
        for p in got:
            if p.poll() is None:
                p.kill()
                p.wait()

    def assertStopped(self, p, threads_before):
        self.assertIsNotNone(p.returncode, "the worker was not reaped")
        self.assertIsNotNone(p.poll())
        self.assertTrue(p.stdout.closed and p.stderr.closed, "pipes left open")
        extra = [t for t in threading.enumerate() if t not in threads_before]
        self.assertEqual(extra, [], "a reader thread is still alive")

    def test_callback_failure_with_output_pending(self):
        before = threading.enumerate()
        got, real = self.tracked()
        boom = RuntimeError("on_row failed (e.g. results.csv: no space left)")

        def on_row(r):
            raise boom
        try:
            t0 = time.time()
            with self.assertRaises(RuntimeError) as cm:
                cpu.run(self.exe, 1024, 8, 1, [(16, 1, 1, 1)], threads=2, reps=5000, on_row=on_row)
            took = time.time() - t0
            self.assertIs(cm.exception, boom)
            (p,) = got
            self.assertStopped(p, before)
            self.assertLess(took, 2 * cpu.STOP_WAIT + 5)
        finally:
            subprocess.Popen = real
            self.cleanup(got)

    def test_parse_error_with_output_pending(self):
        before = threading.enumerate()
        got, real = self.tracked()
        os.environ["FAKE_WORKER_MODE"] = "badline"
        try:
            t0 = time.time()
            with self.assertRaises(ValueError):
                cpu.run(self.fake, 1024, 8, 1, [(16, 1, 1, 1)], threads=2, reps=1)
            (p,) = got
            self.assertStopped(p, before)
            self.assertLess(time.time() - t0, 2 * 5.0 + 5)
        finally:
            subprocess.Popen = real
            os.environ.pop("FAKE_WORKER_MODE", None)
            self.cleanup(got)

    def drive(self, mode, exe, term_after=None):
        pidfile = os.path.join(self.dir, "%s.pid" % self._testMethodName)
        if os.path.exists(pidfile):
            os.remove(pidfile)
        env = dict(os.environ, PYTHONPATH=RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
        t0 = time.time()
        q = subprocess.Popen([sys.executable, self.driver, mode, exe, pidfile], cwd=RUN_DIR, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                             start_new_session=True)
        try:
            if term_after is not None:
                while not os.path.exists(pidfile) and time.time() - t0 < self.WAIT:
                    time.sleep(0.01)
                time.sleep(term_after)
                os.kill(q.pid, signal.SIGTERM)
            try:
                out, err = q.communicate(timeout=self.WAIT)
            except subprocess.TimeoutExpired:
                os.killpg(q.pid, signal.SIGKILL)
                out, err = q.communicate()
                self.fail("the reader did not end within %d s (worker and reader waiting on each other)" % self.WAIT)
            took = time.time() - t0
            time.sleep(0.2)
            self.assertFalse(group_alive(q.pid), "a process of the reader's group (the C worker) is still alive")
            return q.returncode, out, err, took
        finally:
            if group_alive(q.pid):
                os.killpg(q.pid, signal.SIGKILL)

    def test_parent_only_term_on_a_row_with_output_pending(self):
        rc, out, err, took = self.drive("term-on-row", self.exe)
        self.assertEqual(rc, 128 + signal.SIGTERM, out + err[-2000:])
        self.assertIn("SYSTEMEXIT 143", out)
        self.assertLess(took, 2 * 5.0 + 5)

    def test_parent_only_term_while_blocked_reading(self):
        rc, out, err, took = self.drive("plain", self.fake, term_after=0.3)
        self.assertEqual(rc, 128 + signal.SIGTERM, out + err[-2000:])
        self.assertLess(took, 2 * 5.0 + 5)

    def test_cpu_route_term_to_the_python_process_keeps_its_rows(self):
        out_root = os.path.join(helpers.build_dir(), "cpu-reader-route")
        env = dict(os.environ, PYTHONPATH=RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
        for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB"):
            env.pop(k, None)
        q = subprocess.Popen([sys.executable, "-m", "mcl.cpu_route", "--size", "64KiB", "--chains", "16", "--rounds",
                              "1", "--fanout", "1", "--groups", "1", "--threads", "2", "--reps", "100000",
                              "--warmup", "0", "--out-root", out_root], cwd=RUN_DIR, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                             start_new_session=True)
        try:
            t0 = time.time()
            res = None
            while time.time() - t0 < self.WAIT:
                ds = [os.path.join(out_root, d) for d in os.listdir(out_root)] if os.path.isdir(out_root) else []
                ds = [d for d in ds if os.path.basename(d).startswith("cpu_route-")]
                if ds and os.path.exists(os.path.join(ds[0], "results.csv")):
                    with open(os.path.join(ds[0], "results.csv")) as f:
                        if len(f.read().splitlines()) >= 3:
                            res = ds[0]
                            break
                time.sleep(0.01)
            self.assertIsNotNone(res, "no rows within %d s" % self.WAIT)
            os.kill(q.pid, signal.SIGTERM)
            t1 = time.time()
            try:
                out, err = q.communicate(timeout=self.WAIT)
            except subprocess.TimeoutExpired:
                os.killpg(q.pid, signal.SIGKILL)
                q.communicate()
                self.fail("cpu_route did not end within %d s of the TERM" % self.WAIT)
            self.assertLess(time.time() - t1, 2 * 5.0 + 5)
            self.assertEqual(q.returncode, 143, err[-2000:])
            time.sleep(0.2)
            self.assertFalse(group_alive(q.pid), "the C worker outlived its reader")
            meta, rows = load(res)
            self.assertEqual(meta["status"], "failed")
            self.assertGreaterEqual(len(rows), 1)
            self.assertLess(len(rows), 100000)
        finally:
            if group_alive(q.pid):
                os.killpg(q.pid, signal.SIGKILL)

    def test_control_normal_run_unchanged(self):
        before = threading.enumerate()
        got, real = self.tracked()
        seen = []
        try:
            out = cpu.run(self.exe, 1024, 8, 1, [(16, 1, 1, 1)], threads=2, reps=20, warmup=1,
                          check=True, dump_finals=True, on_row=seen.append)
        finally:
            subprocess.Popen = real
            self.cleanup(got)
        self.assertEqual(out["returncode"], 0)
        self.assertEqual(len(out["rows"]), 21)
        self.assertEqual(seen, out["rows"])
        self.assertEqual(len(out["finals"][0]), 16)
        ok, _ = cpu.verify(out, [(16, 1, 1, 1)], 1024, 8, 1)
        self.assertTrue(ok)
        (p,) = got
        self.assertStopped(p, before)


def record_sbatch(job, numa="near"):
    root = tempfile.mkdtemp(prefix="recorder-%s-" % job, dir=helpers.build_dir())
    slurm = os.path.join(root, "code", "measure-cost-law", "slurm")
    os.makedirs(slurm)
    log = os.path.join(root, "calls.log")
    with open(os.path.join(slurm, "common.sh"), "w") as f:
        f.write('mcl() { echo "$*" >> "%s"; }\nmcl_finish() { :; }\nMCL_NUMA_NODE=%s\nMCL_HOST_SIZE=60GiB\n' % (log, numa))
    p = subprocess.run(["bash", os.path.join(helpers.CODE_DIR, "slurm", job + ".sbatch")],
                       env=dict(os.environ, MCL_ROOT=root), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    assert p.returncode == 0, p.stderr
    with open(log) as f:
        return [l.split() for l in f.read().splitlines()]


THR_GPU = ["--concurrency", "1,40", "--target-reads", "100", "--max-rounds", "20", "--reps", "3", "--warmup", "0"]
THR_CPU = ["--cpu-groups", "1", "--cpu-threads", "2", "--cpu-target-reads", "200", "--max-rounds", "20", "--reps", "3",
           "--warmup", "0"]


class TestThroughputSplit(FakeGpuBase):
    def test_the_job_runs_both_halves_at_each_width(self):
        calls = record_sbatch("throughput")
        self.assertEqual(len(calls), 6, calls)
        for b in ("64", "128", "256"):
            mine = [c for c in calls if c[c.index("--line-bytes") + 1] == b]
            routes = sorted(c[c.index("--routes") + 1] for c in mine)
            self.assertEqual(routes, ["cpu", "hbm,host,peer"], (b, mine))
            for c in mine:
                self.assertEqual(c[0], "throughput")
                self.assertEqual(c[c.index("--numa-node") + 1], "near")
                self.assertEqual(c[c.index("--sizes") + 1], "60GiB")
        want = sorted(json.dumps(v, sort_keys=True) for v in evidence.JOB_VARIANTS["throughput"])
        got = sorted(json.dumps(("throughput", {"line_bytes": int(c[c.index("--line-bytes") + 1]),
                                                "routes": c[c.index("--routes") + 1].split(",")}), sort_keys=True)
                     for c in calls)
        self.assertEqual(got, want)
        self.assertIn("#SBATCH --time=02:15:00\n", read(os.path.join(helpers.CODE_DIR, "slurm", "throughput.sbatch")))

    def half(self, b, routes, job="711"):
        extra = {"cpu": THR_CPU, "hbm,host,peer": THR_GPU}.get(routes, THR_GPU + THR_CPU)
        p = py(["mcl.throughput", "--routes", routes, "--numa-node", "none", "--line-bytes", str(b), "--sizes",
                "64KiB"] + extra, self.out, job=job, extra_env=dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="710"))
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])

    def test_a_missing_half_leaves_the_job_incomplete(self):
        self.ok(run_smoke_job(self, self.out, "710"))
        for b in (64, 128, 256):
            self.half(b, "hbm,host,peer")
            self.half(b, "cpu")
        lines, ok = evidence.job_problems(self.out, "throughput", "711", cluster="fakecluster", smoke_job="710")
        self.assertTrue(ok, lines)
        self.assertEqual(len([l for l in lines if l.startswith("OK throughput")]), 6, lines)
        (d,) = [x for x in self.runs() if "-j711" in x and load(x)[0]["args"]["routes"] == ["cpu"]
                and load(x)[0]["args"]["line_bytes"] == 128]
        aside = os.path.join(helpers.build_dir(), "aside-%s" % self._testMethodName)
        shutil.move(d, aside)
        lines, ok = evidence.job_problems(self.out, "throughput", "711", cluster="fakecluster", smoke_job="710")
        self.assertFalse(ok, lines)
        self.assertIn("PROBLEM throughput line_bytes=128 routes=['cpu']: no complete run directory (0 found)", lines)
        self.half(128, "hbm,host,peer,cpu")
        lines, ok = evidence.job_problems(self.out, "throughput", "711", cluster="fakecluster", smoke_job="710")
        self.assertFalse(ok, lines)
        shutil.move(aside, d)
        (g,) = [x for x in self.runs() if "-j711" in x and load(x)[0]["args"]["routes"] == ["hbm", "host", "peer"]
                and load(x)[0]["args"]["line_bytes"] == 256]
        shutil.move(g, aside + "-gpu")
        lines, ok = evidence.job_problems(self.out, "throughput", "711", cluster="fakecluster", smoke_job="710")
        self.assertFalse(ok, lines)
        self.assertIn("PROBLEM throughput line_bytes=256 routes=['hbm', 'host', 'peer']: no complete run directory "
                      "(0 found)", lines)


class TestPlacement(binding_tests.BlockTermLauncher):
    GPU = ["mcl.throughput", "--routes", "hbm,host,peer", "--numa-node", "near", "--sizes", "64KiB"] + THR_GPU
    CPU = ["mcl.throughput", "--routes", "cpu", "--numa-node", "near", "--sizes", "64KiB", "--cpu-groups", "1",
           "--cpu-target-reads", "200", "--max-rounds", "20", "--reps", "1", "--warmup", "0"]

    def test_gpu_half_records_verified_binding(self):
        p = py(self.GPU, self.out, extra_env=self.env)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        (d,) = self.runs()
        meta, _ = load(d)
        n = meta["numa"]
        self.assertIs(n["numa_bound"], True)
        self.assertIs(n["binding_verified"], True)
        self.assertEqual((n["target_node"], n["bind_cpus"]), (1, "4-5"))
        (h,) = [r["host_numa"] for r in meta["regions"] if r["route"] == "host"]
        self.assertEqual((h["placement"], h["target_node"]), ("bound", 1))

    def test_gpu_half_refuses_as_before(self):
        p = py(self.GPU, self.out, extra_env=dict(self.env, MCL_NUMACTL=os.path.join(self.root, "nope", "numactl")))
        self.assertEqual(p.returncode, 7, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertEqual(self.runs(), [])
        self.assertIn("NOT MEASURED", p.stderr)

    def test_cpu_half_keeps_the_jobs_mask(self):
        p = py(self.CPU, self.out, extra_env=self.env)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertIs(meta["numa"]["numa_bound"], False)
        self.assertIs(meta["numa"]["program_binds"], False)
        self.assertEqual(meta["cpu_placement"]["allowed_cpus"], "2-5")
        self.assertEqual(meta["plan"]["cpu_threads"], 4)
        self.assertEqual(self.calls(), [])
        self.assertEqual({r["route"] for r in rows}, {"cpu"})


NODES = ("NodeName=gpu-server Arch=x86_64 CoresPerSocket=56 CPUAlloc=0 CPUEfctv=224 CPUTot=224 CPULoad=0.50 "
         "AvailableFeatures=gpu,gpu-b ActiveFeatures=gpu,gpu-b Gres=gpu:8 OS=Linux 5.15.0 #1 SMP RealMemory=2000000 "
         "Sockets=2 Boards=1 State=IDLE ThreadsPerCore=2 Partitions=part-a")


class TestSubmitWholeServer(TS.SlurmTestBase):
    CPU_JOBS = ("throughput", "cpu_route_64", "cpu_route_128", "cpu_route_256")

    def would_run(self, p):
        return [l for l in p.stdout.splitlines() if l.startswith("would run: ")]

    def job(self, line):
        return re.search(r"/(\w+)\.sbatch", line).group(1)

    def test_dry_run_without_exclusive_is_unchanged(self):
        log = os.path.join(self.base, "scontrol.log")
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run", FAKE_SCONTROL_LOG=log)
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = self.would_run(p)
        self.assertEqual(len(lines), len(TS.JOBS))
        for l in lines:
            self.assertNotIn("--exclusive", l)
            self.assertNotIn("--cpus-per-task", l)
        self.assertFalse(os.path.exists(log) and "node" in read(log))

    def test_dry_run_with_exclusive_asks_the_cpu_jobs_for_the_whole_node(self):
        log = os.path.join(self.base, "scontrol.log")
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run --exclusive", FAKE_SCONTROL_LOG=log)
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = self.would_run(p)
        self.assertEqual([self.job(l) for l in lines], list(TS.JOBS))
        for l in lines:
            self.assertIn("--exclusive", l)
            if self.job(l) in self.CPU_JOBS:
                self.assertIn(" --exclusive --cpus-per-task=224 ", l)
            else:
                self.assertNotIn("--cpus-per-task", l)
        self.assertIn("show node", read(log))
        self.assertIn("cpu-route jobs: --cpus-per-task=224", p.stdout)
        self.assertIn("node gpu-server: CPUs=224", p.stdout)

    def test_submission_with_exclusive_records_the_request(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --exclusive")
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.sbatch_calls()
        self.assertEqual(len(calls), len(TS.JOBS))
        for c in calls:
            j = self.job(c)
            self.assertEqual("--cpus-per-task=224" in c, j in self.CPU_JOBS, c)
        (m,) = self.manifests()
        text = read(m)
        self.assertIn("# cpu-route jobs (throughput, cpu_route_*): --cpus-per-task=224 (--exclusive;", text)
        self.assertIn("exclusive=--exclusive", text)
        self.assertIn("cluster=fakecluster", text)

    def test_nodes_with_different_counts_or_none_or_no_record_are_refused(self):
        other = NODES.replace("gpu-server", "gpu-server-1").replace("CPUEfctv=224", "CPUEfctv=192")
        for nodes, want in ((NODES + "\\n" + other, "do not all have the same schedulable CPU count"),
                            (NODES.replace("gpu,gpu-b", "a100,gpu-b"), "lists the feature gpu"),
                            (NODES.replace("CPUEfctv=224 ", "").replace("CPUTot=224", "CPUTot=224 CoreSpecCount=2"),
                             "no usable schedulable CPU count")):
            for dry in ("", " --dry-run"):
                with self.subTest(want=want, dry=dry):
                    p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --exclusive" + dry, FAKE_NODES=nodes)
                    self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                    self.assertIn(want, p.stderr)
                    self.assertIn("nothing submitted", p.stderr)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --exclusive", FAKE_SCONTROL_NODE_FAIL="1")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("scontrol -o show node failed", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])
        a100 = NODES.replace("gpu-server", "a100-0").replace("gpu,gpu-b", "a100").replace("224", "128")
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --exclusive --dry-run",
                    FAKE_NODES=NODES.replace("CPUEfctv=224 ", "") + "\\n" + a100)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--cpus-per-task=224", p.stdout)

    def test_exclusive_through_the_reuse_gate(self):
        self.smoke_evidence("555")
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --exclusive --only "throughput chase cpu_route" '
                    '--smoke-passed 555 --host-size 64KiB')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("GATE OPEN", p.stdout)
        calls = self.sbatch_calls()
        self.assertEqual([self.job(c) for c in calls], ["throughput", "chase", "cpu_route_64", "cpu_route_128",
                                                        "cpu_route_256"])
        for c in calls:
            self.assertIn("--exclusive", c)
            self.assertEqual("--cpus-per-task=224" in c, self.job(c) != "chase")

    def test_smoke_only_exclusive_needs_no_node_record(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --exclusive --only smoke", FAKE_SCONTROL_NODE_FAIL="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        (c,) = self.sbatch_calls()
        self.assertIn("--exclusive", c)
        self.assertNotIn("--cpus-per-task", c)


def mock_cpu_sysfs(sysfs, online="0-7", sockets=((0, "0-1,4-5"), (1, "2-3,6-7")), smt=((0, 4), (1, 5), (2, 6), (3, 7))):
    root = os.path.join(sysfs, "devices", "system", "cpu")
    os.makedirs(os.path.join(root, "smt"), exist_ok=True)
    with open(os.path.join(root, "online"), "w") as f:
        f.write(online + "\n")
    with open(os.path.join(root, "smt", "active"), "w") as f:
        f.write("1\n")
    from mcl import numa
    sock_of = {c: s for s, cl in sockets for c in numa.parse_cpulist(cl)}
    sib_of = {c: core for core in smt for c in core}
    for c in numa.parse_cpulist(online):
        t = os.path.join(root, "cpu%d" % c, "topology")
        os.makedirs(t, exist_ok=True)
        with open(os.path.join(t, "physical_package_id"), "w") as f:
            f.write("%d\n" % sock_of[c])
        with open(os.path.join(t, "thread_siblings_list"), "w") as f:
            f.write(",".join(str(x) for x in sib_of[c]) + "\n")


CPU_ROUTE = ["mcl.cpu_route", "--size", "64KiB", "--chains", "8", "--rounds", "2", "--fanout", "2", "--groups", "1",
             "--reps", "1", "--warmup", "0"]


class TestBatchCoverage(FakeGpuBase):
    def setUp(self):
        FakeGpuBase.setUp(self)
        self.t = tempfile.TemporaryDirectory()
        self.sysfs, self.proc = placement_tests.mock_machine(self.t.name, nodes=((0, "0-1,4-5"), (1, "2-3,6-7")))
        mock_cpu_sysfs(self.sysfs)
        self.env = {"MCL_SYSFS_ROOT": self.sysfs, "MCL_PROC_ROOT": self.proc}

    def tearDown(self):
        self.t.cleanup()

    def run_cpu(self, mask, threads, out=None, prog=CPU_ROUTE):
        out = out or self.out
        p = py(prog + ["--threads" if prog is CPU_ROUTE else "--cpu-threads", str(threads)], out,
               extra_env=dict(self.env, MCL_TEST_ALLOWED_CPUS=mask))
        self.ok(p)
        (d,) = [x for x in self.runs(out)]
        meta, _ = load(d)
        with open(os.path.join(d, "summary.csv")) as f:
            summary = list(csv.DictReader(f))
        return p, meta["cpu_placement"], summary

    def test_full_mask_is_whole_server(self):
        p, pl, summary = self.run_cpu("0-7", 8)
        self.assertEqual(pl["coverage"], "whole-server", pl)
        self.assertEqual(pl["node_online_cpu_count"], 8)
        self.assertEqual({s: (v["allowed"], v["online"]) for s, v in pl["sockets"].items()},
                         {"0": (4, 4), "1": (4, 4)})
        self.assertEqual((pl["threads_per_core"], pl["cores"], pl["cores_fully_allowed"]), (2, 4, 4))
        self.assertEqual((pl["workers"], pl["mempolicy"]), (8, "default"))
        self.assertIn("first touch", pl["region_placement"])
        self.assertTrue(pl["scope"].startswith("CPU placement whole-server ("), pl["scope"])
        self.assertTrue(summary and all(r["scope"] == pl["scope"] for r in summary))
        self.assertIn("cpu placement: whole-server", p.stdout)

    def test_one_socket_is_partial_and_still_measures(self):
        p, pl, summary = self.run_cpu("2-3,6-7", 4)
        self.assertEqual(pl["coverage"], "partial", pl)
        self.assertEqual({s: (v["allowed"], v["online"]) for s, v in pl["sockets"].items()},
                         {"0": (0, 4), "1": (4, 4)})
        self.assertIn("4 of the node's 8 online logical CPUs", pl["coverage_reason"])
        self.assertTrue(pl["scope"].startswith("CPU placement partial ("), pl["scope"])
        self.assertNotIn("whole-server", pl["scope"])
        self.assertTrue(summary and all(r["scope"].startswith("CPU placement partial") for r in summary))
        self.assertIn("cpu placement: partial", p.stdout)

    def test_fewer_workers_than_cpus_is_partial(self):
        _, pl, _ = self.run_cpu("0-7", 2)
        self.assertEqual(pl["coverage"], "partial", pl)
        self.assertIn("2 workers", pl["coverage_reason"])

    def test_split_cores_are_recorded(self):
        _, pl, _ = self.run_cpu("0-3", 4)
        self.assertEqual(pl["coverage"], "partial")
        self.assertEqual((pl["cores_fully_allowed"], pl["cores_partly_allowed"]), (0, 4))

    def test_unreadable_node_topology_is_never_whole_server(self):
        shutil.rmtree(os.path.join(self.sysfs, "devices", "system", "cpu"))
        _, pl, summary = self.run_cpu("0-7", 8)
        self.assertEqual(pl["coverage"], "unknown", pl)
        self.assertTrue(all(r["scope"].startswith("CPU placement unknown") for r in summary))

    def test_throughput_cpu_half_is_marked_too(self):
        prog = ["mcl.throughput", "--routes", "cpu", "--sizes", "64KiB", "--cpu-groups", "1", "--cpu-target-reads",
                "200", "--max-rounds", "20", "--reps", "1", "--warmup", "0"]
        p = py(prog + ["--cpu-threads", "4"], self.out, extra_env=dict(self.env, MCL_TEST_ALLOWED_CPUS="2-3,6-7"))
        self.ok(p)
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertEqual(meta["cpu_placement"]["coverage"], "partial")
        with open(os.path.join(d, "summary.csv")) as f:
            rows = [r for r in csv.DictReader(f) if r["route"] == "cpu"]
        self.assertTrue(rows and all(r["scope"].startswith("CPU placement partial") for r in rows))
        self.assertIn("cpu placement: partial", p.stdout)

    def test_unit_rule(self):
        cov = cpu.coverage(list(range(8)), 8, prefix=None, sysfs=self.sysfs)
        self.assertEqual(cov["coverage"], "whole-server")
        cov = cpu.coverage(list(range(8)), 8, prefix="numactl --interleave=all", sysfs=self.sysfs)
        self.assertEqual(cov["coverage"], "unknown")
        cov = cpu.coverage(None, 8, sysfs=self.sysfs)
        self.assertEqual(cov["coverage"], "unknown")

    def test_dry_run_plans_at_224_cpus(self):
        p = py(["mcl.cpu_route", "--size", "60GiB", "--line-bytes", "256", "--threads", "224", "--dry-run"], self.out)
        self.ok(p)
        p = py(["mcl.throughput", "--routes", "cpu", "--sizes", "60GiB", "--line-bytes", "256", "--cpu-threads", "224",
                "--dry-run"], self.out)
        self.ok(p)
        self.assertIn('"cpu_threads": 224', p.stdout)


class TestDocs(unittest.TestCase):
    def setUp(self):
        self.text = re.sub(r"\s+", " ", read(README))

    def has(self, s, yes=True):
        self.assertEqual(s in self.text, yes, "README %s %r" % ("lacks" if yes else "still has", s))

    def test_numa_mode_recorded_in_the_allowlisted_environment(self):
        self.assertIn("MCL_NUMA_NODE", runlog.ENV_ALLOWLIST)
        self.assertEqual(runlog.recorded_env({"MCL_NUMA_NODE": "near", "OTHER": "x"}), {"MCL_NUMA_NODE": "near"})


class TestNumaModeInRuns(FakeGpuBase):
    def test_a_run_records_the_campaigns_numa_mode(self):
        p = py(["mcl.cpu_route", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "2", "--groups", "1",
                "--threads", "2", "--reps", "1", "--warmup", "0"], self.out, extra_env={"MCL_NUMA_NODE": "near"})
        self.ok(p)
        (d,) = self.runs()
        self.assertEqual(load(d)[0]["host"]["env"].get("MCL_NUMA_NODE"), "near")


class TestRejectedLaunchMean(FakeGpuBase):
    LAT = ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--warm-reads", "2", "--reps", "1"]

    def launches(self, d):
        with open(os.path.join(d, "launches.csv")) as f:
            return list(csv.DictReader(f))

    def test_no_mean_step_on_a_rejected_launch(self):
        p = py(self.LAT, self.out, extra_env={"FAKE_LAT_BAD": "gt0:host"})
        self.assertEqual(p.returncode, 5, p.stdout[-1500:] + p.stderr[-1500:])
        (d,) = self.runs()
        host = [r for r in self.launches(d) if r["route"] == "host"]
        self.assertTrue(host)
        for r in host:
            self.assertEqual(r["timer_ok"], "0")
            self.assertEqual(r["mean_ns_per_step"], "", r)
            self.assertEqual(r["ns_per_cycle"], "")
            self.assertEqual(r["gt_ns"], "0")
            self.assertIn("globaltimer delta 0", r["timer_reject_reason"])
        for r in self.launches(d):
            if r["route"] != "host":
                self.assertGreater(float(r["mean_ns_per_step"]), 0)

    def test_control_accepted_launches(self):
        self.ok(py(self.LAT, self.out))
        (d,) = self.runs()
        for r in self.launches(d):
            self.assertEqual(r["timer_ok"], "1")
            self.assertGreater(float(r["mean_ns_per_step"]), 0)


if __name__ == "__main__":
    unittest.main()
