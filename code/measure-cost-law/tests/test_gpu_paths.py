import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest

import helpers

RUN_DIR = helpers.run_dir()
FAKE = os.path.join(RUN_DIR, "tests", "fakegpu")


FAKE_SMI = r"""#!/bin/sh
# fake nvidia-smi for tests: logs its arguments, answers queries with "fake".
echo "$*" >> "$FAKE_SMI_LOG"
echo "fake"
"""

CAMPAIGN_ENV = {"SLURM_CLUSTER_NAME": "fakecluster", "MCL_CONSTRAINT": "gpu", "MCL_HOST_SIZE": "64KiB"}

BINDERS = ("mcl.detect", "mcl.latency", "mcl.throughput")


def py(args, out_root, job=None, path_prefix=None, extra_env=None, popen=False):
    if args and args[0] in BINDERS and "--numa-node" not in args and "MCL_NUMACTL" not in (extra_env or {}):
        args = list(args) + ["--numa-node", "none"]
    env = dict(os.environ)
    env["PYTHONPATH"] = FAKE + os.pathsep + RUN_DIR
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if path_prefix:
        env["PATH"] = path_prefix + os.pathsep + env["PATH"]
    for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB", "MCL_HOST_SIZE", "MCL_CONSTRAINT", "SLURM_CLUSTER_NAME"):
        env.pop(k, None)
    env.update(extra_env or {})
    if job:
        env["SLURM_JOB_ID"] = job
    cmd = [helpers.gpu_python(), "-m"] + args + ["--out-root", out_root]
    if popen:
        return subprocess.Popen(cmd, cwd=RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True, env=env)
    return subprocess.run(cmd, cwd=RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, env=env)


def edit_csv(path, fn):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(r for r in (fn(r) for r in rows) if r is not None)


def load(d):
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    rows = []
    if os.path.exists(os.path.join(d, "results.csv")):
        with open(os.path.join(d, "results.csv")) as f:
            rows = list(csv.DictReader(f))
    return meta, rows


def fake_smi_dir():
    bindir = os.path.join(helpers.build_dir(), "fake-smi-bin")
    os.makedirs(bindir, exist_ok=True)
    smi = os.path.join(bindir, "nvidia-smi")
    if not os.path.exists(smi):
        with open(smi, "w") as f:
            f.write(FAKE_SMI)
        os.chmod(smi, 0o755)
    return bindir


SMALL_CHASE = ["mcl.chase", "--size", "64KiB", "--chains", "2", "--rounds", "1", "--fanout", "1",
               "--modes", "thread", "--reps", "1", "--warmup", "0"]

SMOKE_STEPS = [
    ["mcl.selfcheck", "--size", "32KiB", "--chains", "3", "--rounds", "2", "--fanouts", "1,5,33,64"],
    ["mcl.pinprobe", "--size", "64KiB"],
    ["mcl.chase", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "1,8",
     "--reps", "2", "--warmup", "1", "--check-cpu"],
    ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--reps", "1"],
    ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "1,40", "--target-reads", "100",
     "--max-rounds", "20", "--cpu-groups", "1", "--cpu-threads", "2", "--cpu-target-reads", "200",
     "--reps", "1", "--warmup", "0"],
    ["mcl.cpu_route", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "2",
     "--groups", "1", "--threads", "2", "--reps", "1", "--warmup", "0"],
    ["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8",
     "--p", "0,0.3", "--reps", "2", "--warmup", "0"],
]


def run_smoke_job(test, out, job, extra_env=None, skip=(), report=True, replace=None, step_env=None):
    env = dict(CAMPAIGN_ENV)
    env.update(extra_env or {})
    for s in SMOKE_STEPS:
        if s[0] in skip:
            continue
        s = (replace or {}).get(s[0], s)
        p = py(s + ["--run-tag", "smoke"], out, job=job, extra_env=dict(env, **(step_env or {}).get(s[0], {})))
        test.assertEqual(p.returncode, 0, (s, p.stdout[-2000:], p.stderr[-2000:]))
    if report:
        return py(["mcl.smoke_report", "--job", job], out, extra_env=env)
    return None


class FakeGpuBase(unittest.TestCase):
    def setUp(self):
        self.out = os.path.join(helpers.build_dir(), "fake-%s" % self._testMethodName)

    def runs(self, out=None):
        out = out or self.out
        if not os.path.isdir(out):
            return []
        return sorted(os.path.join(out, d) for d in os.listdir(out)
                      if os.path.isdir(os.path.join(out, d)) and d != "nonce-ranges")

    def ok(self, p):
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])


class TestProgramsWithFakeCupy(FakeGpuBase):
    def test_chase_two_timings(self):
        p = py(["mcl.chase", "--size", "64KiB", "--chains", "3,40", "--rounds", "2", "--fanout", "1,9",
                "--reps", "2", "--warmup", "1", "--check-cpu"], self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(meta["coverage"]["missing"], [])
        self.assertEqual(len(rows), 8 * 3 * 2)
        self.assertTrue(all(c["cpu_agrees"] for k, c in meta["checks"].items()))
        deps = meta["deps"]
        self.assertEqual(deps["packages"]["numpy"]["module_version"], "fake-0")
        self.assertIn("fakegpu", deps["packages"]["cupy-cuda12x"]["module_file"])
        self.assertFalse(deps["ok"])
        from mcl import spec
        base = meta["nonce_range"]["base"]
        self.assertEqual(len({r["nonce_index"] for r in rows}), len(rows))
        for r in rows:
            ni = int(r["nonce_index"])
            self.assertEqual(ni, base + int(r["launch"]))
            nv = spec.nonce(1, ni)
            ans, _ = spec.challenge(1, 1024, 8, nv, int(r["chains"]), int(r["rounds"]), int(r["fanout"]))
            self.assertEqual(r["answer"], "%016x" % ans)
            if r["timing"] == "service":
                self.assertGreater(float(r["device_service_ms"]), float(r["chain_ms"]))
                self.assertEqual(r["hold_ok"], "1")
                self.assertEqual(r["host_response_ms"], "")
                self.assertGreaterEqual(float(r["held_us"]), 2000.0)
            else:
                self.assertEqual(r["timing"], "response")
                self.assertGreater(float(r["host_response_ms"]), 0.0)
                self.assertEqual(r["device_service_ms"], "")
            for c in ("sm_mhz_before", "temp_c_before", "power_w_before", "clock_reasons_before"):
                self.assertIn(c, r)
        self.assertNotIn("tau_ms", rows[0])
        with open(os.path.join(d, "summary.csv")) as f:
            summ = list(csv.DictReader(f))
        self.assertEqual({s["value"] for s in summ}, {"device_service_ms", "host_response_ms", "chain_ms"})
        dev = [s for s in summ if s["value"] == "device_service_ms"]
        self.assertTrue(dev and all(s["per_round_spread"] == "not measured" for s in dev))
        self.assertTrue(all(s["n_hold_failures_excluded"] == "0" for s in dev))
        self.assertTrue(all(s["n"] == "2" for s in summ))
        self.assertEqual(meta["clock_policy"]["mode"], "observe only")
        for f in ("summary.csv", "stdout.log", "stderr.log"):
            self.assertTrue(os.path.exists(os.path.join(d, f)))

    def test_hold_failures_are_excluded_and_make_the_run_incomplete(self):
        p = py(SMALL_CHASE, self.out, extra_env={"FAKE_HOLD_FAIL": "1"})
        self.assertEqual(p.returncode, 5, p.stderr[-2000:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "incomplete")
        self.assertTrue(meta["checks_ok"])
        serv = [r for r in rows if r["timing"] == "service"]
        self.assertTrue(serv and all(r["hold_ok"] == "0" for r in serv))
        self.assertTrue(any(m.endswith("/service") for m in meta["coverage"]["missing"]))
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        self.assertTrue(os.path.exists(os.path.join(d, "summary-withheld.json")))
        from mcl import chase
        summ = [{k: str(v) for k, v in s.items()} for s in chase.write_summary(d)]
        self.assertFalse([s for s in summ if s["value"] in ("device_service_ms", "chain_ms")])
        self.assertTrue([s for s in summ if s["value"] == "host_response_ms"])

    def test_latency(self):
        p = py(["mcl.latency", "--sizes", "64KiB,128KiB", "--reads", "50", "--warm-reads", "5", "--reps", "2"],
               self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(len(rows), 3 * 2 * 2 * 50)
        self.assertTrue(os.path.exists(os.path.join(d, "tslow.csv")))
        with open(os.path.join(d, "launches.csv")) as f:
            launches = list(csv.DictReader(f))
        self.assertEqual(len(launches), 12)
        self.assertEqual(sum(int(r["ref_checked"]) for r in launches), 6)
        self.assertIn("temp_c_before", launches[0])

    def test_latency_clip_to(self):
        p = py(["mcl.latency", "--sizes", "64KiB,1MiB,128KiB", "--clip-to", "128KiB", "--reads", "5",
                "--warm-reads", "0", "--reps", "1", "--dry-run"], self.out)
        self.ok(p)
        self.assertIn('"sizes_dropped_by_clip_to": [\n    1048576', p.stdout)

    def test_throughput_gpu_and_cpu(self):
        p = py(["mcl.throughput", "--sizes", "64KiB", "--concurrency", "1,40", "--target-reads", "100",
                "--max-rounds", "20", "--cpu-groups", "1,2", "--cpu-threads", "2", "--cpu-target-reads", "200",
                "--reps", "1", "--warmup", "1"], self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertTrue(meta["checks_ok"])
        self.assertEqual({r["route"] for r in rows}, {"hbm", "host", "peer", "cpu"})
        self.assertEqual(len({r["nonce_index"] for r in rows}), len(rows))
        self.assertEqual(sorted(int(r["launch"]) for r in rows), list(range(len(rows))))
        gpu = [r for r in rows if r["route"] != "cpu"]
        self.assertTrue(all("chase kernel" in r["rate_interval"] for r in gpu))
        self.assertTrue(all(r["timing"] == "service" and r["hold_ok"] == "1" for r in gpu))
        self.assertTrue(all(r["offered_parallelism"] == str(int(r["chains"]) * int(r["fanout"])) for r in gpu))
        cpu = [r for r in rows if r["route"] == "cpu"]
        self.assertTrue(all(float(r["host_response_ms"]) >= float(r["cpu_seconds"]) * 1e3 - 2e-6 for r in cpu))
        self.assertTrue(os.path.exists(os.path.join(d, "best_observed.csv")))

    def test_detect(self):
        p = py(["mcl.detect", "--size", "64KiB", "--chains", "5", "--rounds", "2", "--fanout", "33",
                "--p", "0,0.1,0.3", "--reps", "3", "--warmup", "1"], self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertTrue(meta["checks_ok"])
        self.assertTrue(meta["checks"]["answer_independent_of_p"])
        self.assertEqual(len(rows), 3 * 4 * 2)
        by_p = {}
        for r in rows:
            by_p.setdefault(r["p"], []).append(int(r["slow_reads_total"]))
        self.assertEqual(set(by_p["0"]), {0})
        self.assertGreater(sum(by_p["0.3"]), sum(by_p["0.1"]))
        self.assertEqual(meta["realised_slow_lines"]["0"]["slow_lines"], 0)
        with open(os.path.join(d, "summary.csv")) as f:
            summ = list(csv.DictReader(f))
        self.assertEqual({s["value"] for s in summ}, {"device_service_ms", "host_response_ms", "chain_ms"})
        self.assertTrue(all(s["auc_vs_p0"] for s in summ if s["value"] != "chain_ms"))

    def test_requested_route_that_cannot_run_is_incomplete(self):
        p = py(["mcl.latency", "--routes", "peer", "--peer-device", "2", "--sizes", "64KiB", "--reads", "1",
                "--warm-reads", "0", "--reps", "1"], self.out)
        self.assertEqual(p.returncode, 5, p.stderr[-2000:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "incomplete")
        self.assertEqual(rows, [])
        self.assertEqual(meta["coverage"]["missing"], ["peer/64KiB"])
        with open(os.path.join(d, "stdout.log")) as f:
            self.assertIn("finished: incomplete", f.read())
        for args in (["mcl.throughput", "--sizes", "64KiB", "--concurrency", "1", "--target-reads", "10",
                      "--max-rounds", "10", "--routes", "hbm,peer", "--reps", "1", "--warmup", "0"],
                     ["mcl.selfcheck", "--size", "32KiB", "--chains", "3", "--rounds", "1", "--fanouts", "1"]):
            out = self.out + "-" + args[0]
            p = py(args, out, extra_env={"FAKE_N_DEVICES": "1"})
            self.assertEqual(p.returncode, 5, (args[0], p.stderr[-2000:]))
            (d,) = self.runs(out)
            meta, _ = load(d)
            self.assertEqual(meta["status"], "incomplete")
            self.assertTrue(any("peer" in m for m in meta["coverage"]["missing"]))

    def test_backend_limits_checked_before_running(self):
        for args in (["mcl.throughput", "--routes", "cpu", "--sizes", "64KiB", "--cpu-threads", "1",
                      "--cpu-groups", ",".join(str(g) for g in range(1, 258))],
                     ["mcl.throughput", "--routes", "cpu", "--sizes", "64KiB", "--cpu-threads", "1",
                      "--cpu-groups", "4096", "--fanout", "4096"],
                     ["mcl.cpu_route", "--size", "1MiB", "--groups", "4096", "--fanout", "65536",
                      "--chains", "1"]):
            p = py(args, self.out)
            self.assertNotEqual(p.returncode, 0, args)
            self.assertNotIn("Traceback", p.stderr, args)
            self.assertTrue("configurations" in p.stderr or "scratch" in p.stderr, p.stderr)
            self.assertFalse(os.path.exists(self.out), args)

    def test_fake_enforces_stream_ordering(self):
        script = os.path.join(helpers.build_dir(), "stream_probe.py")
        with open(script, "w") as f:
            f.write("import cupy as cp\n"
                    "from mcl import gpu as G\n"
                    "s = cp.cuda.Stream(non_blocking=True)\n"
                    "a = cp.zeros(4, dtype=cp.uint64)\n"
                    "fn = G.Gpu(0).functions(8, False)['mcl_answer']\n"
                    "try:\n"
                    "    with s:\n"
                    "        fn((1,), (32,), (a, cp.uint32(4), a))\n"
                    "    print('NOT CAUGHT')\n"
                    "except AssertionError as e:\n"
                    "    print('CAUGHT', e)\n"
                    "g = G.Gpu(0)\n"
                    "ch = G.Chaser(g, 8, 'thread', 3)\n"
                    "print('CHASER OK', ch.finals_host())\n")
        env = dict(os.environ, PYTHONPATH=FAKE + os.pathsep + RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([helpers.gpu_python(), script], cwd=RUN_DIR, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, env=env)
        self.ok(p)
        self.assertIn("CAUGHT", p.stdout)
        self.assertNotIn("NOT CAUGHT", p.stdout)
        self.assertIn("CHASER OK [0, 0, 0]", p.stdout)

    def test_hold_kernel_reads_no_host_memory(self):
        import inspect
        from mcl import gpu as G
        src = inspect.getsource(G.Chaser.run)
        self.assertIn('self.fns["mcl_hold"]', src)
        self.assertNotIn("set_flag", src)
        self.assertNotIn("dflag", src)
        with open(os.path.join(helpers.CODE_DIR, "mcl", "kernels.cu")) as f:
            k = f.read()
        hold = k[k.index("void mcl_hold("):k.index("}", k.index("out[2] = how;"))]
        self.assertNotIn("volatile", hold)
        self.assertIn("u64 hold_ns, u64 cycle_cap, u64* out", hold)

    def test_pinned_memory_one_slot_per_gpu_and_all_freed(self):
        cases = {
            "chase": ["mcl.chase", "--size", "64KiB", "--chains", "2,5", "--rounds", "1", "--fanout", "1",
                      "--modes", "thread,warp", "--reps", "1", "--warmup", "0"],
            "detect": ["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "1", "--fanout", "2",
                       "--p", "0,0.3", "--reps", "1", "--warmup", "0"],
            "throughput": ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "1,4", "--target-reads", "10",
                           "--max-rounds", "10", "--routes", "hbm,host", "--reps", "1", "--warmup", "0"],
            "latency": ["mcl.latency", "--sizes", "64KiB", "--reads", "5", "--warm-reads", "0", "--reps", "1"],
        }
        for name, args in cases.items():
            out = self.out + "-" + name
            rep = os.path.join(helpers.build_dir(), "alloc-%s-%s.json" % (self._testMethodName, name))
            p = py(args, out, extra_env={"FAKE_ALLOC_REPORT": rep})
            self.ok(p)
            with open(rep) as f:
                bal = json.load(f)
            self.assertEqual(bal["live_bytes"], [], name)
            self.assertEqual(bal["allocated"], bal["freed"], name)
            (d,) = self.runs(out)
            meta, _ = load(d)
            self.assertEqual(meta["pinned_host_memory"]["0"]["live"], 0, name)
            if name == "chase":
                self.assertEqual(bal["allocated"], 1)

    def test_sigterm_frees_pinned_memory_and_records_failure(self):
        rep = os.path.join(helpers.build_dir(), "alloc-sigterm.json")
        args = ["mcl.chase", "--size", "64KiB", "--chains", "2", "--rounds", "1", "--fanout", "1",
                "--modes", "thread", "--reps", "200", "--warmup", "0"]
        proc = py(args, self.out, extra_env={"FAKE_KERNEL_SLEEP_S": "0.2", "FAKE_ALLOC_REPORT": rep}, popen=True)
        deadline = time.time() + 60
        started = False
        while time.time() < deadline and proc.poll() is None:
            ds = self.runs()
            res = os.path.join(ds[0], "results.csv") if ds else None
            if res and os.path.exists(res):
                with open(res) as f:
                    if len(f.readlines()) >= 3:
                        started = True
                        break
            time.sleep(0.1)
        self.assertTrue(started, "the run did not start measuring")
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 128 + signal.SIGTERM, err[-2000:])
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["pinned_host_memory"]["0"]["live"], 0)
        with open(rep) as f:
            self.assertEqual(json.load(f)["live_bytes"], [])

    def test_credentials_never_saved(self):
        marker = "MCL-NONSECRET-TEST-MARKER-7f3a9c"
        env = {"SLURM_JWT": marker, "SLURM_AUTH_TOKEN_FAKE": marker + "-2",
               "SLURM_SOMETHING_NEW": marker + "-3", "MCL_TEST_PASSWORD": marker + "-4",
               "SLURM_JOB_PARTITION": "part-a", "SLURM_CLUSTER_NAME": "fakecluster"}
        p = py(SMALL_CHASE, self.out, job="9001", extra_env=env)
        self.ok(p)
        p = py(["mcl.smoke_report", "--job", "9001", "--programs", "chase"], self.out, extra_env=env)
        hits = []
        for dirpath, _, files in os.walk(self.out):
            for fn in files:
                with open(os.path.join(dirpath, fn), "rb") as f:
                    if marker.encode() in f.read():
                        hits.append(os.path.join(dirpath, fn))
        self.assertEqual(hits, [])
        (d,) = self.runs()
        meta, _ = load(d)
        saved = meta["host"]["env"]
        self.assertEqual(saved.get("SLURM_JOB_ID"), "9001")
        self.assertEqual(saved.get("SLURM_JOB_PARTITION"), "part-a")
        self.assertNotIn("SLURM_JWT", saved)
        self.assertNotIn("SLURM_SOMETHING_NEW", saved)

    def test_clocks_only_observed_no_lock_option(self):
        bindir = fake_smi_dir()
        log = os.path.join(bindir, "log-%s" % self._testMethodName)
        p = py(SMALL_CHASE, self.out, path_prefix=bindir, extra_env={"FAKE_SMI_LOG": log})
        self.ok(p)
        with open(log) as f:
            calls = f.read()
        for bad in ("-lgc", "-rgc", "-lmc", "-rmc", "-ac", "-rac", "-pl", "-pm", "--lock", "-r "):
            self.assertNotIn(bad, calls)
        self.assertNotIn("-i 0 ", calls)
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertEqual(meta["clock_policy"]["mode"], "observe only")
        self.assertNotIn("clock_lock", meta)
        for opt in (["--lock-clocks", "try"], ["--lock-sm-mhz", "1980"]):
            q = py(SMALL_CHASE + opt, self.out + "-opt")
            self.assertEqual(q.returncode, 2, opt)
            self.assertIn("unrecognized arguments", q.stderr)
        self.assertFalse(os.path.exists(self.out + "-opt"))
        for sub in ("mcl", "slurm"):
            for fn in os.listdir(os.path.join(helpers.CODE_DIR, sub)):
                if not os.path.isfile(os.path.join(helpers.CODE_DIR, sub, fn)) or fn.endswith(".pyc"):
                    continue
                with open(os.path.join(helpers.CODE_DIR, sub, fn)) as f:
                    text = f.read()
                for bad in ('"-lgc"', '"-rgc"', '"-ac"', '"-pl"', "-lgc ", "-rgc ", "lock_clocks"):
                    self.assertNotIn(bad, text, (sub, fn))

    def test_pinprobe_and_allocation_failure(self):
        p = py(["mcl.pinprobe", "--size", "64KiB"], self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertTrue(meta["pinned_ok"])
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(meta["region"]["bytes"], 65536)
        out2 = self.out + "-fail"
        p = py(["mcl.pinprobe", "--size", "64KiB"], out2, extra_env={"FAKE_PINNED_LIMIT": "1000"})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--host-size", p.stderr)
        (d,) = self.runs(out2)
        meta, _ = load(d)
        self.assertEqual(meta["status"], "failed")
        fail = meta["host_alloc_failures"][0]
        self.assertEqual(fail["requested_bytes"], 65536)
        self.assertIn("rlimit_memlock", fail)


class TestSmokeGate(FakeGpuBase):
    def report(self, job, n=None):
        name = "smoke-report-j%s%s.json" % (job, "" if n is None else "-%d" % n)
        with open(os.path.join(self.out, name)) as f:
            return json.load(f)

    def test_complete_job_passes_and_binds(self):
        p = run_smoke_job(self, self.out, "777")
        self.ok(p)
        self.assertIn("smoke gate: PASS", p.stdout)
        rep = self.report("777")
        self.assertEqual(rep["format"], 4)
        self.assertTrue(any(k.endswith("/launches.csv") for k in rep["files"]))
        self.assertTrue(rep["full"])
        self.assertFalse(rep["fatal"])
        self.assertEqual(len(rep["runs"]), 7)
        self.assertTrue(all(i["result"] == "PASS" for i in rep["items"] if i["required"]))
        b = rep["binding"]
        self.assertEqual((b["cluster"], b["constraint"], b["pinned_bytes_probed"]), ("fakecluster", "gpu", 65536))
        from mcl import evidence
        self.assertEqual({i["kind"] for i in rep["items"] if i["required"]} - {"run", "stop/job-wide"},
                         set(evidence.REQUIRED_KINDS))
        gate = ["mcl.gate", "--smoke-passed", "777", "--constraint", "gpu", "--host-size", "64KiB",
                "--cluster", "fakecluster"]
        q = py(gate, self.out)
        self.ok(q)
        self.assertIn("GATE OPEN", q.stdout)
        for i, val, why in ((6, "128KiB", "host size"), (8, "othercluster", "cluster"),
                            (4, "h200", "constraint"), (8, "", "unknown")):
            args = list(gate)
            args[i] = val
            q = py(args, self.out)
            self.assertEqual(q.returncode, 3, (val, q.stdout))
            self.assertIn("GATE CLOSED", q.stdout)
            self.assertIn(why, q.stdout)
        q = py(["mcl.smoke_report", "--job", "777"], self.out, extra_env=CAMPAIGN_ENV)
        self.ok(q)
        self.assertTrue(os.path.exists(os.path.join(self.out, "smoke-report-j777-2.json")))
        shutil.rmtree([d for d in self.runs() if os.path.basename(d).startswith("detect-")][0])
        q = py(gate, self.out)
        self.assertEqual(q.returncode, 3)
        self.assertIn("evidence now", q.stdout)

    def test_production_job_refuses_more_pinned_memory_than_probed(self):
        p = run_smoke_job(self, self.out, "880")
        self.ok(p)
        prod = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="880")
        before = set(self.runs())
        args = ["mcl.detect", "--chains", "3", "--rounds", "1", "--fanout", "2", "--p", "0,0.3",
                "--reps", "80", "--warmup", "0"]
        q = py(args + ["--size", "128KiB"], self.out, job="881", extra_env=prod)
        self.assertEqual(q.returncode, 6, q.stderr[-1500:])
        self.assertIn("pinprobe allocated only 65536 bytes", q.stderr)
        self.assertEqual(set(self.runs()), before)
        for prog_args in (["mcl.latency", "--sizes", "64KiB,128KiB", "--reads", "2", "--warm-reads", "0", "--reps", "1"],
                          ["mcl.throughput", "--sizes", "128KiB", "--routes", "host", "--concurrency", "1",
                           "--target-reads", "8", "--max-rounds", "8", "--reps", "1", "--warmup", "0"]):
            q = py(prog_args, self.out, job="881", extra_env=prod)
            self.assertEqual(q.returncode, 6, prog_args)
        q = py(args + ["--size", "64KiB"], self.out, job="881", extra_env=prod)
        self.ok(q)
        (d,) = set(self.runs()) - before
        meta, _ = load(d)
        self.assertEqual(meta["campaign"]["smoke_job"], "880")
        self.assertEqual(meta["campaign"]["pinned_bytes_probed"], 65536)
        for env in (dict(prod, MCL_SMOKE_JOB="999"), dict(prod, MCL_CONSTRAINT="h200"),
                    dict(prod, SLURM_CLUSTER_NAME="other")):
            q = py(args + ["--size", "64KiB"], self.out, job="882", extra_env=env)
            self.assertEqual(q.returncode, 6, env)
        path = os.path.join(self.out, "smoke-report-j880.json")
        rep = self.report("880")
        rep["binding"]["code_tree_sha256"] = "0" * 64
        os.rename(path, path + ".orig")
        with open(path, "w") as f:
            json.dump(rep, f)
        q = py(args + ["--size", "64KiB"], self.out, job="883", extra_env=prod)
        self.assertEqual(q.returncode, 6)
        self.assertIn("code changed", q.stderr)

    def test_probe_smaller_than_campaign_host_size_fails_the_gate(self):
        p = run_smoke_job(self, self.out, "890", extra_env={"MCL_HOST_SIZE": "128KiB"})
        self.assertEqual(p.returncode, 3)
        self.assertIn("FLAG    required pinprobe", p.stdout)

    def test_missing_program_fails(self):
        p = run_smoke_job(self, self.out, "778", skip=("mcl.detect",))
        self.assertEqual(p.returncode, 3)
        self.assertIn("MISSING", p.stdout)
        q = py(["mcl.gate", "--smoke-passed", "778", "--constraint", "gpu", "--host-size", "64KiB",
                "--cluster", "fakecluster"], self.out)
        self.assertEqual(q.returncode, 3)
        self.assertIn("GATE CLOSED", q.stdout)

    def test_flagged_expectation_fails(self):
        p = run_smoke_job(self, self.out, "779", extra_env={"FAKE_LAT_HOST_CYCLES": "100"})
        self.assertEqual(p.returncode, 3)
        self.assertIn("FLAG    required latency/host", p.stdout)
        self.assertEqual(len([d for d in os.listdir(self.out) if d.endswith("-j779-smoke")]), 7)

    def _tamper_and_report(self, job, prog, fn):
        run_smoke_job(self, self.out, job, report=False)
        (d,) = [x for x in self.runs() if os.path.basename(x).startswith(prog + "-") and ("-j%s-" % job) in x]
        fn(d)
        return py(["mcl.smoke_report", "--job", job], self.out, extra_env=CAMPAIGN_ENV)

    def test_absent_evidence_is_never_a_pass(self):
        def drop_checks_ok(d):
            m, _ = load(d)
            del m["checks_ok"]
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(m, f)

        def header_only(d):
            path = os.path.join(d, "results.csv")
            with open(path) as f:
                head = f.readline()
            with open(path, "w") as f:
                f.write(head)

        def remove_results(d):
            os.remove(os.path.join(d, "results.csv"))

        def blank_hbm_rate(d):
            edit_csv(os.path.join(d, "results.csv"),
                     lambda r: dict(r, logical_lines_per_s="") if r["route"] == "hbm" else r)

        def remove_launches(d):
            os.remove(os.path.join(d, "launches.csv"))

        cases = [("801", "chase", drop_checks_ok, "checks_ok=None"),
                 ("802", "chase", header_only, "results.csv has no data row"),
                 ("803", "detect", remove_results, "results.csv missing"),
                 ("804", "throughput", blank_hbm_rate, "MISSING required throughput/hbm"),
                 ("807", "latency", remove_launches, "launches.csv missing")]
        for job, prog, fn, expect in cases:
            p = self._tamper_and_report(job, prog, fn)
            self.assertEqual(p.returncode, 3, (job, p.stdout[-1500:]))
            self.assertIn(expect, p.stdout, job)
            q = py(["mcl.gate", "--smoke-passed", job, "--constraint", "gpu", "--host-size", "64KiB",
                    "--cluster", "fakecluster"], self.out)
            self.assertEqual(q.returncode, 3, job)

    def test_diagnostic_or_old_report_never_authorises(self):
        run_smoke_job(self, self.out, "805", report=False)
        p = py(["mcl.smoke_report", "--job", "805", "--programs", "chase"], self.out, extra_env=CAMPAIGN_ENV)
        self.assertEqual(p.returncode, 3)
        self.assertIn("DIAGNOSTIC", p.stdout)
        q = py(["mcl.gate", "--smoke-passed", "805", "--constraint", "gpu", "--host-size", "64KiB",
                "--cluster", "fakecluster"], self.out)
        self.assertEqual(q.returncode, 3)
        self.assertIn("diagnostic report", q.stdout)
        with open(os.path.join(self.out, "smoke-report-j805-2.json"), "w") as f:
            json.dump({"fatal": False, "verdict": "PASS", "runs": [os.path.basename(self.runs()[0])]}, f)
        q = py(["mcl.gate", "--smoke-passed", "805", "--constraint", "gpu", "--host-size", "64KiB",
                "--cluster", "fakecluster"], self.out)
        self.assertEqual(q.returncode, 3)
        self.assertIn("report format None", q.stdout)
        q = py(["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "1", "--fanout", "2",
                "--p", "0", "--reps", "1", "--warmup", "0"], self.out, job="806",
               extra_env=dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="805"))
        self.assertEqual(q.returncode, 6)

    GATE = ["mcl.gate", "--constraint", "gpu", "--host-size", "64KiB", "--cluster", "fakecluster",
            "--smoke-passed"]

    def run_dir(self, job, prog):
        (d,) = [x for x in self.runs() if os.path.basename(x).startswith(prog + "-") and ("-j%s-" % job) in x]
        return d

    def test_raw_rows_judged_and_files_bound_by_digest(self):
        self.ok(run_smoke_job(self, self.out, "820"))
        self.ok(py(self.GATE + ["820"], self.out))
        edit_csv(os.path.join(self.run_dir("820", "throughput"), "best_observed.csv"),
                 lambda r: dict(r, best_observed_median_logical_bytes_per_s=""))
        self.ok(py(self.GATE + ["820"], self.out))
        lat = self.run_dir("820", "latency")
        seen = []

        def keep_one_peer(r):
            if r["route"] != "peer":
                return r
            seen.append(r)
            return r if len(seen) == 1 else None
        edit_csv(os.path.join(lat, "results.csv"), keep_one_peer)
        q = py(self.GATE + ["820"], self.out)
        self.assertEqual(q.returncode, 3, q.stdout)
        self.assertIn("results.csv changed since the report", q.stdout)
        self.assertIn("evidence now: required item run/latency not PASS", q.stdout)
        q = py(["mcl.smoke_report", "--job", "820"], self.out, extra_env=CAMPAIGN_ENV)
        self.assertEqual(q.returncode, 3)
        self.assertIn("FLAG    required run/latency", q.stdout)
        self.assertIn("launch 0: 1 read rows in results.csv, n_reads '20'", q.stdout)
        self.assertIn("results.csv differs from what the run recorded: peer/64KiB (0 rows, the run "
                      "recorded 20)", q.stdout)
        q = py(["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "1", "--fanout", "2",
                "--p", "0", "--reps", "1", "--warmup", "0"], self.out, job="821",
               extra_env=dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="820"))
        self.assertEqual(q.returncode, 6)

    def test_meta_change_or_added_run_directory_closes_the_gate(self):
        self.ok(run_smoke_job(self, self.out, "822"))
        mp = os.path.join(self.run_dir("822", "chase"), "meta.json")
        with open(mp, "a") as f:
            f.write(" ")
        q = py(self.GATE + ["822"], self.out)
        self.assertEqual(q.returncode, 3)
        self.assertIn("meta.json changed since the report", q.stdout)
        self.ok(run_smoke_job(self, self.out, "823"))
        p = py(SMALL_CHASE + ["--run-tag", "smoke"], self.out, job="823", extra_env=CAMPAIGN_ENV)
        self.ok(p)
        q = py(self.GATE + ["823"], self.out)
        self.assertEqual(q.returncode, 3)
        self.assertIn("run directories of job 823 changed since the report", q.stdout)

    def test_selfcheck_matrix_and_smoke_profile_required(self):
        small_self = ["mcl.selfcheck", "--size", "32KiB", "--chains", "3", "--rounds", "2", "--fanouts", "1,33"]
        p = run_smoke_job(self, self.out, "824", replace={"mcl.selfcheck": small_self})
        self.assertEqual(p.returncode, 3)
        self.assertIn("FLAG    required selfcheck/matrix", p.stdout)
        no_cpu = [x for x in SMOKE_STEPS[2] if x != "--check-cpu"]
        p = run_smoke_job(self, self.out, "825", replace={"mcl.chase": no_cpu})
        self.assertEqual(p.returncode, 3)
        self.assertIn("chase without --check-cpu", p.stdout)
        one_timing = SMOKE_STEPS[6] + ["--timings", "service"]
        p = run_smoke_job(self, self.out, "826", replace={"mcl.detect": one_timing})
        self.assertEqual(p.returncode, 3)
        self.assertIn("detect without timings response", p.stdout)

    def test_latency_reference_checks_required_per_route_and_size(self):
        no_ref = SMOKE_STEPS[3] + ["--ref-check", "none"]
        p = run_smoke_job(self, self.out, "840", replace={"mcl.latency": no_ref})
        self.assertEqual(p.returncode, 3, p.stdout[-3000:])
        self.assertIn("FLAG    required latency/refcheck", p.stdout)
        self.assertIn("no passed reference check for: ", p.stdout)
        q = py(self.GATE + ["840"], self.out)
        self.assertEqual(q.returncode, 3)
        two = ["mcl.latency", "--sizes", "64KiB,128KiB", "--reads", "20", "--reps", "1"]
        p = run_smoke_job(self, self.out, "841", replace={"mcl.latency": two})
        self.assertEqual(p.returncode, 0, p.stdout[-3000:])
        self.assertIn("PASS    required latency/refcheck", p.stdout)
        self.assertIn("hbm/128KiB", p.stdout)
        self.ok(py(self.GATE + ["841"], self.out))

    def test_binding_comes_from_the_runs_recorded_environment(self):
        p = run_smoke_job(self, self.out, "827", step_env={"mcl.detect": {"MCL_CONSTRAINT": "h200"}})
        self.assertEqual(p.returncode, 3)
        self.assertIn("FLAG    required binding/env", p.stdout)
        run_smoke_job(self, self.out, "828", report=False)
        q = py(["mcl.smoke_report", "--job", "828"], self.out,
               extra_env={"SLURM_CLUSTER_NAME": "elsewhere", "MCL_CONSTRAINT": "h200", "MCL_HOST_SIZE": "1KiB"})
        self.ok(q)
        rep = self.report("828")
        self.assertEqual((rep["binding"]["cluster"], rep["binding"]["constraint"],
                          rep["binding"]["host_size_bytes_planned"]), ("fakecluster", "gpu", 65536))


if __name__ == "__main__":
    unittest.main()
