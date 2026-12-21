import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unittest

import helpers
from test_gpu_paths import CAMPAIGN_ENV, FAKE, RUN_DIR, SMALL_CHASE, SMOKE_STEPS, FakeGpuBase, edit_csv, load, py, \
    run_smoke_job

import importlib

from mcl import cpu_route, evidence, latency, stats, summarize

WITHHELD = "summary-withheld.json"


def support():
    return importlib.import_module("mcl.support")

LAT = ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--warm-reads", "2", "--reps", "1"]


def rows(d, name="results.csv"):
    with open(os.path.join(d, name)) as f:
        return list(csv.DictReader(f))


class TestEligibility(FakeGpuBase):
    def test_check_failed_run_has_no_summary_online_or_offline(self):
        args = ["mcl.detect", "--size", "64KiB", "--chains", "5", "--rounds", "2", "--fanout", "8",
                "--p", "0,0.3", "--reps", "2", "--warmup", "0"]
        p = py(args, self.out, extra_env={"FAKE_WRONG_CHAINS": "5"})
        self.assertEqual(p.returncode, 3, p.stderr[-2000:])
        (d,) = self.runs()
        meta, raw = load(d)
        self.assertEqual(meta["status"], "check_failed")
        self.assertTrue(raw)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        with open(os.path.join(d, WITHHELD)) as f:
            w = json.load(f)
        self.assertTrue(w["withheld"])
        self.assertIn("results.csv", w["raw_files_kept"])
        self.assertTrue(any("status" in x or "check" in x for x in w["problems"]), w["problems"])
        q = subprocess.run([sys.executable, "-m", "mcl.summarize", d], cwd=RUN_DIR, stdout=subprocess.PIPE,
                           universal_newlines=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(q.returncode, 1, q.stdout)
        self.assertIn("WITHHELD", q.stdout)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))

    def test_complete_run_online_equals_offline(self):
        self.ok(py(SMALL_CHASE, self.out))
        (d,) = self.runs()
        self.assertFalse(os.path.exists(os.path.join(d, WITHHELD)))
        with open(os.path.join(d, "summary.csv")) as f:
            online = f.read()
        os.remove(os.path.join(d, "summary.csv"))
        self.assertEqual(summarize.summarize_dir(d), (True, []))
        with open(os.path.join(d, "summary.csv")) as f:
            self.assertEqual(f.read(), online)

    def test_offline_decision_reads_the_final_record(self):
        self.ok(py(SMALL_CHASE, self.out))
        (d,) = self.runs()
        self.assertTrue(os.path.exists(os.path.join(d, "summary.csv")))
        path = os.path.join(d, "meta.json")
        with open(path) as f:
            meta = json.load(f)
        meta["status"] = "incomplete"
        with open(path, "w") as f:
            json.dump(meta, f)
        written, probs = summarize.summarize_dir(d)
        self.assertIs(written, False)
        self.assertTrue(probs)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        self.assertTrue(os.path.exists(os.path.join(d, WITHHELD)))
        self.assertTrue(os.path.exists(os.path.join(d, "results.csv")))


class TestTimerRecords(FakeGpuBase):
    def test_bad_timer_delta_rejects_the_launch(self):
        for kind, why in (("clk0", "clock64 delta"), ("gt0", "globaltimer delta"), ("clkneg", "clock64 delta")):
            with self.subTest(kind=kind):
                out = os.path.join(self.out, kind)
                p = py(LAT, out, extra_env={"FAKE_LAT_BAD": "%s:host" % kind})
                self.assertEqual(p.returncode, 5, p.stderr[-2000:])
                self.assertIn("TIMER RECORD REJECTED host/64KiB", p.stderr)
                (d,) = self.runs(out)
                meta, raw = load(d)
                self.assertEqual(meta["status"], "incomplete")
                self.assertEqual(meta["timer_rejected"]["launches"], 1)
                self.assertEqual(meta["timer_rejected"]["by_label"], {"host/64KiB": 1})
                self.assertIn(why, meta["timer_rejected"]["detail"][0]["reason"])
                self.assertIn("host/64KiB", meta["coverage"]["missing"])
                self.assertNotIn("host/64KiB", meta["coverage"]["rows"])
                launches = {r["route"]: r for r in rows(d, "launches.csv")}
                self.assertEqual(launches["host"]["timer_ok"], "0")
                self.assertIn(why, launches["host"]["timer_reject_reason"])
                self.assertEqual(launches["host"]["ns_per_cycle"], "")
                self.assertEqual(launches["hbm"]["timer_ok"], "1")
                host_rows = [r for r in raw if r["route"] == "host"]
                self.assertEqual(len(host_rows), 20)
                self.assertTrue(all(r["ns"] == "" and r["ns_net"] == "" for r in host_rows))
                self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
                probs = evidence.run_problems(d, "latency")
                self.assertTrue(any("unusable timer record" in x for x in probs), probs)

    def test_summaries_use_only_reads_of_usable_launches(self):
        self.ok(py(LAT, self.out))
        (d,) = self.runs()
        rr, ll = rows(d), rows(d, "launches.csv")
        t, _ = latency.summaries(rr, ll)
        self.assertEqual({r["route"] for r in t}, {"hbm", "host", "peer"})
        bad = [dict(r, clk_cycles="0") if r["route"] == "host" else r for r in ll]
        t2, ts2 = latency.summaries(rr, bad)
        self.assertEqual({r["route"] for r in t2}, {"hbm", "peer"})
        self.assertEqual({r["route"] for r in ts2}, {"peer"})
        self.assertEqual(latency.summaries(rr, [])[0], [])

    def test_rebuilt_evidence_applies_the_writer_rule(self):
        self.ok(py(LAT, self.out))
        (d,) = self.runs()
        self.assertEqual(evidence.run_problems(d, "latency"), [])
        edit_csv(os.path.join(d, "launches.csv"),
                 lambda r: dict(r, gt_ns="0") if r["route"] == "peer" else r)
        probs = evidence.run_problems(d, "latency")
        self.assertTrue(any("unusable timer record" in x for x in probs), probs)
        self.assertTrue(any("differs from what the run recorded" in x for x in probs), probs)

    def test_stats_refuse_non_finite_values(self):
        for bad in (float("nan"), float("inf"), float("-inf"), "nan"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "not finite"):
                    stats.describe([1.0, 2.0, bad])
        self.assertEqual(stats.describe([3, 1, 2])["n"], 3)

    def test_cpu_rows_with_non_finite_times_do_not_count(self):
        good = {"warmup": "0", "seconds": "0.5", "host_response_ms": "500"}
        self.assertTrue(cpu_route.valid_row(good))
        for k in ("seconds", "host_response_ms"):
            for v in ("nan", "inf", "0", "-1", ""):
                self.assertFalse(cpu_route.valid_row(dict(good, **{k: v})), (k, v))
        self.assertFalse(cpu_route.valid_row(dict(good, warmup="1")))

    def test_smoke_gate_fails_on_a_rejected_latency_launch(self):
        env = dict(CAMPAIGN_ENV)
        for s in SMOKE_STEPS:
            e = dict(env, FAKE_LAT_BAD="gt0:peer") if s[0] == "mcl.latency" else env
            p = py(s + ["--run-tag", "smoke"], self.out, job="660", extra_env=e)
            self.assertEqual(p.returncode, 5 if s[0] == "mcl.latency" else 0, (s, p.stderr[-1500:]))
        p = py(["mcl.smoke_report", "--job", "660"], self.out, extra_env=env)
        self.assertNotEqual(p.returncode, 0, p.stdout[-2000:])
        self.assertIn("FAIL: production jobs must not run", p.stdout)


class TestSupport(FakeGpuBase):
    def test_thresholds(self):
        self.assertEqual(support().MAX_LOSS_FRACTION, 0.05)
        self.assertEqual(support().MIN_VALID, {"chase": 40, "detect": 80, "throughput": 3, "cpu_route": 10,
                                             "latency": 10000})
        self.assertEqual(support().needed("chase", 50), 48)
        self.assertEqual(support().needed("chase", 40), 40)
        self.assertEqual(support().needed("detect", 100), 95)
        self.assertEqual(support().needed("throughput", 3), 3)
        self.assertEqual(support().needed("latency", 5 * 20000), 95000)
        meta = {"plan": {"reps": 50}, "coverage": {"requested": ["a", "b"]}, "campaign": {"smoke_job": "1"}}
        rec, probs = support().evaluate("chase", meta, {"a": 50, "b": 47})
        self.assertEqual(len(probs), 1)
        self.assertIn("b: 47 valid of 50 planned (need >= 48)", probs[0])
        self.assertEqual(rec["items"]["b"], {"planned": 50, "valid": 47, "lost": 3})
        rec, probs = support().evaluate("chase", dict(meta, campaign={"smoke_job": None}), {"a": 50, "b": 1})
        self.assertEqual(probs, [])
        self.assertFalse(rec["enforced"])
        self.assertTrue(rec["insufficient"])

    def test_production_run_with_too_few_samples_is_incomplete(self):
        self.ok(run_smoke_job(self, self.out, "630"))
        before = set(self.runs())
        prod = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="630")
        p = py(SMALL_CHASE + ["--reps", "39"], self.out, job="631", extra_env=prod)
        self.assertEqual(p.returncode, 5, p.stderr[-2000:])
        self.assertIn("insufficient support", p.stderr)
        (d,) = set(self.runs()) - before
        meta, raw = load(d)
        self.assertEqual(meta["status"], "incomplete")
        self.assertTrue(meta["support"]["enforced"])
        self.assertEqual(meta["support"]["needed_per_item"], 40)
        self.assertTrue(all(v == {"planned": 39, "valid": 39, "lost": 0} for v in meta["support"]["items"].values()))
        self.assertTrue(raw)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        before = set(self.runs())
        self.ok(py(SMALL_CHASE + ["--reps", "40"], self.out, job="632", extra_env=prod))
        (d40,) = set(self.runs()) - before
        self.assertEqual(evidence.run_problems(d40), [])
        n = [0]

        def drop_one_service(r):
            if r.get("timing") == "service" and n[0] == 0:
                n[0] += 1
                return None
            return r
        edit_csv(os.path.join(d40, "results.csv"), drop_one_service)
        probs = evidence.run_problems(d40)
        self.assertTrue(any("insufficient support" in x for x in probs), probs)

    def test_outside_production_recorded_not_enforced(self):
        self.ok(py(SMALL_CHASE, self.out))
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertFalse(meta["support"]["enforced"])
        self.assertTrue(meta["support"]["insufficient"])
        self.assertEqual(evidence.run_problems(d), [])
        self.assertTrue(any("insufficient support" in x for x in evidence.run_problems(d, production=True)))


class TestLatencyLabels(FakeGpuBase):
    def test_outputs_say_what_is_measured(self):
        self.ok(py(LAT, self.out))
        (d,) = self.runs()
        for r in rows(d, "launches.csv"):
            self.assertGreater(int(r["clk_cycles"]), 0)
            self.assertGreater(int(r["gt_ns"]), 0)
            self.assertEqual(r["timer_ok"], "1")
        summ = rows(d, "summary.csv")
        self.assertEqual({r["value"] for r in summ}, {"ns", "ns_net", "cycles"})
        for r in summ:
            if r["value"] == "cycles":
                self.assertTrue(r["basis"].startswith("measured"), r)
            else:
                self.assertTrue(r["basis"].startswith("ESTIMATE, not a validated per-read ns"), r)
        ts = rows(d, "tslow.csv")
        self.assertTrue(ts)
        self.assertTrue(all(r["basis"].startswith("ESTIMATE, not validated per-read ns") for r in ts))

    def test_kernel_bracket_is_a_data_dependency(self):
        with open(os.path.join(helpers.CODE_DIR, "mcl", "kernels.cu")) as f:
            src = f.read()
        body = src[src.index("void mcl_latency("):]
        body = body[:body.index("\n}\n")]
        self.assertIn("const u64 zero = (u64)(n_warm >> 31);", body)
        self.assertRegex(body, r"u64 t0 = mcl_clock\(\);\s*mcl_load_line\(region, a \+ \(t0 & zero\), w\);")
        self.assertIn("u64 t1 = mcl_clock_after(x, zero);", body)
        self.assertRegex(src, r"@p mov\.u64 %0, %%clock64;")
        from mcl import params
        self.assertLess(params.MAX_WARM_READS, 1 << 31)


class TestCpuScope(FakeGpuBase):
    def test_no_scratch_allocation_inside_a_timed_launch(self):
        exe = os.path.join(helpers.build_dir(), "mcl_cpu_count_alloc")
        helpers.compile_cmd(["cc", "-O2", "-std=c11", "-pthread", "-DMCL_TEST_COUNT_ALLOC", "-o", exe,
                             os.path.join(helpers.CODE_DIR, "cpu", "mcl_cpu.c")])
        out = helpers.run([exe, "--lines", "4096", "--words", "8", "--seed", "1", "--threads", "3", "--reps", "3",
                           "--warmup", "1", "--config", "64:4:8:4", "--config", "16:2:1:1", "--config", "8:2:64:2"])
        head = dict(l[2:].split("=", 1) for l in out.splitlines() if l.startswith("# ") and "=" in l)
        self.assertEqual(head["test_scratch_mallocs"], "6")
        self.assertEqual(head["test_scratch_mallocs_in_timed"], "0")
        self.assertEqual(head["scratch_allocated"], "before_fill_by_each_worker")
        self.assertEqual(head["scratch_words_per_worker"], str(4 + 2 * 64))

    def test_cpu_rows_are_labelled_with_the_observed_allocation(self):
        p = py(["mcl.cpu_route", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "2",
                "--groups", "1", "--threads", "2", "--reps", "1", "--warmup", "0"], self.out,
               extra_env={"MCL_TEST_ALLOWED_CPUS": "0-3"})
        self.ok(p)
        (d,) = self.runs()
        meta, _ = load(d)
        pl = meta["cpu_placement"]
        self.assertEqual(pl["allowed_cpus"], "0-3")
        self.assertEqual(pl["allowed_cpu_count"], 4)
        self.assertEqual(pl["workers"], 2)
        self.assertIs(pl["workers_pinned"], False)
        for k in ("mems_allowed_list", "mempolicy", "numactl_prefix", "region_placement", "worker_scratch"):
            self.assertIn(k, pl)
        summ = rows(d, "summary.csv")
        self.assertTrue(summ)
        for r in summ:
            self.assertTrue(r["scope"].startswith("CPU placement "), r["scope"])
            self.assertIn("): observed allocation: 2 worker threads", r["scope"])
            self.assertIn("0-3", r["scope"])
            self.assertIn("not an all-core ceiling", r["scope"])

    def test_cpu_route_stays_gpu_free(self):
        poison = os.path.join(helpers.build_dir(), "poison-cupy")
        os.makedirs(os.path.join(poison, "cupy"), exist_ok=True)
        with open(os.path.join(poison, "cupy", "__init__.py"), "w") as f:
            f.write("raise ImportError('cupy imported by the CPU route')\n")
        env = dict(os.environ, PYTHONPATH=poison + os.pathsep + RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
        for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB"):
            env.pop(k, None)
        out = os.path.join(self.out, "poison")
        p = subprocess.run([sys.executable, "-m", "mcl.cpu_route", "--size", "64KiB", "--chains", "3", "--rounds",
                            "2", "--fanout", "2", "--groups", "1", "--threads", "2", "--reps", "1", "--warmup", "0",
                            "--out-root", out], cwd=RUN_DIR, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])


class TestWidths(unittest.TestCase):
    def recorded(self, job):
        root = os.path.join(helpers.build_dir(), "recorder-%s" % job)
        slurm = os.path.join(root, "code", "measure-cost-law", "slurm")
        os.makedirs(slurm, exist_ok=True)
        log = os.path.join(root, "calls.log")
        with open(os.path.join(slurm, "common.sh"), "w") as f:
            f.write('mcl() { echo "$*" >> "%s"; }\nmcl_finish() { :; }\nMCL_NUMA_NODE=near\nMCL_HOST_SIZE=60GiB\n' % log)
        p = subprocess.run(["bash", os.path.join(helpers.CODE_DIR, "slurm", job + ".sbatch")],
                           env=dict(os.environ, MCL_ROOT=root), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(log) as f:
            calls = [l.split() for l in f.read().splitlines()]

        def opt(words, name, default):
            return int(words[words.index(name) + 1]) if name in words else default
        got = []
        for w in calls:
            prog = w[0]
            v = {"line_bytes": opt(w, "--line-bytes", 64)}
            if prog == "detect":
                v["fanout"] = opt(w, "--fanout", 64)
            if prog == "throughput":
                v["routes"] = (w[w.index("--routes") + 1] if "--routes" in w else "hbm,host,peer,cpu").split(",")
            got.append((prog, v))
        return got

    PROD = ("chase", "latency", "throughput", "cpu_route_64", "cpu_route_128", "cpu_route_256", "detect_64",
            "detect_128")

    def test_scripts_make_exactly_the_collectors_variants(self):
        for job in self.PROD:
            with self.subTest(job=job):
                got = self.recorded(job)
                want = evidence.JOB_VARIANTS[job]
                self.assertEqual(sorted(json.dumps(x, sort_keys=True) for x in got),
                                 sorted(json.dumps(x, sort_keys=True) for x in want))

    def variants(self, group):
        return [v for job in evidence.JOB_GROUPS.get(group, (group,)) for v in evidence.JOB_VARIANTS[job]]

    def test_128_bytes_where_the_paper_compares(self):
        widths = {g: {v[1].get("line_bytes", 64) for v in self.variants(g)}
                  for g in ("chase", "latency", "throughput", "cpu_route", "detect")}
        for g in ("chase", "latency", "throughput", "cpu_route"):
            self.assertEqual(widths[g], {64, 128, 256}, g)
        self.assertEqual(widths["detect"], {64, 128})
        self.assertEqual(sorted((v[1]["line_bytes"], v[1]["fanout"]) for v in self.variants("detect")),
                         [(64, 8), (64, 64), (128, 8), (128, 64)])
        for job in self.PROD[3:]:
            self.assertEqual(len({v[1]["line_bytes"] for v in evidence.JOB_VARIANTS[job]}), 1, job)
            self.assertIn("_%d" % evidence.JOB_VARIANTS[job][0][1]["line_bytes"], job)

    def test_time_limits(self):
        lim = {}
        for job in ("smoke",) + self.PROD:
            with open(os.path.join(helpers.CODE_DIR, "slurm", job + ".sbatch")) as f:
                lim[job] = re.search(r"^#SBATCH --time=(\S+)$", f.read(), re.M).group(1)
        self.assertEqual(lim, {"smoke": "00:45:00", "chase": "02:00:00", "latency": "01:30:00",
                               "throughput": "02:15:00", "cpu_route_64": "02:00:00", "cpu_route_128": "02:00:00",
                               "cpu_route_256": "02:00:00", "detect_64": "01:00:00", "detect_128": "01:00:00"})


class TestSourceTree(FakeGpuBase):
    @staticmethod
    def tree():
        out = set()
        for dirpath, dirnames, files in os.walk(helpers.CODE_DIR):
            for n in dirnames + files:
                p = os.path.join(dirpath, n)
                out.add((os.path.relpath(p, helpers.CODE_DIR), os.path.getmtime(p) if os.path.isfile(p) else 0))
        return out

    def test_programs_write_nothing_in_the_source_tree(self):
        self.assertNotEqual(os.path.realpath(RUN_DIR), os.path.realpath(helpers.CODE_DIR))
        before = self.tree()
        self.ok(py(["mcl.cpu_route", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "2",
                    "--groups", "1", "--threads", "2", "--reps", "1", "--warmup", "0"], self.out))
        self.ok(py(SMALL_CHASE + ["--check-cpu"], self.out))
        (d1, d2) = self.runs()
        subprocess.run([sys.executable, "-m", "mcl.summarize", d1, d2], cwd=RUN_DIR, stdout=subprocess.PIPE,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(self.tree() ^ before, set())
        self.assertTrue(os.path.isdir(os.path.join(RUN_DIR, "build")))

    def test_nothing_written_in_the_source_tree_since_the_suite_started(self):
        self.assertEqual(helpers.source_tree_changes(), [])
        if not helpers.SOURCE_HAD_BUILD:
            self.assertFalse(os.path.exists(os.path.join(helpers.CODE_DIR, "build")))


class TestDeviceScope(FakeGpuBase):
    def test_latency_on_device_1_with_peer_fill_from_device_0(self):
        log = os.path.join(helpers.build_dir(), "device-log-%s.jsonl" % self._testMethodName)
        if os.path.exists(log):
            os.remove(log)
        p = py(LAT + ["--device", "1", "--peer-device", "0"], self.out,
               extra_env={"FAKE_DEVICE_STRICT": "1", "FAKE_DEVICE_LOG": log})
        self.ok(p)
        with open(log) as f:
            calls = [json.loads(l) for l in f]
        names = {c["call"] for c in calls}
        self.assertTrue({"hostAlloc", "hostGetDevicePointer", "freeHost", "Stream.synchronize"} <= names, names)
        for c in calls:
            if c["intended"] is not None:
                self.assertEqual(c["current"], c["intended"], c)
        self.assertTrue([c for c in calls if c["call"] == "hostGetDevicePointer" and c["current"] == 1])
        self.assertTrue([c for c in calls if c["call"] == "Stream.synchronize" and c["current"] == 0])

    def test_throughput_host_route_on_device_1(self):
        p = py(["mcl.throughput", "--sizes", "64KiB", "--routes", "host,peer", "--device", "1", "--peer-device", "0",
                "--concurrency", "1,40", "--target-reads", "100", "--max-rounds", "20", "--reps", "1", "--warmup", "0"],
               self.out, extra_env={"FAKE_DEVICE_STRICT": "1"})
        self.ok(p)


if __name__ == "__main__":
    unittest.main()
