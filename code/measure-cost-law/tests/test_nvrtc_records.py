import csv
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import unittest

import helpers
from helpers import CODE_DIR
from test_gpu_paths import (CAMPAIGN_ENV, FAKE, RUN_DIR, SMALL_CHASE, SMOKE_STEPS, FakeGpuBase, edit_csv,
                            fake_smi_dir, load, py, run_smoke_job)
import test_nvrtc
import test_slurm as TS

from mcl import evidence, latency, stats, summarize

WITHHELD = "summary-withheld.json"
LAT = ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--warm-reads", "2", "--reps", "1"]
CPU = ["mcl.cpu_route", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "2", "--groups", "1",
       "--threads", "2", "--reps", "1", "--warmup", "0"]


def rows(d, name="results.csv"):
    with open(os.path.join(d, name)) as f:
        return list(csv.DictReader(f))


def summarize_cli(*dirs):
    return subprocess.run([sys.executable, "-m", "mcl.summarize"] + list(dirs), cwd=RUN_DIR, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, universal_newlines=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


SIGNAL_DRIVER = r'''
import inspect, os, signal, sys
sys.path.insert(0, os.getcwd())
from mcl import runlog, summarize
where = sys.argv[1]
if where == "finalisation":
    # on entry to the first step of RunContext.__exit__ after the finalisers (freeing pinned memory): BEFORE the verdict
    orig = runlog.now_iso
    state = {"done": False}
    def hook():
        # RunContext.__exit__'s finalisation is in RunContext._finalise
        if not state["done"] and inspect.stack()[1].function in ("__exit__", "_finalise"):
            state["done"] = True
            os.kill(os.getpid(), signal.SIGTERM)
        return orig()
    runlog.now_iso = hook
elif where == "summaries":
    # on entry to the real summarize_dir: AFTER the verdict was decided and written
    orig = summarize.summarize_dir
    def hook(d):
        os.kill(os.getpid(), signal.SIGTERM)
        return orig(d)
    summarize.summarize_dir = hook
from mcl import latency                          # a program that pins host memory (its host route)
sys.exit(latency.main(sys.argv[2:]))
'''


class TestTermination(FakeGpuBase):
    def drive(self, where, out):
        script = os.path.join(helpers.build_dir(), "termination_driver.py")
        with open(script, "w") as f:
            f.write(SIGNAL_DRIVER)
        env = dict(os.environ, PYTHONPATH=FAKE + os.pathsep + RUN_DIR, PYTHONDONTWRITEBYTECODE="1",
                   FAKE_ALLOC_REPORT=os.path.join(helpers.build_dir(), "alloc-%s-%s.json" % (self._testMethodName,
                                                                                            where)))
        for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB", "MCL_HOST_SIZE", "MCL_CONSTRAINT", "SLURM_CLUSTER_NAME"):
            env.pop(k, None)
        p = subprocess.run([helpers.gpu_python(), script, where] + LAT[1:] + ["--numa-node", "none",
                                                                               "--out-root", out],
                           cwd=RUN_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=300)
        return p, env["FAKE_ALLOC_REPORT"]

    def test_sigterm_before_the_verdict_is_a_failed_run_without_tables(self):
        out = os.path.join(self.out, "before")
        p, alloc = self.drive("finalisation", out)
        self.assertEqual(p.returncode, 128 + 15, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("TERMINATED by signal 15", p.stderr)
        (d,) = self.runs(out)
        meta, raw = load(d)
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["terminated_during_finalisation"]["signal"], 15)
        self.assertEqual(meta["terminated_during_finalisation"]["status_before"], "ok")
        self.assertTrue(raw)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        self.assertTrue(os.path.exists(os.path.join(d, WITHHELD)))
        self.assertTrue(evidence.run_problems(d))
        with open(alloc) as f:
            rep = json.load(f)
        self.assertGreater(rep["allocated"], 0, rep)
        self.assertEqual((rep["freed"], rep["live_bytes"]), (rep["allocated"], []), rep)

    def test_sigterm_after_the_verdict_completes_the_tables_and_still_ends_the_process(self):
        out = os.path.join(self.out, "after")
        p, _ = self.drive("summaries", out)
        self.assertEqual(p.returncode, 128 + 15, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("arrived after run", p.stderr)
        (d,) = self.runs(out)
        meta, _ = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertNotIn("terminated_during_finalisation", meta)
        with open(os.path.join(d, "summary.csv")) as f:
            online = f.read()
        os.remove(os.path.join(d, "summary.csv"))
        self.assertEqual(summarize.summarize_dir(d), (True, []))
        with open(os.path.join(d, "summary.csv")) as f:
            self.assertEqual(f.read(), online)

    def test_control_no_signal(self):
        out = os.path.join(self.out, "none")
        p, _ = self.drive("none", out)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        (d,) = self.runs(out)
        self.assertEqual(load(d)[0]["status"], "ok")
        self.assertTrue(os.path.exists(os.path.join(d, "summary.csv")))

    def test_copy_missing_a_required_input_keeps_no_tables(self):
        self.ok(py(SMALL_CHASE, self.out))
        (d,) = self.runs()
        self.assertTrue(os.path.exists(os.path.join(d, "summary.csv")))
        for gone in ("results.csv", "meta.json"):
            with self.subTest(missing=gone):
                c = os.path.join(helpers.build_dir(), "termination-copy-%s" % gone, os.path.basename(d))
                shutil.copytree(d, c)
                os.remove(os.path.join(c, gone))
                q = summarize_cli(c)
                self.assertEqual(q.returncode, 1, q.stdout + q.stderr)
                self.assertFalse(os.path.exists(os.path.join(c, "summary.csv")), os.listdir(c))
                with open(os.path.join(c, WITHHELD)) as f:
                    w = json.load(f)
                self.assertTrue(any(gone in x for x in w["problems"]), w)
        q = summarize_cli(d)
        self.assertEqual(q.returncode, 0, q.stdout + q.stderr)
        self.assertTrue(os.path.exists(os.path.join(d, "summary.csv")))

    def test_tables_are_written_whole(self):
        path = os.path.join(helpers.build_dir(), "termination-atomic.csv")
        stats.write_csv(path, [{"a": 1, "b": 2}])
        self.assertEqual(os.listdir(os.path.dirname(path)).count("termination-atomic.csv"), 1)
        self.assertFalse([x for x in os.listdir(os.path.dirname(path)) if x.startswith("termination-atomic.csv.tmp")])


class TestReadLevel(FakeGpuBase):
    def test_a_read_longer_than_its_timed_loop_rejects_the_launch(self):
        for kind, why in (("short", "exceeds the launch's whole timed loop"), ("sum", "add up to")):
            with self.subTest(kind=kind):
                out = os.path.join(self.out, kind)
                p = py(LAT, out, extra_env={"FAKE_LAT_BAD": "%s:host" % kind})
                self.assertEqual(p.returncode, 5, p.stderr[-2000:])
                self.assertIn("TIMER RECORD REJECTED host/64KiB", p.stderr)
                (d,) = self.runs(out)
                meta, raw = load(d)
                self.assertEqual(meta["status"], "incomplete")
                self.assertEqual(meta["timer_rejected"]["by_label"], {"host/64KiB": 1})
                self.assertIn(why, meta["timer_rejected"]["detail"][0]["reason"])
                self.assertEqual({r["route"]: r["timer_ok"] for r in rows(d, "launches.csv")}["host"], "0")
                self.assertEqual(len([r for r in raw if r["route"] == "host"]), 20)
                self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
                probs = evidence.run_problems(d, "latency")
                self.assertTrue(any(why in x for x in probs), probs)

    def test_the_report_case_host_cycles_above_the_loop(self):
        out = os.path.join(self.out, "report")
        p = py(LAT, out, extra_env={"FAKE_LAT_HOST_CYCLES": "50000", "FAKE_LAT_BAD": "short:host"})
        self.assertEqual(p.returncode, 5, p.stderr[-2000:])
        (d,) = self.runs(out)
        self.assertEqual(load(d)[0]["timer_rejected"]["launches"], 1)

    def rebuilt(self, d, name, fn):
        c = os.path.join(helpers.build_dir(), "read-level-%s-%s" % (self._testMethodName, name), os.path.basename(d))
        shutil.copytree(d, c)
        n = [0]

        def once(r):
            if r["route"] == "hbm" and n[0] == 0:
                n[0] += 1
                return fn(r)
            return r
        edit_csv(os.path.join(c, "results.csv"), once)
        return c

    def test_a_bad_value_on_a_rebuilt_eligible_launch_is_not_evidence(self):
        self.ok(py(LAT, self.out))
        (d,) = self.runs()
        self.assertEqual(evidence.run_problems(d, "latency"), [])
        meta, raw = load(d)
        base = evidence.raw_counts("latency", raw, rows(d, "launches.csv"), meta)
        cases = {"nan_net": lambda r: dict(r, ns_net="nan"), "inf_ns": lambda r: dict(r, ns="inf"),
                 "blank_net": lambda r: dict(r, ns_net=""), "wrong_net": lambda r: dict(r, ns_net="1.00"),
                 "bad_cycles": lambda r: dict(r, cycles="x"), "dup_idx": lambda r: dict(r, read_idx="1"),
                 "other_route": lambda r: dict(r, route="peer")}
        for name, fn in cases.items():
            with self.subTest(case=name):
                c = self.rebuilt(d, name, fn)
                probs = evidence.run_problems(c, "latency")
                self.assertTrue(any("read row(s) of results.csv are not evidence:" in x for x in probs), probs)
                m2, r2 = load(c)
                got = evidence.raw_counts("latency", r2, rows(c, "launches.csv"), m2)
                self.assertEqual(got.get("hbm/64KiB"), base["hbm/64KiB"] - 1, got)
                chk = latency.read_check(rows(c, "launches.csv"), r2)
                self.assertEqual(len(chk["invalid"]), 1, chk["invalid"])
                q = summarize_cli(c)
                self.assertEqual(q.returncode, 1, q.stdout + q.stderr)
                self.assertFalse(os.path.exists(os.path.join(c, "summary.csv")))
                self.assertEqual(len(r2), len(raw))

    def test_negative_net_value_is_allowed(self):
        lr = {"launch": "0", "route": "hbm", "size_bytes": "65536", "rep": "0", "n_reads": "1", "clk_cycles": "1000",
              "gt_ns": "500", "overhead_cycles": "30"}
        r = {"launch": "0", "route": "hbm", "size_bytes": "65536", "rep": "0", "read_idx": "0", "cycles": "20",
             "overhead_cycles": "30", "ns": "10.00", "ns_net": "-5.00"}
        chk = latency.read_check([lr], [r])
        self.assertEqual(chk["counts"], {"hbm/64KiB": 1}, chk)


class TestUsableObservations(FakeGpuBase):
    def test_zero_or_nan_elapsed_times_are_not_observations_live(self):
        self.ok(run_smoke_job(self, self.out, "640"))
        prod = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="640")
        for bad in ("zero", "nan"):
            with self.subTest(elapsed=bad):
                before = set(self.runs())
                p = py(SMALL_CHASE[:-4] + ["--reps", "50", "--warmup", "0"], self.out, job="64%d" % len(before),
                       extra_env=dict(prod, FAKE_ELAPSED=bad))
                self.assertEqual(p.returncode, 5, p.stderr[-2000:])
                (d,) = set(self.runs()) - before
                meta, raw = load(d)
                self.assertEqual(meta["status"], "incomplete")
                items = meta["support"]["items"]
                svc = {k: v for k, v in items.items() if "service" in k}
                self.assertTrue(svc, items)
                self.assertTrue(all(v["valid"] == 0 and v["lost"] == 50 for v in svc.values()), svc)
                self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
                self.assertTrue(raw)

    def test_rebuild_with_missing_values_never_shrinks_n(self):
        self.ok(run_smoke_job(self, self.out, "650"))
        before = set(self.runs())
        prod = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="650")
        self.ok(py(SMALL_CHASE[:-4] + ["--reps", "50", "--warmup", "0"], self.out, job="651", extra_env=prod))
        (d,) = set(self.runs()) - before
        self.assertEqual(evidence.run_problems(d), [])
        c = os.path.join(helpers.build_dir(), "usable-missing", os.path.basename(d))
        shutil.copytree(d, c)
        n = [0]

        def blank_49(r):
            if r.get("timing") == "service":
                n[0] += 1
                if n[0] <= 49:
                    return dict(r, device_service_ms="")
            return r
        edit_csv(os.path.join(c, "results.csv"), blank_49)
        probs = evidence.run_problems(c, production=True)
        self.assertTrue(any("insufficient support" in x for x in probs), probs)
        q = summarize_cli(c)
        self.assertEqual(q.returncode, 1, q.stdout + q.stderr)
        self.assertFalse(os.path.exists(os.path.join(c, "summary.csv")))

    def test_latency_blank_net_values_are_counted_not_dropped(self):
        self.ok(py(LAT, self.out))
        (d,) = self.runs()
        c = os.path.join(helpers.build_dir(), "usable-lat", os.path.basename(d))
        shutil.copytree(d, c)
        n = [0]

        def blank_all_but_one(r):
            if r["route"] == "hbm":
                n[0] += 1
                if n[0] > 1:
                    return dict(r, ns_net="")
            return r
        edit_csv(os.path.join(c, "results.csv"), blank_all_but_one)
        probs = evidence.run_problems(c, "latency")
        self.assertTrue(any("19 read row(s) of results.csv are not evidence" in x for x in probs), probs)
        q = summarize_cli(c)
        self.assertEqual(q.returncode, 1, q.stdout + q.stderr)
        self.assertFalse(os.path.exists(os.path.join(c, "summary.csv")))

    def test_summary_table_refuses_a_selected_row_without_a_value(self):
        rs = [{"k": "a", "v": "1.0"}, {"k": "a", "v": ""}, {"k": "a", "v": "2.0"}]
        with self.assertRaisesRegex(ValueError, "never shrunk silently"):
            stats.summary_table(rs, ("k",), "v")
        self.assertEqual(stats.summary_table(rs, ("k",), "v", pred=lambda r: r["v"] != "")[0]["n"], 2)

    def test_the_service_rule_is_one_function(self):
        common = importlib.import_module("mcl.common")
        good = {"timing": "service", "hold_ok": "1", "device_service_ms": "0.5", "chain_ms": "0.4"}
        self.assertTrue(common.valid_service(good))
        for k, v in (("device_service_ms", "0"), ("device_service_ms", "nan"), ("chain_ms", ""), ("chain_ms", "inf"),
                     ("hold_ok", "0"), ("timing", "response")):
            self.assertFalse(common.valid_service(dict(good, **{k: v})), (k, v))
        self.assertTrue(common.is_response({"timing": "response", "host_response_ms": "3"}))
        self.assertFalse(common.is_response({"timing": "response", "host_response_ms": "0"}))


class TestPrefixScope(FakeGpuBase):
    def test_prefix_makes_the_record_parent_only(self):
        envbin = shutil.which("env")
        self.assertTrue(envbin)
        out = os.path.join(self.out, "prefix")
        self.ok(py(CPU + ["--numactl", envbin], out, extra_env={"MCL_TEST_ALLOWED_CPUS": "0-3"}))
        (d,) = self.runs(out)
        pl = load(d)[0]["cpu_placement"]
        self.assertEqual(pl["fields_are"], "parent-only")
        self.assertTrue(pl["worker_process_scope"].startswith("NOT OBSERVED"), pl)
        for r in rows(d, "summary.csv"):
            self.assertTrue(r["scope"].startswith("CPU placement "), r["scope"])
            self.assertNotIn("whole-server", r["scope"].split("): ")[0])
            self.assertIn("): parent-only observation", r["scope"])
        out = os.path.join(self.out, "plain")
        self.ok(py(CPU, out, extra_env={"MCL_TEST_ALLOWED_CPUS": "0-3"}))
        (d,) = self.runs(out)
        pl = load(d)[0]["cpu_placement"]
        self.assertTrue(pl["fields_are"].startswith("the worker process's"), pl)
        for r in rows(d, "summary.csv"):
            self.assertTrue(r["scope"].startswith("CPU placement "), r["scope"])
            self.assertIn("): observed allocation", r["scope"])

    def test_help_does_not_promise_all_cores(self):
        p = subprocess.run(["bash", os.path.join(CODE_DIR, "slurm", "run_all.sh"), "--help"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("then uses\n#                          all cores", p.stdout)
        self.assertNotRegex(p.stdout, r"CPU route then uses\s+(#\s+)?all cores")
        self.assertIn("does not make the CPU route use all cores", p.stdout)


class TestOwnNvrtcVerdict(FakeGpuBase):
    def foreign_lib(self):
        path = os.path.join(helpers.build_dir(), "foreign-nvrtc", "libnvrtc.so.12")
        if not os.path.exists(path):
            helpers.compile_stub(path, "foreign")
        return path

    def test_passing_preflight_then_a_failing_check_in_the_measuring_process(self):
        env = dict(os.environ, PYTHONPATH=FAKE + os.pathsep + RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
        pre = subprocess.run([helpers.gpu_python(), "-m", "mcl.nvrtc"], cwd=RUN_DIR, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(pre.returncode, 0, pre.stdout + pre.stderr)
        p = py(SMALL_CHASE, self.out, extra_env={"FAKE_NVRTC_LOAD": self.foreign_lib()})
        self.assertEqual(p.returncode, 6, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("this process's own NVRTC check failed", p.stderr)
        (d,) = self.runs()
        meta, raw = load(d)
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["refused"]["finding"], "own NVRTC check")
        self.assertIn(os.path.realpath(self.foreign_lib()), meta["versions"]["nvrtc_library"]["foreign"])
        self.assertEqual(raw, [])
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        probs = evidence.run_problems(d)
        self.assertTrue(any("own NVRTC check failed" in x for x in probs), probs)
        out = os.path.join(self.out, "control")
        self.ok(py(SMALL_CHASE, out))
        (d,) = self.runs(out)
        self.assertEqual(evidence.run_problems(d), [])
        self.assertTrue(load(d)[0]["versions"]["nvrtc_library"]["ok"])

    def test_a_failed_record_is_rejected_on_rebuild_smoke_and_collection(self):
        self.ok(run_smoke_job(self, self.out, "670"))
        (d,) = [x for x in self.runs() if os.path.basename(x).startswith("chase-")]
        self.assertEqual(evidence.run_problems(d), [])
        path = os.path.join(d, "meta.json")
        with open(path) as f:
            meta = json.load(f)
        meta["versions"]["nvrtc_library"]["ok"] = False
        meta["versions"]["nvrtc_library"]["problems"] = ["an NVRTC library outside the pinned wheel is loaded: /x"]
        with open(path, "w") as f:
            json.dump(meta, f)
        probs = evidence.run_problems(d)
        self.assertTrue(any("own NVRTC check failed" in x for x in probs), probs)
        self.assertEqual(summarize.summarize_dir(d)[0], False)
        q = py(["mcl.smoke_report", "--job", "670"], self.out, extra_env=CAMPAIGN_ENV)
        self.assertNotEqual(q.returncode, 0, q.stdout[-2000:])
        self.assertIn("own NVRTC check failed", q.stdout)
        lines, ok = evidence.job_problems(self.out, "smoke", "670", cluster="fakecluster")
        self.assertFalse(ok)
        del meta["versions"]["nvrtc_library"]
        with open(path, "w") as f:
            json.dump(meta, f)
        self.assertTrue(any("no NVRTC record" in x for x in evidence.run_problems(d)))

    def test_cpu_only_path_needs_no_nvrtc(self):
        env = dict(os.environ, PYTHONPATH=FAKE + os.pathsep + RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
        for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB"):
            env.pop(k, None)
        out = os.path.join(self.out, "cpu")
        p = subprocess.run([sys.executable, "-m"] + CPU + ["--out-root", out], cwd=RUN_DIR, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        (d,) = self.runs(out)
        self.assertNotIn("nvrtc_library", load(d)[0].get("versions") or {})
        self.assertEqual(evidence.run_problems(d), [])
        self.assertFalse(evidence.used_gpu("throughput", {"args": {"routes": ["cpu"]}}))
        self.assertTrue(evidence.used_gpu("throughput", {"args": {"routes": ["hbm", "cpu"]}}))
        self.assertTrue(evidence.used_gpu("throughput", {}))


class TestAuthorisedFiles(test_nvrtc.VenvBase):
    def test_extra_file_in_the_wheel_directory_is_foreign(self):
        lib = test_nvrtc.install_nvrtc_standin(self.site)
        p = self.run_module("mcl.nvrtc")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        extra = helpers.compile_stub(os.path.join(lib, "libnvrtc-builtins.so.12.4"), "other")
        p = self.run_module("mcl.nvrtc", FAKE_NVRTC_LOAD=extra)
        self.assertEqual(p.returncode, 6, p.stdout + p.stderr)
        self.assertEqual(self.record(p)["foreign"], [os.path.realpath(extra)])


class TestIdentityUnit(FakeGpuBase):
    def test_same_id_other_cluster_is_refused_and_left_out(self):
        self.ok(run_smoke_job(self, self.out, "1001", extra_env={"SLURM_CLUSTER_NAME": "other"}))
        lines, ok = evidence.job_problems(self.out, "smoke", "1001", cluster="fakecluster")
        self.assertFalse(ok, lines)
        self.assertTrue(any("ambiguous" in l and "other" in l for l in lines), lines)
        keep, left = evidence.job_files(self.out, "1001", "fakecluster")
        self.assertEqual(keep, [])
        self.assertEqual(len(left), 7 + 1 + len([x for x in os.listdir(os.path.join(self.out, "nonce-ranges"))]),
                         left)
        lines, ok = evidence.job_problems(self.out, "smoke", "1001", cluster="other")
        self.assertTrue(ok, lines)
        keep, left = evidence.job_files(self.out, "1001", "other")
        self.assertEqual(left, [])
        lines, ok = evidence.job_problems(self.out, "smoke", "1001", cluster="")
        self.assertFalse(ok)

    def test_mixed_generations_under_one_id_are_ambiguous(self):
        self.ok(run_smoke_job(self, self.out, "1002"))
        self.assertTrue(evidence.job_problems(self.out, "smoke", "1002", cluster="fakecluster")[1])
        self.ok(py(SMALL_CHASE + ["--run-tag", "smoke"], self.out, job="1002",
                   extra_env=dict(CAMPAIGN_ENV, SLURM_CLUSTER_NAME="other")))
        lines, ok = evidence.job_problems(self.out, "smoke", "1002", cluster="fakecluster")
        self.assertFalse(ok, lines)
        self.assertTrue(any("ambiguous" in l for l in lines), lines)

    def test_production_runs_must_be_gated_by_the_manifests_smoke_job(self):
        self.ok(run_smoke_job(self, self.out, "1003"))
        prod = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="1003")
        for b in (64, 128, 256):
            self.ok(py(SMALL_CHASE[:-4] + ["--reps", "40", "--warmup", "0", "--line-bytes", str(b)], self.out,
                       job="1004", extra_env=prod))
        lines, ok = evidence.job_problems(self.out, "chase", "1004", cluster="fakecluster", smoke_job="1003")
        self.assertTrue(ok, lines)
        lines, ok = evidence.job_problems(self.out, "chase", "1004", cluster="fakecluster", smoke_job="999")
        self.assertFalse(ok)
        self.assertTrue(any("not the manifest's smoke job 999" in l for l in lines), lines)


class TestIdentityCollect(TS.SlurmTestBase):
    def test_other_clusters_evidence_under_the_same_id(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke --host-size 64KiB")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.smoke_evidence("1001", cluster="other")
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("jobs: ALL COMPLETED (1 jobs) on cluster fakecluster", p.stdout)
        self.assertNotIn("status: COMPLETE", p.stdout)
        self.assertIn("results: INCOMPLETE", p.stdout)
        self.assertIn("ambiguous", p.stdout)
        self.assertIn("LEFT OUT", p.stdout)
        b = sorted(os.listdir(os.path.join(self.exp, "bundles")))[-1]
        import tarfile
        with tarfile.open(os.path.join(self.exp, "bundles", b, b + ".tar.gz")) as t:
            names = t.getnames()
        self.assertFalse(any(re.search(r"/(selfcheck|chase|latency|detect)-[^/]*-j1001", n) for n in names), names)
        self.assertFalse(any("smoke-report-j1001" in n for n in names), names)

    def test_control_all_matching_is_complete(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke --host-size 64KiB")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.smoke_evidence("1001")
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertIn("status: COMPLETE", p.stdout)
        b = sorted(os.listdir(os.path.join(self.exp, "bundles")))[-1]
        import tarfile
        with tarfile.open(os.path.join(self.exp, "bundles", b, b + ".tar.gz")) as t:
            names = t.getnames()
        self.assertTrue(any("smoke-report-j1001" in n for n in names), names)
        self.assertTrue(any(re.search(r"/chase-[^/]*-j1001-smoke/results.csv$", n) for n in names), names)


class TestEstimateLabels(FakeGpuBase):
    def test_labels(self):
        self.ok(py(LAT, self.out))
        (d,) = self.runs()
        cols = load(d)[0]["columns"]["results.csv"]
        self.assertTrue(cols["cycles"].startswith("measured"))
        for k in ("ns", "ns_net"):
            self.assertIn("ESTIMATE", cols[k])
        self.assertEqual(set(cols), set(rows(d)[0]))
        for r in rows(d, "tslow.csv"):
            self.assertIn("minus HBM's", r["basis"])
            self.assertIn("(cycles - the launch's timer overhead cycles)", r["basis"])
        self.assertNotIn("differences of launch-average-scaled", open(os.path.join(d, "tslow.csv")).read())

    def test_smoke_report_text(self):
        p = run_smoke_job(self, self.out, "690")
        self.ok(p)
        lat = [l for l in p.stdout.splitlines() if "latency/hbm" in l or "latency/host" in l]
        self.assertTrue(lat, p.stdout)
        self.assertTrue(all("ESTIMATE" in l for l in lat), lat)


class TestAllocationScope(FakeGpuBase):
    def test_gpu_queries_name_the_runs_own_gpus(self):
        bindir = fake_smi_dir()
        log = os.path.join(bindir, "log-%s" % self._testMethodName)
        self.ok(py(LAT, self.out, path_prefix=bindir, extra_env={"FAKE_SMI_LOG": log}))
        with open(log) as f:
            calls = f.read().splitlines()
        self.assertTrue(calls)
        for c in calls:
            self.assertRegex(c, r"(^| )-i ", c)
            self.assertNotIn("-L", c.split())
            self.assertNotIn("topo -m", c)
        self.assertTrue(any(c.startswith("topo -p -i ") and "," in c for c in calls), calls)
        (d,) = self.runs()
        facts = load(d)[0]["node_gpu_facts"]
        self.assertIn("no node-wide query", facts["scope"])

    def test_job_scripts_run_no_gpu_inventory(self):
        for name in sorted(os.listdir(os.path.join(CODE_DIR, "slurm"))):
            with open(os.path.join(CODE_DIR, "slurm", name)) as f:
                for i, line in enumerate(f, 1):
                    code = line.split("#", 1)[0]
                    self.assertNotIn("nvidia-smi", code, "%s:%d %s" % (name, i, line))


class TestJobsFitTheReservations(TS.SlurmTestBase):
    ORDER = ["smoke", "latency", "throughput", "detect_64", "detect_128", "chase", "cpu_route_64", "cpu_route_128",
             "cpu_route_256"]
    LIMITS = {"smoke": 45, "latency": 90, "throughput": 135, "detect_64": 60, "detect_128": 60, "chase": 120,
              "cpu_route_64": 120, "cpu_route_128": 120, "cpu_route_256": 120}

    def jobs_of(self, calls):
        return [c.rsplit("/", 1)[1][:-len(".sbatch")] for c in calls]

    def test_default_sequence_and_gates(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.sbatch_calls()
        self.assertEqual(self.jobs_of(calls), self.ORDER)
        for i, c in enumerate(calls[1:], 1):
            self.assertIn("afterok:1001", c, c)
            if i > 1:
                self.assertIn("afterany:%d" % (1000 + i), c, c)
            self.assertIn("--kill-on-invalid-dep=yes", c)

    def test_limits_are_the_per_variant_allowances(self):
        got = {}
        for job in self.ORDER:
            with open(os.path.join(TS.SLURM_SRC, job + ".sbatch")) as f:
                h, m, s = re.search(r"^#SBATCH --time=(\d+):(\d\d):(\d\d)$", f.read(), re.M).groups()
            got[job] = int(h) * 60 + int(m)
        self.assertEqual(got, self.LIMITS)
        self.assertEqual(sum(got.values()), 14 * 60 + 30)
        self.assertFalse(os.path.exists(os.path.join(TS.SLURM_SRC, "cpu_route.sbatch")))
        self.assertFalse(os.path.exists(os.path.join(TS.SLURM_SRC, "detect.sbatch")))

    def test_only_accepts_the_groups_and_the_single_widths(self):
        self.smoke_evidence("555")
        for only, want in (("cpu_route", ["cpu_route_64", "cpu_route_128", "cpu_route_256"]),
                           ("cpu_route_256", ["cpu_route_256"]),
                           ("detect cpu_route_128", ["detect_64", "detect_128", "cpu_route_128"]),
                           ("chase cpu_route", ["chase", "cpu_route_64", "cpu_route_128", "cpu_route_256"])):
            with self.subTest(only=only):
                log = self.sbatch_log
                if os.path.exists(log):
                    os.remove(log)
                p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "%s" --smoke-passed 555 '
                            '--host-size 64KiB' % only)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(self.jobs_of(self.sbatch_calls()), want)
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "smoke cpu_route_512"')
        self.assertEqual(p.returncode, 2, p.stderr)


if __name__ == "__main__":
    unittest.main()
