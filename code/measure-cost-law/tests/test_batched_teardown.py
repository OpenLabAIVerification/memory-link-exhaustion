import json
import os
import re
import subprocess
import time
import unittest

import batched_support as bs
import helpers
import test_batched as tb
import test_gpu_paths as gp
import test_batched_evidence as bf
import test_batched_geometry as geometry_tests

SLURM = os.path.join(helpers.CODE_DIR, "slurm")
BUDGET = os.path.join(gp.RUN_DIR, "tests", "budget_batched.py")
STICKY = {"FAKE_MCLB_AFTER_FAIL": "sticky"}


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [x for x in f.read().splitlines() if x.strip()]


class Owned(object):
    def __init__(self, args, tag, extra=None, runner=None, left_s=None):
        self.out = os.path.join(helpers.build_dir(), "bteardown-%s" % tag)
        os.makedirs(self.out, exist_ok=True)
        self.own_log = os.path.join(self.out, "ownership.log")
        self.free_log = os.path.join(self.out, "free.log")
        env = {"FAKE_MCLB_PENDING": "1", "FAKE_OWNERSHIP_LOG": self.own_log, "FAKE_FREE_LOG": self.free_log}
        env.update(extra or {})
        if runner is None:
            self.p = gp.py(args, self.out, extra_env=bs.fake_env(env))
        else:
            env.update({"MCL_DEADLINE_UNIX": str(int(time.time() + left_s)), "MCL_DEADLINE_FROM": "test"})
            self.p = subprocess.run([helpers.gpu_python(), runner] + list(args) + ["--out-root", self.out],
                                    cwd=gp.RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True, env=bf.env_for(env), timeout=900)
        prog = args[0].split(".")[1]
        dirs = tb.run_dirs(self.out, prog)
        self.d = dirs[0] if len(dirs) == 1 else None
        self.meta = {}
        if self.d:
            with open(os.path.join(self.d, "meta.json")) as f:
                self.meta = json.load(f)
        self.violations = read_lines(self.own_log)
        self.frees = read_lines(self.free_log)

    def why(self):
        return (self.p.returncode, self.violations[:5], self.p.stdout[-1500:], self.p.stderr[-2500:])


class _Teardown(object):
    def assert_clean(self, r, rc, status):
        self.assertEqual(r.p.returncode, rc, r.why())
        self.assertIsNotNone(r.d, r.why())
        self.assertEqual(r.meta.get("status"), status, r.why())
        self.assertEqual(r.violations, [], r.why())
        td = r.meta.get("teardown") or {}
        self.assertIs(td.get("fail_closed"), False, td)
        steps = td.get("steps") or []
        self.assertIn("quiescent (at the teardown)", steps)
        self.assertTrue(steps[-1].endswith("buffer(s) released, the last made first"), steps)
        self.assertLess(steps.index("quiescent (at the teardown)"),
                        [i for i, s in enumerate(steps) if "C context(s) freed" in s][0])
        pin = r.meta["pinned_host_memory"]["0"]
        self.assertEqual(pin["live"], 0, pin)
        self.assertEqual(pin["freed"], pin["allocated"], pin)
        self.assertNotIn("shared_failure", r.meta)
        self.assertNotIn("finalizer_errors", r.meta)
        return td

    def assert_fail_closed(self, r):
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual(r.meta.get("status"), "failed", r.why())
        self.assertEqual(r.violations, [], r.why())
        sf = r.meta["shared_failure"]
        self.assertTrue(sf["fail_closed"])
        self.assertEqual(sf["exit_status"], 11)
        td = r.meta["teardown"]
        self.assertTrue(td["fail_closed"])
        self.assertIn("quiescence not established", " ".join(td["why"]))
        pin = r.meta["pinned_host_memory"]["0"]
        self.assertEqual(pin["freed"], 0, pin)
        self.assertEqual(pin["held_at_close"], pin["allocated"], pin)
        self.assertEqual([x for x in r.frees if x.startswith("host ")], [], r.frees)
        self.assertIn("SHARED PREREQUISITE FAILED (exit status 11, job-wide, FAIL CLOSED)", r.meta["error"])
        self.assertIn("SHARED PREREQUISITE FAILED", r.p.stderr)
        return td


class TestDetectBatched(_Teardown, unittest.TestCase):
    def test_normal_return(self):
        r = Owned(geometry_tests.DB64, "db-normal")
        td = self.assert_clean(r, 0, "ok")
        self.assertEqual(td["steps"][0], "quiescent (before the HBM copy is restored)")
        self.assertEqual(len([x for x in r.frees if x.startswith("host ")]), r.meta["pinned_host_memory"]["0"]["allocated"])

    def test_check_phase_failure(self):
        r = Owned(geometry_tests.DB64, "db-check", {"FAKE_MCLB_FAIL_LAUNCH_NTH": "6"})
        self.assert_clean(r, 1, "failed")
        ch = r.meta["checks"]
        cf = ch["c_path_failure"]
        self.assertEqual((cf["p"], cf["mode"], cf["context_unsafe"]), ("0.05", "batched", False), cf)
        self.assertIn("cuLaunchKernel", cf["error"])
        self.assertNotIn("hybrid", ch["p=0.05"])
        self.assertNotIn("gpuload_cycle", ch["p=0.05"])
        self.assertNotIn("p=0.3", ch)
        self.assertIn("CPathError", r.meta["error"])

    def test_timed_failure(self):
        r = Owned(geometry_tests.DB64, "db-timed", {"FAKE_MCLB_FAIL_LAUNCH_NTH": "40"})
        self.assert_clean(r, 1, "failed")
        runs = r.meta["checks"]["runs"]
        self.assertFalse(runs["ok"])
        self.assertIn("the C-path run failed", runs["failure"])
        self.assertIs(runs["context_unsafe"], False)
        meta, rows = tb.load(r.d)
        self.assertEqual(rows[-1]["answer_ok"], "0")
        self.assertEqual(len(rows), runs["launches"] + 1)

    def test_exception(self):
        r = Owned(geometry_tests.DB64, "db-exception", {"FAKE_RAISE_AT": "mclb_place:5"})
        self.assert_clean(r, 1, "failed")
        self.assertIn("an exception injected at launch 5 of mclb_place", r.meta["error"])

    def test_time_budget(self):
        r = Owned(geometry_tests.DB64, "db-budget", {"FAKE_CHECKS_S": "300"}, runner=BUDGET, left_s=400)
        self.assert_clean(r, 9, "stopped_budget")

    def test_fail_closed(self):
        r = Owned(geometry_tests.DB64, "db-closed", dict(STICKY, FAKE_MCLB_FAIL_LAUNCH_NTH="6"))
        td = self.assert_fail_closed(r)
        self.assertTrue(r.meta["checks"]["c_path_failure"]["context_unsafe"])
        self.assertIn("cheater: staging", td["held"])
        self.assertIn("the hbm region", td["held"])


class TestLink(_Teardown, unittest.TestCase):
    def test_normal_return(self):
        self.assert_clean(Owned(geometry_tests.LINK, "link-normal"), 0, "ok")

    def test_check_failure(self):
        r = Owned(geometry_tests.LINK, "link-check", geometry_tests.DROP_BULK)
        self.assert_clean(r, 3, "check_failed")
        self.assertFalse(r.meta["checks"]["bulk_content"]["ok"])

    def test_timed_failure(self):
        r = Owned(geometry_tests.LINK, "link-timed", {"FAKE_MCLB_FAIL_QUERY_NTH": "3"})
        self.assert_clean(r, 1, "failed")
        self.assertIn("mclb_deliver failed: cuEventQuery (staging slot) failed", r.meta["error"])

    def test_exception(self):
        r = Owned(geometry_tests.LINK, "link-exception", {"FAKE_RAISE_AT": "mclb_verify:2"})
        self.assert_clean(r, 1, "failed")
        self.assertIn("an exception injected at launch 2 of mclb_verify", r.meta["error"])

    def test_time_budget(self):
        r = Owned(geometry_tests.LINK, "link-budget", {"FAKE_PASS_COSTS": json.dumps({"bulk": [10, 10, 270], "gather": 0})},
                  runner=BUDGET, left_s=350)
        self.assert_clean(r, 9, "stopped_budget")

    def test_fail_closed(self):
        r = Owned(geometry_tests.LINK, "link-closed", dict(STICKY, FAKE_MCLB_FAIL_QUERY_NTH="3"))
        td = self.assert_fail_closed(r)
        self.assertIn("the staging ring", td["held"])
        self.assertIn("the host region", td["held"])


def abort(fault, nth=0, hold_ms=500, threads=4, n=2000, emu=None):
    args = ["abort", 4096, 7, n, threads, 16, 32, 2, fault, nth, hold_ms]
    if emu is None:
        p = bs.run_emu(8, args, timeout=120)
    else:
        p = subprocess.run([emu] + [str(x) for x in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=120)
    kv = {}
    for line in p.stdout.splitlines():
        k, _, v = line.partition(" ")
        kv[k.rstrip(":")] = v
    kv["_rc"], kv["_stderr"] = p.returncode, p.stderr
    return kv


class TestWrappedDelivery(unittest.TestCase):
    def check_common(self, kv):
        self.assertEqual(kv["_rc"], 0, kv)
        self.assertEqual(kv["gather_violations"], "0", kv)
        self.assertEqual(kv["driver_violations"], "0", kv)

    def test_success_respects_ownership(self):
        kv = abort(0)
        self.check_common(kv)
        self.assertEqual((kv["rc"], kv["bad"], kv["pending_after"], kv["free_rc"], kv["stop_rc"]),
                         ("0", "0", "0", "0", "0"), kv)

    def test_abort_drains_and_hands_back(self):
        for fault, nths in ((1, (2, 3, 5, 9, 40)), (4, (1, 2, 3, 7, 30))):
            for nth in nths:
                with self.subTest(fault=fault, nth=nth):
                    kv = abort(fault, nth)
                    self.check_common(kv)
                    self.assertEqual(kv["rc"], "-1", kv)
                    self.assertEqual((kv["busy_after"], kv["pending_after"], kv["ctx_unsafe"], kv["pool_unsafe"]),
                                     ("0", "0", "0", "0"), kv)
                    self.assertEqual((kv["rc2"], kv["bad2"], kv["gather_violations2"]), ("0", "0", "0"), kv)
                    self.assertEqual((kv["free_rc"], kv["stop_rc"], kv["pending_end"]), ("0", "0", "0"), kv)

    def test_abort_fails_closed(self):
        for fault in (2, 5):
            with self.subTest(fault=fault):
                kv = abort(fault, 3)
                self.check_common(kv)
                self.assertEqual((kv["rc"], kv["ctx_unsafe"], kv["pool_unsafe"], kv["busy_after"]),
                                 ("-2", "1", "0", "0"), kv)
                self.assertIn("quiescence was not established", kv["error"])
                self.assertEqual(kv["free_rc"], "-1", kv)
        self.assertEqual(abort(5, 3)["pending_after"], "1")

    def test_never_idle_bounded(self):
        kv = abort(3, 3)
        self.check_common(kv)
        self.assertEqual((kv["rc"], kv["ctx_unsafe"], kv["pending_after"], kv["free_rc"]), ("-2", "1", "1", "-1"), kv)
        self.assertIn("not shown idle", kv["error"])
        self.assertGreaterEqual(float(kv["ms"]), 100.0)
        self.assertLess(float(kv["ms"]), 5000.0)

    def test_retirement_bounded_and_terminates(self):
        kv = abort(6, 0, hold_ms=500)
        self.check_common(kv)
        self.assertEqual((kv["rc"], kv["pool_unsafe"], kv["ctx_unsafe"], kv["busy_after"]), ("-2", "1", "1", "1"), kv)
        self.assertIn("did not retire within the bound", kv["error"])
        self.assertEqual((kv["stop_rc"], kv["free_rc"], kv["busy_later"]), ("-1", "-1", "0"), kv)

    def test_model_catches_the_old_abort(self):
        src = os.path.join(helpers.CODE_DIR, "cpu", "mcl_batched.c")
        with open(src) as f:
            text = f.read()
        new = "atomic_store_explicit(&j->cancel, 1, memory_order_release);"
        if new not in text:
            self.skipTest("this library has no cancel to revert")
        out = os.path.join(helpers.build_dir(), "bteardown-oldabort")
        os.makedirs(out, exist_ok=True)
        old_c = os.path.join(out, "mcl_batched.c")
        with open(old_c, "w") as f:
            f.write(text.replace(new, "atomic_store(&j->limit, UINT64_MAX);"))
        with open(os.path.join(helpers.CODE_DIR, "cpu", "mcl_batched.h")) as f:
            header = f.read()
        with open(os.path.join(out, "mcl_batched.h"), "w") as f:
            f.write(header)
        lib_o = os.path.join(out, "mcl_batched.o")
        helpers.compile_cmd(["cc", "-std=c11"] + bs.FLAGS + ["-DMCLB_TEST_HOOKS", "-c", old_c, "-o", lib_o])
        obj = os.path.join(out, "emu_batched_8.o")
        helpers.compile_cmd(["c++", "-std=c++17"] + bs.FLAGS + ["-DLINE_WORDS=8", "-DMCL_DETECT=0",
                                                                "-DMCLB_TEST_HOOKS", "-c",
                                                                os.path.join(bs.EMU, "emu_batched.cpp"), "-o", obj])
        emu = os.path.join(out, "emu_batched_8")
        helpers.compile_cmd(["c++", "-pthread", obj, lib_o, "-o", emu])
        caught = 0
        for fault in (3, 4, 5):
            kv = abort(fault, 3, emu=emu)
            caught += int(kv["gather_violations"])
        self.assertGreater(caught, 0)


def bash_fn(name, path=os.path.join(SLURM, "common.sh")):
    with open(path) as f:
        text = f.read()
    m = re.search(r"(?ms)^%s\(\) \{.*?^\}" % re.escape(name), text)
    return m.group(0) if m else ""


def variants(tag, first_env, fail_closed=True, first_args=None):
    work = os.path.join(helpers.build_dir(), "bteardown-variants-%s" % tag)
    os.makedirs(work)
    log = os.path.join(work, "calls.log")
    fake = os.path.join(work, "py")
    with open(fake, "w") as f:
        f.write('#!/bin/bash\necho "$*" >> "%s"\nn=$(wc -l < "%s" | tr -d " ")\n'
                'if [ "$n" = 1 ]; then exec "%s" "$@" --out-root "%s"; fi\nexit 0\n'
                % (log, log, helpers.gpu_python(), work))
    os.chmod(fake, 0o755)
    db_args = " ".join((first_args or geometry_tests.DB64)[1:])
    script = ('MCL_SKIP_REST=""\n' + bash_fn("mcl") + '\nPY=%s; MCL_FAILED=0\nMCL_JOB_WIDE_STOP=1\n' % fake +
              ("MCL_FAIL_CLOSED=1\n" if fail_closed else "") +
              "mcl detect_batched %s --run-tag one\nmcl detect_batched %s --run-tag two\n"
              "mcl detect_batched %s --run-tag three\necho \"failed=$MCL_FAILED\"\n" % (db_args, db_args, db_args))
    p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, cwd=gp.RUN_DIR, env=bf.env_for(first_env), timeout=900)
    with open(log) as f:
        calls = [l.split()[-1] for l in f.read().splitlines()]
    return calls, p.stdout + p.stderr


def stub_variants(rc, fail_closed):
    script = ('MCL_SKIP_REST=""\n' + bash_fn("mcl") + '\nPY=stub; MCL_FAILED=0\nMCL_JOB_WIDE_STOP=1\n' +
              ("MCL_FAIL_CLOSED=1\n" if fail_closed else "") +
              'n=0\nstub() { n=$((n + 1)); echo "CALLED $n"; [ $n = 1 ] && return %d; return 0; }\n' % rc +
              "mcl detect_batched one\nmcl detect_batched two\nmcl detect_batched three\n")
    p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=60)
    return p.stdout.count("CALLED "), p.stdout


class TestSharedFailures(unittest.TestCase):
    def check_shared(self, r, what):
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual(r.meta.get("status"), "failed")
        sf = r.meta["shared_failure"]
        self.assertIn(what, sf["what"])
        self.assertFalse(sf["fail_closed"])
        self.assertEqual(r.violations, [], r.why())
        pin = r.meta["pinned_host_memory"]["0"]
        self.assertEqual(pin["freed"], pin["allocated"], pin)
        self.assertFalse(os.path.exists(os.path.join(r.d, "results.csv")))

    def test_programs_exit_11(self):
        for args, prog in ((geometry_tests.DB64, "db"), (geometry_tests.LINK, "link")):
            with self.subTest(prog=prog, fault="context"):
                r = Owned(args, "d-ctx-" + prog, {"FAKE_MCLB_FAIL_STREAM_CREATE": "1"})
                self.check_shared(r, "making the C context")
                self.assertIn("mclb_ctx_new failed", r.meta["shared_failure"]["reason"])
            with self.subTest(prog=prog, fault="device allocation"):
                r = Owned(args, "d-alloc-" + prog, {"FAKE_DEVICE_ALLOC_FAIL_NTH": "2"})
                self.check_shared(r, "allocating")
                self.assertIn("cudaErrorMemoryAllocation", r.meta["shared_failure"]["reason"])

    def test_wrapper_skips_the_rest(self):
        calls, out = variants("ctx", {"FAKE_MCLB_FAIL_STREAM_CREATE": "1"})
        self.assertEqual(calls, ["one"], out[-3000:])
        self.assertIn("mcl.detect_batched exit status 11", out)
        self.assertEqual(out.count("SKIPPED python -m mcl.detect_batched"), 2, out[-3000:])
        self.assertIn("a prerequisite all variants share failed", out)
        self.assertIn("failed=1", out)
        calls, out = variants("ctx-open", {"FAKE_MCLB_FAIL_STREAM_CREATE": "1"}, fail_closed=False)
        self.assertEqual(calls, ["one"], out[-3000:])

    def test_unclassified_error_fails_closed(self):
        calls, out = variants("exc", {"FAKE_RAISE_AT": "mclb_place:5"})
        self.assertEqual(calls, ["one"], out[-3000:])
        self.assertIn("mcl.detect_batched exit status 1\n", out)
        self.assertIn("a failure no status classifies (MCL_FAIL_CLOSED", out)
        calls, out = variants("exc-open", {"FAKE_RAISE_AT": "mclb_place:5"}, fail_closed=False)
        self.assertEqual(calls, ["one", "two", "three"], out[-3000:])

    def test_variant_local_statuses_kept(self):
        for rc, fc, want in ((0, True, 3), (3, True, 3), (5, True, 3), (1, True, 1), (2, True, 1), (11, True, 1),
                             (11, False, 1), (1, False, 3), (3, False, 3), (9, False, 1), (137, True, 1)):
            with self.subTest(rc=rc, fail_closed=fc):
                n, out = stub_variants(rc, fc)
                self.assertEqual(n, want, out)

    def test_job_scripts(self):
        for name in ("link.sbatch", "detect_batched_64.sbatch", "detect_batched_128.sbatch"):
            with open(os.path.join(SLURM, name)) as f:
                text = f.read()
            self.assertIn("\nMCL_JOB_WIDE_STOP=1\n", text, name)
            self.assertRegex(text, r"\nMCL_FAIL_CLOSED=1\s", name)
        with open(os.path.join(SLURM, "detect_peer.sbatch")) as f:
            self.assertNotIn("MCL_FAIL_CLOSED", f.read())


if __name__ == "__main__":
    unittest.main()
