import json
import os
import re
import subprocess
import unittest

import batched_support as bs
import helpers
import test_batched as tb
import test_gpu_paths as gp
import test_batched_evidence as bf
import test_batched_geometry as geometry_tests
import test_batched_teardown as teardown_tests

RUNNER = os.path.join(gp.RUN_DIR, "tests", "exitpath_batched.py")
DB_CLOSED = dict(teardown_tests.STICKY, FAKE_MCLB_FAIL_LAUNCH_NTH="6")
LINK_CLOSED = dict(teardown_tests.STICKY, FAKE_MCLB_FAIL_QUERY_NTH="3")
QNS = "quiescence not shown"
REL = "release error after quiescence"


class Exit(object):
    def __init__(self, args, tag, faults=(), extra=None, pending=True):
        self.out = os.path.join(helpers.build_dir(), "bexit-%s" % tag)
        os.makedirs(self.out)
        self.own_log = os.path.join(self.out, "ownership.log")
        self.free_log = os.path.join(self.out, "free.log")
        self.marker = os.path.join(self.out, "atexit.marker")
        self.dummy_log = os.path.join(self.out, "dummy.log")
        env = {"FAKE_OWNERSHIP_LOG": self.own_log, "FAKE_FREE_LOG": self.free_log, "EXIT_MARKER": self.marker,
               "EXIT_FAULT": ",".join(faults), "DUMMY_LOG": self.dummy_log}
        if pending:
            env["FAKE_MCLB_PENDING"] = "1"
        env.update(extra or {})
        self.p = subprocess.run([helpers.gpu_python(), RUNNER] + list(args) + ["--out-root", self.out],
                                cwd=gp.RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True, env=bf.env_for(env), timeout=900)
        prog = args[0].split(".")[1]
        dirs = tb.run_dirs(self.out, prog)
        self.d = dirs[0] if len(dirs) == 1 else None
        self.meta = {}
        if self.d:
            with open(os.path.join(self.d, "meta.json")) as f:
                self.meta = json.load(f)
        self.violations = teardown_tests.read_lines(self.own_log)
        self.frees = teardown_tests.read_lines(self.free_log)
        self.host_frees = [x for x in self.frees if x.startswith("host ")]
        self.atexit = os.path.exists(self.marker)
        self.dummy = teardown_tests.read_lines(self.dummy_log)

    def why(self):
        return (self.p.returncode, self.atexit, self.violations[:5], self.p.stdout[-1500:], self.p.stderr[-2500:])

    def has(self, name):
        return bool(self.d) and os.path.exists(os.path.join(self.d, name))


class TestHardExit(unittest.TestCase):
    def assert_hard(self, r):
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertFalse(r.atexit, r.why())
        self.assertEqual(r.violations, [], r.why())
        self.assertEqual(r.host_frees, [], r.why())
        self.assertIn("FAIL CLOSED: run ", r.p.stderr)
        self.assertIn("ends by os._exit(11)", r.p.stderr)

    def assert_record(self, r):
        self.assertEqual(r.meta.get("status"), "failed", r.why())
        sf = r.meta["shared_failure"]
        self.assertTrue(sf["fail_closed"])
        self.assertEqual(sf["kind"], QNS)
        self.assertTrue(r.meta["teardown"]["fail_closed"])
        pin = r.meta["pinned_host_memory"]["0"]
        self.assertEqual(pin["freed"], 0, pin)
        self.assertEqual(pin["held_at_close"], pin["allocated"], pin)

    def test_control_without_reporting_fault(self):
        r = Exit(geometry_tests.DB64, "hard-exit-control", (), DB_CLOSED)
        self.assert_hard(r)
        self.assert_record(r)

    def test_final_meta_write_enospc(self):
        r = Exit(geometry_tests.DB64, "hard-exit-enospc", ["meta_enospc"], DB_CLOSED)
        self.assert_hard(r)
        self.assertEqual(r.meta.get("status"), "running", r.why())
        self.assertIn("OSError", r.p.stderr)
        self.assertIn("No space left on device", r.p.stderr)

    def test_failing_flush(self):
        r = Exit(geometry_tests.DB64, "hard-exit-flush", ["flush"], DB_CLOSED)
        self.assert_hard(r)
        self.assert_record(r)

    def test_term_after_the_verdict(self):
        r = Exit(geometry_tests.DB64, "hard-exit-term-verdict", ["term_after_verdict"], DB_CLOSED)
        self.assert_hard(r)
        self.assert_record(r)
        self.assertIn("signal(s) 15 recorded, not acted on", r.p.stderr)

    def test_term_at_handler_restoration(self):
        r = Exit(geometry_tests.DB64, "hard-exit-term-restore", ["term_at_restore"], DB_CLOSED)
        self.assert_hard(r)
        self.assert_record(r)

    def test_everything_at_once(self):
        r = Exit(geometry_tests.DB64, "hard-exit-all", ["meta_enospc", "flush", "term_after_verdict", "term_at_restore"], DB_CLOSED)
        self.assert_hard(r)

    def test_link(self):
        for faults in (["meta_enospc"], ["flush"], ["term_after_verdict"]):
            with self.subTest(faults=faults):
                r = Exit(geometry_tests.LINK, "hard-exit-link-" + faults[0], faults, LINK_CLOSED)
                self.assert_hard(r)

    def test_first_gpu_work(self):
        for args, prog in ((geometry_tests.DB64, "detect_batched"), (gp.SMOKE_STEPS[2], "chase")):
            with self.subTest(prog=prog):
                r = Exit(args, "hard-exit-first-" + prog, ["first_sync"], pending=False)
                self.assertEqual(r.p.returncode, 11, r.why())
                self.assertFalse(r.atexit, r.why())
                self.assertEqual(r.dummy, [], r.why())
                sf = r.meta["shared_failure"]
                self.assertTrue(sf["fail_closed"])
                self.assertEqual(sf["kind"], QNS)
                self.assertIn("the dummy word zeroed on its nonblocking stream", sf["latch"])
                self.assertEqual(r.meta["status"], "failed")
                self.assertNotIn("teardown", r.meta)

    def test_first_gpu_work_control(self):
        r = Exit(gp.SMOKE_STEPS[2], "hard-exit-first-control", (), pending=False)
        self.assertEqual(r.p.returncode, 0, r.why())
        self.assertTrue(r.atexit, r.why())
        self.assertEqual(r.dummy, ["the GPU's dummy word released"], r.why())


class TestCleanupFailure(unittest.TestCase):
    def assert_failed(self, r, kind, what):
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual(r.meta.get("status"), "failed", r.why())
        self.assertEqual(r.violations, [], r.why())
        sf = r.meta["shared_failure"]
        self.assertEqual(sf["kind"], kind, sf)
        self.assertEqual(sf["fail_closed"], kind == QNS, sf)
        self.assertIn(what, sf["what"] + " " + sf["reason"])
        self.assertFalse(r.has("summary.csv"), r.why())
        self.assertTrue(r.has("summary-withheld.json"), r.why())
        self.assertIn("SHARED PREREQUISITE FAILED (exit status 11, job-wide", r.meta["error"])
        return sf

    def test_release_error_after_quiescence(self):
        for args, prog in ((geometry_tests.DB64, "db"), (geometry_tests.LINK, "link")):
            with self.subTest(prog=prog):
                r = Exit(args, "cleanup-release-" + prog, ["release_error"])
                self.assert_failed(r, REL, "freeHost failed")
                td = r.meta["teardown"]
                self.assertEqual((td["verdict"], td["completed"], td["fail_closed"]), (REL, False, False), td)
                self.assertTrue(td["failed_steps"])
                self.assertTrue(any("quiescent (at the teardown)" == s for s in td["steps"]), td)
                pin = r.meta["pinned_host_memory"]["0"]
                self.assertGreater(pin["live"], 0, pin)
                self.assertTrue(pin["release_errors"], pin)
                self.assertTrue(r.atexit)

    def test_release_error_in_the_gpu_close(self):
        r = Exit(geometry_tests.DB64, "cleanup-close-release", ["close_release_error"])
        self.assert_failed(r, REL, "closing the GPU")
        self.assertTrue(r.meta["teardown"]["completed"])
        self.assertEqual([c["kind"] for c in r.meta["cleanup_failures"]], [REL])

    def test_refusal_during_the_gpu_close(self):
        r = Exit(geometry_tests.DB64, "cleanup-close-sync", ["close_sync"])
        self.assert_failed(r, QNS, "closing GPU 0")
        self.assertFalse(r.atexit, r.why())
        self.assertTrue(r.meta["teardown"]["completed"])
        self.assertIn("GpuCloseError", r.meta["pinned_host_memory"]["0"]["error"])
        self.assertGreater(r.meta["pinned_host_memory"]["0"]["live"], 0)
        self.assertEqual([c["kind"] for c in r.meta["cleanup_failures"]], [QNS])

    def test_pool_that_cannot_be_stopped(self):
        r = Exit(geometry_tests.DB64, "cleanup-pool", ["pool_refuses"])
        self.assert_failed(r, QNS, "stopping the worker pool")
        self.assertFalse(r.atexit, r.why())
        self.assertEqual(r.host_frees, [], r.why())
        self.assertEqual(r.meta["teardown"]["where"], "stopping the worker pool")

    def test_missing_teardown(self):
        r = Exit(geometry_tests.DB64, "cleanup-missing", ["no_teardown"])
        self.assert_failed(r, QNS, "batched teardown")
        self.assertFalse(r.atexit, r.why())
        self.assertEqual(r.host_frees, [], r.why())
        steps = [c["step"] for c in r.meta["cleanup_failures"]]
        self.assertIn("the batched teardown (mcl/batched.py Teardown)", steps)

    def test_told_apart(self):
        a = Exit(geometry_tests.DB64, "cleanup-apart-closed", (), DB_CLOSED).meta
        b = Exit(geometry_tests.DB64, "cleanup-apart-release", ["release_error"]).meta
        self.assertEqual((a["teardown"]["verdict"], a["shared_failure"]["kind"]), (QNS, QNS))
        self.assertEqual((b["teardown"]["verdict"], b["shared_failure"]["kind"]), (REL, REL))

    def test_wrapper_skips_the_rest(self):
        for fc in (True, False):
            with self.subTest(fail_closed=fc):
                calls, out = runner_variants("cleanup-%s" % fc, {"EXIT_FAULT": "release_error"}, fail_closed=fc)
                self.assertEqual(calls, ["one"], out[-3000:])
                self.assertIn("mcl.detect_batched exit status 11", out)
                self.assertEqual(out.count("SKIPPED python -m mcl.detect_batched"), 2, out[-3000:])
                self.assertIn("failed=1", out)


def runner_variants(tag, first_env, fail_closed=True):
    work = os.path.join(helpers.build_dir(), "bexit-variants-%s" % tag)
    os.makedirs(work)
    log = os.path.join(work, "calls.log")
    fake = os.path.join(work, "py")
    with open(fake, "w") as f:
        f.write('#!/bin/bash\necho "$*" >> "%s"\nn=$(wc -l < "%s" | tr -d " ")\n'
                'if [ "$n" = 1 ]; then shift; mod="$1"; shift; exec "%s" "%s" "$mod" "$@" --out-root "%s"; fi\n'
                'exit 0\n' % (log, log, helpers.gpu_python(), RUNNER, work))
    os.chmod(fake, 0o755)
    db_args = " ".join(geometry_tests.DB64[1:])
    script = ('MCL_SKIP_REST=""\n' + teardown_tests.bash_fn("mcl") + '\nPY=%s; MCL_FAILED=0\nMCL_JOB_WIDE_STOP=1\n' % fake +
              ("MCL_FAIL_CLOSED=1\n" if fail_closed else "") +
              "mcl detect_batched %s --run-tag one\nmcl detect_batched %s --run-tag two\n"
              "mcl detect_batched %s --run-tag three\necho \"failed=$MCL_FAILED\"\n" % (db_args, db_args, db_args))
    env = bf.env_for(dict(first_env, FAKE_MCLB_PENDING="1"))
    p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, cwd=gp.RUN_DIR, env=env, timeout=900)
    with open(log) as f:
        calls = [l.split()[-1] for l in f.read().splitlines()]
    return calls, p.stdout + p.stderr


SMOKE = os.path.join(teardown_tests.SLURM, "smoke.sbatch")
STUB = r'''
stub() {
    local prog="${2#mcl.}"
    # (only mcl.detect has these two routes' names; mcl.remote --slow-route peer is still `remote`)
    if [ "$prog" = detect ]; then
        case " $* " in (*" --slow-route peer "*) prog=detect_peer ;; (*" --slow-route regen-pad "*) prog=detect_regen ;; esac
    fi
    echo "RUN $prog switch=${MCL_SMOKE_BATCHED-unset} stop=[${MCL_SMOKE_STOP:-}]"
    local v="RC_$prog"
    return "${!v:-0}"
}
'''


def whole_smoke(stub, env_extra, batched=None, timeout=120, base_env=None):
    import tempfile
    d = tempfile.mkdtemp(prefix="smoke-root-", dir=helpers.build_dir())
    os.makedirs(os.path.join(d, "code", "measure-cost-law", "slurm"))
    with open(os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh"), "w") as f:
        f.write(stub + 'MCL_SKIP_REST=""\nMCL_FAILED=0\nPY=stub\nMCL_NUMA_NODE=none\nMCL_HOST_SIZE=64KiB\n' +
                "\n".join(teardown_tests.bash_fn(n) for n in ("mcl", "mcl_optional", "mcl_finish")) + "\n")
    env = {k: v for k, v in (os.environ if base_env is None else base_env).items()
           if not k.startswith(("RC_", "MCL_"))}
    env.update(env_extra)
    env["MCL_ROOT"] = d
    if batched is not None:
        env["MCL_SMOKE_BATCHED"] = batched
    p = subprocess.run(["bash", SMOKE], stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=d,
                       universal_newlines=True, env=env, timeout=timeout)
    runs = re.findall(r"(?m)^RUN (\S+) switch=(\S+) stop=\[(.*)\]$", p.stdout)
    return p.returncode, runs, p.stdout + p.stderr


def smoke_sequence(rcs, batched=None):
    rc, runs, log = whole_smoke(STUB, {"RC_" + k: str(v) for k, v in rcs.items()}, batched)
    want = batched if batched is not None else "1"
    bad = [(n, s) for n, s, _ in runs if s != want]
    assert not bad, ("a step saw another switch than %s: %s" % (want, bad), log[-2000:])
    return rc, [(n, stop) for n, _, stop in runs], log


REQUIRED = ["selfcheck", "pinprobe", "chase", "latency", "throughput", "cpu_route", "detect"]


class TestSmokeSequence(unittest.TestCase):
    def check_stop(self, rcs, ran, skipped, batched=None):
        rc, runs, log = smoke_sequence(rcs, batched)
        names = [n for n, _ in runs]
        for prog, want in rcs.items():
            self.assertIn(prog, names, log[-3000:])
            self.assertRegex(log, r"mcl\.%s exit status %d" % ("detect" if prog in ("detect_peer", "detect_regen")
                                                               else prog, want))
        self.assertEqual(names, REQUIRED + ran + ["smoke_report"], log[-3000:])
        for prog in skipped:
            self.assertRegex(log, r"SKIPPED python -m mcl\.%s .*no further GPU step runs" % prog)
        stop = dict(runs)["smoke_report"]
        self.assertIn("no further GPU step runs, and this job opens no gate", stop)
        self.assertIn("JOB-WIDE STOP", log)
        self.assertEqual(rc, 1, log[-3000:])
        self.assertIn("job done, failed=1", log)
        return log

    def test_link_11(self):
        log = self.check_stop({"link": 11}, ["link"], ["detect_batched", "detect"])
        self.assertIn("mcl.link ended with exit status 11", log)

    def test_detect_batched_11(self):
        self.check_stop({"detect_batched": 11}, ["link", "detect_batched"], ["detect"])

    def test_other_job_wide_statuses_and_cancellation(self):
        for rc in (6, 7, 8, 9, 130, 143):
            with self.subTest(rc=rc):
                self.check_stop({"link": rc}, ["link"], ["detect_batched", "detect"])

    def test_peer_step_11(self):
        self.check_stop({"detect_peer": 11}, ["link", "detect_batched", "detect_peer"], ["detect"], batched="1")
        self.check_stop({"detect_peer": 11}, ["detect_peer"], ["detect"], batched="0")

    def test_regen_step_11(self):
        self.check_stop({"detect_regen": 11}, ["link", "detect_batched", "detect_peer", "detect_regen"], [],
                        batched="1")
        self.check_stop({"detect_regen": 11}, ["detect_peer", "detect_regen"], [], batched="0")

    def test_default_runs_the_batched_steps(self):
        rc, runs, log = smoke_sequence({})
        self.assertEqual([n for n, _ in runs], REQUIRED + ["link", "detect_batched", "detect_peer", "detect_regen",
                                                           "smoke_report"], log[-3000:])
        self.assertEqual(rc, 0, log[-3000:])

    def test_refused_switch_runs_nothing(self):
        for bad in ("", "2", "yes"):
            with self.subTest(value=bad):
                rc, runs, log = whole_smoke(STUB, {}, batched=bad)
                self.assertEqual(rc, 2, log[-2000:])
                self.assertEqual(runs, [], log[-2000:])

    def test_required_step_11(self):
        rc, runs, log = smoke_sequence({"chase": 11})
        self.assertEqual([n for n, _ in runs], ["selfcheck", "pinprobe", "chase", "smoke_report"], log[-3000:])
        self.assertEqual(log.count("SKIPPED python -m mcl."), 8, log[-3000:])
        self.assertTrue(dict(runs)["smoke_report"])
        self.assertEqual(rc, 1)

    def test_ordinary_optional_failures_unchanged(self):
        rc, runs, log = smoke_sequence({"link": 1, "detect_batched": 3, "detect_peer": 10, "detect_regen": 3})
        self.assertEqual([n for n, _ in runs], REQUIRED + ["link", "detect_batched", "detect_peer", "detect_regen",
                                                           "smoke_report"])
        self.assertEqual(dict(runs)["smoke_report"], "")
        self.assertNotIn("SKIPPED", log)
        self.assertEqual(rc, 0, log[-3000:])

    def test_all_pass(self):
        rc, runs, log = smoke_sequence({})
        self.assertEqual(rc, 0, log[-3000:])
        self.assertEqual(dict(runs)["smoke_report"], "")

    def test_batched_off_peer_ordinary(self):
        rc, runs, log = smoke_sequence({"detect_peer": 10}, batched="0")
        self.assertEqual([n for n, _ in runs], REQUIRED + ["detect_peer", "detect_regen", "smoke_report"])
        self.assertEqual(rc, 0, log[-3000:])


class TestReportAndGate(gp.FakeGpuBase):
    def smoke(self, job, extra=()):
        for s in gp.SMOKE_STEPS:
            self.ok(gp.py(s + ["--run-tag", "smoke"], self.out, job=job, extra_env=gp.CAMPAIGN_ENV))
        for args, env, want in extra:
            p = gp.py(args + ["--run-tag", "smoke"], self.out, job=job, extra_env=dict(gp.CAMPAIGN_ENV, **env))
            self.assertEqual(p.returncode, want, (p.stdout[-1500:], p.stderr[-1500:]))

    def report(self, job, stop=None):
        env = dict(gp.CAMPAIGN_ENV)
        if stop:
            env["MCL_SMOKE_STOP"] = stop
        p = gp.py(["mcl.smoke_report", "--job", job], self.out, extra_env=env)
        names = sorted((f for f in os.listdir(self.out) if f.startswith("smoke-report-j%s" % job)),
                       key=lambda f: (len(f), f))
        with open(os.path.join(self.out, names[-1])) as f:
            return p, json.load(f)

    def gate(self, job):
        return gp.py(["mcl.gate", "--smoke-passed", job, "--constraint", "gpu", "--host-size", "64KiB",
                      "--cluster", "fakecluster"], self.out)

    def stop_item(self, rep):
        (it,) = [i for i in rep["items"] if i["kind"] == "stop/job-wide"]
        self.assertTrue(it["required"])
        return it

    def test_recorded_stop_closes_every_gate(self):
        self.smoke("951")
        p, rep = self.report("951", stop="the optional step mcl.link ended with exit status 11 (test)")
        self.assertEqual(p.returncode, 3, p.stdout[-2000:])
        self.assertEqual(rep["verdict"], "FAIL: production jobs must not run")
        it = self.stop_item(rep)
        self.assertEqual(it["result"], "FLAG")
        self.assertIn("mcl.link ended with exit status 11", it["detail"])
        self.assertTrue(os.path.exists(os.path.join(self.out, "smoke-stop-j951.json")))
        p, rep2 = self.report("951")
        self.assertEqual(self.stop_item(rep2)["result"], "FLAG")
        q = self.gate("951")
        self.assertEqual(q.returncode, 3, q.stdout)
        self.assertIn("GATE CLOSED", q.stdout)
        self.assertIn("stop/job-wide", q.stdout)

    def test_control_no_stop(self):
        self.smoke("952")
        p, rep = self.report("952")
        self.assertEqual(rep["verdict"], "PASS", p.stdout[-2000:])
        self.assertEqual(self.stop_item(rep)["result"], "PASS")
        self.assertEqual(self.gate("952").returncode, 0)

    def test_a_runs_own_fail_closed_record_closes_the_gate(self):
        env = bs.fake_env(dict(DB_CLOSED, FAKE_MCLB_PENDING="1"))
        self.smoke("953", extra=[(geometry_tests.DB64, env, 11)])
        p, rep = self.report("953")
        it = self.stop_item(rep)
        self.assertEqual(it["result"], "FLAG")
        self.assertIn("FAIL CLOSED", it["detail"])
        self.assertEqual(rep["verdict"], "FAIL: production jobs must not run")
        self.assertEqual(self.gate("953").returncode, 3)

    def test_job_stops_rules(self):
        from mcl import smoke_report
        os.makedirs(self.out, exist_ok=True)
        metas = {"a": {"status": "ok"}, "b": {"status": "running"}, "c": {"status": "failed", "terminated_by_signal": 15},
                 "d": {"status": "failed", "shared_failure": {"exit_status": 11, "kind": REL, "what": "x"}}}
        out = smoke_report.job_stops(self.out, "954", metas)
        self.assertEqual([x.split(":")[0] for x in out], ["b", "c", "d"])
        self.assertEqual(smoke_report.job_stops(self.out, "954", {"a": {"status": "ok"}}), [])
        env = lambda n: {"host": {"env": {"SLURM_RESTART_COUNT": str(n)}}}
        metas = {"e0": dict(env(0), status="running"), "s0": dict(env(0), status="failed", terminated_by_signal=15),
                 "f0": dict(env(0), status="failed", shared_failure={"exit_status": 11, "fail_closed": True}),
                 "r1": dict(env(1), status="running"), "ok1": dict(env(1), status="ok")}
        out = smoke_report.job_stops(self.out, "954", metas, selected=1)
        self.assertEqual([x.split(":")[0] for x in out], ["f0", "r1"])


if __name__ == "__main__":
    unittest.main()
