import json
import os
import re
import subprocess
import unittest

import helpers
import test_batched as tb
import test_gpu_paths as gp
import test_batched_evidence as bf
import test_batched_geometry as geometry_tests
import test_batched_teardown as teardown_tests
import test_batched_exit as exit_tests

HANDOFF = os.path.join(gp.RUN_DIR, "tests", "handoff_batched.py")
QNS = exit_tests.QNS
REL = exit_tests.REL
TD_STEP = "the batched teardown (mcl/batched.py Teardown)"


class Handoff(object):
    def __init__(self, scope, at, tag, how="call"):
        self.out = os.path.join(helpers.build_dir(), "bhandoff-handoff-%s" % tag)
        os.makedirs(self.out)
        self.free_log = os.path.join(self.out, "free.log")
        env = {"HANDOFF_OUT": self.out, "HANDOFF_SCOPE": scope, "HANDOFF_AT": str(at), "HANDOFF_HOW": how,
               "FAKE_FREE_LOG": self.free_log}
        self.p = subprocess.run([helpers.gpu_python(), HANDOFF], cwd=gp.RUN_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True, env=bf.env_for(env), timeout=300)
        self.probe = self._json("probe.json")
        self.readers = self._json("readers.json")
        self.atexit = os.path.exists(os.path.join(self.out, "atexit.marker"))
        self.frees = teardown_tests.read_lines(self.free_log)
        runs = os.path.join(self.out, "runs")
        dirs = tb.run_dirs(runs, "handoff") if os.path.isdir(runs) else []
        self.meta = {}
        if len(dirs) == 1:
            with open(os.path.join(dirs[0], "meta.json")) as f:
                self.meta = json.load(f)

    def _json(self, name):
        p = os.path.join(self.out, name)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)

    def why(self):
        return (self.p.returncode, self.atexit, self.probe, self.frees[:6], self.p.stdout[-1200:],
                self.p.stderr[-2500:])

    def td_done(self):
        return dict((n, d) for n, d in (self.probe or {}).get("required_done", [])).get(TD_STEP)


def count(scope, tag=""):
    r = Handoff(scope, 0, "%s-count%s" % (scope, tag))
    assert r.probe is not None, r.why()
    return r.probe["lines"], r


class TestHandoff(unittest.TestCase):
    def assert_held(self, r, k):
        ctx = (k,) + r.why()
        self.assertIsNotNone(r.probe, ctx)
        done, latch, held = r.td_done(), r.probe["latch"], r.probe["held"]
        self.assertFalse(done is True and (not latch or not held), ctx)
        self.assertNotIn(r.probe["state"], ("done", "release_failed", "releasing"), ctx)
        self.assertEqual(r.frees, [], ctx)
        self.assertEqual(r.probe["pinned_stats"].get("freed"), 0, ctx)
        self.assertEqual(r.p.returncode, 11, ctx)
        self.assertFalse(r.atexit, ctx)
        self.assertIn("FAIL CLOSED: run ", r.p.stderr, ctx)

    def every_line(self, scope, how):
        n, base = count(scope, "-" + how)
        self.assertGreaterEqual(n, 8, base.why())
        self.assert_held(base, 0)
        wheres = []
        for k in range(1, n + 1):
            with self.subTest(k=k):
                r = Handoff(scope, k, "%s-%s-%d" % (scope, how, k), how=how)
                self.assertTrue(r.probe and r.probe["injected"], (k,) + r.why())
                self.assert_held(r, k)
                wheres.append("%s/%s" % (r.probe["injected"][0]["where"], r.probe["injected"][0]["handler"])
                              if r.probe and r.probe["injected"] else "-")
        print("\n  %s (%s): %d line events, TERM injected at each: %s" % (scope, how, n, ", ".join(wheres)))
        return n

    def test_term_at_every_line_of_the_failed_transition(self):
        self.every_line("transition", "call")

    def test_real_sigterm_at_every_line_of_the_failed_transition(self):
        self.every_line("transition", "kill")

    def test_repeated_term_at_every_line_of_the_entry_to_the_finalisation(self):
        self.every_line("entry", "call")

    def test_single_term_at_the_entry_after_a_clean_body(self):
        n, base = count("entry_clean")
        self.assertGreaterEqual(n, 8, base.why())
        self.assertEqual(base.p.returncode, 0, base.why())
        self.assertEqual(base.probe["state"], "done", base.why())
        seen = []
        for k in range(1, n + 1):
            with self.subTest(k=k):
                r = Handoff("entry_clean", k, "entry-clean-%d" % k)
                ctx = (k,) + r.why()
                seen.append("%s:%s" % ((r.probe or {}).get("injected", [{}])[0].get("where"), r.meta.get("status")))
                self.assertIsNotNone(r.probe, ctx)
                self.assertEqual(r.probe["state"], "done", ctx)
                self.assertEqual(r.td_done(), True, ctx)
                self.assertFalse(r.probe["latch"], ctx)
                self.assertEqual(r.p.returncode, 143, ctx)
                self.assertIn(r.meta.get("status"), ("failed", "ok"), ctx)
                if r.meta.get("status") == "ok":
                    self.assertNotIn("terminated_during_finalisation", r.meta, ctx)
        print("\n  entry_clean: %d line events; at each (where: status): %s" % (n, ", ".join(seen)))

    def test_auditors_intermediate_state(self):
        r = Handoff("auditor", 0, "auditor")
        rd = r.readers
        self.assertIsNotNone(rd, r.why())
        self.assertEqual((rd["latch_before"], rd["held_before"]), (False, None), rd)
        self.assertEqual(dict(rd["required_done"]).get(TD_STEP), False, rd)
        self.assertTrue(rd["holding"], rd)
        self.assertEqual(rd["finish_freed"], 0, rd)
        self.assertEqual(rd["close"], "GpuCloseError", rd)
        self.assertEqual(rd["close_freed"], 0, rd)
        self.assertTrue(rd["latch_after"], rd)
        self.assertTrue(rd["held_after"], rd)
        self.assertEqual(r.frees, [], r.why())
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertFalse(r.atexit, r.why())


def destroy_env(tag, which):
    log = os.path.join(helpers.build_dir(), "bhandoff-destroy-%s.log" % tag)
    return {"FAKE_MCLB_DESTROY_ERROR": which, "FAKE_MCLB_DESTROY_LOG": log}, log


class TestNativeRelease(unittest.TestCase):
    def assert_release_failed(self, r, op):
        exit_tests.TestCleanupFailure.assert_failed(self, r, REL, op)
        td = r.meta["teardown"]
        self.assertEqual((td["verdict"], td["completed"], td["fail_closed"]), (REL, False, False), td)
        self.assertTrue(any(op in s for s in td["failed_steps"]), td)
        self.assertTrue(any(s == "quiescent (at the teardown)" for s in td["steps"]), td)
        self.assertTrue(r.atexit, r.why())
        return td

    def destroy_lines(self, log, kind):
        lines = [x.split() for x in teardown_tests.read_lines(log)]
        return [int(rc) for k, rc in lines if k == kind]

    def failed_counts(self, td):
        ms = re.findall(r"(\d+) of (\d+) destroy call\(s\) of the C context failed", " ".join(td["failed_steps"]))
        self.assertTrue(ms, td)
        return sum(int(a) for a, _ in ms), sum(int(b) for _, b in ms)

    def test_detect_event_destroy_error_400(self):
        env, log = destroy_env("detect-event", "event")
        r = exit_tests.Exit(geometry_tests.DB64, "native-destroy-detect", (), env)
        td = self.assert_release_failed(r, "cuEventDestroy")
        rcs = self.destroy_lines(log, "event")
        self.assertTrue(rcs and all(rc == 400 for rc in rcs), rcs)
        failed, calls = self.failed_counts(td)
        self.assertEqual(failed, len(rcs), td)
        self.assertEqual(calls, len(rcs) + len(self.destroy_lines(log, "stream")), td)
        self.assertIn("CUDA error 400", " ".join(td["failed_steps"]))
        print("\n  detect_batched: %d event destroys, all 400; %d calls in all" % (len(rcs), calls))

    def test_link_stream_destroy_error_400(self):
        env, log = destroy_env("link-stream", "stream")
        r = exit_tests.Exit(geometry_tests.LINK, "native-destroy-link", (), env)
        td = self.assert_release_failed(r, "cuStreamDestroy")
        rcs = self.destroy_lines(log, "stream")
        self.assertTrue(rcs and all(rc == 400 for rc in rcs), rcs)
        failed, calls = self.failed_counts(td)
        self.assertEqual(failed, len(rcs), td)
        print("\n  link: %d stream destroys, all 400; %d calls in all" % (len(rcs), calls))

    def test_control_destroys_succeed(self):
        for args, prog in ((geometry_tests.DB64, "detect"), (geometry_tests.LINK, "link")):
            with self.subTest(prog=prog):
                env, log = destroy_env("control-%s" % prog, "")
                r = exit_tests.Exit(args, "native-destroy-control-%s" % prog, (), env)
                self.assertEqual(r.p.returncode, 0, r.why())
                self.assertEqual(r.meta.get("status"), "ok", r.why())
                self.assertTrue(r.meta["teardown"]["completed"], r.meta["teardown"])
                self.assertNotIn("shared_failure", r.meta)
                self.assertTrue(r.has("summary.csv"), r.why())
                rcs = self.destroy_lines(log, "event") + self.destroy_lines(log, "stream")
                self.assertTrue(rcs and all(rc == 0 for rc in rcs), rcs)

    def test_join_error(self):
        r = exit_tests.Exit(geometry_tests.DB64, "native-join", ["join_error"])
        td = self.assert_release_failed(r, "pthread_join")
        self.assertIn("worker pool stopped; a join FAILED", td["steps"])

    def assert_job_wide_without_record(self, r):
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual(r.meta.get("status"), "running", r.why())
        self.assertIn("RECORD INCOMPLETE", r.p.stderr)
        self.assertIn("No space left on device", r.p.stderr)
        self.assertFalse(r.has("summary.csv"), r.why())
        self.assertEqual(r.violations, [], r.why())

    def test_release_error_with_final_meta_enospc(self):
        for args, prog in ((geometry_tests.DB64, "detect"), (geometry_tests.LINK, "link")):
            with self.subTest(prog=prog):
                r = exit_tests.Exit(args, "native-rel-enospc-%s" % prog, ["release_error", "meta_enospc"])
                self.assert_job_wide_without_record(r)

    def test_destroy_error_with_final_meta_enospc(self):
        env, _ = destroy_env("enospc", "event")
        r = exit_tests.Exit(geometry_tests.DB64, "native-destroy-enospc", ["meta_enospc"], env)
        self.assert_job_wide_without_record(r)

    def test_ordinary_failure_with_enospc_unchanged(self):
        r = exit_tests.Exit(geometry_tests.DB64, "native-plain-enospc", ["meta_enospc"])
        self.assertEqual(r.p.returncode, 1, r.why())
        self.assertNotIn("RECORD INCOMPLETE", r.p.stderr)

    def test_calibration_wrapper(self):
        env, _ = destroy_env("wrapper", "event")
        cases = (("destroy", env), ("rel-enospc", {"EXIT_FAULT": "release_error,meta_enospc"}))
        for name, first_env in cases:
            for fc in (True, False):
                with self.subTest(case=name, fail_closed=fc):
                    calls, out = exit_tests.runner_variants("calibration-%s-%s" % (name, fc), first_env, fail_closed=fc)
                    self.assertEqual(calls, ["one"], out[-3000:])
                    self.assertIn("mcl.detect_batched exit status 11", out)
                    self.assertEqual(out.count("SKIPPED python -m mcl.detect_batched"), 2, out[-3000:])
                    self.assertIn("failed=1", out)

    def test_optional_smoke_sequence(self):
        env, _ = destroy_env("smoke-link", "stream")
        rc, runs, log = real_smoke_sequence("link-destroy", "link", geometry_tests.LINK, env)
        self.assert_stopped(rc, runs, log, ["link"], ["detect_batched", "detect"])
        rc, runs, log = real_smoke_sequence("link-rel-enospc", "link", geometry_tests.LINK,
                                            {"EXIT_FAULT": "release_error,meta_enospc"})
        self.assert_stopped(rc, runs, log, ["link"], ["detect_batched", "detect"])
        env, _ = destroy_env("smoke-db", "event")
        rc, runs, log = real_smoke_sequence("db-destroy", "detect_batched", geometry_tests.DB64, env)
        self.assert_stopped(rc, runs, log, ["link", "detect_batched"], ["detect"])

    def test_optional_smoke_sequence_control(self):
        env, _ = destroy_env("smoke-control", "")
        rc, runs, log = real_smoke_sequence("link-control", "link", geometry_tests.LINK, env)
        self.assertEqual([n for n, _ in runs], exit_tests.REQUIRED + ["link", "detect_batched", "detect_peer", "detect_regen",
                                                               "smoke_report"], log[-3000:])
        self.assertIn("mcl.link exit status 0 (optional step)", log)
        self.assertNotIn("SKIPPED", log)
        self.assertEqual(rc, 0, log[-3000:])

    def assert_stopped(self, rc, runs, log, ran, skipped):
        names = [n for n, _ in runs]
        self.assertEqual(names, exit_tests.REQUIRED + ran + ["smoke_report"], log[-3000:])
        self.assertRegex(log, r"mcl\.%s exit status 11 \(optional step\)" % ran[-1])
        for prog in skipped:
            self.assertRegex(log, r"SKIPPED python -m mcl\.%s .*no further GPU step runs" % prog)
        self.assertIn("no further GPU step runs, and this job opens no gate", dict(runs)["smoke_report"])
        self.assertEqual(rc, 1, log[-3000:])
        self.assertIn("job done, failed=1", log)


STUB_REAL = r'''
stub() {
    local prog="${2#mcl.}"
    case " $* " in (*" --slow-route peer "*) prog=detect_peer ;; (*" --slow-route regen-pad "*) prog=detect_regen ;; esac
    echo "RUN $prog switch=${MCL_SMOKE_BATCHED-unset} stop=[${MCL_SMOKE_STOP:-}]"
    if [ "$prog" = "$REAL_PROG" ]; then
        # the real program (tests/exitpath_batched.py), with the test's small arguments and faults
        "$GPU_PY" "$RUNNER" "mcl.$prog" $REAL_ARGS --out-root "$REAL_OUT"
        return $?
    fi
    local v="RC_$prog"
    return "${!v:-0}"
}
'''


def real_smoke_sequence(tag, prog, args, env):
    work = os.path.join(helpers.build_dir(), "bhandoff-smoke-%s" % tag)
    os.makedirs(work)
    full = bf.env_for(dict(env, FAKE_MCLB_PENDING="1", EXIT_MARKER=os.path.join(work, "atexit.marker"),
                           FAKE_OWNERSHIP_LOG=os.path.join(work, "ownership.log")))
    full.update({"REAL_PROG": prog, "REAL_ARGS": " ".join(args[1:]), "REAL_OUT": work, "GPU_PY": helpers.gpu_python(),
                 "RUNNER": exit_tests.RUNNER})
    rc, runs, log = exit_tests.whole_smoke(STUB_REAL, {}, None, timeout=900, base_env=full)
    assert all(s == "1" for _, s, _ in runs), (runs, log[-2000:])
    real = tb.run_dirs(work, prog)
    assert len(real) == 1, (real, log[-3000:])
    return rc, [(n, stop) for n, _, stop in runs], log


if __name__ == "__main__":
    unittest.main()
