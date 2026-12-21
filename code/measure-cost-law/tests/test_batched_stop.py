import argparse
import json
import os
import re
import signal
import subprocess
import sys
import unittest
from unittest import mock

import helpers
import test_gpu_paths as gp
import test_batched_evidence as bf
import test_batched_geometry as geometry_tests
import test_batched_teardown as teardown_tests
import test_batched_exit as exit_tests
import test_batched_handoff as handoff_tests

from mcl import batched, runlog

QNS = exit_tests.QNS
REL = exit_tests.REL


def run(args, tag, faults=(), extra=None, pending=True):
    logs = {k: os.path.join(helpers.build_dir(), "bstop-%s-%s.log" % (tag, k)) for k in ("cmd", "pool", "freehost")}
    env = dict(extra or {}, CMD_LOG=logs["cmd"], POOL_LOG=logs["pool"], FREEHOST_LOG=logs["freehost"])
    r = exit_tests.Exit(args, "stop-" + tag, faults, env, pending)
    r.cmds = teardown_tests.read_lines(logs["cmd"])
    r.pool = teardown_tests.read_lines(logs["pool"])
    r.freehost = teardown_tests.read_lines(logs["freehost"])
    return r


class TestNoCommandAfterTheLatch(unittest.TestCase):
    def check_closed(self, r):
        self.assertEqual(r.p.returncode, 11, r.why())
        late = [c for c in r.cmds if c.startswith("latched=1")]
        self.assertEqual(late, [], (late, r.why()))
        self.assertTrue(any("nvidia-smi" in c for c in r.cmds), r.cmds)
        end = r.meta.get("smi_end") or {}
        self.assertIs(end.get("skipped"), True, end)
        self.assertTrue(end.get("latch"), end)
        self.assertIn("after the fail-closed latch;", end.get("why", ""))

    def test_fail_closed_teardown_starts_no_command(self):
        for args, env, prog in ((geometry_tests.DB64, exit_tests.DB_CLOSED, "db"), (geometry_tests.LINK, exit_tests.LINK_CLOSED, "link")):
            with self.subTest(prog=prog):
                r = run(args, "latch-closed-" + prog, (), env)
                self.check_closed(r)
                self.assertTrue(r.meta["teardown"]["fail_closed"], r.meta.get("teardown"))

    def test_a_latch_set_by_the_gpu_close_itself(self):
        r = run(geometry_tests.DB64, "latch-close-sync", ["close_sync"])
        self.check_closed(r)
        self.assertTrue(r.meta["teardown"]["completed"], r.meta.get("teardown"))

    def test_control_a_healthy_run_records_its_end_snapshot(self):
        r = run(geometry_tests.DB64, "latch-control", ())
        self.assertEqual(r.p.returncode, 0, r.why())
        self.assertEqual([c for c in r.cmds if c.startswith("latched=1")], [])
        end = r.meta.get("smi_end") or {}
        self.assertNotIn("skipped", end)
        (snap,) = end.values()
        self.assertEqual(sorted(snap), ["q_clock_power_perf", "query", "query_extra"], snap)
        self.assertEqual(len([c for c in r.cmds if "nvidia-smi" in c and "--query-gpu" in c]), 4, r.cmds)


class TestFallbackPoolStop(unittest.TestCase):
    def test_started_pool_safe_stream_unsafe_enters_no_native_join(self):
        for args, env, prog in ((geometry_tests.DB64, exit_tests.DB_CLOSED, "db"), (geometry_tests.LINK, exit_tests.LINK_CLOSED, "link")):
            with self.subTest(prog=prog):
                r = run(args, "pool-stop-unsafe-" + prog, (), env)
                self.assertEqual(r.p.returncode, 11, r.why())
                self.assertGreater(r.meta["workers"]["pool"]["workers"], 0, r.meta["workers"])
                why = " ".join(r.meta["teardown"]["why"])
                self.assertIn("a C context", why)
                self.assertNotIn("the worker pool", why)
                self.assertEqual([x for x in r.pool if "latched=1" in x], [], r.pool)
                self.assertFalse(r.atexit, r.why())
                self.assertEqual(r.violations, [], r.why())

    def test_gpu_side_latch_before_any_teardown(self):
        r = run(geometry_tests.DB64, "pool-stop-first-sync", ["first_sync"], pending=False)
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual([x for x in r.pool if "latched=1" in x], [], r.pool)
        self.assertEqual(r.pool, [], r.pool)
        fb = r.meta.get("pool_stop_fallback") or {}
        self.assertEqual(fb.get("verdict"), "not called", fb)
        self.assertIn("dummy word", fb.get("latch", ""))
        self.assertFalse(r.atexit, r.why())

    def test_missing_teardown_verdict_does_not_hand_the_stop_back(self):
        r = run(geometry_tests.DB64, "pool-stop-no-teardown", ["no_teardown"])
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual(r.pool, [], r.pool)
        self.assertIn("the batched teardown (mcl/batched.py Teardown)", [c["step"] for c in r.meta["cleanup_failures"]])

    def test_early_classification_kept(self):
        r = run(geometry_tests.DB64, "pool-stop-early", ["early_snapshot_final_ok", "join_error"])
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual(r.meta["pool_stop_fallback"]["verdict"], REL, r.meta.get("pool_stop_fallback"))
        self.assertEqual(r.meta["shared_failure"]["kind"], REL)
        self.assertEqual(r.pool, ["mclb_pool_stop latched=0 owner=none"], r.pool)

    def test_clean_run_one_native_stop_by_the_teardown(self):
        for args, prog in ((geometry_tests.DB64, "db"), (geometry_tests.LINK, "link")):
            with self.subTest(prog=prog):
                r = run(args, "pool-stop-clean-" + prog, ())
                self.assertEqual(r.p.returncode, 0, r.why())
                self.assertEqual(r.pool, ["mclb_pool_stop latched=0 owner=teardown"], r.pool)
                self.assertNotIn("pool_stop_fallback", r.meta)


def handoff(scope, at, tag, sig, how="call"):
    with mock.patch.dict(os.environ, {"HANDOFF_SIG": sig}):
        return handoff_tests.Handoff(scope, at, "stop-%s" % tag, how=how)


class TestSigintAtTheEntry(unittest.TestCase):
    def every_line(self, scope, sig, how="call"):
        tag = "%s-%s-%s" % (scope, sig.replace(",", "-"), how)
        base = handoff(scope, 0, tag + "-count", sig, how)
        self.assertIsNotNone(base.probe, base.why())
        n = base.probe["lines"]
        self.assertGreaterEqual(n, 8, base.why())
        handoff_tests.TestHandoff.assert_held(self, base, 0)
        wheres = []
        for k in range(1, n + 1):
            with self.subTest(k=k):
                r = handoff(scope, k, "%s-%d" % (tag, k), sig, how)
                self.assertTrue(r.probe and r.probe["injected"], (k,) + r.why())
                handoff_tests.TestHandoff.assert_held(self, r, k)
                wheres.append("%s/%s" % (r.probe["injected"][0]["where"], r.probe["injected"][0]["handler"])
                              if r.probe and r.probe["injected"] else "-")
        print("\n  %s %s (%s): %d line events, injected at each: %s" % (scope, sig, how, n, ", ".join(wheres)))

    def test_repeated_int_at_every_line_of_the_entry(self):
        self.every_line("entry", "INT")

    def test_real_sigint_at_every_line_of_the_entry(self):
        self.every_line("entry", "INT", how="kill")

    def test_int_after_a_term_at_every_line_of_the_entry(self):
        self.every_line("entry", "TERM,INT")

    def test_term_after_an_int_at_every_line_of_the_entry(self):
        self.every_line("entry", "INT,TERM")

    def test_single_int_at_the_entry_after_a_clean_body(self):
        base = handoff("entry_clean", 0, "clean-int-count", "INT")
        n = base.probe["lines"]
        self.assertEqual(base.p.returncode, 0, base.why())
        seen = []
        for k in range(1, n + 1):
            with self.subTest(k=k):
                r = handoff("entry_clean", k, "clean-int-%d" % k, "INT")
                ctx = (k,) + r.why()
                self.assertIsNotNone(r.probe, ctx)
                self.assertEqual(r.probe["state"], "done", ctx)
                self.assertEqual(r.td_done(), True, ctx)
                self.assertFalse(r.probe["latch"], ctx)
                self.assertIn(r.p.returncode, (130, -signal.SIGINT), ctx)
                self.assertIn(r.meta.get("status"), ("failed", "ok"), ctx)
                if r.meta.get("status") == "ok":
                    self.assertNotIn("terminated_during_finalisation", r.meta, ctx)
                seen.append("%s:%s:%s" % ((r.probe or {}).get("injected", [{}])[0].get("where"),
                                          r.meta.get("status"), r.p.returncode))
        print("\n  entry_clean INT: %d line events; at each (where: status: exit): %s" % (n, ", ".join(seen)))

    def test_handlers_installed_at_enter(self):
        script = os.path.join(helpers.build_dir(), "bstop-enter-int.py")
        with open(script, "w") as f:
            f.write("import argparse, json, os, signal, sys\nfrom mcl import runlog\n"
                    "if sys.argv[2] == 'ign':\n    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                    "out = {}\n"
                    "with runlog.RunContext('unit', argparse.Namespace(), out_root=sys.argv[1], nonces=False):\n"
                    "    h = signal.getsignal(signal.SIGINT)\n"
                    "    out['int'] = 'SIG_IGN' if h is signal.SIG_IGN else getattr(h, '__name__', repr(h))\n"
                    "    out['term'] = getattr(signal.getsignal(signal.SIGTERM), '__name__', None)\n"
                    "print('RESULT ' + json.dumps(out))\n")
        res = {}
        for mode in ("default", "ign"):
            p = subprocess.run([sys.executable, script, os.path.join(helpers.build_dir(), "bstop-enter-%s" % mode), mode],
                               cwd=gp.RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                               env=bf.env_for({}), timeout=120)
            self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
            res[mode] = json.loads(re.search(r"(?m)^RESULT (.*)$", p.stdout).group(1))
        self.assertEqual(res["default"], {"int": "_sigint", "term": "_sigterm"}, res)
        self.assertEqual(res["ign"], {"int": "SIG_IGN", "term": "_sigterm"}, res)

    def test_sigint_handler_rules(self):
        h = getattr(runlog, "_sigint", None)
        self.assertIsNotNone(h, "runlog._sigint")
        T = runlog._TERM
        saved = (T.raised, list(T.deferred), T.finalised, getattr(T, "int_prev", None))
        try:
            T.raised, T.deferred, T.finalised, T.int_prev = None, [], False, signal.default_int_handler
            with self.assertRaises(KeyboardInterrupt):
                h(signal.SIGINT, sys._getframe())
            self.assertEqual(T.raised, signal.SIGINT)
            h(signal.SIGINT, sys._getframe())
            self.assertEqual(T.deferred, [signal.SIGINT])
            T.raised, T.deferred = None, []
            calls = []
            T.int_prev = lambda s, f: calls.append(s)
            h(signal.SIGINT, sys._getframe())
            self.assertEqual(calls, [signal.SIGINT])
        finally:
            T.raised, T.deferred, T.finalised, T.int_prev = saved[0], saved[1], saved[2], saved[3]


class TestNoSecondRelease(unittest.TestCase):
    def check(self, r):
        self.assertEqual(r.p.returncode, 11, r.why())
        handles = [x.split()[1] for x in r.freehost]
        self.assertTrue(handles, r.why())
        self.assertEqual(len(handles), len(set(handles)), handles)
        pin = r.meta["pinned_host_memory"]["0"]
        self.assertEqual(len(set(handles)), pin["allocated"], (handles, pin))
        self.assertEqual(pin["freed"], 0, pin)
        self.assertEqual(pin["live"], pin["allocated"], pin)
        self.assertTrue(pin.get("not_retried_at_close"), pin)
        sf = r.meta["shared_failure"]
        self.assertEqual(sf["kind"], REL, sf)
        self.assertFalse(sf["fail_closed"], sf)
        td = r.meta["teardown"]
        self.assertEqual(td["verdict"], REL, td)
        self.assertIn("injected in the runtime's freeHost", " ".join(td["failed_steps"]))
        return pin, sf

    def test_link_without_an_independent_answer_slot(self):
        r = run(geometry_tests.LINK, "second-release-link", ["freehost_error"])
        pin, sf = self.check(r)
        self.assertNotIn("release_errors", pin)
        self.assertEqual(sf["what"], "teardown (%s)" % REL, sf)
        self.assertNotIn("earlier", sf)
        self.assertEqual([c["kind"] for c in r.meta.get("cleanup_failures", [])], [], r.meta.get("cleanup_failures"))

    def test_detect_batched_with_a_close_owned_answer_slot(self):
        r = run(geometry_tests.DB64, "second-release-db", ["freehost_error"])
        pin, sf = self.check(r)
        self.assertEqual(len(pin.get("release_errors", [])), 1, pin)
        self.assertEqual(pin["not_retried_at_close"] + 1, pin["allocated"], pin)
        self.assertIn("answer slot", pin["release_errors"][0])
        self.assertEqual(sf.get("earlier", {}).get("what"), "teardown (%s)" % REL, sf)


class TestLostStop(unittest.TestCase):
    def status(self, meta, before=(), after=(), exc_type=None, exc=None):
        rc = runlog.RunContext("unit", argparse.Namespace())
        rc.meta = meta
        sigs = runlog._SignalRecorder.__new__(runlog._SignalRecorder)
        sigs.before, sigs.after, sigs._published, sigs.installed, sigs._old = list(before), list(after), True, False, {}
        return rc._job_wide_status(sigs, exc_type, exc)

    def test_rule(self):
        bad = {"numa": {"binding_verified": False}}
        self.assertEqual(self.status({}, after=[signal.SIGTERM]), 143)
        self.assertEqual(self.status(bad), 7)
        self.assertEqual(self.status(bad, exc_type=SystemExit, exc=SystemExit(0)), 7)
        self.assertEqual(self.status({}, before=[signal.SIGTERM]), 143)
        self.assertEqual(self.status({}, exc_type=SystemExit, exc=SystemExit(7)), 7)
        self.assertEqual(self.status({"shared_failure": {"exit_status": 11}}), 11)
        self.assertIsNone(self.status({}))
        self.assertIsNone(self.status(bad, exc_type=RuntimeError, exc=RuntimeError("x")))

    def test_late_signal_with_the_final_write_failing(self):
        for args, prog in ((geometry_tests.LINK, "link"), (geometry_tests.DB64, "db")):
            with self.subTest(prog=prog):
                r = run(args, "lost-stop-late-" + prog, ["term_after_verdict", "meta_enospc"])
                self.assertEqual(r.p.returncode, 143, r.why())
                self.assertIn("RECORD INCOMPLETE", r.p.stderr)

    def test_contradicted_metadata_with_the_final_write_failing(self):
        r = run(geometry_tests.LINK, "lost-stop-numa", ["numa_contradicted", "meta_enospc"])
        self.assertEqual(r.p.returncode, 7, r.why())
        self.assertIn("RECORD INCOMPLETE", r.p.stderr)

    def test_controls_with_the_final_write_working(self):
        r = run(geometry_tests.LINK, "lost-stop-numa-control", ["numa_contradicted"])
        self.assertEqual(r.p.returncode, 7, r.why())
        self.assertEqual(r.meta["status"], "failed")
        r = run(geometry_tests.LINK, "lost-stop-late-control", ["term_after_verdict"])
        self.assertEqual(r.p.returncode, 143, r.why())
        self.assertEqual(r.meta["status"], "ok")

    def test_through_the_real_optional_smoke_step(self):
        for fault, want in (("term_after_verdict,meta_enospc", 143), ("numa_contradicted,meta_enospc", 7)):
            with self.subTest(fault=fault):
                rc, runs, log = handoff_tests.real_smoke_sequence("stop-lost-stop-" + fault.replace(",", "-"), "link", geometry_tests.LINK,
                                                        {"EXIT_FAULT": fault})
                self.assertIn("mcl.link exit status %d (optional step)" % want, log)
                self.assertEqual([n for n, _ in runs], exit_tests.REQUIRED + ["link", "smoke_report"], log[-3000:])
                self.assertIn("no further GPU step runs, and this job opens no gate", dict(runs)["smoke_report"])
                self.assertEqual(rc, 1, log[-3000:])


class TestRequiredSmokeStep(unittest.TestCase):
    def test_required_refusal_or_signal_stops_the_later_gpu_steps(self):
        optional = ["link", "detect_batched", "detect"]
        for prog, code in (("selfcheck", 6), ("latency", 7), ("pinprobe", 137), ("chase", 143), ("detect", 130),
                           ("throughput", 6), ("cpu_route", 7)):
            with self.subTest(prog=prog, rc=code):
                rc, runs, log = exit_tests.smoke_sequence({prog: code})
                names = [n for n, _ in runs]
                i = exit_tests.REQUIRED.index(prog)
                self.assertRegex(log, r"mcl\.%s exit status %d" % (prog, code))
                self.assertEqual(names, exit_tests.REQUIRED[:i + 1] + ["smoke_report"], log[-3000:])
                for later in exit_tests.REQUIRED[i + 1:] + optional:
                    self.assertRegex(log, r"SKIPPED python -m mcl\.%s .*no further GPU step runs" % later)
                self.assertIn("JOB-WIDE STOP", log)
                self.assertIn("no further GPU step runs, and this job opens no gate", dict(runs)["smoke_report"])
                self.assertEqual(rc, 1, log[-3000:])
                self.assertIn("job done, failed=1", log)

    def test_control_local_failures_of_required_steps_go_on(self):
        rc, runs, log = exit_tests.smoke_sequence({"chase": 1, "latency": 3, "detect": 5})
        self.assertEqual([n for n, _ in runs], exit_tests.REQUIRED + ["link", "detect_batched", "detect_peer", "detect_regen",
                                                                "smoke_report"], log[-3000:])
        self.assertNotIn("SKIPPED", log)
        self.assertEqual(dict(runs)["smoke_report"], "")
        self.assertEqual(rc, 1, log[-3000:])

    def test_control_other_jobs_unchanged(self):
        script = ('MCL_SKIP_REST=""\n' + teardown_tests.bash_fn("mcl") + '\nMCL_FAILED=0\n'
                  'stub() { echo "RUN $2"; v="RC_${2#mcl.}"; return "${!v:-0}"; }\nPY=stub\n'
                  'mcl one\nmcl two\nmcl three\necho "skip=[$MCL_SKIP_REST]"\n')
        for code in ("6", "7", "143"):
            with self.subTest(rc=code):
                env = dict(os.environ, RC_one=code)
                p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   universal_newlines=True, env=env, timeout=60)
                self.assertEqual(re.findall(r"(?m)^RUN mcl\.(\w+)$", p.stdout), ["one", "two", "three"], p.stdout)
                self.assertIn("skip=[]", p.stdout)


class _Ctx(object):
    def __init__(self, ok, polled):
        self.p, self.ok, self.polled = 1, ok, polled

    def quiesce(self, bound_ns=0):
        self.polled.append(self)
        return self.ok


class _L(object):
    @staticmethod
    def mclb_pool_unsafe():
        return 0


class _Lib(object):
    L = _L()

    def error(self):
        return "inert context: not idle by its bound"


class _Gpu(object):
    def __init__(self):
        self.teardowns, self.held, self.synced = [], None, 0

    class device(object):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    device = device()

    def sync(self, what, bound_s=None):
        self.synced += 1

    def hold_pinned(self, reason):
        self.held = reason


class _Run(object):
    def __init__(self):
        self.meta, self.fins, self.req = {}, [], []

    def add_finalizer(self, fn):
        self.fins.append(fn)

    def require_cleanup(self, name, done):
        self.req.append((name, done))


class TestOneFailedContextEndsTheDrain(unittest.TestCase):
    def setUp(self):
        self.saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def tearDown(self):
        for s, h in self.saved.items():
            signal.signal(s, h)

    def quiesce(self, oks):
        polled = []
        latch = runlog._FailClosedLatch()
        with mock.patch.object(runlog, "FAIL_CLOSED", latch), mock.patch.object(batched, "_HELD", []):
            run_, g = _Run(), _Gpu()
            td = batched.Teardown(run_, _Lib(), g)
            for ok in oks:
                td.ctx(_Ctx(ok, polled))
            got = td.quiesce("test")
        return got, polled, td, latch, run_, g

    def test_the_first_failure_ends_the_polling(self):
        for n in (4, 19):
            with self.subTest(contexts=n):
                got, polled, td, latch, run_, g = self.quiesce([False] * n)
                self.assertFalse(got)
                self.assertEqual(len(polled), 1, "polled %d of %d after the first failure" % (len(polled), n))
                self.assertTrue(latch)
                self.assertEqual(td.state, "fail_closed")
                self.assertTrue(g.held)
                self.assertEqual(g.synced, 0)
                self.assertIn("%d other C context(s) not polled" % (n - 1), " ".join(run_.meta["teardown"]["why"]))

    def test_a_later_failure_polls_up_to_it(self):
        got, polled, td, latch, run_, g = self.quiesce([True, False, False, True])
        self.assertFalse(got)
        self.assertEqual(len(polled), 2)
        self.assertTrue(latch)

    def test_control_every_context_must_pass(self):
        for n in (4, 19):
            with self.subTest(contexts=n):
                got, polled, td, latch, run_, g = self.quiesce([True] * n)
                self.assertTrue(got)
                self.assertEqual(len(polled), n)
                self.assertFalse(latch)
                self.assertEqual(td.state, "open")
                self.assertEqual(g.synced, 1)


if __name__ == "__main__":
    unittest.main()
