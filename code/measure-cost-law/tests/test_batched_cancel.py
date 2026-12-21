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

from mcl import runlog


def run(args, tag, faults=(), extra=None, pending=True):
    base = os.path.join(helpers.build_dir(), "bcancel-%s" % tag)
    os.makedirs(base)
    alloc, probe = os.path.join(base, "alloc.log"), os.path.join(base, "handback.json")
    env = dict(extra or {}, ALLOC_LOG=alloc)
    if "HANDBACK_AT" in env or "HANDBACK_PRESENT" in env:
        env["HANDBACK_PROBE"] = probe
    r = exit_tests.Exit(args, "cancel-" + tag, faults, env, pending)
    r.allocs = teardown_tests.read_lines(alloc)
    r.hb = None
    if os.path.exists(probe):
        with open(probe) as f:
            r.hb = json.load(f)
    return r


def stop_rc(sig):
    return (128 + int(sig), -int(sig))


class TestBodyInt(unittest.TestCase):
    def status(self, raised, exc_type, exc, meta=None, before=()):
        rc = runlog.RunContext("status-check", argparse.Namespace(), nonces=False)
        rc.meta = dict(meta or {})
        rec = runlog._SignalRecorder.__new__(runlog._SignalRecorder)
        rec.before, rec.after, rec._published, rec.installed, rec._old = list(before), [], False, False, {}
        T = runlog._TERM
        saved = T.raised
        try:
            T.raised = raised
            return rc._job_wide_status(rec, exc_type, exc)
        finally:
            T.raised = saved

    def test_auditor_doctest(self):
        self.assertEqual(self.status(signal.SIGINT, KeyboardInterrupt, KeyboardInterrupt()), 130)

    def test_rule_controls(self):
        self.assertIsNone(self.status(None, KeyboardInterrupt, KeyboardInterrupt()))
        self.assertIsNone(self.status(signal.SIGINT, RuntimeError, RuntimeError("x")))
        self.assertIsNone(self.status(signal.SIGINT, None, None))
        self.assertEqual(self.status(signal.SIGINT, KeyboardInterrupt, KeyboardInterrupt(),
                                     meta={"shared_failure": {"exit_status": 11}}), 11)
        self.assertEqual(self.status(None, SystemExit, SystemExit(143), meta={"shared_failure": {"exit_status": 11}}),
                         11)
        self.assertEqual(self.status(signal.SIGINT, KeyboardInterrupt, KeyboardInterrupt(), before=[signal.SIGTERM]),
                         143)

    def check_meta(self, r):
        self.assertEqual(r.meta.get("status"), "failed", r.why())
        self.assertEqual(r.meta.get("terminated_by_signal"), int(signal.SIGINT), r.why())
        self.assertIn("KeyboardInterrupt", r.meta.get("error", ""))

    def test_body_int_with_the_final_write_working(self):
        for args, fault, prog in ((geometry_tests.LINK, "int_in_deliver", "link"), (geometry_tests.DB64, "int_in_cheat", "db")):
            with self.subTest(prog=prog):
                r = run(args, "body-int-" + prog, [fault])
                self.assertIn(r.p.returncode, stop_rc(signal.SIGINT), r.why())
                self.check_meta(r)
                self.assertTrue(r.meta["teardown"]["completed"], r.meta.get("teardown"))
                self.assertTrue(r.host_frees, r.why())
                self.assertEqual(r.violations, [], r.why())

    def test_body_int_with_the_final_write_failing(self):
        for args, fault, prog in ((geometry_tests.LINK, "int_in_deliver", "link"), (geometry_tests.DB64, "int_in_cheat", "db")):
            with self.subTest(prog=prog):
                r = run(args, "body-int-lost-" + prog, [fault, "meta_enospc"])
                self.assertEqual(r.p.returncode, 130, r.why())
                self.assertIn("RECORD INCOMPLETE", r.p.stderr)
                self.assertNotEqual(r.meta.get("status"), "ok", r.why())
                self.assertTrue(r.host_frees, r.why())
                self.assertEqual(r.violations, [], r.why())

    def test_through_the_real_optional_smoke_step(self):
        for fault in ("int_in_deliver,meta_enospc", "int_in_deliver"):
            with self.subTest(fault=fault):
                rc, runs, log = handoff_tests.real_smoke_sequence("cancel-body-int-" + fault.replace(",", "-"), "link", geometry_tests.LINK,
                                                        {"EXIT_FAULT": fault})
                self.assertIn("mcl.link exit status 130 (optional step)", log, log[-3000:])
                self.assertEqual([n for n, _ in runs], exit_tests.REQUIRED + ["link", "smoke_report"], log[-3000:])
                self.assertIn("no further GPU step runs, and this job opens no gate", dict(runs)["smoke_report"])
                self.assertEqual(rc, 1, log[-3000:])

    def own_handler_script(self):
        script = os.path.join(helpers.build_dir(), "bcancel-own-int.py")
        with open(script, "w") as f:
            f.write("import argparse, os, signal, sys, time\nfrom mcl import runlog\n"
                    "mode, lose = sys.argv[2], sys.argv[3] == 'lose'\n"
                    "got = []\n"
                    "if mode == 'ign':\n    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                    "else:\n    signal.signal(signal.SIGINT, lambda s, fr: got.append(s))   # the program's own: ignores\n"
                    "if lose:\n"
                    "    orig = runlog.RunContext.write_meta\n"
                    "    def wm(self):\n"
                    "        if self.meta.get('end_time'):\n"
                    "            raise OSError(28, 'No space left on device (injected)')\n"
                    "        return orig(self)\n"
                    "    runlog.RunContext.write_meta = wm\n"
                    "with runlog.RunContext('unit', argparse.Namespace(), out_root=sys.argv[1], nonces=False):\n"
                    "    os.kill(os.getpid(), signal.SIGINT)\n"
                    "    for _ in range(50):\n        time.sleep(0.01)\n"
                    "print('BODY DONE got=%r' % got)\n")
        return script

    def test_control_program_ignoring_its_int_not_reinterpreted(self):
        script = self.own_handler_script()
        for mode in ("own", "ign"):
            for lose, want in ((False, 0), (True, 1)):
                with self.subTest(mode=mode, lose=lose):
                    out = os.path.join(helpers.build_dir(), "bcancel-own-%s-%s" % (mode, lose))
                    p = subprocess.run([sys.executable, script, out, mode, "lose" if lose else "keep"], cwd=gp.RUN_DIR,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                       env=bf.env_for({}), timeout=120)
                    self.assertEqual(p.returncode, want, (p.stdout[-1500:], p.stderr[-1500:]))
                    if not lose:
                        self.assertIn("BODY DONE", p.stdout)
                        self.assertIn("got=[2]" if mode == "own" else "got=[]", p.stdout)


class TestPublicationBoundary(unittest.TestCase):
    def sweep(self, how):
        base = handoff_tests.Handoff("finalise_clean", 0, "cancel-fin-count-" + how, how=how)
        self.assertEqual(base.p.returncode, 0, base.why())
        self.assertEqual(base.meta.get("status"), "ok", base.why())
        n = (base._json("trace.json") or {}).get("lines")
        self.assertGreaterEqual(n or 0, 20, base.why())
        seen, bad = [], []
        for k in range(1, n + 1):
            with self.subTest(k=k):
                r = handoff_tests.Handoff("finalise_clean", k, "cancel-fin-%s-%d" % (how, k), how=how)
                tr = r._json("trace.json") or {}
                inj = (tr.get("injected") or [{}])[0]
                ctx = (k, inj, r.meta.get("status"), r.p.returncode, r.p.stderr[-1500:])
                status = r.meta.get("status")
                seen.append("%s:%s:%s" % (inj.get("where"), status, r.p.returncode))
                if status == "ok" and r.p.returncode == 0:
                    bad.append(k)
                self.assertFalse(status == "ok" and r.p.returncode == 0, ctx)
                self.assertEqual(r.p.returncode, 143, ctx)
                if status == "ok":
                    self.assertIn("arrived after run", r.p.stderr, ctx)
                else:
                    self.assertEqual(status, "failed", ctx)
                    self.assertEqual(r.meta.get("terminated_during_finalisation", {}).get("signal"), 15, ctx)
        print("\n  finalise_clean TERM (%s): %d line events; at each (where:status:exit): %s"
              % (how, n, ", ".join(seen)))

    def test_term_at_every_line_of_the_finalisation(self):
        self.sweep("call")

    def test_real_term_at_every_line_of_the_finalisation(self):
        self.sweep("kill")


class TestHandBack(unittest.TestCase):
    def check_one_stop(self, r, sig, ctx):
        self.assertIn(r.p.returncode, stop_rc(sig), ctx)
        self.assertEqual(r.allocs, [], ctx)
        self.assertFalse((r.hb or {}).get("opened"), ctx)
        self.assertEqual(r.meta.get("status"), "failed", ctx)
        self.assertNotIn("signals_deferred_before_finalisation", r.meta, ctx)
        self.assertNotIn("shared_failure", r.meta, ctx)
        if sig == signal.SIGTERM:
            self.assertEqual(r.meta.get("terminated_by_signal"), 15, ctx)

    def sweep(self, sig, how, present=False):
        name = signal.Signals(sig).name[3:]
        tag = "hand-back-%s-%s%s" % (name, how, "-present" if present else "")
        extra = {"HANDBACK_AT": "0", "HANDBACK_SIG": name, "HANDBACK_HOW": how}
        if present:
            extra["HANDBACK_PRESENT"] = "1"
        base = run(geometry_tests.LINK, tag + "-count", (), extra)
        n = (base.hb or {}).get("lines")
        if present:
            self.check_one_stop(base, sig, base.why())
        else:
            self.assertEqual(base.p.returncode, 0, base.why())
            self.assertTrue(base.allocs, base.why())
        self.assertGreaterEqual(n or 0, 5, (base.hb, base.why()))
        seen = []
        for k in range(1, n + 1):
            with self.subTest(k=k):
                r = run(geometry_tests.LINK, "%s-%d" % (tag, k), (), dict(extra, HANDBACK_AT=str(k)))
                inj = ((r.hb or {}).get("injected") or [{}])[0]
                ctx = (k, inj, r.hb, r.allocs[:3]) + r.why()
                self.assertTrue(inj, ctx)
                seen.append("%s/%s:%s" % (inj.get("where"), inj.get("handler"), r.p.returncode))
                self.check_one_stop(r, sig, ctx)
        print("\n  hand-back %s (%s%s): %d line events; at each (where/handler:exit): %s"
              % (name, how, ", stop present at sync" if present else "", n, ", ".join(seen)))

    def test_term_at_every_line_of_the_hand_back(self):
        self.sweep(signal.SIGTERM, "call")

    def test_real_term_at_every_line_of_the_hand_back(self):
        self.sweep(signal.SIGTERM, "kill")

    def test_int_at_every_line_of_the_hand_back(self):
        self.sweep(signal.SIGINT, "call")

    def test_stop_present_at_sync_and_another_during_the_hand_back(self):
        self.sweep(signal.SIGTERM, "call", present=True)

    def test_stop_present_at_sync(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            name = signal.Signals(sig).name[3:]
            with self.subTest(sig=name):
                r = run(geometry_tests.LINK, "hand-back-present-" + name, (), {"HANDBACK_PRESENT": "1", "HANDBACK_SIG": name})
                self.check_one_stop(r, sig, (r.hb,) + r.why())
                self.assertEqual(r.hb["disarm"], [[int(sig)]], r.hb)
                self.assertEqual(r.hb["replayed"], [[int(sig)]], r.hb)
                self.assertEqual(r.hb["latch_after_disarm"], [], r.hb)

    def test_control_failed_sync_with_a_stop_pending_ends_by_os_exit_11(self):
        r = run(geometry_tests.LINK, "hand-back-present-failed-sync", ["first_sync"], {"HANDBACK_PRESENT": "1", "HANDBACK_SIG": "TERM"},
                pending=False)
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertFalse(r.atexit, r.why())
        self.assertEqual(r.allocs, [], r.why())
        self.assertEqual(r.hb["disarm"], [], r.hb)

    def setUp(self):
        self.saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def tearDown(self):
        for s, h in self.saved.items():
            signal.signal(s, h)

    def test_auditor_mocked_restoration_boundary(self):
        latch, arrivals = runlog._FailClosedLatch(), []

        def disposition(sig):
            if sig == signal.SIGINT and not arrivals:
                arrivals.append(int(sig))
                latch._record(sig, None)
            return latch._record
        with mock.patch.object(signal, "signal"), mock.patch.object(signal, "getsignal", return_value=signal.SIG_DFL):
            owner = runlog._Provisional(latch, "idle owner", [object()])
            with mock.patch.object(signal, "getsignal", side_effect=disposition):
                replay = owner.disarm()
        self.assertEqual(arrivals, [2])
        self.assertEqual(sorted(list(replay) + list(latch.signals)), [2], (replay, latch.signals))

    def test_another_reason_keeps_the_signals_in_the_latch_only(self):
        latch = runlog._FailClosedLatch()
        latch.set("another failure", "owner-2")
        p = runlog._Provisional(latch, "queued", ["inert"])
        latch._record(signal.SIGTERM, None)
        self.assertEqual(p.disarm(), [])
        self.assertEqual(latch.signals, [signal.SIGTERM])
        self.assertTrue(latch)


if __name__ == "__main__":
    unittest.main()
