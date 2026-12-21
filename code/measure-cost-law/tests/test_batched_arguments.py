import ctypes
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

import helpers
import batched_support as bs
import test_batched as tb
import test_gpu_paths as gp
import test_batched_evidence as bf
import test_batched_geometry as geometry_tests
import test_batched_exit as exit_tests

from mcl import batched, budget, detect_batched, evidence, link, report, runlog

CODE = helpers.CODE_DIR
REL = exit_tests.REL
QNS = exit_tests.QNS
sys.path.insert(0, os.path.join(CODE, "tests"))


def slurp(path):
    with open(path) as f:
        return f.read()


def new(module, name):
    return getattr(module, name, None)


NV = {"sm_mhz": "1980", "mem_mhz": "2619", "temp_c": "45", "power_w": "300", "clock_reasons": "0"}


def fill(d, mutate=None, sample=True):
    def fn(r):
        if sample:
            for w in ("before", "after"):
                for k, v in NV.items():
                    if k + "_" + w in r:
                        r[k + "_" + w] = v
        return mutate(r) if mutate else r
    gp.edit_csv(os.path.join(d, "results.csv"), fn)


class TestReportChecks(geometry_tests.Copies, unittest.TestCase):
    case_n = 0

    def run_bundles(self, adverse=None, sample_good=True, sample_adverse=True, adverse_prog="db", patches=()):
        TestReportChecks.case_n += 1
        c = geometry_tests.clean_runs()
        root = os.path.join(helpers.build_dir(), "barguments-report-%d" % self.case_n)
        a, b = os.path.join(root, "bundle-a"), os.path.join(root, "bundle-b")
        lk = geometry_tests.as_production(self, c["link"], a)
        db = geometry_tests.as_production(self, c["db"], a)
        fill(lk, sample=sample_good)
        fill(db, sample=sample_good)
        roots = [a]
        if adverse is not None:
            bad = geometry_tests.as_production(self, c["db"], b, job="983", smoke="981")
            fill(bad, adverse, sample=sample_adverse)
            roots.append(b)
        out = os.path.join(root, "tables")
        with geometry_tests.Mocked(geometry_tests.production_mocks() + list(patches)):
            with redirect_stdout(io.StringIO()):
                report.tables(roots, out)
        _, rows = geometry_tests.read_csv(os.path.join(out, "checks.csv"))
        return {r["id"]: r for r in rows}, out

    def test_control_good_runs_pass(self):
        ch, out = self.run_bundles(adverse=lambda r: r)
        self.assertEqual(ch["C09b"]["result"], "PASS", ch["C09b"])
        self.assertEqual(ch["C07"]["result"], "PASS", ch["C07"])
        self.assertIn("detect_batched", ch["C07"]["check"])
        self.assertEqual(ch["C06b"]["result"], "PASS", ch["C06b"])
        self.assertIn("link.csv, detect_batched.csv", ch["C06b"]["check"])
        self.assertRegex(ch["C06b"]["detail"], r"^\d+ table rows checked")
        self.assertGreater(int(ch["C06b"]["detail"].split()[0]), 20)
        self.assertIn("launches sampled", ch["C09b"]["detail"])
        self.assertNotIn("EMPTY DENOMINATOR", ch["C09b"]["detail"])

    def test_runs_csv_keeps_fanout_for_detect_batched(self):
        _, out = self.run_bundles()
        _, runs = geometry_tests.read_csv(os.path.join(out, "runs.csv"))
        db = [r for r in runs if r["program"] == "detect_batched"]
        self.assertTrue(db)
        self.assertEqual({r["fanout"] for r in db}, {"16"})

    def test_empty_denominator_is_never_a_pass(self):
        ch, _ = self.run_bundles(sample_good=False)
        self.assertEqual(ch["C09b"]["result"], "FAIL", ch["C09b"])
        self.assertIn("EMPTY DENOMINATOR", ch["C09b"]["detail"])
        self.assertIn("0 usable", ch["C09b"]["detail"])

    def test_missing_samples_in_a_bundle_mixed_with_good_runs(self):
        ch, _ = self.run_bundles(adverse=lambda r: r, sample_adverse=False)
        self.assertEqual(ch["C09b"]["result"], "FAIL", ch["C09b"])
        self.assertIn("ENDPOINT COVERAGE INCOMPLETE", ch["C09b"]["detail"])

    def test_one_missing_endpoint_in_a_bundle_mixed_with_good_runs(self):
        seen = []

        def drop(r):
            if not seen:
                seen.append(1)
                r["sm_mhz_after"] = ""
            return r
        ch, _ = self.run_bundles(adverse=drop)
        self.assertEqual(ch["C09b"]["result"], "FAIL", ch["C09b"])
        self.assertIn("ENDPOINT COVERAGE INCOMPLETE", ch["C09b"]["detail"])

    def test_clock_drop_in_a_mixed_bundle(self):
        seen = []

        def drop(r):
            if not seen:
                seen.append(1)
                r["sm_mhz_after"] = "1410"
            return r
        ch, _ = self.run_bundles(adverse=drop)
        self.assertEqual(ch["C09b"]["result"], "FAIL", ch["C09b"])
        self.assertIn("1410", ch["C09b"]["detail"])

    def test_nonzero_clock_event_reason_in_a_mixed_bundle(self):
        seen = []

        def reason(r):
            if not seen:
                seen.append(1)
                r["clock_reasons_before"] = "0x4"
            return r
        ch, _ = self.run_bundles(adverse=reason)
        self.assertEqual(ch["C09b"]["result"], "FAIL", ch["C09b"])
        self.assertIn("1 samples with a non-zero reason", ch["C09b"]["detail"])

    def test_failed_hold_in_a_mixed_bundle(self):
        seen = []

        def hold(r):
            if r.get("timing") == "service" and r.get("warmup") == "0" and not seen:
                seen.append(1)
                r["hold_ok"] = "0"
            return r
        ch, _ = self.run_bundles(adverse=hold)
        self.assertTrue(seen)
        self.assertEqual(ch["C07"]["result"], "FAIL", ch["C07"])
        self.assertIn("measured: 1", ch["C07"]["detail"])

    def test_warmup_hold_counted_separately(self):
        seen = []

        def hold(r):
            if r.get("timing") == "service" and r.get("warmup") == "1" and not seen:
                seen.append(1)
                r["hold_ok"] = "0"
            return r
        ch, _ = self.run_bundles(adverse=hold)
        self.assertTrue(seen)
        self.assertEqual(ch["C07"]["result"], "PASS", ch["C07"])
        self.assertIn("(measured: 0, warm-up: 1)", ch["C07"]["detail"])

    def test_c06b_checks_the_batched_cells(self):
        real = report.table_n_problems
        ch, _ = self.run_bundles(patches=[mock.patch.object(
            report, "table_n_problems", lambda r, prog, rows: ["injected n problem"] if prog == "link" else real(r, prog, rows))])
        self.assertEqual(ch["C06b"]["result"], "FAIL", ch["C06b"])

    def test_earlier_checks_unchanged(self):
        self.assertEqual(report.BATCHED_TABULATED, ("link", "detect_batched"))
        text = slurp(os.path.join(CODE, "mcl", "report.py"))
        self.assertIn('"detect%s and throughput runs (warm-up launches included)"', text)


class TestStopRule(unittest.TestCase):
    def sim(self, units, left_s, cost, after=None, patch_mono=True):
        t = {"now": 1.0e9}

        class R(object):
            meta = {}
        with mock.patch.object(budget, "clock", lambda: t["now"]), redirect_stdout(io.StringIO()):
            bud = budget.Budget(R(), environ={"MCL_DEADLINE_UNIX": str(int(t["now"] + left_s))})
            bud.plan(units, "test", after=after) if after is not None else bud.plan(units, "test")
            n = 0
            for i, u in enumerate(units):
                if bud.admit(u[0], u[1], u[2]):
                    break
                t["now"] += cost(i)
                bud.done()
                n += 1
        return bud, n, t["now"] - 1.0e9

    def test_durations_use_the_monotonic_clock(self):
        wall = {"n": 0}

        def stepping():
            wall["n"] += 1
            return 1.0e9 + 3600.0 * wall["n"]

        class R(object):
            meta = {}
        self.assertTrue(callable(new(budget, "mono")), "budget.mono: the clock of durations")
        with mock.patch.object(budget, "_wall", stepping), redirect_stdout(io.StringIO()):
            bud = budget.Budget(R(), environ={"MCL_DEADLINE_UNIX": str(int(1.0e12))})
            bud.plan([("bulk", 0, ("b", i), 1.0) for i in range(3)], "t")
            for i in range(3):
                self.assertIsNone(bud.admit("bulk", 0, ("b", i)))
                bud.done()
        secs = sum(p["seconds"] for p in bud.rec["passes"])
        self.assertLess(secs, 5.0, bud.rec["passes"])
        self.assertGreaterEqual(secs, 0.0)

    def test_work_between_units_is_counted_in_the_projection(self):
        units = ([("bulk", 0, ("b", i), 1.0) for i in range(10)] + [("gather", 0, ("g", i), 1.0) for i in range(100)])
        left = 3000
        bud, n, _ = self.sim(units, left, lambda i: 1.0, after={9: 6000.0})
        self.assertTrue(bud.stopped)
        self.assertLess(n, 10, bud.rec["decision"])
        bud, n, _ = self.sim(units, left, lambda i: 1.0 + (6000.0 if i == 9 else 0.0))
        self.assertGreaterEqual(n, 10)
        bud, n, _ = self.sim(units, left, lambda i: 1.0 + (200.0 if i == 9 else 0.0), after={9: 200.0})
        self.assertIsNone(bud.stopped, bud.rec["decision"])
        self.assertEqual(n, len(units))

    def test_work_between_units_measured_is_added_to_the_unit(self):
        units = [("bulk", 0, ("b", i), 1.0) for i in range(4)] + [("gather", 0, ("g", i), 1.0) for i in range(40)]
        bud, n, used = self.sim(units, 3000, lambda i: 1.0 + (50.0 if i == 3 else 0.0), after={3: 50.0})
        self.assertIsNone(bud.stopped)
        self.assertAlmostEqual(bud.rec.get("between_units_s", 0.0), 0.0, places=6)
        t = {"now": 1.0e9}

        class R(object):
            meta = {}
        with mock.patch.object(budget, "clock", lambda: t["now"]), redirect_stdout(io.StringIO()):
            b = budget.Budget(R(), environ={"MCL_DEADLINE_UNIX": str(int(t["now"] + 3000))})
            b.plan([("bulk", 0, ("b", 0), 1.0), ("gather", 0, ("g", 0), 1.0)], "t")
            self.assertIsNone(b.admit())
            t["now"] += 2.0
            b.done()
            t["now"] += 30.0
            self.assertIsNone(b.admit())
        self.assertAlmostEqual(b.rec["between_units_s"], 30.0, places=6)
        self.assertAlmostEqual(b.rec["passes"][0]["seconds"], 32.0, places=6)

    def test_link_plan_states_its_region_check(self):
        a = link.build_parser().parse_args([])
        _, gi, bi = link.plan_of(a)
        bs_, gs = link.schedule(a, gi, bi)
        order = link.execution_order(bs_, gs)
        units = link.budget_units(order, bs_, gs)
        self.assertTrue(all(len(u) == 4 and u[3] > 0 for u in units))
        self.assertGreater(max(u[3] for u in units if u[0] == "bulk"), 100 * max(u[3] for u in units if u[0] == "gather") / 100)
        self.assertGreater(link.region_check_estimate(a), 0.5)
        text = slurp(os.path.join(CODE, "mcl", "link.py"))
        self.assertIn("after={last_bulk: region_check_estimate(a)}", text)

    def test_no_false_stop_on_a_fitting_grid_detect_heterogeneous(self):
        import stop_rule_sim as sim
        shape = sim.DETECT_SHAPES["0.2 + 150p batched/hybrid, 0.2 + 10p others (worked example)"]
        c = sim.cell(sim.detect_units, shape, 0.62 * sim.DEADLINE, "offline weights")
        self.assertEqual(c["false_stops"], 0, c)

    def test_detect_plan_weights_are_offline_estimates(self):
        a = detect_batched.build_parser().parse_args(["--chains", "5", "--rounds", "4", "--fanout", "16", "--reps", "2",
                                                      "--warmup", "1"])
        text = slurp(os.path.join(CODE, "mcl", "detect_batched.py"))
        self.assertIn("unit_cost.detect_estimate(", text)
        from mcl import unit_cost
        lo = unit_cost.detect_estimate("batched", "0.001", "response", 131072, 64, 64, 64)
        hi = unit_cost.detect_estimate("batched", "0.1", "response", 131072, 64, 64, 64)
        self.assertGreater(hi, 10 * lo)


class TestLabels(geometry_tests.Copies, unittest.TestCase):
    def test_both_denominators_named_in_the_cheater_rows(self):
        c = geometry_tests.clean_runs()
        meta, rows = tb.load(c["db"])
        summ = detect_batched.summarize(rows, meta)
        cheaters = [s for s in summ if s["mode"] in ("batched", "hybrid") and s["timing"] == "response"]
        self.assertTrue(cheaters)
        for s in cheaters:
            self.assertIn("comparators_note", s)
            n = s["comparators_note"]
            for word in ("ratio_to_gpuload ", "ratio_to_gpuload_cycle", "per-round global atomics", "slow mask",
                         "NEITHER ratio isolates the cost of the transfer route or of the launch path"):
                self.assertIn(word, n)
            self.assertNotEqual(s.get("ratio_to_gpuload"), None)
            self.assertNotEqual(s.get("ratio_to_gpuload_cycle"), None)

    def test_the_comparators_note_reaches_detect_batched_csv(self):
        self.assertIn("comparators_note", slurp(os.path.join(CODE, "mcl", "report.py")))

    def test_timing_background_recorded(self):
        c = geometry_tests.clean_runs()
        meta, _ = tb.load(c["db"])
        tbg = meta.get("timing_background")
        self.assertTrue(tbg, meta.keys())
        self.assertIs(tbg["gather_workers_spinning_during_timed_schedule"], True)
        self.assertIn("same-background", tbg["note"])
        self.assertIn("honest", " ".join(tbg["applies_to"]))


class TestCArguments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path, _ = batched.build(build_root=os.path.join(helpers.build_dir(), "barguments-lib"))
        cls.lib = batched.Lib(path)
        emu = ctypes.CDLL(os.path.join(bs.build(), "libmclb_emu_8.so"))
        cls.emu, cls.table = emu, batched.MclbApi()
        emu.mclb_emu_fill_api(ctypes.byref(cls.table))
        cls.lib.check(cls.lib.L.mclb_set_api(ctypes.byref(cls.table)), "set_api")

    def test_bulk_refusals_at_the_c_interface(self):
        for ns in (1, 2, 4):
            p = bs.run_emu(8, ["bulk", 1 << 16, ns])
            self.assertEqual(p.returncode, 0, p.stderr)
            head, _ = bs.parse_runs(p.stdout)
            self.assertEqual((head["h2d_same"], head["d2h_same"]), (1, 1))
            for k in ("rc_bad_size", "rc_zero_size", "rc_dir_2", "rc_dir_minus1", "rc_no_result"):
                self.assertEqual(head[k], -4, (k, ns, head))
            self.assertEqual(head["refused_submitted_nothing"], 1)
            self.assertEqual(head["safe_after_refusals"], 1)
            self.assertEqual(head["valid_after_refusals"], 1)

    def test_bulk_nondivisible_size_covered_exactly(self):
        for ns in (2, 4, 8):
            p = bs.run_emu(8, ["bulk", 3 * 4096, ns])
            self.assertEqual(p.returncode, 0, (ns, p.stderr))
            head, _ = bs.parse_runs(p.stdout)
            self.assertEqual((head["h2d_same"], head["d2h_same"]), (1, 1), ns)
            self.assertTrue(1 <= head["parts"] <= ns, head)

    def test_refused_python_call_is_not_an_unsafe_context(self):
        M = 4096
        words = (ctypes.c_uint64 * (M * 8))()
        staging = ctypes.create_string_buffer(1 << 16)
        x = self.lib.ctx(ctypes.addressof(words), M, 64, ctypes.addressof(staging), 1 << 16, 64, 1, 64, 64, 0)
        try:
            with self.assertRaises(batched.CPathError) as cm:
                x.bulk(0x1000, ctypes.addressof(words), 4097, 0, 1)
            self.assertEqual(cm.exception.rc, getattr(batched, "MCLB_INVALID", None))
            with self.assertRaises(batched.CPathError) as cm:
                x.bulk(0x1000, ctypes.addressof(words), 8192, 7, 1)
            self.assertEqual(cm.exception.rc, getattr(batched, "MCLB_INVALID", None))
            self.assertFalse(x.unsafe())
        finally:
            x.free()

    def test_cpu_ids_the_mask_cannot_represent_are_refused(self):
        for bad in (1024, 5000, -2):
            with self.subTest(cpu=bad):
                with self.assertRaises(batched.CPathError) as cm:
                    self.lib.start_pool([bad])
                self.assertIn("cannot be represented", str(cm.exception))
        self.lib.start_pool([-1, -1])
        self.assertTrue(self.lib.stop_pool())

    def test_size_arithmetic_is_checked_before_use(self):
        M = 4096
        words = (ctypes.c_uint64 * (M * 8))()
        staging = ctypes.create_string_buffer(1 << 16)
        for chunk, mx in ((1 << 62, 64), (64, (1 << 64) - 1)):
            with self.subTest(chunk_lines=chunk, max_lines=mx):
                with self.assertRaises(RuntimeError):
                    self.lib.ctx(ctypes.addressof(words), M, 64, ctypes.addressof(staging), 1 << 16, chunk, 1, mx, 64, 0)
        x = self.lib.ctx(ctypes.addressof(words), M, 64, ctypes.addressof(staging), 1 << 16, 64, 1, 64, 64, 0)
        try:
            dst = ctypes.create_string_buffer(64)
            with self.assertRaises(batched.CPathError) as cm:
                x.deliver(ctypes.addressof(words), 1 << 62, ctypes.addressof(dst))
            self.assertEqual(cm.exception.rc, getattr(batched, "MCLB_INVALID", None))
            self.assertFalse(x.unsafe())
        finally:
            x.free()


class TestBulkDiagnosis(geometry_tests.Copies, unittest.TestCase):
    def bulk_problems(self, edit):
        d = self.copy(geometry_tests.clean_runs()["link"])
        done = []

        def fn(r):
            if r["kind"] == "bulk" and r["warmup"] == "1" and not done:
                done.append(1)
                edit(r)
            return r
        gp.edit_csv(os.path.join(d, "results.csv"), fn)
        self.assertTrue(done)
        return evidence.run_problems(d, "link")

    def test_missing_event_time_in_a_warmup_bulk_row(self):
        probs = self.bulk_problems(lambda r: r.update(event_ms=""))
        self.assertTrue(any("event_ms" in x for x in probs), probs)

    def test_nonfinite_or_nonpositive_event_time(self):
        for v in ("nan", "inf", "0", "-1"):
            with self.subTest(v=v):
                probs = self.bulk_problems(lambda r, v=v: r.update(event_ms=v))
                self.assertTrue(any("event_ms" in x for x in probs), (v, probs))

    def test_zero_host_time(self):
        probs = self.bulk_problems(lambda r: r.update(host_ns="0"))
        self.assertTrue(any("host_ns" in x for x in probs), probs)

    def test_control_the_clean_run_has_no_such_problem(self):
        probs = evidence.run_problems(self.copy(geometry_tests.clean_runs()["link"]), "link")
        self.assertFalse(any("event_ms" in x or "host_ns" in x for x in probs), probs)

    def test_zero_duration_gather_is_a_diagnostic_not_a_division_by_zero(self):
        text = slurp(os.path.join(CODE, "mcl", "link.py"))
        self.assertIn('"%.6e" % (n * 1e9 / dt) if dt > 0 else ""', text)
        r = exit_tests.Exit(geometry_tests.LINK, "bulk-zero-clock", ["zero_clock"])
        self.assertNotIn("ZeroDivisionError", r.p.stderr, r.why())
        rows = [x for x in (tb.load(r.d)[1] if r.d else []) if x.get("kind") == "gather"]
        self.assertTrue(rows, r.why())
        self.assertEqual({x["host_ns"] for x in rows}, {"0"})
        self.assertEqual({x["lines_per_s"] for x in rows}, {""})
        self.assertTrue(any("host_ns" in x for x in evidence.run_problems(r.d, "link")))


class TestChunkPathRange(unittest.TestCase):
    def test_the_geometry_test_allows_one_worker_on_the_even_piece_path(self):
        text = slurp(os.path.join(CODE, "tests", "test_batched_geometry.py"))
        i = text.index("def test_every_batch_above_m_by_more_than_one_worker")
        j = text.index("def test_link_defaults")
        body = text[i:j]
        self.assertIn("st.by_workers + st.by_caller, n", body)
        self.assertIn("1 <= st.workers_used <= min(self.WORKERS, st.chunks)", body)


class TestMinors(unittest.TestCase):
    def test_late_detect_allocation_is_a_shared_prerequisite(self):
        r = exit_tests.Exit(geometry_tests.DB64, "late-allocation-chaser", ["chaser_fail"])
        self.assertEqual(r.p.returncode, 11, r.why())
        sf = r.meta.get("shared_failure") or {}
        self.assertIn("detect Chasers", sf.get("what", ""), r.meta.get("shared_failure"))
        self.assertEqual(r.meta.get("status"), "failed", r.why())
        self.assertEqual(r.violations, [], r.why())
        self.assertFalse(r.has("summary.csv"))

    def test_emulator_failure_flag_is_atomic(self):
        text = slurp(os.path.join(CODE, "tests", "emu", "batched_driver.h"))
        self.assertIn("std::atomic<int> emu_failed", text)


class TestDriverWaits(unittest.TestCase):
    def test_every_native_call_is_armed(self):
        seen = []

        class Rec(object):
            def __init__(self, bound, what):
                seen.append((what, bound))

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class Cfuncs(object):
            def __getattr__(self, name):
                return lambda *a: 0

        class Lib(object):
            L = Cfuncs()

            def check(self, rc, what):
                if rc != 0:
                    raise AssertionError(what)

        x = batched.Ctx(Lib(), 1234)
        with mock.patch.object(runlog, "driver_wait", Rec):
            x.deliver(0, 10, 0, wait=True, timeout_ns=int(5e9))
            x.bulk(0, 0, 1 << 30, 0, 1)
            x.copy_dtoh(0, 0, 1 << 20)
            x.copy_htod(0, 0, 1 << 20)
            x.sync()
            x.quiesce(int(1e9))
        names = [w for w, _ in seen]
        self.assertEqual(names, ["mclb_deliver", "mclb_bulk", "mclb_copy_dtoh", "mclb_copy_htod", "mclb_ctx_sync",
                                 "mclb_ctx_quiesce"])
        bounds = dict(seen)
        self.assertGreater(bounds["mclb_deliver"], 5.0 + batched.WAIT_RETIRE_S)
        self.assertGreater(bounds["mclb_bulk"], (1 << 30) / batched.WAIT_FLOOR_BPS)
        self.assertTrue(all(b > 0 for b in bounds.values()))

    def test_bound_expiry_takes_the_fail_closed_path(self):
        fired = []
        watch = runlog.DriverWatch()
        watch.on_fire = fired.append
        latch = runlog._FailClosedLatch()
        with mock.patch.object(runlog, "WATCH", watch), mock.patch.object(runlog, "FAIL_CLOSED", latch), \
                mock.patch.object(runlog, "WATCH_POLL_S", 0.02), mock.patch.object(runlog, "_OVERRIDE_BOUND_S", 0.2):
            watch.ensure()
            with runlog.driver_wait(300.0, "a stream that never returns"):
                for _ in range(100):
                    if fired:
                        break
                    time.sleep(0.05)
        self.assertEqual(len(fired), 1, "the watch fired once")
        self.assertIn("did not return within its bound", fired[0])
        self.assertTrue(latch, "the fail-closed latch was set")

    def test_a_wait_that_returns_in_time_does_not_fire(self):
        fired = []
        watch = runlog.DriverWatch()
        watch.on_fire = fired.append
        with mock.patch.object(runlog, "WATCH", watch), mock.patch.object(runlog, "FAIL_CLOSED",
                                                                          runlog._FailClosedLatch()), \
                mock.patch.object(runlog, "WATCH_POLL_S", 0.02):
            watch.ensure()
            with runlog.driver_wait(30.0, "a healthy wait"):
                time.sleep(0.3)
            time.sleep(0.2)
        self.assertEqual(fired, [])
        self.assertIsNone(watch.armed)

    def hung_run(self, tag, args, mode=""):
        out = os.path.join(helpers.build_dir(), "barguments-hang-%s" % tag)
        os.makedirs(out)
        marker = os.path.join(out, "hang.marker")
        env = {"EXIT_FAULT": "hang_sync", "EXIT_MARKER": os.path.join(out, "atexit.marker"), "HANG_AFTER": "1",
               "HANG_MODE": mode, "HANG_MARKER": marker, "MCL_DRIVER_WAIT_BOUND_S": "3", "MCL_SIGNAL_GRACE_S": "2",
               "FAKE_MCLB_PENDING": "1"}
        return out, marker, env

    def test_a_hung_stream_synchronisation_fails_closed_instead_of_hanging(self):
        for name, args in (("link", geometry_tests.LINK), ("db", geometry_tests.DB64)):
            with self.subTest(program=name):
                out, marker, env = self.hung_run("plain-" + name, args)
                t0 = time.time()
                p = subprocess.run([helpers.gpu_python(), exit_tests.RUNNER] + list(args) + ["--out-root", out], cwd=gp.RUN_DIR,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                   env=bf.env_for(env), timeout=300)
                self.assertEqual(p.returncode, 11, (p.stdout[-1500:], p.stderr[-2500:]))
                self.assertLess(time.time() - t0, 200)
                self.assertTrue(os.path.exists(marker))
                (d,) = tb.run_dirs(out, args[0].split(".")[1])
                with open(os.path.join(d, "meta.json")) as f:
                    meta = json.load(f)
                self.assertEqual(meta["status"], "failed")
                self.assertTrue(meta["shared_failure"]["fail_closed"], meta["shared_failure"])
                self.assertIn("did not return within its bound", meta["driver_wait"]["why"])
                self.assertFalse(os.path.exists(os.path.join(out, "atexit.marker")))
                self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))

    def test_a_term_inside_a_wait_that_never_returns_is_not_waited_for_ever(self):
        out, marker, env = self.hung_run("term", geometry_tests.DB64, mode="blocked")
        env["MCL_DRIVER_WAIT_BOUND_S"] = "600"
        p = subprocess.Popen([helpers.gpu_python(), exit_tests.RUNNER] + list(geometry_tests.DB64) + ["--out-root", out], cwd=gp.RUN_DIR,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=bf.env_for(env))
        try:
            for _ in range(600):
                if os.path.exists(marker) or p.poll() is not None:
                    break
                time.sleep(0.2)
            self.assertTrue(os.path.exists(marker), "the hang never began")
            time.sleep(0.5)
            t0 = time.time()
            p.send_signal(signal.SIGTERM)
            so, se = p.communicate(timeout=120)
            self.assertLess(time.time() - t0, 100)
        finally:
            if p.poll() is None:
                p.kill()
        self.assertEqual(p.returncode, 11, (so[-1500:], se[-2500:]))
        (d,) = tb.run_dirs(out, "detect_batched")
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        self.assertIn("signal 15 arrived during the wait", meta["driver_wait"]["why"])
        self.assertTrue(meta["shared_failure"]["fail_closed"])
        self.assertFalse(os.path.exists(os.path.join(out, "atexit.marker")))


class TestSignalUnderTheOwnershipModel(unittest.TestCase):
    def check(self, r):
        self.assertEqual(r.violations, [], r.why())
        self.assertEqual(r.p.returncode in (143, 11, 1), True, r.why())
        self.assertFalse(r.has("summary.csv"), r.why())
        self.assertEqual(r.meta.get("status") in ("failed", "interrupted", "terminated"), True, r.meta.get("status"))
        td = r.meta.get("teardown") or {}
        return td

    def test_term_during_a_delivery(self):
        r = exit_tests.Exit(geometry_tests.LINK, "arguments-term-deliver", ["term_in_deliver"])
        td = self.check(r)
        self.assertTrue(td.get("completed") or td.get("fail_closed"), (td, r.why()))

    def test_term_during_a_cheating_cycle(self):
        r = exit_tests.Exit(geometry_tests.DB64, "arguments-term-cheat", ["term_in_cheat"])
        td = self.check(r)
        self.assertTrue(td.get("completed") or td.get("fail_closed"), (td, r.why()))


class TestProvisionalOwner(unittest.TestCase):
    def setUp(self):
        self.latch = runlog._FailClosedLatch()
        self.saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def tearDown(self):
        for s, h in self.saved.items():
            signal.signal(s, h)

    def prov(self, reason="queued"):
        return runlog._Provisional(self.latch, reason, ["inert"])

    def test_armed_owner_counts_as_latched_and_defers_signals(self):
        pre = signal.getsignal(signal.SIGTERM)
        sentinel = []
        signal.signal(signal.SIGTERM, lambda s, f: sentinel.append(s))
        p = self.prov()
        self.assertTrue(self.latch)
        self.assertEqual(self.latch._held, [["inert"]])
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)
        self.assertEqual(sentinel, [], "the pre-latch handler did not run: the TERM was only recorded")
        self.assertEqual(self.latch.signals, [signal.SIGTERM])
        late = p.disarm()
        self.assertEqual(late, [signal.SIGTERM])
        self.assertFalse(self.latch)
        self.assertEqual(self.latch._held, [])
        self.assertTrue(callable(signal.getsignal(signal.SIGTERM)))
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)
        self.assertEqual(sentinel, [signal.SIGTERM])
        self.assertIsNot(pre, None)

    def test_commit_keeps_the_latch_for_ever(self):
        p = self.prov("first work queued")
        p.commit("first work could not be shown finished")
        self.assertTrue(self.latch)
        self.assertEqual(self.latch.reasons, ["first work could not be shown finished"])
        self.assertEqual(p.disarm(), [])
        self.assertTrue(self.latch)
        self.assertEqual(self.latch._held, [["inert"]])

    def test_disarm_does_not_clear_another_reason(self):
        self.latch.set("another failure", "owner-2")
        p = self.prov()
        p.disarm()
        self.assertEqual(self.latch.reasons, ["another failure"])
        self.assertEqual(self.latch._held, ["owner-2"])
        self.assertTrue(self.latch)

    def gpu_open(self, tag, term, sync_fail):
        out = os.path.join(helpers.build_dir(), "barguments-prov-%s.json" % tag)
        env = bf.env_for({"PROV_OUT": out, "PROV_TERM": "1" if term else "0", "PROV_SYNC_FAIL": "1" if sync_fail else "0"})
        p = subprocess.run([helpers.gpu_python(), os.path.join(gp.RUN_DIR, "tests", "provisional_batched.py")],
                           cwd=gp.RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=env, timeout=300)
        self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-2500:]))
        with open(out) as f:
            return json.load(f)

    def test_gpu_init_registers_before_the_first_work_and_disarms_after(self):
        r = self.gpu_open("clean", term=False, sync_fail=False)
        self.assertEqual(r["events"], [["work", True], ["sync", True], ["after", False]], r)
        self.assertIsNone(r["raised"], r)
        self.assertFalse(r["latched"], r)
        self.assertEqual((r["reasons"], r["held"]), ([], 0), r)
        self.assertTrue(r["handler_is_pre_latch"], r)

    def test_term_between_the_first_work_and_its_synchronisation_is_deferred_then_honoured(self):
        r = self.gpu_open("term", term=True, sync_fail=False)
        self.assertEqual([e[0] for e in r["events"]], ["work", "sync", "handler", "after"], r)
        handler = [e for e in r["events"] if e[0] == "handler"][0]
        self.assertFalse(handler[1], "the handler ran after the provisional owner was taken back, never while armed")
        self.assertTrue(r["handler_ran"] and r["handler_is_pre_latch"], r)
        self.assertEqual(r["signals_recorded"], [], r)

    def test_term_and_a_failed_synchronisation_commit_the_latch_and_never_reach_the_handler(self):
        r = self.gpu_open("term-fail", term=True, sync_fail=True)
        self.assertFalse(r["handler_ran"], r)
        self.assertTrue(r["latched"], r)
        self.assertIn("could not be shown finished", r["reasons"][0], r)
        self.assertEqual(r["signals_recorded"], [signal.SIGTERM], r)
        self.assertIn("RuntimeError", r["raised"] or "", r)
        self.assertEqual(r["held"], 1, r)

    def test_a_failed_synchronisation_alone_commits_the_latch(self):
        r = self.gpu_open("fail", term=False, sync_fail=True)
        self.assertTrue(r["latched"], r)
        self.assertEqual(len(r["reasons"]), 1, r)
        self.assertIn("could not be shown finished", r["reasons"][0], r)
        self.assertIn("RuntimeError", r["raised"] or "", r)


class TestFallbackPoolStop(unittest.TestCase):
    def assert_job_wide(self, r, final_written):
        self.assertEqual(r.p.returncode, 11, r.why())
        self.assertEqual(r.violations, [], r.why())
        self.assertFalse(r.has("summary.csv"), r.why())
        if final_written:
            self.assertEqual(r.meta.get("status"), "failed", r.why())
            sf = r.meta["shared_failure"]
            self.assertEqual(sf["kind"], REL, sf)
            self.assertIn("pthread_join", json.dumps(r.meta.get("pool_stop_fallback", {})) + sf["reason"])
            self.assertEqual(r.meta["pool_stop_fallback"]["verdict"], REL)
            self.assertFalse(r.meta.get("finalizer_errors"), r.meta.get("finalizer_errors"))
        else:
            self.assertEqual(r.meta.get("status"), "running", r.why())
            self.assertIn("RECORD INCOMPLETE", r.p.stderr)

    def test_early_snapshot_join_error_final_write_ok(self):
        for args, prog in ((geometry_tests.LINK, "link"), (geometry_tests.DB64, "db")):
            with self.subTest(prog=prog):
                r = exit_tests.Exit(args, "fallback-early-ok-%s" % prog, ["early_snapshot_final_ok", "join_error"])
                self.assert_job_wide(r, final_written=True)

    def test_early_snapshot_join_error_final_write_fails_too(self):
        for args, prog in ((geometry_tests.LINK, "link"), (geometry_tests.DB64, "db")):
            with self.subTest(prog=prog):
                r = exit_tests.Exit(args, "fallback-early-enospc-%s" % prog, ["early_snapshot", "join_error"])
                self.assert_job_wide(r, final_written=False)

    def test_early_snapshot_alone_is_an_ordinary_failure(self):
        r = exit_tests.Exit(geometry_tests.DB64, "fallback-early-control", ["early_snapshot_final_ok"])
        self.assertEqual(r.p.returncode, 1, r.why())
        self.assertNotIn("shared_failure", r.meta)

    def test_through_the_real_optional_smoke_wrapper(self):
        import test_batched_handoff as handoff_tests
        for fault in ("early_snapshot_final_ok,join_error", "early_snapshot,join_error"):
            with self.subTest(fault=fault):
                rc, runs, log = handoff_tests.real_smoke_sequence("fallback-" + fault.replace(",", "-"), "link", geometry_tests.LINK,
                                                        {"EXIT_FAULT": fault})
                names = [n for n, _ in runs]
                self.assertEqual(names, exit_tests.REQUIRED + ["link", "smoke_report"], log[-3000:])
                self.assertIn("mcl.link exit status 11", log)

    def test_rollback_joins_of_the_pool_start_are_checked(self):
        text = slurp(os.path.join(CODE, "cpu", "mcl_batched.c"))
        self.assertIn("could not be joined (first: worker", text)
        self.assertIn("MCLB_JOIN(P.th[i], i)", text)


if __name__ == "__main__":
    unittest.main()
