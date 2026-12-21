import errno
import json
import os
import re
import subprocess
import time
import unittest
from unittest import mock

import batched_support as bs
import helpers
import test_batched as tb
import test_gpu_paths as gp
import test_batched_evidence as bf
import test_batched_geometry as geometry_tests
from mcl import budget, evidence, link, summarize

try:
    from mcl import time_estimate
except ImportError:
    time_estimate = None

SLURM = os.path.join(helpers.CODE_DIR, "slurm")
POOLFAIL = os.path.join(gp.RUN_DIR, "tests", "poolfail_batched.py")
BUDGET = os.path.join(gp.RUN_DIR, "tests", "budget_batched.py")


def run_dirs(out, prog):
    return tb.run_dirs(out, prog) if os.path.isdir(out) else []


def bash_fn(name, path=os.path.join(SLURM, "common.sh")):
    with open(path) as f:
        text = f.read()
    m = re.search(r"(?ms)^%s\(\) \{.*?^\}" % re.escape(name), text)
    return m.group(0) if m else ""


def readme():
    with open(os.path.join(helpers.CODE_DIR, "README.md")) as f:
        return f.read()


def flat(s):
    return re.sub(r"\s+", " ", s)


def poolfail(how, args, tag, extra=None):
    out = os.path.join(helpers.build_dir(), "bpool-poolfail-%s" % tag)
    os.makedirs(out, exist_ok=True)
    env = bf.env_for(dict({"POOLFAIL_DIR": out}, **(extra or {})))
    p = subprocess.run([helpers.gpu_python(), POOLFAIL, how] + list(args) + ["--out-root", out], cwd=gp.RUN_DIR,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env, timeout=900)
    return p, out


class TestPoolCreation(unittest.TestCase):
    def test_c_partial_start_is_cleaned_up(self):
        p = bs.run_emu(8, ["pool", 8, 3])
        self.assertEqual(p.returncode, 0, p.stderr)
        out = p.stdout
        kv = dict(l.split(" ", 1) for l in out.splitlines() if " " in l and not l.startswith("error:"))
        self.assertEqual(kv["start_rc"], "-1")
        err = [l for l in out.splitlines() if l.startswith("error:")][0]
        self.assertIn("pthread_create failed for worker 3 of 8 (error %d: " % errno.EAGAIN, err)
        self.assertIn("the 3 worker(s) already made were stopped and joined", err)
        self.assertEqual((kv["started_threads"], kv["exited_threads"], kv["pool_size"]), ("3", "3", "0"))
        self.assertEqual(kv["exited_after_stop"], "3")
        self.assertEqual((kv["restart_rc"], kv["restart_size"], kv["restart_spin_rc"], kv["restart_spinning"]),
                         ("0", "8", "0", "8"))
        self.assertEqual((kv["total_started"], kv["total_exited"]), ("11", "11"))
        kv0 = dict(l.split(" ", 1) for l in bs.run_emu(8, ["pool", 8, 0]).stdout.splitlines()
                   if " " in l and not l.startswith("error:"))
        self.assertEqual((kv0["start_rc"], kv0["started_threads"], kv0["pool_size"], kv0["restart_size"]),
                         ("-1", "0", "0", "8"))
        kvp = dict(l.split(" ", 1) for l in bs.run_emu(8, ["pool", 4, -1]).stdout.splitlines()
                   if " " in l and not l.startswith("error:"))
        self.assertEqual((kvp["start_rc"], kvp["pool_size"], kvp["exited_after_stop"]), ("0", "4", "4"))

    def check_preflight(self, p, out, prog, expect):
        self.assertEqual(p.returncode, 8, (p.returncode, p.stdout[-2000:], p.stderr[-2000:]))
        self.assertIn("NOT MEASURED", p.stderr)
        self.assertIn("could not be created", p.stderr)
        self.assertIn("POOLFAIL pool_size_at_exit=0 ", p.stdout)
        (d,) = run_dirs(out, prog)
        meta, _ = evidence.read_meta(d)
        self.assertEqual(meta["status"], "not_measured")
        pf = meta["preflight"]
        self.assertFalse(pf["ok"])
        self.assertIn(expect, pf["pool_creation_error"])
        self.assertTrue(any("could not be created" in x and expect in x for x in pf["problems"]), pf["problems"])
        self.assertEqual(meta["stopped_before_measuring"]["exit_status"], 8)
        self.assertIn(expect, meta["stopped_before_measuring"]["pool_creation_error"])
        self.assertEqual(meta["workers"]["pool"]["workers_after_cleanup"], 0)
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
        self.assertNotIn("regions", meta)
        self.assertNotIn("smi_start", meta)
        self.assertTrue(evidence.run_problems(d, prog))
        return meta

    def test_return_path_exception(self):
        for args, prog in ((geometry_tests.DB64, "detect_batched"), (geometry_tests.LINK, "link")):
            with self.subTest(prog=prog):
                p, out = poolfail("return-path", args, "return-" + prog)
                self.check_preflight(p, out, prog, "RuntimeError: mclb_pool_start failed: an error injected on the "
                                                   "return path")
                started = re.search(r"started_by_c=(\d+)", p.stdout)
                self.assertTrue(started and int(started.group(1)) >= 1, p.stdout[-500:])

    def test_pthread_create_failure(self):
        for args, prog in ((geometry_tests.DB64, "detect_batched"), (geometry_tests.LINK, "link")):
            with self.subTest(prog=prog):
                p, out = poolfail("pthread", args, "pthread-" + prog)
                meta = self.check_preflight(p, out, prog, "pthread_create failed for worker 1 of ")
                self.assertIn("(error %d: " % errno.EAGAIN, meta["preflight"]["pool_creation_error"])
                self.assertIn("the 1 worker(s) already made were stopped and joined",
                              meta["preflight"]["pool_creation_error"])
                self.assertIn("cc-hooks", meta["batched_build"]["cmd"])

    def variants(self, first, tag):
        work = os.path.join(helpers.build_dir(), "bpool-variants-%s" % tag)
        os.makedirs(work)
        log = os.path.join(work, "calls.log")
        fake = os.path.join(work, "py")
        realpy = helpers.gpu_python()
        run = ('exec "%s" -m "$@"' % realpy) if first is None else ('exec "%s" "%s" %s "$@"' % (realpy, first[0],
                                                                                              first[1]))
        with open(fake, "w") as f:
            f.write('#!/bin/bash\necho "$*" >> "%s"\nn=$(wc -l < "%s" | tr -d " ")\n'
                    'if [ "$n" = 1 ]; then shift; %s --out-root "%s"; fi\nexit 0\n' % (log, log, run, work))
        os.chmod(fake, 0o755)
        db_args = " ".join(geometry_tests.DB64[1:])
        script = ('MCL_SKIP_REST=""\n' + bash_fn("mcl") + '\nPY=%s; MCL_FAILED=0\nMCL_JOB_WIDE_STOP=1\n' % fake +
                  "mcl detect_batched %s --run-tag one\nmcl detect_batched %s --run-tag two\n"
                  "mcl detect_batched %s --run-tag three\necho \"failed=$MCL_FAILED\"\n" % (db_args, db_args, db_args))
        env = bf.env_for({"POOLFAIL_DIR": work})
        p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, cwd=gp.RUN_DIR, env=env, timeout=900)
        with open(log) as f:
            calls = [l.split()[-1] for l in f.read().splitlines()]
        return calls, p.stdout + p.stderr, work

    def test_zero_later_variant_invocations(self):
        calls, out, work = self.variants((POOLFAIL, "return-path"), "return")
        self.assertEqual(calls, ["one"], out[-3000:])
        self.assertIn("mcl.detect_batched exit status 8", out)
        self.assertEqual(out.count("SKIPPED python -m mcl.detect_batched"), 2, out[-3000:])
        self.assertIn("8 a short or failed CPU pool", out)
        self.assertIn("failed=1", out)
        (d,) = run_dirs(work, "detect_batched")
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
        calls, out, work = self.variants(None, "clean")
        self.assertEqual(calls, ["one", "two", "three"], out[-3000:])
        self.assertIn("mcl.detect_batched exit status 0", out)
        self.assertIn("failed=0", out)


def budgeted(out, args, left_s, extra):
    os.makedirs(out, exist_ok=True)
    env = bf.env_for(dict({"MCL_DEADLINE_UNIX": str(int(time.time() + left_s)), "MCL_DEADLINE_FROM": "test"},
                          **extra))
    return subprocess.run([helpers.gpu_python(), BUDGET] + list(args) + ["--out-root", out], cwd=gp.RUN_DIR,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env,
                          timeout=900)


class _Run(object):
    def __init__(self):
        self.meta = {}


def simulate(units, left_s, unit_cost):
    t = {"now": 1.0e9}
    with mock.patch.object(budget, "clock", lambda: t["now"]):
        bud = budget.Budget(_Run(), environ={"MCL_DEADLINE_UNIX": str(int(t["now"] + left_s))})
        bud.plan(units, "test")
        n = 0
        for u in units:
            kind, rep, key = u[:3]
            if bud.admit(kind, rep, key):
                break
            t["now"] += unit_cost(kind, rep)
            bud.done()
            n += 1
    return bud, n, t["now"] - 1.0e9


def production_link_units():
    a = link.build_parser().parse_args([])
    _, gi, bi = link.plan_of(a)
    bs_, gs = link.schedule(a, gi, bi)
    return link.budget_units(link.execution_order(bs_, gs), bs_, gs), len(bi), len(gi), a


class TestBudget(unittest.TestCase):
    def test_350_s_case(self):
        out = os.path.join(helpers.build_dir(), "bpool-350")
        p = budgeted(out, geometry_tests.LINK, 350, {"FAKE_PASS_COSTS": json.dumps({"bulk": [10, 10, 270], "gather": 0})})
        self.assertEqual(p.returncode, 9, (p.stdout[-2000:], p.stderr[-2000:]))
        (d,) = run_dirs(out, "link")
        meta, rows = tb.load(d)
        self.assertEqual(meta["status"], "stopped_budget")
        dec = meta["budget"]["decision"]
        self.assertTrue(dec["stopped"])
        self.assertEqual(dec["after"], "bulk")
        self.assertTrue(dec["before"].startswith("before gather unit"), dec)
        self.assertLessEqual(dec["left_s"], budget.MARGIN_S)
        self.assertGreater(dec["left_s"], 0)
        self.assertIn("the reserve of 120 s", dec["why"])
        self.assertIn("the unit does not start", dec["why"])
        kinds = [r["kind"] for r in rows]
        last_bulk = max(i for i, k in enumerate(kinds) if k == "bulk")
        self.assertNotIn("gather", kinds[last_bulk + 1:])
        self.assertEqual({(r["warmup"], r["rep"]) for r in rows if r["kind"] == "bulk"},
                         {("1", "0"), ("0", "0"), ("0", "1")})
        self.assertEqual({(r["warmup"], r["rep"]) for r in rows if r["kind"] == "gather"}, {("1", "0")})
        self.assertTrue(meta["checks"]["bulk_content"]["ok"])
        self.assertEqual(meta["checks"]["bulk_content"]["region_lines_not_intact"], 0)
        passes = {(x["kind"], x["rep"]): x for x in meta["budget"]["passes"]}
        self.assertEqual(sorted(passes), [("bulk", 0), ("bulk", 1), ("bulk", 2), ("gather", 0)])
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        self.assertTrue(any("status" in x for x in evidence.run_problems(d, "link")))
        written, _ = summarize.summarize_dir(d)
        self.assertIs(written, False)

    def test_12_plus_12_production_plan(self):
        units, nb, ng, a = production_link_units()
        self.assertEqual((nb, ng, a.warmup + a.reps), (24, 378, 12))
        self.assertEqual(len(units), 12 * (24 + 378))
        bud, n, used = simulate(units, 3600, lambda kind, rep: 285.0 / nb if kind == "bulk" else 90.0 / ng)
        dec = bud.rec["decision"]
        self.assertTrue(dec["stopped"], dec)
        done = units[:n]
        self.assertTrue(all(u[1] == 0 for u in done))
        self.assertLess(sum(1 for u in done if u[0] == "gather"), ng)
        self.assertLess(used, 285.0 + 90.0)
        self.assertGreater(dec["projected_s"], dec["left_s"] - budget.MARGIN_S)
        self.assertEqual(sorted(dec["projected_by_kind"]), ["bulk", "gather"])
        self.assertLessEqual(set(dec.get("not_yet_projectable") or {}), {"gather"})
        bud, n, used = simulate(units, 3600, lambda kind, rep: 90.0 / nb if kind == "bulk" else 285.0 / ng)
        dec = bud.rec["decision"]
        self.assertTrue(dec["stopped"], dec)
        self.assertLess(sum(1 for u in units[:n] if u[0] == "gather"), ng)
        self.assertGreater(dec["projected_by_kind"]["gather"], dec["projected_by_kind"]["bulk"])
        self.assertEqual(dec.get("not_yet_projectable"), {})
        bud, n, used = simulate(units, 3600, lambda kind, rep: 100.0 / nb if kind == "bulk" else 90.0 / ng)
        self.assertEqual(bud.rec["decision"], None)
        self.assertEqual(n, len(units))
        self.assertAlmostEqual(used, 12 * 190.0, places=2)

    def test_12_plus_12_program(self):
        args = list(geometry_tests.LINK)
        args[args.index("--reps") + 1] = "10"
        args[args.index("--warmup") + 1] = "2"
        out = os.path.join(helpers.build_dir(), "bpool-12x12")
        p = budgeted(out, args, 3600, {"FAKE_PASS_COSTS": json.dumps({"bulk": 285, "gather": 90})})
        self.assertEqual(p.returncode, 9, (p.stdout[-2000:], p.stderr[-2000:]))
        (d,) = run_dirs(out, "link")
        meta, rows = tb.load(d)
        dec = meta["budget"]["decision"]
        self.assertTrue(dec["stopped"])
        self.assertGreater(dec["projected_s"], dec["left_s"] - budget.MARGIN_S)
        self.assertEqual({r["warmup"] for r in rows}, {"1"})
        self.assertLessEqual(max(int(r["rep"]) for r in rows), 1)
        self.assertGreater(dec["left_s"], budget.MARGIN_S)
        self.assertLess(len(rows), 2 * (meta["plan"]["gather"]["items"] + meta["plan"]["bulk"]["items"]))
        self.assertEqual(meta["status"], "stopped_budget")

    def test_detect_admission_after_the_check_phase(self):
        out = os.path.join(helpers.build_dir(), "bpool-db-admit")
        p = budgeted(out, geometry_tests.DB64, 300, {"FAKE_CHECKS_S": "250"})
        self.assertEqual(p.returncode, 9, (p.stdout[-2000:], p.stderr[-2000:]))
        (d,) = run_dirs(out, "detect_batched")
        meta, rows = tb.load(d)
        self.assertEqual(rows, [])
        dec = meta["budget"]["decision"]
        self.assertEqual((dec["after"], dec["units_done"]), ("set-up", 0))
        self.assertTrue(dec["before"].startswith("before launch unit 1 of"), dec)
        self.assertLessEqual(dec["left_s"], budget.MARGIN_S)
        self.assertTrue(all(v.get("ok") for k, v in meta["checks"].items() if k.startswith("p=")))
        self.assertEqual(meta["status"], "stopped_budget")
        self.assertEqual(meta["checks_status"], "passed")

    def test_detect_reserve_after_the_set_up(self):
        out = os.path.join(helpers.build_dir(), "bpool-db-setup")
        p = budgeted(out, geometry_tests.DB64, 300, {"FAKE_SETUP_S": "250"})
        self.assertEqual(p.returncode, 9, (p.stdout[-2000:], p.stderr[-2000:]))
        (d,) = run_dirs(out, "detect_batched")
        meta, rows = tb.load(d)
        self.assertEqual(rows, [])
        self.assertEqual(meta["checks"]["check_phase"]["complete"], False)
        self.assertEqual(meta["checks"]["check_phase"]["p_checked"], [])
        self.assertEqual(meta["checks_status"], "unchecked")
        self.assertTrue(meta["budget"]["decision"]["before"].startswith("after the set-up"))
        self.assertEqual(meta["status"], "stopped_budget")

    def test_link_reserve_after_the_set_up(self):
        out = os.path.join(helpers.build_dir(), "bpool-link-setup")
        p = budgeted(out, geometry_tests.LINK, 300, {"FAKE_SETUP_S": "250"})
        self.assertEqual(p.returncode, 9, (p.stdout[-2000:], p.stderr[-2000:]))
        (d,) = run_dirs(out, "link")
        meta, rows = tb.load(d)
        self.assertEqual(rows, [])
        self.assertEqual(meta["budget"]["decision"]["before"], "after the set-up")
        self.assertEqual(meta["checks_status"], "unchecked")
        self.assertEqual(meta["status"], "stopped_budget")

    def test_merged_first_repetitions(self):
        units, nb, ng, a = production_link_units()
        a2 = link.build_parser().parse_args([])
        _, gi, bi = link.plan_of(a2)
        bsch, gsch = link.schedule(a2, gi, bi)
        order = link.execution_order(bsch, gsch)
        self.assertEqual(len(order), len(set(order)))
        self.assertEqual(sorted(order), sorted([("bulk", r, p) for r in range(12) for p in range(nb)] +
                                               [("gather", r, p) for r in range(12) for p in range(ng)]))
        first = order[:nb + ng]
        self.assertEqual({(k, r) for k, r, _ in first}, {("bulk", 0), ("gather", 0)})
        self.assertEqual(first[:3], [("bulk", 0, 0), ("gather", 0, 0), ("gather", 0, 1)])
        for kind in ("bulk", "gather"):
            pos = [(r, p) for k, r, p in order if k == kind]
            self.assertEqual(pos, sorted(pos))
        seen, m = {"bulk": 0, "gather": 0}, None
        for i, (k, _, _) in enumerate(first):
            seen[k] += 1
            if seen["bulk"] >= budget.sample_units(nb) and seen["gather"] >= budget.sample_units(ng):
                m = i + 1
                break
        self.assertEqual((budget.sample_units(nb), budget.sample_units(ng), m), (3, 38, 41))

    def test_budget_rules(self):
        units = [("a", 0, ("a", 1), 1.0), ("a", 0, ("a", 2), 3.0), ("b", 0, ("b", 1), 1.0),
                 ("a", 1, ("a", 1), 1.0), ("a", 1, ("a", 2), 3.0), ("b", 1, ("b", 1), 1.0)]
        t = {"now": 1000.0}
        with mock.patch.object(budget, "clock", lambda: t["now"]), \
                mock.patch.object(budget, "MIN_SAMPLE_UNITS", 1):
            bud = budget.Budget(_Run(), environ={"MCL_DEADLINE_UNIX": "2000"})
            bud.plan(units)
            self.assertEqual(bud.projection(), (0.0, {}, {"a": 4, "b": 2}))
            self.assertIsNone(bud.admit("a", 0, ("a", 1)))
            t["now"] += 10.0
            bud.done()
            total, by_kind, unproj = bud.projection()
            self.assertEqual((total, by_kind, unproj), (30.0, {"a": 30.0}, {"b": 2}))
            with self.assertRaises(RuntimeError):
                bud.admit("b", 0, ("b", 1))
            t["now"] = 2000.0 - budget.MARGIN_S
            why = bud.admit("a", 0, ("a", 2))
            self.assertIn("the unit does not start", why)
            self.assertEqual(bud.rec["decision"]["units_done"], 1)
        self.assertEqual([budget.sample_units(n) for n in (1, 2, 3, 24, 26, 378)], [1, 2, 3, 3, 3, 38])


class TestOrderSeed(geometry_tests.Copies, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.link_dir = geometry_tests.clean_runs()["link"]

    def rep7(self, d):
        path = os.path.join(d, "results.csv")
        fields, rows = geometry_tests.read_csv(path)
        r0 = [r for r in rows if r["kind"] == "bulk" and (r["warmup"], r["rep"], r["direction"]) == ("0", "0", "h2d")]
        i1 = [i for i, r in enumerate(rows) if r["kind"] == "bulk" and (r["warmup"], r["rep"], r["direction"]) ==
              ("0", "1", "h2d")]
        self.assertEqual((len(r0), len(i1)), (1, 1))
        rows[i1[0]] = dict(r0[0], rep="7")
        geometry_tests.write_csv(path, fields, rows)

    @staticmethod
    def set_seed(d, value=None, remove=False):
        def fn(m):
            if remove:
                del m["args"]["order_seed"]
            else:
                m["args"]["order_seed"] = value
        geometry_tests.edit_meta(d, fn)

    def test_clean_copy_is_evidence(self):
        self.assertEqual(evidence.run_problems(self.copy(self.link_dir), "link"), [])

    def test_rep7_with_the_order_seed_removed(self):
        d = self.copy(self.link_dir)
        self.rep7(d)
        self.assert_rejected(d, "link", "not a planned observation")
        self.set_seed(d, remove=True)
        probs = self.assert_rejected(d, "link", "no order seed recorded (meta.json args.order_seed is missing)")
        self.assertTrue(any("cannot be identified" in x for x in probs), probs)

    def test_the_order_seed_alone(self):
        d = self.copy(self.link_dir)
        self.set_seed(d, remove=True)
        self.assert_rejected(d, "link", "no order seed recorded")
        for value in ("12345", None, 1.5, True):
            with self.subTest(value=value):
                d = self.copy(self.link_dir)
                self.set_seed(d, value)
                self.assert_rejected(d, "link", "the recorded order seed is not an integer")
        db = self.copy(geometry_tests.clean_runs()["db"])
        self.set_seed(db, remove=True)
        self.assert_rejected(db, "detect_batched", "no order seed recorded")

    def test_a_schedule_that_cannot_be_rebuilt(self):
        d = self.copy(self.link_dir)
        with mock.patch.object(evidence, "expected_observations", side_effect=RuntimeError("no schedule")):
            probs = evidence.run_problems(d, "link")
        self.assertTrue(any("the planned order cannot be rebuilt from the recorded arguments (RuntimeError: no "
                            "schedule)" in x for x in probs), probs)

    def test_collection_rejects_it(self):
        root = os.path.join(helpers.build_dir(), "bpool-collect")
        clean = geometry_tests.as_production(self, self.link_dir, root)
        bad_root = os.path.join(root, "bad")
        bad = geometry_tests.as_production(self, self.link_dir, bad_root)
        self.rep7(bad)
        self.set_seed(bad, remove=True)
        with geometry_tests.Mocked(geometry_tests.production_mocks()):
            lines, ok = evidence.job_problems(root, "link", "982", cluster="fakecluster", smoke_job="981")
            self.assertTrue(ok, lines)
            lines, ok = evidence.job_problems(bad_root, "link", "982", cluster="fakecluster", smoke_job="981")
        self.assertFalse(ok)
        self.assertIn("no order seed recorded", "\n".join(lines))
        self.assertIsNotNone(clean)


if __name__ == "__main__":
    unittest.main()
