import csv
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
import test_slurm as ts
from mcl import detect_batched, evidence, link, report, smoke_report, summarize

try:
    from mcl import time_estimate
except ImportError:
    time_estimate = None

SLURM = os.path.join(helpers.CODE_DIR, "slurm")
BUDGET = os.path.join(gp.RUN_DIR, "tests", "budget_batched.py")
ROW_LABEL = "median for this mode, p, geometry and timing; not a bound"
SHORT = {"SLURM_CPUS_PER_TASK": str((os.cpu_count() or 1) + 1)}


def run_dirs(out, prog):
    return tb.run_dirs(out, prog) if os.path.isdir(out) else []


def bash_fn(name, path=os.path.join(SLURM, "common.sh")):
    with open(path) as f:
        text = f.read()
    m = re.search(r"(?ms)^%s\(\) \{.*?^\}" % re.escape(name), text)
    return m.group(0) if m else ""


class TestCompleteSet(geometry_tests.Copies, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = geometry_tests.clean_runs()
        cls.link_dir, cls.db_dir = c["link"], c["db"]

    def test_clean_runs_are_the_expected_set(self):
        for d, prog in ((self.link_dir, "link"), (self.db_dir, "detect_batched")):
            self.assertEqual(evidence.run_problems(self.copy(d), prog), [], prog)
        meta, rows = tb.load(self.link_dir)
        want_l, want_b = evidence.expected_observations("link", meta["args"])
        got_b = {(r["warmup"], r["rep"], r["order_pos"]): (r["direction"], r["bytes"], r["streams"])
                 for r in rows if r["kind"] == "bulk"}
        self.assertEqual(got_b, want_b)
        self.assertEqual(sorted(int(r["launch"]) for r in rows if r["kind"] == "gather"), sorted(want_l))

    def test_bulk_repetition_7(self):
        d = self.copy(self.link_dir)
        path = os.path.join(d, "results.csv")
        fields, rows = geometry_tests.read_csv(path)
        r0 = [r for r in rows if r["kind"] == "bulk" and r["warmup"] == "0" and r["rep"] == "0"
              and r["direction"] == "h2d"]
        i1 = [i for i, r in enumerate(rows) if r["kind"] == "bulk" and r["warmup"] == "0" and r["rep"] == "1"
              and r["direction"] == "h2d"]
        self.assertEqual((len(r0), len(i1)), (1, 1))
        rows[i1[0]] = dict(r0[0], rep="7")
        geometry_tests.write_csv(path, fields, rows)
        probs = self.assert_rejected(d, "link", "not a planned observation")
        self.assertTrue(any("planned observations without a row" in x for x in probs), probs)

    def gpuload_cycle_row(self, d, **edit):
        path = os.path.join(d, "results.csv")
        fields, rows = geometry_tests.read_csv(path)
        idx = [i for i, r in enumerate(rows) if (r["mode"], r["p"], r["warmup"]) == ("gpuload_cycle", "0", "0")]
        self.assertTrue(idx)
        self.assertEqual(rows[idx[0]]["batches"], "0")
        rows[idx[0]] = dict(rows[idx[0]], **edit)
        geometry_tests.write_csv(path, fields, rows)

    def test_c_ns_deliver_without_a_delivery(self):
        d = self.copy(self.db_dir)
        self.gpuload_cycle_row(d, c_ns_deliver="2000000000")
        probs = self.assert_rejected(d, "detect_batched", "raw gather diagnostics contradict the run")
        text = "\n".join(probs)
        self.assertIn("delivery time, copies or a largest batch without a delivered batch", text)
        self.assertIn("exceed c_ns_total", text)

    def test_workers_allowed_200(self):
        meta, _ = tb.load(self.db_dir)
        self.assertEqual(meta["workers"]["pool"]["workers"], 2)
        d = self.copy(self.db_dir)
        self.gpuload_cycle_row(d, workers_allowed="200")
        self.assert_rejected(d, "detect_batched", "workers_allowed not the run's pool of 2 workers")

    def test_link_workers_allowed_bound_to_threads_requested(self):
        d = self.copy(self.link_dir)
        done = {"x": False}

        def edit(r):
            if not done["x"] and r["kind"] == "gather" and r["threads_requested"] == "2":
                done["x"] = True
                return dict(r, workers_allowed="3")
            return r
        gp.edit_csv(os.path.join(d, "results.csv"), edit)
        self.assert_rejected(d, "link", "workers_allowed not threads_requested's share of the run's pool")

    def test_collection_withholds(self):
        root = os.path.join(helpers.build_dir(), "bbudget-collect")
        clean = geometry_tests.as_production(self, self.link_dir, root)
        bad_root = os.path.join(root, "bad")
        bad = geometry_tests.as_production(self, self.link_dir, bad_root)
        path = os.path.join(bad, "results.csv")
        fields, rows = geometry_tests.read_csv(path)
        r0 = [r for r in rows if r["kind"] == "bulk" and (r["warmup"], r["rep"], r["direction"]) == ("0", "0", "h2d")]
        i1 = [i for i, r in enumerate(rows) if r["kind"] == "bulk" and (r["warmup"], r["rep"], r["direction"]) ==
              ("0", "1", "h2d")]
        rows[i1[0]] = dict(r0[0], rep="7")
        geometry_tests.write_csv(path, fields, rows)
        with geometry_tests.Mocked(geometry_tests.production_mocks()):
            lines, ok = evidence.job_problems(root, "link", "982", cluster="fakecluster", smoke_job="981")
            self.assertTrue(ok, lines)
            lines, ok = evidence.job_problems(bad_root, "link", "982", cluster="fakecluster", smoke_job="981")
            self.assertFalse(ok)
            self.assertIn("not a planned observation", "\n".join(lines))
        self.assertIsNotNone(clean)


class TestPersistedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = os.path.join(helpers.build_dir(), "bbudget-requeue")
        t = unittest.TestCase()
        cls.first = {}
        for job, extra in (("971", {"FAKE_MCLB_PLACE_FAULT_NTH": "1"}), ("972", {})):
            p = geometry_tests.interrupted(cls.out, job, "checks", tb.DB_SMALL, extra, restart=0)
            t.assertEqual(p.returncode, 137, (job, p.stdout[-2000:], p.stderr[-2000:]))
            (cls.first[job],) = [os.path.join(cls.out, d) for d in evidence.job_dirs(cls.out, job)]
            gp.run_smoke_job(t, cls.out, job, report=False, extra_env={"SLURM_RESTART_COUNT": "1"})
            t.assertEqual(bf.batched_smoke(t, cls.out, job, restart=1), [0, 0])
            p = gp.py(["mcl.smoke_report", "--job", job], cls.out, extra_env=gp.CAMPAIGN_ENV)
            t.assertEqual(p.returncode, 0, (job, p.stdout[-3000:]))

    def gate(self, job, programs):
        return gp.py(["mcl.gate", "--smoke-passed", job, "--constraint", "gpu", "--host-size", "64KiB",
                      "--cluster", "fakecluster", "--programs", programs], self.out)

    def items(self, job):
        rep, _, err = evidence.load_report(self.out, job)
        self.assertIsNone(err)
        return rep, {i["kind"]: i for i in rep["items"] if i.get("gates")}

    def test_the_fixture_is_auditors(self):
        meta, _ = evidence.read_meta(self.first["971"])
        self.assertEqual(meta["host"]["env"].get("SLURM_RESTART_COUNT"), "0")
        self.assertNotIn(meta.get("status"), ("ok", "check_failed"))
        self.assertNotIn("checks_ok", meta)
        self.assertNotIn("checks_status", meta)
        self.assertFalse(os.path.exists(os.path.join(self.first["971"], "results.csv")))
        bad = [k for k, v in meta["checks"].items() if isinstance(v, dict) and v.get("ok") is False]
        self.assertTrue(bad and bad[0].startswith("p="), meta["checks"])
        self.assertIn("placement_change", meta["checks"][bad[0]])
        meta2, _ = evidence.read_meta(self.first["972"])
        self.assertTrue(all(v is True or (isinstance(v, dict) and v.get("ok") is True)
                            for v in meta2["checks"].values()), meta2["checks"])

    def test_failed_check_vetoes_detect_batched_only(self):
        rep, items = self.items("971")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(items["attempt/detect_batched"]["result"], "FLAG", items["attempt/detect_batched"])
        self.assertIn("explicit failed check", items["attempt/detect_batched"]["detail"])
        self.assertIn("vetoes detect_batched's production jobs only", items["attempt/detect_batched"]["detail"])
        self.assertEqual(items["attempt/link"]["result"], "PASS")
        self.assertEqual(items["run/detect_batched"]["result"], "PASS")
        q = self.gate("971", "detect_batched")
        self.assertEqual(q.returncode, 3, q.stdout[-2000:])
        self.assertIn("attempt/detect_batched item is not PASS", q.stdout)
        for programs in ("", "link"):
            q = self.gate("971", programs)
            self.assertEqual(q.returncode, 0, (programs, q.stdout[-2000:]))

    def test_resource_only_interruption_is_no_veto(self):
        rep, items = self.items("972")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(items["attempt/detect_batched"]["result"], "PASS", items["attempt/detect_batched"])
        q = self.gate("972", "link,detect_batched")
        self.assertEqual(q.returncode, 0, q.stdout[-2000:])

    def test_persisted_check_failures(self):
        fn = getattr(smoke_report, "persisted_check_failures", None)
        self.assertIsNotNone(fn, "no smoke_report.persisted_check_failures")
        self.assertEqual(fn({"checks": {"p=0": {"ok": True}, "answer_independent_of_p": True}}), [])
        self.assertEqual(fn({"status": "stopped_budget"}), [])
        self.assertTrue(fn({"status": "failed", "checks": {"p=0.05": {"ok": False}}}))
        self.assertTrue(fn({"checks": {"answer_independent_of_p": False}}))


class TestShortPool(unittest.TestCase):
    def check_not_measured(self, args, prog, tag):
        out = os.path.join(helpers.build_dir(), "bbudget-short-%s" % tag)
        p = gp.py(args, out, extra_env=bs.fake_env(SHORT))
        self.assertEqual(p.returncode, 8, (p.returncode, p.stdout[-1500:], p.stderr[-1500:]))
        self.assertIn("NOT MEASURED", p.stderr)
        (d,) = run_dirs(out, prog)
        meta, _ = evidence.read_meta(d)
        self.assertEqual(meta["status"], "not_measured")
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
        self.assertNotIn("regions", meta)
        self.assertNotIn("smi_start", meta)
        self.assertFalse(meta["preflight"]["ok"])
        self.assertTrue(any("smaller pool than requested" in x for x in meta["preflight"]["problems"]), meta)
        self.assertEqual(meta["stopped_before_measuring"]["exit_status"], 8)
        self.assertTrue(evidence.run_problems(d, prog))

    def test_detect_batched_short_mask(self):
        self.check_not_measured(geometry_tests.DB64, "detect_batched", "db")

    def test_link_short_mask(self):
        self.check_not_measured(geometry_tests.LINK, "link", "link")

    def test_a_good_pool_passes_the_preflight(self):
        meta, _ = tb.load(geometry_tests.clean_runs()["db"])
        self.assertTrue(meta["preflight"]["ok"], meta.get("preflight"))
        self.assertEqual(meta["preflight"]["problems"], [])

    def test_the_preflight_comes_before_any_large_allocation(self):
        for mod in (detect_batched, link):
            with open(mod.__file__) as f:
                src = f.read()
            body = src[src.index("def main("):]
            i = body.index("start_pool_checked(")
            for big in ("G.Gpu(", "G.Region(", "batched.HostBuf(", "batched.DevBuf("):
                self.assertLess(i, body.index(big), (mod.__name__, big))

    def run_variants(self, rcs, job_wide=True):
        work = os.path.join(helpers.build_dir(), "bbudget-variants-%d-%s" % (len(os.listdir(helpers.build_dir())),
                                                                             "".join(map(str, rcs))))
        os.makedirs(work)
        log = os.path.join(work, "calls.log")
        fake = os.path.join(work, "py")
        with open(fake, "w") as f:
            f.write('#!/bin/bash\necho "$*" >> "%s"\nn=$(wc -l < "%s" | tr -d " ")\n'
                    'case $n in (1) exit %d ;; (2) exit %d ;; (*) exit %d ;; esac\n' % ((log, log) + tuple(rcs)))
        os.chmod(fake, 0o755)
        script = ('MCL_SKIP_REST=""\n' + bash_fn("mcl") + '\nPY=%s; MCL_FAILED=0\n' % fake +
                  ("MCL_JOB_WIDE_STOP=1\n" if job_wide else "") +
                  "mcl detect_batched --run-tag one\nmcl detect_batched --run-tag two\n"
                  "mcl detect_batched --run-tag three\necho \"failed=$MCL_FAILED\"\n")
        p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        with open(log) as f:
            calls = [l.split()[-1] for l in f.read().splitlines()]
        return calls, p.stdout

    def test_a_failing_variant_stops_the_rest(self):
        for rc in (8, 9, 6, 7, 143):
            calls, out = self.run_variants((rc, 0, 0))
            self.assertEqual(calls, ["one"], (rc, out))
            self.assertEqual(out.count("SKIPPED python -m mcl.detect_batched"), 2, out)
            self.assertIn("failed=1", out)
        calls, out = self.run_variants((3, 5, 0))
        self.assertEqual(calls, ["one", "two", "three"], out)
        self.assertIn("failed=1", out)
        calls, out = self.run_variants((8, 0, 0), job_wide=False)
        self.assertEqual(calls, ["one", "two", "three"], out)

    def test_job_scripts(self):
        for job in ("link", "detect_batched_64", "detect_batched_128"):
            with open(os.path.join(SLURM, job + ".sbatch")) as f:
                text = f.read()
            m = re.search(r"^#SBATCH --time=(\d+):(\d+):(\d+)$", text, re.M)
            limit = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            first = text.index("\nmcl %s " % ("link" if job == "link" else "detect_batched"))
            for line in ("\nMCL_JOB_WIDE_STOP=1\n", "\nMCL_TIME_LIMIT_S=%d\n" % limit,
                         '\nmcl_deadline "$MCL_TIME_LIMIT_S"\n'):
                self.assertIn(line, text, (job, line))
                self.assertLess(text.index(line), first, (job, line))
        for job in ("smoke", "latency", "throughput", "detect_64", "detect_128", "chase", "cpu_route_64"):
            with open(os.path.join(SLURM, job + ".sbatch")) as f:
                self.assertNotIn("MCL_JOB_WIDE_STOP", f.read(), job)


def budgeted(out, args, pass_s, left_s):
    os.makedirs(out, exist_ok=True)
    env = bf.env_for({"FAKE_PASS_S": str(pass_s), "MCL_DEADLINE_UNIX": str(int(time.time() + left_s)),
                      "MCL_DEADLINE_FROM": "test"})
    return subprocess.run([helpers.gpu_python(), BUDGET] + list(args) + ["--out-root", out], cwd=gp.RUN_DIR,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env,
                          timeout=900)


class TestBudget(unittest.TestCase):
    def test_no_time_left_measures_nothing(self):
        for args, prog in ((geometry_tests.DB64, "detect_batched"), (geometry_tests.LINK, "link")):
            out = os.path.join(helpers.build_dir(), "bbudget-budget-start-%s" % prog)
            p = budgeted(out, args, 0, 60)
            self.assertEqual(p.returncode, 9, (prog, p.stdout[-1500:], p.stderr[-1500:]))
            (d,) = run_dirs(out, prog)
            meta, _ = evidence.read_meta(d)
            self.assertEqual(meta["status"], "stopped_budget")
            self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
            self.assertNotIn("regions", meta)
            self.assertTrue(meta["budget"]["enforced"])
            self.assertEqual(meta["budget"]["decision"]["after"], "start")

    def test_projected_overrun_stops_cleanly(self):
        for args, prog, kinds in ((geometry_tests.DB64, "detect_batched", ["launch"]), (geometry_tests.LINK, "link", ["bulk", "gather"])):
            out = os.path.join(helpers.build_dir(), "bbudget-budget-pass-%s" % prog)
            p = budgeted(out, args, 1500, 3600)
            self.assertEqual(p.returncode, 9, (prog, p.stdout[-1500:], p.stderr[-1500:]))
            self.assertIn("STOPPED (time budget)", p.stdout)
            (d,) = run_dirs(out, prog)
            meta, rows = tb.load(d)
            self.assertEqual(meta["status"], "stopped_budget")
            b = meta["budget"]
            self.assertEqual(sorted({x["kind"] for x in b["passes"]}), kinds)
            self.assertTrue(all(x["rep"] == 0 and x["units"] < x["of"] for x in b["passes"]), b["passes"])
            self.assertTrue(b["decision"]["stopped"])
            self.assertGreater(b["decision"]["projected_s"], b["decision"]["left_s"] - b["margin_s"])
            self.assertEqual(len(rows), b["decision"]["units_done"])
            reps = {r["rep"] + "/" + r["warmup"] for r in rows}
            self.assertEqual(reps, {"0/1"}, reps)
            probs = evidence.run_problems(d, prog)
            self.assertTrue(any("status" in x for x in probs), probs)
            written, _ = summarize.summarize_dir(d)
            self.assertIs(written, False)
            self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))

    def test_fits_goes_on(self):
        out = os.path.join(helpers.build_dir(), "bbudget-budget-fits")
        p = budgeted(out, geometry_tests.DB64, 100, 3600)
        self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
        (d,) = run_dirs(out, "detect_batched")
        meta, _ = tb.load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(len(meta["budget"]["passes"]), 3)
        self.assertEqual(meta["budget"]["decision"], {"stopped": False})
        self.assertEqual(evidence.run_problems(d, "detect_batched"), [])

    def test_outside_a_job_not_enforced(self):
        meta, _ = tb.load(geometry_tests.clean_runs()["db"])
        self.assertFalse(meta["budget"]["enforced"])
        self.assertEqual(meta["budget"]["decision"], {"stopped": False})

    def test_mcl_deadline(self):
        fn = bash_fn("mcl_deadline")
        self.assertTrue(fn, "no mcl_deadline in slurm/common.sh")

        def run(env):
            p = subprocess.run(["bash", "-c", fn + '\nMCL_JOB_T0=1000\nmcl_deadline 3600\n'
                                                   'echo "dl=$MCL_DEADLINE_UNIX from=$MCL_DEADLINE_FROM"'],
                               stdout=subprocess.PIPE, universal_newlines=True,
                               env=dict({k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}, **env))
            return p.stdout.strip().splitlines()[-1]
        self.assertTrue(run({}).startswith("dl=4600 from=the job script's start"))
        self.assertTrue(run({"SLURM_JOB_START_TIME": "2000"}).startswith("dl=5600 from=SLURM_JOB_START_TIME"))
        self.assertEqual(run({"SLURM_JOB_START_TIME": "2000", "SLURM_JOB_END_TIME": "3000"}),
                         "dl=3000 from=SLURM_JOB_END_TIME")


class TestOneAtATime(ts.SlurmTestBase):
    RUN = "bash code/measure-cost-law/slurm/run_all.sh"

    def test_more_than_one_job_refused(self):
        for only in ("link detect_batched", "detect_batched", "link chase", "detect_batched_64 detect_batched_128"):
            p = self.sh('%s --only "%s" --smoke-passed 555 --host-size 64KiB' % (self.RUN, only))
            self.assertEqual(p.returncode, 2, (only, p.stderr))
            self.assertIn("booked one at a time", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])


class TestLabels(unittest.TestCase):
    def test_every_summary_row(self):
        meta, rows = tb.load(geometry_tests.clean_runs()["db"])
        t = detect_batched.summarize(rows, meta)
        self.assertTrue(t)
        for r in t:
            self.assertEqual(r.get("label"), ROW_LABEL, (r.get("mode"), r.get("p"), r.get("timing")))
            for k, v in r.items():
                self.assertNotIn("best observed", str(v), k)

    def test_report_label(self):
        self.assertEqual(getattr(report, "DB_LABEL", None), ROW_LABEL)
        self.assertNotIn("best observed", detect_batched.VS_CYCLE_NOTE)


class TestMinor(unittest.TestCase):
    def readme_section(self):
        with open(os.path.join(helpers.CODE_DIR, "README.md")) as f:
            text = f.read()
        return text[text.index("## Batched host route"):text.index("## Limits")]

    def test_two_workers_on_the_even_piece_path_only(self):
        for mod in (link, detect_batched):
            h = re.sub(r"\s+", " ", mod.build_parser().format_help()).replace("- ", "-")
            self.assertNotIn("every batch of more than m lines is gathered by at least two workers", h, mod.__name__)
            self.assertIn("EVEN-PIECE path", h, mod.__name__)

    def test_join_and_denominator(self):
        meta, rows = tb.load(geometry_tests.clean_runs()["db"])
        t = [r for r in detect_batched.summarize(rows, meta) if r.get("mode") in ("batched", "hybrid")
             and r.get("timing") == "response" and r.get("p") != "0"]
        self.assertTrue(t)
        for r in t:
            self.assertIn("worker_batches_per_batch_median", r)
            self.assertIn("denominator one challenge", r["per_cycle_note"])
        self.assertIn("same run directory", detect_batched.__doc__)
        self.assertIn("same run directory", link.__doc__)
        self.assertIn("worker_batches_per_batch_median", report.DB_FIELDS)

    def test_dummy_word(self):
        a = detect_batched.build_parser().parse_args(["--size", "60GiB", "--line-bytes", "64"])
        plan = detect_batched.plan_of(a)[0]
        self.assertEqual(plan["device_explicit_bytes"].get("gpu_dummy_word"), 8)
        self.assertIn("not the GPU's peak memory", plan["device_scope"])
        self.assertIn("8-byte dummy", plan["device_scope"])


if __name__ == "__main__":
    unittest.main()
