import csv
import json
import os
import shutil
import subprocess
import unittest
from unittest import mock

import batched_support as bs
import helpers
import test_batched as tb
import test_gpu_paths as gp
import test_slurm as ts
from mcl import batched, detect_batched, evidence, link, smoke_report, summarize

TRACE = os.path.join(gp.RUN_DIR, "tests", "trace_batched.py")
DB = list(tb.DB_SMALL[1:])
DB[DB.index("--rounds") + 1] = "5"
CTR_BYTES = batched.COUNTER_WORDS * 8
FLAG_BYTES = 5 * 8


def env_for(extra=None, job=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = gp.FAKE + os.pathsep + gp.RUN_DIR
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB", "MCL_HOST_SIZE", "MCL_CONSTRAINT", "SLURM_CLUSTER_NAME",
              "SLURM_RESTART_COUNT"):
        env.pop(k, None)
    env.update(bs.fake_env(extra))
    if job:
        env["SLURM_JOB_ID"] = job
    return env


def traced(out, args, extra=None):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "trace-%d.json" % len(os.listdir(out)))
    p = subprocess.run([helpers.gpu_python(), TRACE, path] + list(args) + ["--out-root", out], cwd=gp.RUN_DIR,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                       env=env_for(extra), timeout=900)
    with open(path) as f:
        return p, json.load(f)


def ordering_problems(events, rows):
    out = []
    gens = [i for i, e in enumerate(events) if e["ev"] == "gen" and not e["check"] and not e.get("reader")]
    for r in rows:
        mine = [i for i in gens if events[i]["index"] == int(r["nonce_index"])]
        if len(mine) != 1:
            out.append("launch %s: %d generations of its nonce" % (r["launch"], len(mine)))
            continue
        g = mine[0]
        prev = max([i for i in gens if i < g] or [-1])
        if r["mode"] in detect_batched.C_PATH:
            call = [i for i, e in enumerate(events) if i > g and e["ev"] == "cheat"]
            if not call or events[call[0]]["nonce"] != events[g]["nonce"]:
                out.append("launch %s: the C call after the generation does not carry its nonce" % r["launch"])
                continue
            c = call[0]
            late = [events[i]["bytes"] for i in range(g + 1, c) if events[i]["ev"] == "zero"]
            if late:
                out.append("launch %s: clear(s) of %s bytes AFTER the nonce was generated, before the C call"
                           % (r["launch"], late))
            early = {events[i]["bytes"] for i in range(prev + 1, g) if events[i]["ev"] == "zero"}
            if not {CTR_BYTES, FLAG_BYTES} <= early:
                out.append("launch %s: the counters' and round flags' clears are not before the generation"
                           % r["launch"])
        else:
            call = [i for i, e in enumerate(events) if i > g and e["ev"] == "chaser" and e["caller_clock"]]
            if not call or events[call[0]]["nonce"] != events[g]["nonce"]:
                out.append("launch %s: no timed gpu.Chaser.run with its nonce after the generation" % r["launch"])
                continue
            c = call[0]
        if "t_nonce_ns" in r:
            tp, tn = int(r["t_prepared_ns"]), int(r["t_nonce_ns"])
            if not tp <= events[g]["t"] <= tn <= events[c]["t"]:
                out.append("launch %s: not prepared <= generated <= clock start <= call (%d, %d, %d, %d)"
                           % (r["launch"], tp, events[g]["t"], tn, events[c]["t"]))
            if r["timing"] == "response":
                if abs(float(r["host_response_ms"]) - (int(r["t_answer_ns"]) - tn) / 1e6) > 2e-6:
                    out.append("launch %s: host_response_ms is not the instants' difference" % r["launch"])
                if int(r["t_answer_ns"]) < events[c]["t"]:
                    out.append("launch %s: the clock stopped before the call" % r["launch"])
    return out


class TestClockStart(unittest.TestCase):
    def test_ordering_at_the_timed_caller(self):
        out = os.path.join(helpers.build_dir(), "bevidence-clock")
        p, tr = traced(out, DB + ["--line-bytes", "64"])
        self.assertEqual(p.returncode, 0, (p.stdout[-2000:], p.stderr[-3000:]))
        (d,) = tb.run_dirs(out, "detect_batched")
        meta, rows = tb.load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual({r["mode"] for r in rows}, {"honest", "gpuload", "batched", "hybrid", "gpuload_cycle"})
        self.assertEqual(ordering_problems(tr["events"], rows), [])
        reads = [i for i, e in enumerate(tr["events"]) if e["ev"] == "gen" and e.get("reader")]
        self.assertEqual(len(reads) % len(rows), 0)
        self.assertGreater(len(reads), 0)
        last_call = max(i for i, e in enumerate(tr["events"]) if e["ev"] in ("cheat", "chaser"))
        self.assertGreater(min(reads), last_call)
        self.assertEqual(len(rows), meta["plan"]["launches"])
        self.assertIn("release", detect_batched.TIME_NOTE)

    def test_the_checker_fails_on_the_old_order(self):
        ev = [{"ev": "gen", "check": False, "index": 7, "nonce": "%016x" % 99, "t": 10},
              {"ev": "zero", "bytes": CTR_BYTES, "t": 11}, {"ev": "zero", "bytes": FLAG_BYTES, "t": 12},
              {"ev": "cheat", "nonce": "%016x" % 99, "t": 13}]
        probs = ordering_problems(ev, [{"launch": "0", "nonce_index": "7", "mode": "batched"}])
        self.assertEqual(len(probs), 2, probs)
        self.assertIn("AFTER the nonce was generated", probs[0])
        good = [ev[1], ev[2], ev[0], ev[3]]
        self.assertEqual(ordering_problems(good, [{"launch": "0", "nonce_index": "7", "mode": "batched"}]), [])

    def test_evidence_rejects_a_release_before_the_preparation(self):
        rows = [{"mode": "batched", "timing": "response", "t_prepared_ns": "200", "t_nonce_ns": "100",
                 "t_answer_ns": "300"}]
        why = evidence._db_row_problems(rows[0])
        self.assertTrue(any("preparation ended after the nonce's release" in w for w in why), why)


class TestEveryAnswerCompared(unittest.TestCase):
    def test_one_bit_fault_in_each_mode_stops_the_run(self):
        for mode in ("honest", "gpuload", "batched", "hybrid", "gpuload_cycle"):
            with self.subTest(mode=mode):
                out = os.path.join(helpers.build_dir(), "bevidence-fault-" + mode)
                p, tr = traced(out, DB + ["--line-bytes", "64"], {"MCLB_TEST_FAULT": mode})
                self.assertTrue(tr["faulted"], mode)
                self.assertEqual(p.returncode, 3, (mode, p.stdout[-1500:], p.stderr[-1500:]))
                (d,) = tb.run_dirs(out, "detect_batched")
                meta, rows = tb.load(d)
                self.assertEqual(meta["status"], "check_failed")
                self.assertTrue(all(meta["checks"]["p=%s" % ps]["ok"] for ps in ("0", "0.05", "0.3")))
                fail = meta["checks"]["runs"]["failure"]
                self.assertIn("(%s, p=" % mode, fail)
                self.assertIn("the reference", fail)
                last = rows[-1]
                self.assertEqual((last["mode"], last["answer_ok"]), (mode, "0"))
                self.assertEqual(int(last["answer"], 16) ^ 1, int(last["ref_answer"], 16))
                self.assertEqual(last["ref_answer"], last["ref_reduced"])
                self.assertEqual(last["warmup"], "1")
                self.assertTrue(all(r["answer_ok"] == "1" for r in rows[:-1]))
                self.assertLess(len(rows), meta["plan"]["launches"])
                probs = evidence.run_problems(d, "detect_batched")
                self.assertTrue(any("not evidence" in x and "not equal" in x for x in probs), probs)
                self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
                self.assertEqual(summarize.summarize_dir(d)[0], False)

    def test_every_row_records_its_reference(self):
        self.assertIn("ref_answer", detect_batched.FIELDS)
        self.assertIn("ref_reduced", detect_batched.FIELDS)
        base = {"warmup": "0", "mode": "gpuload", "timing": "response", "host_response_ms": "1.5", "answer_ok": ""}
        self.assertFalse(detect_batched.valid_row(base))
        self.assertTrue(detect_batched.valid_row(dict(base, answer_ok="1")))


class TestBulkCheck(unittest.TestCase):
    def run_link(self, tag, extra):
        out = os.path.join(helpers.build_dir(), "bevidence-bulk-" + tag)
        p = gp.py(tb.LINK_SMALL, out, extra_env=bs.fake_env(extra))
        (d,) = tb.run_dirs(out, "link")
        return p, d

    def test_dropped_short_and_one_direction_fail_the_run(self):
        cases = (("all", {"FAKE_MCLB_DROP_NTH": "all"}),
                 ("short", {"FAKE_MCLB_DROP_NTH": "1", "FAKE_MCLB_DROP_MODE": "short"}),
                 ("d2h", {"FAKE_MCLB_DROP_NTH": "all", "FAKE_MCLB_DROP_DIR": "d2h"}),
                 ("h2d", {"FAKE_MCLB_DROP_NTH": "all", "FAKE_MCLB_DROP_DIR": "h2d"}))
        for tag, extra in cases:
            with self.subTest(tag=tag):
                p, d = self.run_link(tag, dict(extra, FAKE_MCLB_DROP_MIN="16384"))
                self.assertEqual(p.returncode, 3, (tag, p.stdout[-1500:], p.stderr[-1500:]))
                meta, rows = tb.load(d)
                self.assertEqual(meta["status"], "check_failed")
                bc = meta["checks"]["bulk_content"]
                self.assertFalse(bc["ok"])
                self.assertIn("not verified", bc["failure"])
                bulk = [r for r in rows if r["kind"] == "bulk"]
                self.assertEqual(bulk[-1]["verified"], "0")
                self.assertGreater(int(bulk[-1]["bad_lines"]), 0)
                self.assertEqual(bulk[-1]["pre_differing"], bulk[-1]["lines_checked"])
                self.assertTrue(all(r["verified"] == "1" for r in bulk[:-1]))
                if tag in ("d2h", "h2d"):
                    self.assertEqual(bulk[-1]["direction"], tag)
                if tag == "short":
                    self.assertLess(int(bulk[-1]["bad_lines"]), int(bulk[-1]["lines_checked"]))
                self.assertEqual(rows[-1], bulk[-1])
                self.assertTrue(all((r["warmup"], r["rep"]) == ("1", "0") for r in rows if r["kind"] == "gather"))
                probs = evidence.run_problems(d, "link")
                self.assertTrue(any("bulk transfer not verified" in x for x in probs), probs)
                self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))


class TestHandoff(unittest.TestCase):
    def handoff(self, njobs, schedule, n=512, chunk=16):
        p = bs.run_emu(8, ["handoff", 4096, 3, njobs, n, chunk, 64, schedule, 3000], timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = p.stdout.splitlines()
        trailer = {k: int(v) for k, v in (l.split() for l in lines[-3:])}
        _, runs = bs.parse_runs("\n".join(lines[:-3]))
        return trailer, runs

    def test_forced_interleaving_one_worker(self):
        head, runs = self.handoff(5, 1)
        self.assertEqual(head["schedule_realised"], 1)
        self.assertEqual((head["waits_failed"], head["failed"]), (0, 0))
        self.assertEqual(len(runs), 5)
        for r in runs:
            self.assertEqual((r["rc"], r["bad"], r["by_workers"], r["workers_used"]), (0, 0, 512, 1))
            self.assertLess(float(r["ms"]), 1000.0)

    def test_random_delays_many_jobs(self):
        head, runs = self.handoff(300, 2)
        self.assertEqual(head["failed"], 0)
        self.assertEqual(len(runs), 300)
        self.assertTrue(all(r["rc"] == 0 and r["bad"] == 0 and r["by_workers"] == 512 for r in runs))


class TestPlacementStop(unittest.TestCase):
    def run_db(self, tag, nth):
        out = os.path.join(helpers.build_dir(), "bevidence-place-" + tag)
        p = gp.py(["mcl.detect_batched"] + DB + ["--line-bytes", "64"], out,
                  extra_env=bs.fake_env({"FAKE_MCLB_PLACE_FAULT_NTH": str(nth)}))
        (d,) = tb.run_dirs(out, "detect_batched")
        return p, tb.load(d)

    def test_in_the_check_phase(self):
        p, (meta, rows) = self.run_db("check", 1)
        self.assertEqual(p.returncode, 3, p.stderr[-1500:])
        self.assertEqual(rows, [])
        self.assertIn("placement_change", meta["checks"]["p=0.05"])
        self.assertNotIn("p=0.3", meta["checks"])
        self.assertFalse(meta["checks"]["placements"]["ok"])

    def test_in_the_timed_runs(self):
        p, (meta, rows) = self.run_db("timed", 3)
        self.assertEqual(p.returncode, 3, p.stderr[-1500:])
        self.assertEqual(meta["status"], "check_failed")
        self.assertIn("placement change", meta["checks"]["runs"]["failure"])
        self.assertEqual(len(meta["checks"]["placements"]["mismatches"]), 1)
        self.assertLess(len(rows), meta["plan"]["launches"])
        self.assertEqual(meta["checks"]["runs"]["launches"], len(rows))
        thr = {r["thr"] for r in rows if r["mode"] != "honest"}
        self.assertLessEqual(len(thr), 1)


def batched_smoke(test, out, job, link_extra=None, db=True, lnk=True, restart=None):
    env = dict(gp.CAMPAIGN_ENV)
    if restart is not None:
        env["SLURM_RESTART_COUNT"] = str(restart)
    runs = []
    if lnk:
        runs.append((tb.LINK_SMALL, link_extra))
    if db:
        runs.append((tb.DB_SMALL, None))
    rcs = []
    for args, extra in runs:
        p = gp.py(args + ["--run-tag", "smoke"], out, job=job, extra_env=bs.fake_env(dict(env, **(extra or {}))))
        rcs.append(p.returncode)
    return rcs


class TestProgramAwareGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = os.path.join(helpers.build_dir(), "bevidence-gate")
        t = unittest.TestCase()
        env = dict(gp.CAMPAIGN_ENV)
        gp.run_smoke_job(t, cls.out, "951", report=False)
        gp.run_smoke_job(t, cls.out, "952", report=False)
        t.assertEqual(batched_smoke(t, cls.out, "952", lnk=False), [0])
        gp.run_smoke_job(t, cls.out, "953", report=False)
        t.assertEqual(batched_smoke(t, cls.out, "953", link_extra={"FAKE_MCLB_CORRUPT_NTH": "1",
                                                                  "FAKE_MCLB_CORRUPT_MIN": "640"}), [3, 0])
        t.assertEqual(batched_smoke(t, cls.out, "954", restart=0, db=False,
                                    link_extra={"FAKE_MCLB_CORRUPT_NTH": "1", "FAKE_MCLB_CORRUPT_MIN": "640"}), [3])
        gp.run_smoke_job(t, cls.out, "954", report=False, extra_env={"SLURM_RESTART_COUNT": "1"})
        t.assertEqual(batched_smoke(t, cls.out, "954", restart=1), [0, 0])
        for job in ("951", "952", "953", "954"):
            p = gp.py(["mcl.smoke_report", "--job", job], cls.out, extra_env=env)
            t.assertEqual(p.returncode, 0, (job, p.stdout[-3000:]))

    def gate(self, job, programs=None):
        args = ["mcl.gate", "--smoke-passed", job, "--constraint", "gpu", "--host-size", "64KiB",
                "--cluster", "fakecluster"] + (["--programs", programs] if programs is not None else [])
        return gp.py(args, self.out)

    def report(self, job):
        rep, _, err = evidence.load_report(self.out, job)
        self.assertIsNone(err)
        return rep

    def assert_open(self, job, programs=None):
        q = self.gate(job, programs)
        self.assertEqual(q.returncode, 0, (job, programs, q.stdout[-2000:]))
        self.assertIn("GATE OPEN", q.stdout)
        return q

    def assert_closed(self, job, programs, expect):
        q = self.gate(job, programs)
        self.assertEqual(q.returncode, 3, (job, programs, q.stdout[-2000:]))
        self.assertIn("GATE CLOSED", q.stdout)
        self.assertIn(expect, q.stdout)

    def test_required_only(self):
        self.assertEqual(self.report("951")["verdict"], "PASS")
        q = self.assert_open("951")
        self.assertIn("optional programs' own items passed: none selected", q.stdout)
        self.assert_open("951", "")
        self.assert_closed("951", "link", "link: the smoke report has no run/link item")
        self.assert_closed("951", "detect_batched", "detect_batched: the smoke report has no run/detect_batched")

    def test_optional_missing(self):
        self.assertEqual(self.report("952")["verdict"], "PASS")
        self.assert_open("952")
        q = self.assert_open("952", "detect_batched")
        self.assertIn("own items passed: detect_batched", q.stdout)
        self.assert_closed("952", "link", "no run/link item")
        self.assert_closed("952", "link,detect_batched", "no run/link item")

    def test_optional_failed(self):
        rep = self.report("953")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertTrue(evidence.gate_problems(rep, "link"))
        self.assertEqual(evidence.gate_problems(rep, "detect_batched"), [])
        self.assert_open("953")
        self.assert_open("953", "detect_batched")
        self.assert_closed("953", "link", "link: the smoke report's run/link item is not PASS")

    def test_requeue(self):
        rep = self.report("954")
        self.assertEqual(rep["verdict"], "PASS")
        att = [i for i in rep["items"] if i["kind"] == "attempt" and i["what"] == "earlier attempts"]
        self.assertEqual([i["result"] for i in att], ["PASS"])
        items = {i["kind"]: i for i in rep["items"] if i.get("gates")}
        self.assertEqual(items["attempt/link"]["result"], "FLAG")
        self.assertIn("vetoes link's production jobs only", items["attempt/link"]["detail"])
        self.assertEqual(items["attempt/detect_batched"]["result"], "PASS")
        self.assertEqual(items["run/link"]["result"], "PASS")
        self.assert_open("954")
        self.assert_open("954", "detect_batched")
        self.assert_closed("954", "link", "link: the smoke report's attempt/link item is not PASS")

    def test_unknown_program_refused(self):
        q = self.gate("951", "chase")
        self.assertEqual(q.returncode, 2)


class TestRunAllProgramAware(ts.SlurmTestBase):
    RUN = "bash code/measure-cost-law/slurm/run_all.sh"

    def test_never_behind_a_smoke_job_of_the_same_submission(self):
        for only in ("smoke link", "smoke detect_batched", "smoke link detect_batched", "detect_batched_128 smoke"):
            p = self.sh('%s --only "%s"' % (self.RUN, only))
            self.assertEqual(p.returncode, 2, (only, p.stderr))
            self.assertIn("not queued behind a smoke job submitted now", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh("%s --only smoke" % self.RUN)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_smoke_passed_opens_only_the_programs_whose_items_passed(self):
        self.smoke_evidence("555")
        line = '%s --only %%s --smoke-passed 555 --host-size 64KiB' % self.RUN
        for job, prog in (("link", "link"), ("detect_batched_64", "detect_batched")):
            p = self.sh(line % job)
            self.assertEqual(p.returncode, 3, p.stderr)
            self.assertIn("%s: the smoke report has no run/%s item" % (prog, prog), p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh('%s --only chase --smoke-passed 555 --host-size 64KiB' % self.RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([c.rsplit("/", 1)[1] for c in self.sbatch_calls()], ["chase.sbatch"])
        env = dict(os.environ, PYTHONPATH=gp.FAKE + os.pathsep + self.code, SLURM_JOB_ID="555",
                   SLURM_CLUSTER_NAME="fakecluster", MCL_CONSTRAINT="gpu", MCL_HOST_SIZE="64KiB",
                   PYTHONDONTWRITEBYTECODE="1", **bs.fake_env())
        env.pop("MCL_SMOKE_JOB", None)
        for args in (tb.LINK_SMALL, tb.DB_SMALL, ["mcl.smoke_report", "--job", "555"]):
            extra = ["--run-tag", "smoke"] if args[0] != "mcl.smoke_report" else []
            q = subprocess.run([helpers.gpu_python(), "-m"] + args + extra + ["--out-root", self.exp], cwd=self.code,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env,
                               timeout=600)
            self.assertEqual(q.returncode, 0, (args[0], q.stdout[-1500:], q.stderr[-1500:]))
        for job in ("link", "detect_batched_64", "detect_batched_128"):
            p = self.sh(line % job)
            self.assertEqual(p.returncode, 0, (job, p.stderr))
        calls = [c.rsplit("/", 1)[1] for c in self.sbatch_calls()]
        self.assertEqual(calls[1:], ["link.sbatch", "detect_batched_64.sbatch", "detect_batched_128.sbatch"])
        texts = []
        for m in self.manifests():
            with open(m) as f:
                texts.append(f.read())
        self.assertTrue(any("optional programs' own items passed: link" in t for t in texts))
        self.assertTrue(any("optional programs' own items passed: detect_batched" in t for t in texts))


class TestEvidenceRebuilt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = os.path.join(helpers.build_dir(), "bevidence-evidence")
        t = unittest.TestCase()
        for args in (tb.LINK_SMALL, ["mcl.detect_batched"] + DB + ["--line-bytes", "64"]):
            p = gp.py(args, cls.out, extra_env=bs.fake_env())
            t.assertEqual(p.returncode, 0, p.stderr[-2000:])
        (cls.link_dir,) = tb.run_dirs(cls.out, "link")
        (cls.db_dir,) = tb.run_dirs(cls.out, "detect_batched")
        cls.n = 0

    def copy(self, src):
        type(self).n += 1
        dst = os.path.join(self.out, "copies", "%d" % self.n, os.path.basename(src))
        shutil.copytree(src, dst)
        for name in summarize.DERIVED:
            if os.path.exists(os.path.join(dst, name)):
                os.remove(os.path.join(dst, name))
        return dst

    def tampered(self, src, row_fn=None, meta_fn=None):
        d = self.copy(src)
        if row_fn:
            gp.edit_csv(os.path.join(d, "results.csv"), row_fn)
        if meta_fn:
            path = os.path.join(d, "meta.json")
            with open(path) as f:
                m = json.load(f)
            meta_fn(m)
            with open(path, "w") as f:
                json.dump(m, f)
        return d

    def assert_rejected(self, d, prog, expect):
        probs = evidence.run_problems(d, prog)
        self.assertTrue(any(expect in x for x in probs), (expect, probs))
        written, sprobs = summarize.summarize_dir(d)
        self.assertIs(written, False)
        self.assertTrue(os.path.exists(os.path.join(d, summarize.WITHHELD)))
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))

    def test_clean_runs_are_evidence(self):
        self.assertEqual(evidence.run_problems(self.copy(self.link_dir), "link"), [])
        self.assertEqual(evidence.run_problems(self.copy(self.db_dir), "detect_batched"), [])

    def first(self, pred):
        hit = {"done": False}

        def apply(fn):
            def f(r):
                if not hit["done"] and pred(r):
                    hit["done"] = True
                    return fn(r)
                return r
            return f
        return apply

    def test_detect_batched_contradictions(self):
        timed = lambda m: (lambda r: r["mode"] == m and r["warmup"] == "0")
        cases = [
            (timed("batched"), lambda r: dict(r, answer="zz"), "64-bit hexadecimal"),
            (timed("honest"), lambda r: dict(r, answer="%016x" % (int(r["answer"], 16) ^ 4)), "not equal"),
            (timed("gpuload"), lambda r: dict(r, staged_visits=str(int(r["staged_visits"]) + 1)), "staged"),
            (timed("hybrid"), lambda r: dict(r, batches=str(int(r["batches"]) + 1)), "batches for"),
            (lambda r: r["timing"] == "response" and r["warmup"] == "0",
             lambda r: dict(r, host_response_ms="%.6f" % (2 * float(r["host_response_ms"]))), "host_response_ms"),
            (timed("batched"), lambda r: dict(r, t_prepared_ns=str(int(r["t_nonce_ns"]) + 1)), "preparation ended"),
            (lambda r: r["mode"] == "batched" and r["staged_visits"] != "0",
             lambda r: dict(r, h2d_staged_payload_bytes="0"), "h2d_staged_payload_bytes 0 != staged visits"),
            (lambda r: r["warmup"] == "1" and r["mode"] == "gpuload",
             lambda r: dict(r, answer="%016x" % (int(r["answer"], 16) ^ 1)), "not equal"),
        ]
        for pred, fn, expect in cases:
            with self.subTest(expect=expect):
                d = self.tampered(self.db_dir, row_fn=self.first(pred)(fn))
                self.assert_rejected(d, "detect_batched", expect)

    def test_coverage_against_the_recorded_arguments(self):
        lab = "batched/p=0.3/response"

        def drop_item(m):
            m["coverage"]["requested"] = [x for x in m["coverage"]["requested"] if x != lab]
            m["coverage"]["rows"].pop(lab, None)
        d = self.tampered(self.db_dir, row_fn=lambda r: None if (r["mode"], r["p"]) == ("batched", "0.3") else r,
                          meta_fn=drop_item)
        self.assert_rejected(d, "detect_batched", "coverage.requested is not the grid of the recorded arguments")
        d = self.tampered(self.link_dir, meta_fn=lambda m: m["plan"]["gather"].update(items=1))
        self.assert_rejected(d, "link", "plan does not match")

    def test_link_contradictions(self):
        gat = lambda r: r["kind"] == "gather" and r["warmup"] == "0"
        cases = [
            (gat, lambda r: dict(r, bad_lines="1"), "verified = 1 with 1 bad lines"),
            (gat, lambda r: dict(r, lines_per_s="9e+20"), "lines_per_s"),
            (gat, lambda r: dict(r, host_sampled=str(int(r["host_sampled"]) + 1)), "host-sampled"),
            (gat, lambda r: dict(r, by_caller=str(int(r["by_caller"]) + 1)), "gathered by workers"),
            (lambda r: r["kind"] == "bulk", lambda r: dict(r, bad_lines="2"), "differing before"),
            (lambda r: r["kind"] == "bulk", lambda r: dict(r, bytes_per_s_event="9e+20"), "bytes_per_s_event"),
        ]
        for pred, fn, expect in cases:
            with self.subTest(expect=expect):
                d = self.tampered(self.link_dir, row_fn=self.first(pred)(fn))
                self.assert_rejected(d, "link", expect)

    def test_summaries_rank_rebuilt_rates(self):
        _, rows = tb.load(self.link_dir)
        _, best0 = link.summaries(rows)
        bad = [dict(r, lines_per_s="9e+20") if r["kind"] == "gather" else r for r in rows]
        _, best1 = link.summaries(bad)
        self.assertEqual(best0, best1)
        self.assertTrue(all(float(b["best_observed_median_lines_per_s"]) < 9e20 for b in best1
                            if b["kind"] == "gather"))

    def test_production_profile(self):
        meta, _ = tb.load(self.link_dir)
        meta = json.loads(json.dumps(meta))
        meta.setdefault("host", {}).setdefault("env", {})["MCL_HOST_SIZE"] = "64KiB"
        probs = evidence.profile_problems("link", meta)
        self.assertTrue(any("not the promised production profile" in x for x in probs), probs)
        d = vars(link.build_parser().parse_args([]))
        meta["args"] = json.loads(json.dumps(dict(d, size=65536)))
        self.assertEqual(evidence.profile_problems("link", meta), [])
        meta["host"]["env"]["MCL_HOST_SIZE"] = "60GiB"
        self.assertTrue(any("--size" in x for x in evidence.profile_problems("link", meta)))
        dm = {"args": json.loads(json.dumps(dict(vars(detect_batched.build_parser().parse_args([])),
                                                 size=65536, line_bytes=128, fanout=8))),
              "host": {"env": {"MCL_HOST_SIZE": "64KiB"}}}
        self.assertEqual(evidence.profile_problems("detect_batched", dm), [])
        dm["args"]["reps"] = 3
        self.assertTrue(any("--reps" in x for x in evidence.profile_problems("detect_batched", dm)))


class TestCollectorWithholds(unittest.TestCase):
    def test_tampered_production_run(self):
        out = os.path.join(helpers.build_dir(), "bevidence-collect")
        t = self
        gp.run_smoke_job(t, out, "971", report=False)
        self.assertEqual(batched_smoke(t, out, "971"), [0, 0])
        p = gp.py(["mcl.smoke_report", "--job", "971"], out, extra_env=gp.CAMPAIGN_ENV)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:])
        small = tb.TestGateAndSmoke.with_args(tb.LINK_SMALL, line_sizes="64", threads="0", streams="1",
                                              bulk_sizes="16KiB", bulk_streams="1", reps="10", warmup="0")
        p = gp.py(small, out, job="972", extra_env=bs.fake_env(dict(gp.CAMPAIGN_ENV, MCL_SMOKE_JOB="971")))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        lines, ok = evidence.job_problems(out, "link", "972", cluster="fakecluster", smoke_job="971")
        self.assertFalse(ok)
        self.assertTrue(any("not the promised production profile" in l for l in lines), lines)
        with mock.patch.object(evidence, "profile_problems", lambda prog, meta: []):
            lines, ok = evidence.job_problems(out, "link", "972", cluster="fakecluster", smoke_job="971")
            self.assertTrue(ok, lines)
            (d,) = [os.path.join(out, x) for x in evidence.job_dirs(out, "972")]
            done = {"x": False}

            def bad_line(r):
                if not done["x"] and r["kind"] == "gather":
                    done["x"] = True
                    return dict(r, bad_lines="1")
                return r
            gp.edit_csv(os.path.join(d, "results.csv"), bad_line)
            lines, ok = evidence.job_problems(out, "link", "972", cluster="fakecluster", smoke_job="971")
            self.assertFalse(ok)
            self.assertTrue(any("not evidence" in l for l in lines), lines)
            self.assertIs(summarize.summarize_dir(d)[0], False)


class TestLabels(unittest.TestCase):
    def test_fields_and_formula_labels(self):
        for gone in ("bytes_moved", "lines_moved", "slow_reads_total", "direct_reads", "slow_lines_per_s_effective"):
            self.assertNotIn(gone, detect_batched.FIELDS)
        for new in ("h2d_staged_payload_bytes", "staged_visits", "direct_visits", "slow_visits", "t_prepared_ns",
                    "t_nonce_ns", "t_answer_ns"):
            self.assertIn(new, detect_batched.FIELDS)
        self.assertTrue(detect_batched.EXCESS_FORMULA.startswith(
            "median slow visits (with repeats, including hybrid direct reads) / excess median response time "
            "(median host_response_ms - the honest median host_response_ms) (descriptive"))
        self.assertIn("nominal placement parameter", detect_batched.P_NOTE)
        self.assertIn("routed benchmark", detect_batched.ROUTE_NOTE)
        self.assertIn("poisoned", detect_batched.ROUTE_NOTE)
        self.assertIn("No memory is freed", detect_batched.ROUTE_NOTE)
        self.assertIn("not cleared between nonces", detect_batched.STAGED_NOTE)
        self.assertNotIn("exist only in host memory", detect_batched.__doc__)
        self.assertNotIn("fastest", link.BEST_NOTE)
        self.assertIn("MEDIAN", link.BEST_NOTE)
        self.assertIn("workers_used", link.FIELDS)

    def test_pinned_accounting(self):
        a = detect_batched.build_parser().parse_args(["--size", "60GiB", "--line-bytes", "128", "--fanout", "64"])
        plan, _, _, _, _ = detect_batched.plan_of(a)
        ex = plan["pinned_explicit_bytes"]
        self.assertEqual(ex["answer_slot"], 64)
        self.assertEqual(plan["pinned_beyond_mirror_bytes"], 8913024)
        self.assertEqual(plan["pinned_bytes_total"], sum(ex.values()))
        self.assertIn("page rounding", plan["pinned_scope"])

    def test_smoke_indication_takes_the_maximum_and_names_it(self):
        meta, rows = tb.load(self._clean_link())

        def rate(r):
            if r["kind"] != "gather" or r["line_bytes"] != "64":
                return r
            n = int(r["lines"])
            want = 2e6 if n == 10 else 1e6
            ns = int(round(n * 1e9 / want))
            return dict(r, host_ns=str(ns), lines_per_s="%.6e" % (n * 1e9 / ns),
                        bytes_per_s="%.6e" % (n * 64 * 1e9 / ns))
        rows = [rate(r) for r in rows]
        ok, detail = smoke_report.batched_judgement("link", meta, rows)
        self.assertTrue(ok, detail)
        self.assertIn("gather 64 B: 2.000e+06 lines/s at N=10 lines", detail)
        self.assertIn("workers used", detail)
        self.assertIn("not bounds", detail)

    def _clean_link(self):
        out = os.path.join(helpers.build_dir(), "bevidence-labels")
        p = gp.py(tb.LINK_SMALL, out, extra_env=bs.fake_env())
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        (d,) = tb.run_dirs(out, "link")
        return d


if __name__ == "__main__":
    unittest.main()
