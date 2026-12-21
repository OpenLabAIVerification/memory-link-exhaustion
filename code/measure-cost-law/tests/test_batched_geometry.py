import csv
import ctypes
import io
import json
import os
import shutil
import statistics
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest import mock

import batched_support as bs
import helpers
import test_batched as tb
import test_gpu_paths as gp
import test_batched_evidence as bf
from mcl import batched, detect_batched, evidence, link, report, smoke_report, spec, summarize, support

try:
    from mcl import time_estimate
except ImportError:
    time_estimate = None

INTERRUPT = os.path.join(gp.RUN_DIR, "tests", "interrupt_batched.py")
SLURM = os.path.join(helpers.CODE_DIR, "slurm")
LINK = ["mcl.link", "--size", "128KiB", "--line-sizes", "64", "--lines", "10,200,1100", "--threads", "0,2",
        "--chunk-bytes", "64KiB", "--streams", "1", "--staging-bytes", "64KiB", "--bulk-sizes", "16KiB",
        "--bulk-streams", "1", "--reps", "2", "--warmup", "1", "--numa-node", "none"]
DB64 = tb.DB_SMALL + ["--line-bytes", "64"]
DROP_BULK = {"FAKE_MCLB_DROP_NTH": "all", "FAKE_MCLB_DROP_MIN": "16384"}


def read_csv(path):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def edit_meta(d, fn):
    path = os.path.join(d, "meta.json")
    with open(path) as f:
        m = json.load(f)
    fn(m)
    with open(path, "w") as f:
        json.dump(m, f)


_CLEAN = {}


def clean_runs():
    if not _CLEAN:
        out = os.path.join(helpers.build_dir(), "bgeometry-clean")
        for args in (LINK, DB64):
            p = gp.py(args, out, extra_env=bs.fake_env())
            if p.returncode != 0:
                raise AssertionError((args[0], p.returncode, p.stdout[-2000:], p.stderr[-2000:]))
        (_CLEAN["link"],) = tb.run_dirs(out, "link")
        (_CLEAN["db"],) = tb.run_dirs(out, "detect_batched")
    return _CLEAN


class Copies(object):
    n = 0

    def copy(self, src, root=None, name=None):
        Copies.n += 1
        root = root or os.path.join(helpers.build_dir(), "bgeometry-copies", "%d" % Copies.n)
        dst = os.path.join(root, name or os.path.basename(src))
        shutil.copytree(src, dst)
        for x in summarize.DERIVED:
            if os.path.exists(os.path.join(dst, x)):
                os.remove(os.path.join(dst, x))
        return dst

    def assert_rejected(self, d, prog, expect):
        probs = evidence.run_problems(d, prog)
        self.assertTrue(any(expect in x for x in probs), (expect, probs))
        written, _ = summarize.summarize_dir(d)
        self.assertIs(written, False)
        self.assertTrue(os.path.exists(os.path.join(d, summarize.WITHHELD)))
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        return probs


def as_production(test, src, root, job="982", smoke="981"):
    d = test.copy(src, root=root, name=os.path.basename(src) + "-j" + job)

    def bind(m):
        m["campaign"] = dict(m.get("campaign") or {}, smoke_job=smoke)
        m.setdefault("host", {}).setdefault("env", {}).update(SLURM_JOB_ID=job, SLURM_CLUSTER_NAME="fakecluster",
                                                             MCL_HOST_SIZE="64KiB")
    edit_meta(d, bind)
    return d


def production_mocks():
    return [mock.patch.object(evidence, "profile_problems", lambda prog, meta: []),
            mock.patch.dict(support.MIN_VALID_BATCHED, {"link": 1, "detect_batched": 1})]


class Mocked(object):
    def __init__(self, patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()
        return False


class TestRawGeometry(Copies, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = clean_runs()
        cls.link_dir, cls.db_dir = c["link"], c["db"]

    def test_clean_runs_are_evidence(self):
        self.assertEqual(evidence.run_problems(self.copy(self.link_dir), "link"), [])
        self.assertEqual(evidence.run_problems(self.copy(self.db_dir), "detect_batched"), [])

    def test_fanout_column_16_to_8(self):
        d = self.copy(self.db_dir)
        gp.edit_csv(os.path.join(d, "results.csv"), lambda r: dict(r, fanout="8"))
        _, rows = read_csv(os.path.join(d, "results.csv"))
        self.assertEqual({(r["chains"], r["rounds"], r["k_lines"]) for r in rows}, {("5", "4", "320")})
        probs = self.assert_rejected(d, "detect_batched", "fanout not the arguments' 16")
        self.assertTrue(any("raw geometry contradicts the record" in x for x in probs), probs)
        self.assertTrue(any("k_lines not chains x rounds x fan-out of the row" in x for x in probs), probs)
        want = {"line_bytes": 64, "fanout": 16, "chains": 5}
        self.assertIsNone(evidence.variant_row_problems(self.db_dir, want))
        self.assertIn("fanout=8", evidence.variant_row_problems(d, want))

    def test_duplicated_row_does_not_stand_in_for_a_repetition(self):
        d = self.copy(self.db_dir)
        path = os.path.join(d, "results.csv")
        fields, rows = read_csv(path)
        idx = [i for i, r in enumerate(rows) if (r["mode"], r["p"], r["timing"], r["warmup"]) ==
               ("batched", "0.3", "response", "0")]
        self.assertEqual(len(idx), 2)
        rows[idx[1]] = dict(rows[idx[0]])
        write_csv(path, fields, rows)
        self.assert_rejected(d, "detect_batched", "appear more than once")

    def test_plan_sample_denominator(self):
        for key, val in (("reps", 1), ("launches", 1), ("k_lines", 640)):
            with self.subTest(key=key):
                d = self.copy(self.db_dir)
                edit_meta(d, lambda m: m["plan"].update({key: val}))
                self.assert_rejected(d, "detect_batched", "plan.%s" % key)
        d = self.copy(self.link_dir)
        edit_meta(d, lambda m: m["plan"].update(reps=1))
        self.assert_rejected(d, "link", "plan.reps")

    def test_link_configuration_and_duplicate(self):
        d = self.copy(self.link_dir)
        done = {"x": False}

        def chunk(r):
            if not done["x"] and r["kind"] == "gather":
                done["x"] = True
                return dict(r, chunk_bytes="32768")
            return r
        gp.edit_csv(os.path.join(d, "results.csv"), chunk)
        self.assert_rejected(d, "link", "a gather configuration not in the plan")
        d = self.copy(self.link_dir)
        path = os.path.join(d, "results.csv")
        fields, rows = read_csv(path)
        idx = [i for i, r in enumerate(rows) if r["kind"] == "gather" and r["warmup"] == "0"
               and (r["lines"], r["threads_requested"]) == ("200", "0")]
        self.assertEqual(len(idx), 2)
        rows[idx[1]] = dict(rows[idx[0]])
        write_csv(path, fields, rows)
        self.assert_rejected(d, "link", "appear more than once")

    def test_collection_withholds(self):
        root = os.path.join(helpers.build_dir(), "bgeometry-collect")
        clean = as_production(self, self.db_dir, root)
        bad = as_production(self, self.db_dir, os.path.join(root, "bad"))
        gp.edit_csv(os.path.join(bad, "results.csv"), lambda r: dict(r, fanout="8"))
        variants = {"detect_batched_64": [("detect_batched", {"line_bytes": 64, "fanout": 16, "chains": 5})]}
        with Mocked(production_mocks() + [mock.patch.dict(evidence.JOB_VARIANTS, variants)]):
            lines, ok = evidence.job_problems(root, "detect_batched_64", "982", cluster="fakecluster",
                                              smoke_job="981")
            self.assertTrue(ok, lines)
            lines, ok = evidence.job_problems(os.path.join(root, "bad"), "detect_batched_64", "982",
                                              cluster="fakecluster", smoke_job="981")
            self.assertFalse(ok)
            text = "\n".join(lines)
            self.assertIn("raw geometry contradicts the record", text)
            self.assertIn("raw rows are not the promised variant", text)
        self.assertIsNotNone(clean)


def interrupted(out, job, when, args, extra, restart):
    env = bf.env_for(dict(gp.CAMPAIGN_ENV, SLURM_RESTART_COUNT=str(restart), **extra), job=job)
    os.makedirs(out, exist_ok=True)
    return subprocess.run([helpers.gpu_python(), INTERRUPT, when] + list(args) + ["--run-tag", "smoke",
                                                                                  "--out-root", out],
                          cwd=gp.RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                          env=env, timeout=900)


class TestInterruptedAttempt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = os.path.join(helpers.build_dir(), "bgeometry-requeue")
        t = unittest.TestCase()
        cls.first = {}
        for job, when, extra in (("961", "failure", DROP_BULK), ("962", "first", {})):
            p = interrupted(cls.out, job, when, tb.LINK_SMALL, extra, restart=0)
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
        meta, rows = tb.load(self.first["961"])
        self.assertEqual(meta["host"]["env"].get("SLURM_RESTART_COUNT"), "0")
        self.assertNotIn(meta.get("status"), ("ok", "check_failed"))
        self.assertNotIn("checks_ok", meta)
        bulk = [r for r in rows if r["kind"] == "bulk"]
        self.assertEqual(bulk[-1]["verified"], "0")
        self.assertEqual(bulk[-1]["bad_lines"], bulk[-1]["lines_checked"])
        self.assertEqual(smoke_report.flushed_failures(self.first["962"], "link"), [])

    def test_failing_flushed_row_vetoes_link_only(self):
        rep, items = self.items("961")
        self.assertEqual(rep["verdict"], "PASS")
        att = [i for i in rep["items"] if i["kind"] == "attempt" and i["what"] == "earlier attempts"]
        self.assertEqual([i["result"] for i in att], ["PASS"])
        self.assertEqual(items["attempt/link"]["result"], "FLAG", items["attempt/link"])
        self.assertIn("flushed row(s) record an explicit failure", items["attempt/link"]["detail"])
        self.assertIn("vetoes link's production jobs only", items["attempt/link"]["detail"])
        self.assertEqual(items["attempt/detect_batched"]["result"], "PASS")
        self.assertEqual(items["run/link"]["result"], "PASS")
        q = self.gate("961", "link")
        self.assertEqual(q.returncode, 3, q.stdout[-2000:])
        self.assertIn("link: the smoke report's attempt/link item is not PASS", q.stdout)
        for programs in ("", "detect_batched"):
            q = self.gate("961", programs)
            self.assertEqual(q.returncode, 0, (programs, q.stdout[-2000:]))

    def test_no_failure_on_disk_is_no_veto(self):
        rep, items = self.items("962")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(items["attempt/link"]["result"], "PASS", items["attempt/link"])
        q = self.gate("962", "link,detect_batched")
        self.assertEqual(q.returncode, 0, q.stdout[-2000:])

    def test_scope_items(self):
        _, items = self.items("962")
        for prog in ("link", "detect_batched"):
            it = items.get("scope/" + prog)
            self.assertIsNotNone(it, sorted(items))
            self.assertEqual(it["result"], "PASS", it)
            self.assertIn("allowed logical CPUs", it["detail"])
            self.assertIn("scope/" + prog, evidence.GATE_KINDS[prog])


def emu_deliver(args):
    out = subprocess.run([bs.emu(8), "deliver"] + [str(x) for x in args], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, universal_newlines=True, timeout=300)
    if out.returncode:
        raise AssertionError(out.stderr)
    runs, cur = [], None
    for line in out.stdout.splitlines():
        k, _, v = line.partition(" ")
        if k == "run":
            cur = {}
            runs.append(cur)
        elif cur is not None and k != "index" and v.isdigit():
            cur[k] = int(v)
    return runs


class TestWorkersCounted(Copies, unittest.TestCase):
    def test_auditors_emulator_delivery(self):
        for r in emu_deliver([4096, 3, "5,7", 32, 8, 16, 16, 2, -1, 1]):
            self.assertEqual((r["bad"], r["chunks"], r["by_workers"], r["by_caller"]), (0, 2, 32, 0))
            self.assertTrue(1 <= r["workers_used"] <= 2, r)
            self.assertEqual(r.get("workers_allowed"), 8, r)

    def test_link_rows(self):
        c = clean_runs()
        _, rows = tb.load(c["link"])
        gat = [r for r in rows if r["kind"] == "gather"]
        for r in gat:
            used, allowed, pieces = int(r["workers_used"]), int(r["workers_allowed"]), int(r["pieces"])
            self.assertLessEqual(used, allowed)
            self.assertEqual(used == 0, r["by_workers"] == "0")
            if pieces:
                self.assertEqual(used, pieces)
        self.assertNotIn("workers", link.FIELDS)
        d = self.copy(c["link"])
        done = {"x": False}

        def more(r):
            if not done["x"] and r["kind"] == "gather" and r["workers_used"] != "0":
                done["x"] = True
                return dict(r, workers_used=str(int(r["workers_allowed"]) + 1))
            return r
        gp.edit_csv(os.path.join(d, "results.csv"), more)
        self.assert_rejected(d, "link", "workers used of")
        d = self.copy(c["link"])
        done["x"] = False

        def fewer(r):
            if not done["x"] and r["kind"] == "gather" and int(r["pieces"]) > 1:
                done["x"] = True
                return dict(r, workers_used=str(int(r["pieces"]) - 1))
            return r
        gp.edit_csv(os.path.join(d, "results.csv"), fewer)
        self.assert_rejected(d, "link", "even pieces gathered by")

    def test_detect_batched_rows(self):
        _, rows = tb.load(clean_runs()["db"])
        for r in rows:
            if r["mode"] in ("batched", "hybrid"):
                self.assertLessEqual(int(r["workers_used_max"]), int(r["workers_allowed"]))
                self.assertLessEqual(int(r["piece_batches"]), int(r["worker_batches"]))
                self.assertLessEqual(int(r["worker_batches"]), int(r["batches"]))

    def test_readme_and_smoke_say_which_is_which(self):
        meta, rows = tb.load(clean_runs()["link"])
        ok, detail = smoke_report.batched_judgement("link", meta, rows)
        self.assertTrue(ok, detail)
        self.assertIn("workers allowed", detail)
        self.assertIn("workers used", detail)
        self.assertIn("(counted: gathered a non-empty share)", detail)


class TestComparator(Copies, unittest.TestCase):
    def test_in_the_production_profile(self):
        a = detect_batched.build_parser().parse_args([])
        self.assertIn("gpuload_cycle", a.modes)
        self.assertEqual(set(a.modes), {"batched", "hybrid", "gpuload", "gpuload_cycle"})
        for b in (64, 128):
            with open(os.path.join(SLURM, "detect_batched_%d.sbatch" % b)) as f:
                self.assertNotIn("--modes", f.read())
        a = detect_batched.build_parser().parse_args(["--size", "60GiB", "--line-bytes", "64"])
        plan = detect_batched.plan_of(a)[0]
        self.assertEqual(plan["launch_paths"]["C"], ["batched", "hybrid", "gpuload_cycle"])

    def test_rows(self):
        meta, rows = tb.load(clean_runs()["db"])
        cyc = [r for r in rows if r["mode"] == "gpuload_cycle"]
        self.assertEqual({r["p"] for r in cyc}, {"0", "0.05", "0.3"})
        for r in cyc:
            self.assertEqual(r["direct_max"], r["fanout"])
            self.assertEqual((r["cycles"], r["batches"], r["staged_visits"], r["chain_rounds_posted"]),
                             ("1", "0", "0", "0"))
            self.assertEqual(r["direct_visits"], r["slow_visits"])
            self.assertEqual(r["answer"], r["ref_answer"])
        self.assertTrue(any(int(r["slow_visits"]) > 0 for r in cyc if r["p"] == "0.3"))

    def test_a_posting_gpuload_cycle_row_is_rejected(self):
        d = self.copy(clean_runs()["db"])
        done = {"x": False}

        def two(r):
            if not done["x"] and r["mode"] == "gpuload_cycle" and r["warmup"] == "0":
                done["x"] = True
                return dict(r, cycles="2", batches="1")
            return r
        gp.edit_csv(os.path.join(d, "results.csv"), two)
        self.assert_rejected(d, "detect_batched", "a gpuload_cycle run with 2 cycles")

    def test_summary_like_for_like(self):
        meta, rows = tb.load(clean_runs()["db"])
        by = {}
        for r in rows:
            if detect_batched.valid_row(r) and r["timing"] == "response":
                by.setdefault((r["mode"], r["p"]), []).append(
                    (int(r["t_answer_ns"]) - int(r["t_nonce_ns"])) / 1e6)
        med = {k: statistics.median(v) for k, v in by.items()}
        summ = {(s["mode"], s["p"]): s for s in detect_batched.summarize(rows, meta) if s["timing"] == "response"}
        close = lambda a, b: self.assertAlmostEqual(float(a), float(b), delta=1e-9 * max(1.0, abs(b)))
        for mode in ("batched", "hybrid", "gpuload_cycle"):
            for ps in ("0", "0.05", "0.3"):
                s = summ[(mode, ps)]
                self.assertEqual(s["launch_path"], "C")
                close(s["own_path_p0_median_ms"], med[(mode, "0")])
                close(s["own_path_excess_median_ms"], med[(mode, ps)] - med[(mode, "0")])
                close(s["path_difference_ms"], med[(mode, "0")] - med[("honest", "0")])
                self.assertLessEqual(float(s["path_difference_p25_ms"]), float(s["path_difference_ms"]))
                self.assertGreaterEqual(float(s["path_difference_p75_ms"]), float(s["path_difference_ms"]))
                close(s["excess_median_response_ms"], med[(mode, ps)] - med[("honest", "0")])
                self.assertIn("launch-path difference", s["old_columns_note"])
                if mode != "gpuload_cycle":
                    close(s["ratio_to_gpuload_cycle"], med[(mode, ps)] / med[("gpuload_cycle", ps)])
                    close(s["gpuload_cycle_median_ms"], med[("gpuload_cycle", ps)])
                    close(s["ratio_to_gpuload"], med[(mode, ps)] / med[("gpuload", ps)])
                    gex = med[("gpuload_cycle", ps)] - med[("gpuload_cycle", "0")]
                    if gex > 0:
                        close(s["excess_ratio_to_gpuload_cycle"], (med[(mode, ps)] - med[(mode, "0")]) / gex)
                    self.assertIn("same kernel and launch path", s["vs_gpuload_cycle_note"])
        self.assertEqual(summ[("gpuload", "0.3")]["launch_path"], "CuPy")
        self.assertEqual(summ[("honest", "0")]["launch_path"], "CuPy")


class TestLargeGeometry(unittest.TestCase):
    def test_job_scripts_and_variants(self):
        L = getattr(detect_batched, "LARGE", None)
        self.assertEqual(L, {"chains": 131072, "rounds": 64, "fanout": 64, "reps": 20, "warmup": 1})
        for b in (64, 128):
            with open(os.path.join(SLURM, "detect_batched_%d.sbatch" % b)) as f:
                text = f.read().replace("\\\n", " ")
            runs = [l for l in text.splitlines() if l.startswith("mcl detect_batched")]
            self.assertEqual(len(runs), 3, runs)
            words = runs[2].split()
            got = {k: int(words[words.index("--" + k) + 1]) for k in ("chains", "rounds", "fanout", "reps", "warmup")}
            self.assertEqual(got, L)
            self.assertIn("#SBATCH --time=01:00:00", text)
            self.assertIn(("detect_batched", {"line_bytes": b, "fanout": 64, "chains": 131072}),
                          evidence.JOB_VARIANTS["detect_batched_%d" % b])

    def test_profile_and_support(self):
        L = getattr(detect_batched, "LARGE", {})
        base = vars(detect_batched.build_parser().parse_args([]))
        meta = {"args": json.loads(json.dumps(dict(base, size=65536, line_bytes=128, **L))),
                "host": {"env": {"MCL_HOST_SIZE": "64KiB"}}}
        self.assertEqual(evidence.profile_problems("detect_batched", meta), [])
        self.assertEqual(support.min_valid("detect_batched", meta), 19)
        self.assertEqual(support.needed("detect_batched", 20, meta), 19)
        meta["args"]["reps"] = 19
        probs = evidence.profile_problems("detect_batched", meta)
        self.assertTrue(any("--reps" in x and "closest profile: large" in x for x in probs), probs)
        meta["args"] = json.loads(json.dumps(dict(base, size=65536, line_bytes=64, chains=131072)))
        self.assertTrue(evidence.profile_problems("detect_batched", meta))

    def test_declared_memory(self):
        for b, staged in ((64, 512 << 20), (128, 1 << 30)):
            a = detect_batched.build_parser().parse_args(["--size", "60GiB", "--line-bytes", str(b), "--chains",
                                                          "131072", "--rounds", "64", "--fanout", "64", "--reps",
                                                          "20", "--warmup", "1"])
            plan = detect_batched.plan_of(a)[0]
            dev, pin = plan["device_explicit_bytes"], plan["pinned_explicit_bytes"]
            self.assertEqual(dev["staged"], staged)
            self.assertEqual(pin["staging"], staged)
            self.assertEqual(dev["slots"], 64 << 20)
            self.assertEqual(pin["request_list"], 64 << 20)
            self.assertEqual(dev["hbm_region"], 60 << 30)
            self.assertEqual(plan["device_beyond_region_bytes"], sum(v for k, v in dev.items() if k != "hbm_region"))
            self.assertEqual(plan["geometry"], detect_batched.LARGE_LABEL)

    def test_round_trip_label(self):
        lab = getattr(detect_batched, "ROUND_TRIP_LABEL", "")
        self.assertEqual(lab, "per-round round-trip cost of this implementation at 1,024 chains")
        self.assertTrue(detect_batched.geometry_label(1024, 64, 64).startswith(lab))
        self.assertIn("not the throughput scale", detect_batched.geometry_label(1024, 64, 8))
        meta, rows = tb.load(clean_runs()["db"])
        self.assertTrue(all("not a production geometry" in s["geometry"]
                            for s in detect_batched.summarize(rows, meta)))


class TestGatherSplit(Copies, unittest.TestCase):
    WORKERS = 31

    @classmethod
    def setUpClass(cls):
        path, _ = batched.build(build_root=os.path.join(helpers.build_dir(), "bgeometry-lib"))
        cls.lib = batched.Lib(path)
        emu = ctypes.CDLL(os.path.join(bs.build(), "libmclb_emu_8.so"))
        cls.emu, cls.table = emu, batched.MclbApi()
        emu.mclb_emu_fill_api(ctypes.byref(cls.table))
        cls.lib.check(cls.lib.L.mclb_set_api(ctypes.byref(cls.table)), "set_api")
        cls.M = 4096
        cls.words = (ctypes.c_uint64 * (cls.M * 8))()
        for g in range(cls.M * 8):
            cls.words[g] = spec.word(99, g)
        cls.lib.start_pool([-1] * cls.WORKERS)

    @classmethod
    def tearDownClass(cls):
        cls.lib.stop_pool()

    def deliver(self, n, prog="detect_batched"):
        mod = {"detect_batched": detect_batched, "link": link}[prog]
        a = mod.build_parser().parse_args([])
        cb = a.chunk_bytes if prog == "detect_batched" else a.chunk_bytes[0]
        sb = 1024 * 64 * 64 if prog == "detect_batched" else a.staging_bytes
        streams = a.streams if prog == "detect_batched" else a.streams[0]
        kw = {"min_piece": a.min_piece_lines} if hasattr(a, "min_piece_lines") else {}
        staging = ctypes.create_string_buffer(sb)
        dst = ctypes.create_string_buffer(max(n, 1) * 64)
        x = self.lib.ctx(ctypes.addressof(self.words), self.M, 64, ctypes.addressof(staging), sb, cb // 64, streams,
                         max(n, 1), a.min_parallel_lines, self.WORKERS, **kw)
        try:
            idx = self.lib.indices(n, 4242 + n, self.M)
            st = x.deliver(ctypes.addressof(idx), n, ctypes.addressof(dst), wait=True)
            got = (ctypes.c_uint64 * (n * 8)).from_buffer(dst)
            for j in sorted({0, n // 2, n - 1}):
                self.assertEqual(list(got[j * 8:(j + 1) * 8]), spec.line_words(99, batched.index(4242 + n, j, self.M), 8))
            return st
        finally:
            x.free()

    def test_1100_lines_at_64_b(self):
        st = self.deliver(1100)
        self.assertEqual(getattr(st, "pieces", 0), 18)
        self.assertEqual((st.workers_used, st.by_workers, st.by_caller), (18, 1100, 0))
        self.assertLessEqual(st.max_worker_lines, 62)
        self.assertEqual(st.workers_allowed, self.WORKERS)

    def test_every_batch_above_m_by_more_than_one_worker(self):
        m = getattr(detect_batched.build_parser().parse_args([]), "min_piece_lines", 64)
        for n in (1, 64, 65, 100, 129, 1100, 4096, 31744, 31745, 65536):
            with self.subTest(n=n):
                st = self.deliver(n)
                pieces = getattr(st, "pieces", 0)
                largest = getattr(st, "max_worker_lines", n)
                if n <= m:
                    self.assertEqual((st.workers_used, st.by_caller), (0, n))
                else:
                    self.assertEqual(st.by_workers + st.by_caller, n, (n, st.by_workers, st.by_caller))
                    if n <= self.WORKERS * 1024:
                        self.assertGreaterEqual(st.workers_used, 2, (n, st.workers_used, pieces, st.chunks))
                        self.assertLess(largest, n)
                        self.assertEqual(pieces, min(self.WORKERS, -(-n // m)))
                        self.assertLessEqual(largest, -(-n // pieces))
                    else:
                        self.assertEqual(pieces, 0)
                        self.assertTrue(1 <= st.workers_used <= min(self.WORKERS, st.chunks),
                                        (n, st.workers_used, st.chunks))
                        self.assertLessEqual(largest, n)

    def test_link_defaults(self):
        for n, want in ((1024, 16), (100, 2)):
            st = self.deliver(n, prog="link")
            self.assertEqual((getattr(st, "pieces", 0), st.workers_used), (want, want), n)

    def test_profile_accepts_the_defaults_only(self):
        d = vars(link.build_parser().parse_args([]))
        self.assertEqual((d.get("min_parallel_lines"), d.get("min_piece_lines")), (65, 64))
        meta = {"args": json.loads(json.dumps(dict(d, size=65536))), "host": {"env": {"MCL_HOST_SIZE": "64KiB"}}}
        self.assertEqual(evidence.profile_problems("link", meta), [])
        for k, v in (("min_piece_lines", 32), ("min_parallel_lines", 2048)):
            with self.subTest(k=k):
                bad = json.loads(json.dumps(meta))
                bad["args"][k] = v
                probs = evidence.profile_problems("link", bad)
                self.assertTrue(any("--" + k.replace("_", "-") in x for x in probs), probs)
        a = detect_batched.build_parser().parse_args(["--size", "60GiB", "--line-bytes", "64"])
        g = detect_batched.plan_of(a)[0]["gather"]
        self.assertEqual((g["min_parallel_lines"], g["min_piece_lines"]), (65, 64))
        self.assertIn("not chosen by a pre-run", g["min_piece_lines_from"])

    def test_per_cycle_columns_next_to_every_batched_time(self):
        meta, rows = tb.load(clean_runs()["db"])
        for s in detect_batched.summarize(rows, meta):
            if s["mode"] in ("batched", "hybrid") and s["timing"] == "response":
                for col in ("worker_batches_median", "c_ns_deliver_per_cycle", "c_ns_wait_gpu_per_cycle",
                            "cpu_scope"):
                    self.assertNotIn(s.get(col), (None, ""), (s["mode"], s["p"], col))


class TestCpuScope(Copies, unittest.TestCase):
    def test_recorded_and_carried(self):
        c = clean_runs()
        for prog, d in (("link", c["link"]), ("detect_batched", c["db"])):
            meta, rows = tb.load(d)
            w = meta["workers"]
            sc = w.get("scope") or {}
            self.assertEqual(sc.get("allowed_logical"), w["allowed_count"])
            self.assertIsInstance(sc.get("node_logical"), int)
            self.assertIn("of the node's %d logical CPUs" % sc["node_logical"], sc.get("scope", ""))
            self.assertIn("workers allowed", sc["scope"])
            summ = link.summaries(rows, meta)[0] if prog == "link" else detect_batched.summarize(rows, meta)
            gathered = [s for s in summ if prog == "detect_batched" or s["kind"] == "gather"]
            self.assertTrue(gathered)
            self.assertTrue(all(s["cpu_scope"] == sc["scope"] for s in gathered))
            if prog == "link":
                best = [b for b in link.summaries(rows, meta)[1] if b["kind"] == "gather"]
                self.assertTrue(best and all(b["cpu_scope"] == sc["scope"] for b in best))

    def test_smaller_pool_flagged(self):
        meta, _ = tb.load(clean_runs()["link"])
        n = meta["workers"]["allowed_count"]
        ok = json.loads(json.dumps(meta))
        ok.setdefault("host", {}).setdefault("env", {})["SLURM_CPUS_PER_TASK"] = str(n)
        self.assertEqual(evidence.pool_problems(ok), [])
        small = json.loads(json.dumps(ok))
        small["host"]["env"]["SLURM_CPUS_PER_TASK"] = str(n + 22)
        self.assertTrue(any("a smaller pool than requested" in x for x in evidence.pool_problems(small)))
        unpinned = json.loads(json.dumps(ok))
        unpinned["workers"]["pinned_per_worker"] = True
        unpinned["workers"]["pool"]["pinned"] = unpinned["workers"]["pool"]["workers"] - 1
        self.assertTrue(any("pinned" in x for x in evidence.pool_problems(unpinned)))
        noscope = json.loads(json.dumps(ok))
        noscope["workers"].pop("scope")
        self.assertTrue(any("no CPU scope recorded" in x for x in evidence.pool_problems(noscope)))
        d = self.copy(clean_runs()["db"])
        edit_meta(d, lambda m: m.setdefault("host", {}).setdefault("env", {}).update(
            SLURM_CPUS_PER_TASK=str(m["workers"]["allowed_count"] + 1)))
        self.assert_rejected(d, "detect_batched", "a smaller pool than requested")

    def test_gate_needs_the_scope_item(self):
        rep = {"items": [{"kind": k + "/link", "result": "PASS", "gates": ["link"]} for k in
                         ("run", "batched", "attempt", "scope")]}
        self.assertEqual(evidence.gate_problems(rep, "link"), [])
        rep["items"][-1]["result"] = "FLAG"
        self.assertTrue(evidence.gate_problems(rep, "link"))
        rep["items"].pop()
        self.assertTrue(evidence.gate_problems(rep, "link"))

    def test_job_scripts_ask_for_32(self):
        for job in ("link", "detect_batched_64", "detect_batched_128"):
            with open(os.path.join(SLURM, job + ".sbatch")) as f:
                self.assertIn("#SBATCH --cpus-per-task=32\n", f.read(), job)

    def test_link_growth_4_to_all(self):
        meta, rows = tb.load(clean_runs()["link"])
        base = [r for r in rows if r["kind"] == "gather" and r["warmup"] == "0" and r["lines"] == "200"
                and r["threads_requested"] == "0"]
        self.assertEqual(len(base), 2)

        def at(threads, rates):
            return [dict(r, threads_requested=threads, host_ns=str(int(round(200 * 1e9 / q))))
                    for r, q in zip(base, rates)]
        for rates4, rates0, verdict in (((1e6, 1.1e6), (2e6, 2.2e6), "grows"),
                                        ((1e6, 1.1e6), (1.0e6, 1.04e6), "does not grow"),
                                        ((1e6, 1.4e6), (1.2e6, 1.3e6), "overlaps")):
            with self.subTest(verdict=verdict):
                summ, best = link.summaries(at("4", rates4) + at("0", rates0), meta)
                s = [x for x in summ if x["value"] == "lines_per_s" and str(x["threads_requested"]) == "0"]
                self.assertEqual([x["grows_4_to_all"] for x in s], [verdict])
                self.assertAlmostEqual(float(s[0]["growth_4_to_all"]),
                                       statistics.median(rates0) / statistics.median(rates4), places=4)
                self.assertEqual(best[0]["grows_4_to_all_at_this_chunk_and_streams"], verdict)


class TestTables(Copies, unittest.TestCase):
    def test_link_and_detect_batched_tables(self):
        c = clean_runs()
        root = os.path.join(helpers.build_dir(), "bgeometry-report", "bundle-a")
        out = os.path.join(helpers.build_dir(), "bgeometry-report", "tables")
        lk = as_production(self, c["link"], root)
        db = as_production(self, c["db"], root)
        bad = as_production(self, c["db"], root, job="983")
        os.rename(bad, bad + "-contradictory")
        gp.edit_csv(os.path.join(bad + "-contradictory", "results.csv"), lambda r: dict(r, fanout="8"))
        with Mocked(production_mocks()):
            with redirect_stdout(io.StringIO()):
                report.tables([root], out)
        _, inv = read_csv(os.path.join(out, "runs.csv"))
        tab = {r["run_id"]: r["tabulated"] for r in inv}
        self.assertEqual(tab[os.path.basename(lk)], "yes")
        self.assertEqual(tab[os.path.basename(db)], "yes")
        self.assertEqual(tab[os.path.basename(bad) + "-contradictory"], "no: not complete evidence")
        lmeta, _ = tb.load(lk)
        scope = lmeta["workers"]["scope"]["scope"]
        _, lrows = read_csv(os.path.join(out, "link.csv"))
        self.assertTrue(lrows)
        self.assertEqual({r["run_id"] for r in lrows}, {os.path.basename(lk)})
        gat = [r for r in lrows if r["kind"] == "gather"]
        self.assertEqual({(r["lines"], r["threads_requested"]) for r in gat},
                         {(n, t) for n in ("10", "200", "1100") for t in ("0", "2")})
        self.assertTrue(all(r["cpu_scope"] == scope and r["workers_allowed"] and r["workers_used"] != "" for r in gat))
        for key in (("gather", "64", "10"), ("gather", "64", "200"), ("gather", "64", "1100")):
            best = [r for r in gat if (r["kind"], r["line_bytes"], r["lines"]) == key and r["best_observed"] == "1"]
            self.assertEqual(len(best), 1, key)
            self.assertEqual(best[0]["label"], report.BEST_LABEL)
            self.assertIn("not an upper bound", best[0]["label"])
        bulk = [r for r in lrows if r["kind"] == "bulk"]
        self.assertEqual(sorted(r["direction"] for r in bulk if r["best_observed"] == "1"), ["d2h", "h2d"])
        _, drows = read_csv(os.path.join(out, "detect_batched.csv"))
        self.assertEqual({r["run_id"] for r in drows}, {os.path.basename(db)})
        self.assertEqual({(r["mode"], r["p"]) for r in drows if r["timing"] == "response"},
                         {("honest", "0")} | {(m, p) for m in ("batched", "hybrid", "gpuload", "gpuload_cycle")
                                              for p in ("0", "0.05", "0.3")})
        dmeta, _ = tb.load(db)
        for r in drows:
            self.assertEqual(r["geometry"], "5 chains x 4 rounds x fan-out 16: not a production geometry")
            self.assertEqual(r["cpu_scope"], dmeta["workers"]["scope"]["scope"])
            self.assertEqual(r["label"], getattr(report, "DB_LABEL", report.BEST_LABEL))
            self.assertIn(r["launch_path"], ("C", "CuPy"))
        for r in drows:
            if r["mode"] in ("batched", "hybrid") and r["timing"] == "response":
                for col in ("own_path_excess_median_ms", "path_difference_ms", "ratio_to_gpuload_cycle",
                            "excess_median_response_ms", "c_ns_deliver_per_cycle", "worker_batches_median",
                            "old_columns_note"):
                    self.assertNotEqual(r[col], "", (r["mode"], r["p"], col))
        self.assertEqual(report.TABLES[:6], ("runs.csv", "environment.csv", "latency.csv", "throughput.csv",
                                             "chase.csv", "detect.csv"))
        self.assertNotIn("link.csv", report.TABLES)


class TestSmokeRingWrap(unittest.TestCase):
    def test_smoke_script(self):
        with open(os.path.join(SLURM, "smoke.sbatch")) as f:
            text = f.read().replace("\\\n", " ")
        (line,) = [l for l in text.splitlines() if l.startswith("mcl_optional link")]
        words = line.split()
        val = lambda k: words[words.index(k) + 1]
        from mcl import params
        staging = params.parse_size(val("--staging-bytes"))
        self.assertEqual(staging, 4 << 20)
        largest = max(int(x) for x in val("--lines").split(",")) * max(int(x) for x in val("--line-sizes").split(","))
        self.assertGreater(largest, staging)
        with open(os.path.join(SLURM, "link.sbatch")) as f:
            self.assertNotIn("--staging-bytes", f.read())
        self.assertEqual(link.build_parser().parse_args([]).staging_bytes, 64 << 20)

    def test_a_smoke_without_a_wrapped_delivery_is_flagged(self):
        meta, rows = tb.load(clean_runs()["link"])
        self.assertTrue(any(r["kind"] == "gather" and r["ring_wraps"] != "0" for r in rows))
        ok, detail = smoke_report.batched_judgement("link", meta, rows)
        self.assertTrue(ok, detail)
        flat = [dict(r, ring_wraps="0") if r["kind"] == "gather" else r for r in rows]
        ok, detail = smoke_report.batched_judgement("link", meta, flat)
        self.assertFalse(ok)
        self.assertIn("no delivery wrapped the staging ring", detail)
        lone = [dict(r, workers_used="1") if r["kind"] == "gather" and int(r["pieces"] or 0) > 1 else r for r in rows]
        ok, detail = smoke_report.batched_judgement("link", meta, lone)
        self.assertFalse(ok)
        self.assertIn("due an even split gathered by at most one worker", detail)


if __name__ == "__main__":
    unittest.main()
