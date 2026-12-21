import csv
import hashlib
import os
import shutil
import tempfile
import unittest

import helpers
from mcl import twoday


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def tmpdir(test):
    d = tempfile.mkdtemp(prefix="report-tables-1201-repeat-", dir=helpers.build_dir())
    test.addCleanup(shutil.rmtree, d, True)
    return d


def write_csv(path, fields, rs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rs:
            w.writerow(r)


LAT = ("bundle", "line_bytes", "route", "size_bytes", "median_ns_net", "n")
TP = ("bundle", "route", "line_bytes", "size_bytes", "offered_parallelism", "chains", "group", "threads", "fanout",
      "rounds", "n", "median_lines_per_s")
DET = ("bundle", "line_bytes", "fanout", "mode", "chains", "rounds", "k_lines", "lines_M", "p", "timing", "median_ms",
       "n", "rho_bundle")
CH = ("bundle", "mode", "chains", "rounds", "fanout", "line_bytes", "k_lines", "timing", "median_ms", "n")
RUNS = ("bundle", "run_id", "program", "job", "tabulated")
ENV = ("bundle", "run_id", "program", "job", "gpu_role", "gpu_uuid", "host", "start_time", "end_time", "cpu_mask",
       "cpu_count", "cpu_mask_before_bind", "mempolicy", "numa_bound", "cpu_placement_coverage", "code_tree_sha256",
       "git_commit")
A, B = "dayA", "dayB"


def synthetic(d, lat=None, tp=None, det=None, ch=None):
    lat = [dict(zip(LAT, (A, "64", "hbm", "100", "10", "5"))), dict(zip(LAT, (B, "64", "hbm", "100", "20", "5")))] \
        if lat is None else lat
    write_csv(os.path.join(d, "latency.csv"), LAT, lat)
    write_csv(os.path.join(d, "throughput.csv"), TP, tp or [])
    write_csv(os.path.join(d, "detect.csv"), DET, det or [])
    write_csv(os.path.join(d, "chase.csv"), CH, ch or [])
    write_csv(os.path.join(d, "runs.csv"), RUNS, [
        dict(zip(RUNS, (A, "r1", "latency", "1", "yes"))), dict(zip(RUNS, (B, "r2", "latency", "2", "yes")))])
    write_csv(os.path.join(d, "environment.csv"), ENV, [
        dict(zip(ENV, (A, "r1", "latency", "1", "measuring", "GPU-a", "h", "t1", "t2", "56-59", "4", "56-59", "bind:1", "True", "", "tree1", "c1"))),
        dict(zip(ENV, (B, "r2", "latency", "2", "measuring", "GPU-b", "h", "t3", "t4", "0-3", "4", "0-7", "bind:0", "True", "", "tree1", "c2")))])


class TwodaySynthetic(unittest.TestCase):
    def build(self, **kw):
        d = tmpdir(self)
        synthetic(d, **kw)
        out = os.path.join(d, "out")
        rs = twoday.build(d, out, A, B)
        return d, out, rs

    def test_ratio_and_match(self):
        _, out, rs = self.build()
        self.assertEqual(len(rs), 1)
        self.assertEqual((rs[0]["match"], rs[0]["day1_median"], rs[0]["day2_median"], rs[0]["ratio_day2_over_day1"]),
                         ("both", "10", "20", 2.0))
        self.assertEqual(rows(os.path.join(out, "twoday.csv"))[0]["ratio_day2_over_day1"], "2")

    def test_a_configuration_of_one_day_only_is_listed_and_has_no_ratio(self):
        lat = [dict(zip(LAT, (A, "64", "hbm", "100", "10", "5"))), dict(zip(LAT, (B, "64", "hbm", "100", "20", "5"))),
               dict(zip(LAT, (B, "128", "hbm", "100", "30", "5"))), dict(zip(LAT, (A, "256", "hbm", "100", "30", "5")))]
        _, out, rs = self.build(lat=lat)
        m = {(r["line_bytes"], r["match"]): r for r in rs}
        self.assertEqual(sorted(m), [("128", "day2 only"), ("256", "day1 only"), ("64", "both")])
        t = rows(os.path.join(out, "twoday.csv"))
        for r in t:
            if r["match"] != "both":
                self.assertEqual(r["ratio_day2_over_day1"], "")
        self.assertEqual([r["line_bytes"] for r in t], ["64", "128", "256"])

    def test_a_zero_median_has_no_ratio(self):
        lat = [dict(zip(LAT, (A, "64", "hbm", "100", "0", "5"))), dict(zip(LAT, (B, "64", "hbm", "100", "20", "5")))]
        _, _, rs = self.build(lat=lat)
        self.assertIsNone(rs[0]["ratio_day2_over_day1"])

    def test_repeated_configurations_that_agree_are_one_row_and_that_disagree_are_refused(self):
        det = [dict(zip(DET, (A, "64", "8", "warp", "1024", "64", "100", "1000", "0", "response", "0.5", "10", "x"))),
               dict(zip(DET, (A, "64", "8", "warp", "1024", "64", "100", "1000", "0", "response", "0.5", "10", "y"))),
               dict(zip(DET, (B, "64", "8", "warp", "1024", "64", "100", "1000", "0", "response", "0.6", "10", "z")))]
        _, _, rs = self.build(det=det)
        d = [r for r in rs if r["table"] == "detect"]
        self.assertEqual(len(d), 1)
        self.assertAlmostEqual(d[0]["ratio_day2_over_day1"], 1.2)
        det[1]["median_ms"] = "0.51"
        with self.assertRaises(ValueError):
            self.build(det=det)

    def det_row(self, bundle, lines_M, med="0.5"):
        return dict(zip(DET, (bundle, "64", "64", "warp", "1024", "64", "4194304", lines_M, "0", "service", med,
                              "100", "x")))

    def test_a_changed_detect_working_set_is_not_a_repeat(self):
        det = [self.det_row(A, "1006632960"), self.det_row(B, "503316480", "0.55")]
        lat = [dict(zip(LAT, (A, "64", "hbm", "100", "10", "5"))), dict(zip(LAT, (B, "64", "hbm", "100", "20", "5")))]
        _, out, rs = self.build(det=det, lat=lat)
        d = [r for r in rs if r["table"] == "detect"]
        self.assertEqual(sorted(r["match"] for r in d), ["day1 only", "day2 only"])
        self.assertTrue(all(r["ratio_day2_over_day1"] is None for r in d))
        self.assertTrue(all("lines_M=" in r["config"] for r in d))
        s = {(x["table"], x["route"]): x for x in rows(os.path.join(out, "twoday_summary.csv"))}
        self.assertNotIn(("detect", ""), s)
        self.assertEqual(s[("latency", "hbm")]["configurations_in_both"], "1")

    def test_the_same_working_set_is_paired(self):
        det = [self.det_row(A, "1006632960"), self.det_row(B, "1006632960", "0.55")]
        _, _, rs = self.build(det=det)
        (d,) = [r for r in rs if r["table"] == "detect"]
        self.assertEqual(d["match"], "both")
        self.assertAlmostEqual(d["ratio_day2_over_day1"], 1.1)

    def test_the_summary_counts_matched_configurations_apart_from_defined_ratios(self):
        lat = [dict(zip(LAT, (A, "64", "hbm", "100", "0", "5"))), dict(zip(LAT, (B, "64", "hbm", "100", "20", "5"))),
               dict(zip(LAT, (A, "128", "hbm", "100", "10", "5"))), dict(zip(LAT, (B, "128", "hbm", "100", "30", "5"))),
               dict(zip(LAT, (A, "256", "hbm", "100", "0", "5"))), dict(zip(LAT, (B, "256", "hbm", "100", "0", "5")))]
        _, out, _ = self.build(lat=lat)
        (s,) = [x for x in rows(os.path.join(out, "twoday_summary.csv")) if x["table"] == "latency"]
        self.assertEqual((s["configurations_in_both"], s["ratios_defined"]), ("3", "1"))
        self.assertEqual((s["ratio_min"], s["ratio_median"], s["ratio_max"]), ("3", "3", "3"))
        self.assertEqual((s["ratios_below_1"], s["ratios_above_1"]), ("0", "1"))

    def test_a_matched_zero_denominator_alone_still_gets_its_summary_row(self):
        lat = [dict(zip(LAT, (A, "64", "hbm", "100", "0", "5"))), dict(zip(LAT, (B, "64", "hbm", "100", "20", "5")))]
        _, out, _ = self.build(lat=lat)
        (s,) = [x for x in rows(os.path.join(out, "twoday_summary.csv")) if x["table"] == "latency"]
        self.assertEqual((s["configurations_in_both"], s["ratios_defined"], s["ratio_min"], s["ratio_max"]),
                         ("1", "0", "", ""))

    def test_context_names_the_effective_masks_and_policies_of_the_gpu_runs(self):
        _, out, _ = self.build()
        ctx = {x["item"]: x for x in rows(os.path.join(out, "twoday_context.csv"))}
        eff = ctx["GPU-route runs (latency, throughput, detect): CPU mask in force at the measurement (cpu_mask)"]
        self.assertEqual((eff["day1"], eff["day2"], eff["same"]), ("56-59", "0-3", "no"))
        n = ctx["GPU-route runs: logical CPUs in force at the measurement (cpu_count)"]
        self.assertEqual((n["day1"], n["day2"], n["same"]), ("4", "4", "yes"))
        before = ctx["GPU-route runs: CPU mask allocated to the job before the bind (cpu_mask_before_bind)"]
        self.assertEqual((before["day1"], before["day2"]), ("56-59", "0-7"))
        pol = ctx["GPU-route runs: memory policy at the measurement (mempolicy)"]
        self.assertEqual((pol["day1"], pol["day2"], pol["same"]), ("bind:1", "bind:0", "no"))

    def test_no_common_configuration_is_refused(self):
        lat = [dict(zip(LAT, (A, "64", "hbm", "100", "10", "5"))), dict(zip(LAT, (B, "128", "hbm", "100", "20", "5")))]
        with self.assertRaises(ValueError):
            self.build(lat=lat)

    def test_the_cpu_route_is_not_in_twoday_csv_and_is_paired_by_chains_per_worker(self):
        def t(b, thr, grp, rounds, med):
            return dict(zip(TP, (b, "cpu", "64", "1000", str(thr * grp), str(thr * grp), str(grp), str(thr), "1",
                                 str(rounds), "3", med)))
        tp = [t(A, 32, 1, 100, "100"), t(A, 32, 2, 100, "180"), t(B, 208, 1, 100, "400"), t(B, 208, 2, 50, "500"),
              t(B, 208, 4, 25, "600")]
        tp += [dict(zip(TP, (A, "hbm", "64", "1000", "1", "1", "", "", "1", "10", "3", "1000"))),
               dict(zip(TP, (B, "hbm", "64", "1000", "1", "1", "", "", "1", "10", "3", "2000")))]
        _, out, rs = self.build(tp=tp)
        self.assertEqual({r["route"] for r in rs if r["table"] == "throughput"}, {"hbm"})
        cpu = rows(os.path.join(out, "twoday_cpu.csv"))
        g = {x["chains_per_worker"]: x for x in cpu if x["kind"] == "group"}
        self.assertEqual(sorted(g), ["1", "2", "4"])
        self.assertEqual(g["1"]["match"], "both")
        self.assertEqual(g["1"]["note"], "not like-for-like: workers differ (32 vs 208); chains differ (32 vs 208)")
        self.assertEqual(float(g["1"]["ratio_day2_over_day1"]), 4.0)
        self.assertAlmostEqual(float(g["1"]["ratio_per_worker"]), 4.0 * 32 / 208, places=6)
        self.assertIn("rounds differ (100 vs 50)", g["2"]["note"])
        self.assertEqual((g["4"]["match"], g["4"]["day1_median_lines_per_s"], g["4"]["ratio_day2_over_day1"]),
                         ("day2 only", "", ""))
        best = [x for x in cpu if x["kind"] == "best"]
        self.assertEqual(len(best), 1)
        self.assertEqual((best[0]["day1_median_lines_per_s"], best[0]["day2_median_lines_per_s"]), ("180", "600"))
        self.assertEqual(best[0]["chains_per_worker"], "2 vs 4")

    def test_context_lists_gpus_and_commits_of_the_tabulated_runs_only(self):
        d, out, _ = self.build()
        ctx = {x["item"]: x for x in rows(os.path.join(out, "twoday_context.csv"))}
        self.assertEqual((ctx["measuring GPU (uuid)"]["day1"], ctx["measuring GPU (uuid)"]["day2"],
                          ctx["measuring GPU (uuid)"]["same"]), ("GPU-a", "GPU-b", "no"))
        self.assertEqual((ctx["host"]["same"], ctx["git commit"]["same"]), ("yes", "no"))
        self.assertEqual((ctx["first run start"]["day1"], ctx["last run end"]["day2"]), ("t1", "t4"))

    def test_the_output_is_deterministic(self):
        d, out, _ = self.build()
        again = os.path.join(d, "out2")
        twoday.build(d, again, A, B)
        for n in ("twoday.csv", "twoday_summary.csv", "twoday_cpu.csv", "twoday_context.csv"):
            self.assertEqual(sha(os.path.join(out, n)), sha(os.path.join(again, n)))

    def test_command_line(self):
        d = tmpdir(self)
        synthetic(d)
        out = os.path.join(d, "cli")
        self.assertEqual(twoday.main([d, out, "--day1", A, "--day2", B]), 0)
        self.assertTrue(os.path.isfile(os.path.join(out, "twoday.csv")))


if __name__ == "__main__":
    unittest.main()
