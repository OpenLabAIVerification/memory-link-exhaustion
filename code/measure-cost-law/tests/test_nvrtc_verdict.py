import json
import os
import shutil
import unittest

import helpers
from test_gpu_paths import CAMPAIGN_ENV, SMALL_CHASE, FakeGpuBase, load, py, run_smoke_job
from test_nvrtc_records import LAT, rows

from mcl import evidence, latency, summarize

PROD_LAT = ["mcl.latency", "--sizes", "64KiB", "--reads", "20000", "--warm-reads", "2", "--reps", "1"]


class TestZeroRawInterval(FakeGpuBase):
    LR = {"launch": "0", "route": "host", "size_bytes": "65536", "rep": "0", "n_reads": "3", "clk_cycles": "10000",
          "gt_ns": "5000", "overhead_cycles": "30"}

    def row(self, i, cycles, net):
        return {"launch": "0", "route": "host", "size_bytes": "65536", "rep": "0", "read_idx": str(i),
                "cycles": str(cycles), "overhead_cycles": "30", "ns": "%.2f" % (cycles * 0.5), "ns_net": net}

    def test_read_check_zero_raw_interval_is_kept_with_a_reason_and_counted_lost(self):
        rs = [self.row(0, 0, "-15.00"), self.row(1, 100, "35.00"), self.row(2, 10, "-10.00")]
        chk = latency.read_check([self.LR], rs)
        self.assertEqual(chk["counts"], {"host/64KiB": 2}, chk)
        self.assertEqual(len(chk["invalid"]), 1)
        self.assertEqual(chk["invalid"][0][0], 1)
        self.assertIn("not an integer > 0", chk["invalid"][0][2])
        self.assertEqual(len(chk["valid"]), 2)

    def test_the_report_case_every_thirteenth_host_read_zero_after_a_passing_smoke(self):
        self.ok(run_smoke_job(self, self.out, "640"))
        prod = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="640")
        p = py(PROD_LAT, self.out, job="641", extra_env=dict(prod, FAKE_LAT_ZERO_EVERY="13:host"))
        self.assertEqual(p.returncode, 5, p.stdout[-1500:] + p.stderr[-2000:])
        (d,) = [x for x in self.runs() if "latency" in os.path.basename(x) and "smoke" not in os.path.basename(x)
                and load(x)[0].get("campaign", {}).get("job_id", "641") == "641"
                and load(x)[0].get("args", {}).get("reads") == 20000]
        meta, raw = load(d)
        self.assertEqual(meta["status"], "incomplete")
        item = meta["support"]["items"]["host/64KiB"]
        self.assertEqual(item["planned"], 20000)
        self.assertEqual(item["valid"], 20000 - 1539)
        self.assertLess(item["valid"], 19000)
        self.assertEqual(meta["support"]["items"]["hbm/64KiB"]["valid"], 20000)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        self.assertEqual(len([r for r in raw if r["route"] == "host"]), 20000)
        self.assertTrue(any("insufficient support" in x for x in evidence.run_problems(d, "latency")))

    def test_control_all_intervals_positive(self):
        self.ok(run_smoke_job(self, self.out, "650"))
        prod = dict(CAMPAIGN_ENV, MCL_SMOKE_JOB="650")
        self.ok(py(PROD_LAT, self.out, job="651", extra_env=prod))
        (d,) = [x for x in self.runs() if load(x)[0].get("args", {}).get("reads") == 20000]
        meta, raw = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(meta["support"]["items"]["host/64KiB"]["valid"], 20000)
        self.assertTrue(os.path.exists(os.path.join(d, "summary.csv")))
        self.assertEqual(evidence.run_problems(d, "latency"), [])


class TestOneNvrtcVerdict(FakeGpuBase):
    SECOND_FAILS = {"FAKE_NVRTC_VERSION_FROM_CALL": "12.5:3"}

    def test_first_check_passes_second_fails_the_run_is_failed_and_rebuild_refused(self):
        p = py(SMALL_CHASE, self.out, extra_env=self.SECOND_FAILS)
        self.assertEqual(p.returncode, 6, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("this process's own NVRTC check failed", p.stderr)
        (d,) = self.runs()
        meta, raw = load(d)
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["refused"]["finding"], "own NVRTC check")
        self.assertIn("deps.check", json.dumps(meta["refused"]))
        self.assertEqual(raw, [])
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        probs = evidence.run_problems(d)
        self.assertTrue(any("NVRTC" in x for x in probs), probs)
        self.assertEqual(summarize.summarize_dir(d)[0], False)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))

    def test_control_both_checks_pass(self):
        self.ok(py(SMALL_CHASE, self.out))
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["versions"]["nvrtc_library"]["ok"])
        self.assertEqual(evidence.run_problems(d), [])
        self.assertTrue(os.path.exists(os.path.join(d, "summary.csv")))

    def test_a_recorded_nvrtc_entry_in_deps_problems_disqualifies_in_the_readers(self):
        self.ok(run_smoke_job(self, self.out, "660"))
        (d,) = [x for x in self.runs() if os.path.basename(x).startswith("chase-")]
        self.assertEqual(evidence.run_problems(d), [])
        path = os.path.join(d, "meta.json")
        with open(path) as f:
            meta = json.load(f)
        self.assertTrue(meta["versions"]["nvrtc_library"]["ok"])
        meta["deps"]["problems"] = list(meta["deps"].get("problems") or []) + [
            "nvidia-cuda-nvrtc-cu12: NVRTC reports 12.5, pinned 12.6"]
        with open(path, "w") as f:
            json.dump(meta, f)
        self.assertTrue(any("deps.check recorded NVRTC problems" in x for x in evidence.run_problems(d)))
        self.assertEqual(summarize.summarize_dir(d)[0], False)
        q = py(["mcl.smoke_report", "--job", "660"], self.out, extra_env=CAMPAIGN_ENV)
        self.assertNotEqual(q.returncode, 0, q.stdout[-2000:])
        lines, ok = evidence.job_problems(self.out, "smoke", "660", cluster="fakecluster")
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
