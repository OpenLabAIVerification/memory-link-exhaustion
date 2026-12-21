import csv
import json
import os
import subprocess
import sys
import unittest

import helpers

PROGRAMS = ("chase", "latency", "throughput", "cpu_route", "detect", "selfcheck", "pinprobe")


def py(args, out_root, job=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("SLURM_JOB_ID", None)
    if job:
        env["SLURM_JOB_ID"] = job
    p = subprocess.run([sys.executable, "-m"] + args + ["--out-root", out_root], cwd=helpers.run_dir(),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env)
    return p


def run_dirs(out):
    return sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d)) and d != "nonce-ranges")


REFUSED = [
    ["mcl.cpu_route", "--size", "1MiB", "--reps", "-1", "--warmup", "0"],
    ["mcl.cpu_route", "--size", "1MiB", "--reps", "0"],
    ["mcl.cpu_route", "--size", "1MiB", "--warmup", "-1"],
    ["mcl.cpu_route", "--size", "1MiB", "--threads", "-1"],
    ["mcl.cpu_route", "--size", "1MiB", "--threads", "5000"],
    ["mcl.cpu_route", "--size", "1MiB", "--groups", "0"],
    ["mcl.cpu_route", "--size", "1MiB", "--chains", "1,-3"],
    ["mcl.latency", "--sizes", "1MiB", "--warm-reads", "-1", "--reads", "1", "--reps", "0"],
    ["mcl.latency", "--sizes", "1MiB", "--reads", "0"],
    ["mcl.latency", "--sizes", "1MiB", "--reps", "0"],
    ["mcl.latency", "--sizes", "1MiB", "--reads", str(2**27)],
    ["mcl.chase", "--size", "1MiB", "--reps", "0"],
    ["mcl.chase", "--size", "1MiB", "--warmup", "-1"],
    ["mcl.chase", "--size", "1MiB", "--chains", "0"],
    ["mcl.chase", "--size", "1MiB", "--chains", str(2**24 + 1)],
    ["mcl.chase", "--size", "1MiB", "--rounds", "0"],
    ["mcl.chase", "--size", "1MiB", "--fanout", "65537"],
    ["mcl.chase", "--size", "1MiB", "--block", "48"],
    ["mcl.chase", "--size", "1MiB", "--reps", "1.5"],
    ["mcl.chase", "--size", "1MiB", "--reps", "100000",
     "--chains", ",".join(str(c) for c in range(1, 29))],
    ["mcl.detect", "--size", "1MiB", "--reps", "0"],
    ["mcl.detect", "--size", "1MiB", "--chains", "-5"],
    ["mcl.detect", "--size", "1MiB", "--p", "0,abc"],
    ["mcl.throughput", "--sizes", "1MiB", "--concurrency", "0"],
    ["mcl.throughput", "--sizes", "1MiB", "--min-rounds", "100", "--max-rounds", "10"],
    ["mcl.throughput", "--sizes", "1MiB", "--cpu-threads", "-1"],
    ["mcl.throughput", "--sizes", "1MiB", "--reps", "-2"],
    ["mcl.selfcheck", "--chains", "0"],
    ["mcl.pinprobe", "--size", "0"],
]


class TestPrograms(unittest.TestCase):
    def setUp(self):
        self.out = os.path.join(helpers.build_dir(), "runs-%s" % self._testMethodName)

    def test_dry_runs(self):
        for prog in PROGRAMS:
            p = py(["mcl." + prog, "--dry-run"], self.out)
            self.assertEqual(p.returncode, 0, (prog, p.stderr))
            self.assertIn("dry run: %s" % prog, p.stdout)
        self.assertFalse(os.path.exists(self.out))

    def test_dry_run_rejects_bad_parameters(self):
        p = py(["mcl.chase", "--dry-run", "--line-bytes", "96"], self.out)
        self.assertNotEqual(p.returncode, 0)
        p = py(["mcl.detect", "--dry-run", "--p", "0,1.0"], self.out)
        self.assertNotEqual(p.returncode, 0)
        p = py(["mcl.chase", "--dry-run", "--fanout", "0"], self.out)
        self.assertNotEqual(p.returncode, 0)

    def test_out_of_range_counts_are_refused(self):
        for args in REFUSED:
            p = py(args, self.out)
            self.assertNotEqual(p.returncode, 0, ("accepted", args, p.stdout[-500:]))
            self.assertNotIn("Traceback", p.stderr, args)
            self.assertFalse(os.path.exists(self.out), ("wrote something", args))

    def _one_run(self):
        runs = run_dirs(self.out)
        self.assertEqual(len(runs), 1)
        d = os.path.join(self.out, runs[0])
        for f in ("results.csv", "meta.json", "stdout.log", "stderr.log", "summary.csv"):
            self.assertTrue(os.path.exists(os.path.join(d, f)), f)
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        with open(os.path.join(d, "results.csv")) as f:
            rows = list(csv.DictReader(f))
        return d, meta, rows

    def test_cpu_route_end_to_end(self):
        p = py(["mcl.cpu_route", "--size", "1MiB", "--chains", "3,40", "--rounds", "4", "--fanout", "1,9",
                "--groups", "1,4", "--threads", "2", "--reps", "2", "--warmup", "1"], self.out)
        self.assertEqual(p.returncode, 0, p.stderr)
        d, meta, rows = self._one_run()
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks"]["ok"])
        self.assertEqual(len(rows), 8 * 3)
        self.assertTrue(meta["code_tree_sha256"])
        self.assertIn("start_time", meta)
        self.assertIn("end_time", meta)
        from mcl import spec
        M = 2**20 // 64
        for r in rows:
            nv = spec.nonce(1, int(r["nonce_index"]))
            self.assertEqual(r["nonce"], "%016x" % nv)
            ans, _ = spec.challenge(1, M, 8, nv, int(r["chains"]), int(r["rounds"]), int(r["fanout"]))
            self.assertEqual(r["answer"], "%016x" % ans)
            self.assertGreater(float(r["seconds"]), 0.0)
        self.assertEqual(sorted(int(r["launch"]) for r in rows), list(range(24)))
        with open(os.path.join(d, "stdout.log")) as f:
            self.assertIn("finished: ok", f.read())
        import statistics
        with open(os.path.join(d, "summary.csv")) as f:
            summ = [r for r in csv.DictReader(f) if r["value"] == "host_response_ms"]
        self.assertEqual(len(summ), 8)
        for srow in summ:
            grp = [r for r in rows if r["warmup"] == "0" and all(
                r[x] == srow[x] for x in ("chains", "rounds", "fanout", "group", "threads"))]
            k = float(grp[0]["k_lines"])
            med = statistics.median(float(r["host_response_ms"]) for r in grp)
            self.assertAlmostEqual(float(srow["lines_per_s_at_median"]), 1000.0 * k / med,
                                   delta=1e-6 * 1000.0 * k / med)

    def test_nonce_ranges_disjoint_per_run(self):
        args = ["mcl.cpu_route", "--size", "1MiB", "--chains", "3", "--rounds", "2", "--fanout", "2",
                "--groups", "1", "--threads", "1", "--reps", "2", "--warmup", "1"]
        for job in ("4242", "4242", None):
            p = py(args, self.out, job=job)
            self.assertEqual(p.returncode, 0, p.stderr)
        seen = []
        for d in run_dirs(self.out):
            with open(os.path.join(self.out, d, "meta.json")) as f:
                meta = json.load(f)
            nr = meta["nonce_range"]
            with open(os.path.join(self.out, d, "results.csv")) as f:
                idx = [int(r["nonce_index"]) for r in csv.DictReader(f)]
            self.assertEqual(nr["base"], (nr["job"] << 32) | (nr["k"] << 24))
            self.assertTrue(all(nr["base"] <= i < nr["base"] + (1 << 24) - 1 for i in idx))
            self.assertTrue(os.path.exists(nr["reservation_file"]))
            seen.append((nr["job"], nr["k"], set(idx)))
        self.assertEqual(sorted((j, k) for j, k, _ in seen), [(0, 0), (4242, 0), (4242, 1)])
        for a in range(3):
            for b in range(a + 1, 3):
                self.assertFalse(seen[a][2] & seen[b][2])

    def test_throughput_cpu_only_end_to_end(self):
        p = py(["mcl.throughput", "--routes", "cpu", "--sizes", "1MiB,2MiB", "--cpu-groups", "1,3",
                "--cpu-threads", "2", "--cpu-target-reads", "5000", "--reps", "2", "--warmup", "1",
                "--max-rounds", "100"], self.out)
        self.assertEqual(p.returncode, 0, p.stderr)
        d, meta, rows = self._one_run()
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(len(rows), 2 * 2 * 3)
        self.assertTrue(all(r["route"] == "cpu" for r in rows))
        self.assertEqual(len({r["nonce_index"] for r in rows}), len(rows))
        self.assertEqual(sorted(int(r["launch"]) for r in rows), list(range(12)))
        self.assertTrue(all(r["offered_parallelism"] and r["logical_lines_per_s"] for r in rows))
        with open(os.path.join(d, "best_observed.csv")) as f:
            best = list(csv.DictReader(f))
        self.assertTrue(all("not an upper bound" in r["note"] for r in best))
        self.assertFalse(os.path.exists(os.path.join(d, "peak.csv")))

    def test_summarize_rewrites(self):
        p = py(["mcl.cpu_route", "--size", "1MiB", "--chains", "3", "--rounds", "2", "--fanout", "2",
                "--groups", "1", "--threads", "1", "--reps", "3", "--warmup", "0"], self.out)
        self.assertEqual(p.returncode, 0, p.stderr)
        d, meta, rows = self._one_run()
        os.rename(os.path.join(d, "summary.csv"), os.path.join(d, "summary.old"))
        q = subprocess.run([sys.executable, "-m", "mcl.summarize", d], cwd=helpers.run_dir(),
                           stdout=subprocess.PIPE, universal_newlines=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(q.returncode, 0)
        with open(os.path.join(d, "summary.csv")) as f, open(os.path.join(d, "summary.old")) as g:
            self.assertEqual(f.read(), g.read())


if __name__ == "__main__":
    unittest.main()
