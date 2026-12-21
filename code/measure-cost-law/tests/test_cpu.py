import os
import unittest

import helpers
from mcl import cpu, spec


class TestCpuRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe, cls.rec = cpu.build(build_root=os.path.join(helpers.build_dir(), "cpu"))

    def _run(self, M, W, seed, configs, **kw):
        return cpu.run(self.exe, M, W, seed, configs, **kw)

    def test_full_answers_match_reference(self):
        seed = 11
        for W in (8, 16, 32):
            M = 3001
            configs = [(1, 1, 1, 1), (5, 3, 4, 2), (7, 2, 33, 3), (9, 4, 64, 16)]
            for threads in (1, 3):
                for prefetch in (0, 1):
                    out = self._run(M, W, seed, configs, threads=threads, prefetch=prefetch,
                                    reps=2, warmup=1, nonce_base=100, check=True, dump_finals=True)
                    nonce_c = spec.nonce(seed, spec.CHECK_NONCE_INDEX)
                    for k, (c, l, nu, g) in enumerate(configs):
                        ans, finals = spec.challenge(seed, M, W, nonce_c, c, l, nu)
                        self.assertEqual(out["checks"][k], "%016x" % ans, (W, threads, k))
                        self.assertEqual([out["finals"][k][i] for i in range(c)], finals)
                    self.assertEqual(len(out["rows"]), len(configs) * 3)
                    for r in out["rows"]:
                        k = int(r["config_idx"])
                        c, l, nu, g = configs[k]
                        nv = spec.nonce(seed, int(r["nonce_index"]))
                        self.assertEqual(r["nonce"], "%016x" % nv)
                        ans, _ = spec.challenge(seed, M, W, nv, c, l, nu)
                        self.assertEqual(r["answer"], "%016x" % ans)
                    idx = [int(r["nonce_index"]) for r in out["rows"]]
                    self.assertEqual(idx, list(range(100, 100 + len(configs) * 3)))
                    ok, recs = cpu.verify(out, configs, M, W, seed)
                    self.assertTrue(ok, recs)

    def test_group_and_threads_do_not_change_answer(self):
        seed, M, W = 4, 777, 8
        answers = set()
        for g in (1, 2, 5, 13):
            for threads in (1, 2, 4):
                out = self._run(M, W, seed, [(13, 3, 3, g)], threads=threads, check=True)
                answers.add(out["checks"][0])
        self.assertEqual(len(answers), 1)

    def test_host_seconds_start_at_the_nonce(self):
        out = self._run(500, 8, 3, [(4, 2, 3, 1), (9, 1, 2, 2)], threads=2, reps=3, warmup=1)
        self.assertEqual(len(out["rows"]), 8)
        for r in out["rows"]:
            self.assertGreaterEqual(float(r["host_seconds"]), float(r["seconds"]))
            self.assertGreater(float(r["seconds"]), 0.0)

    def test_scratch_limit_and_allocation_failure(self):
        import subprocess
        base = [self.exe, "--lines", "100", "--words", "8", "--seed", "1", "--threads", "2"]
        p = subprocess.run(base + ["--config", "2:2:65536:4096"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=20)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("scratch", p.stderr)
        self.assertNotIn("# threads", p.stdout)
        p = subprocess.run(base + ["--config", "2:2:64:4096"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        fail_exe, _ = cpu.build(build_root=os.path.join(helpers.build_dir(), "cpu-failscratch"),
                                defines=("MCL_TEST_FAIL_SCRATCH",))
        for extra in (["--check", "--reps", "0"], ["--reps", "2"]):
            p = subprocess.run([fail_exe] + base[1:] + ["--config", "3:2:2:1"] + extra, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True, timeout=20)
            self.assertEqual(p.returncode, 3, (extra, p.stderr))
            self.assertIn("could not allocate its scratch", p.stderr)
            self.assertNotIn("row,", p.stdout)
            self.assertNotIn("check,", p.stdout)
        with self.assertRaises(RuntimeError):
            cpu.run(fail_exe, 100, 8, 1, [(3, 2, 2, 1)], threads=2)

    def test_metadata_lines(self):
        out = self._run(100, 8, 1, [(2, 2, 2, 1)], threads=2)
        self.assertEqual(out["meta"]["threads"], "2")
        self.assertEqual(out["meta"]["lines"], "100")
        self.assertIn("fill_seconds", out["meta"])

    def test_rejects_bad_arguments(self):
        with self.assertRaises(RuntimeError):
            self._run(100, 12, 1, [(2, 2, 2, 1)])
        with self.assertRaises(RuntimeError):
            self._run(100, 8, 1, [(2, 2, 0, 1)])

    def test_refuses_negative_and_malformed_numbers(self):
        import subprocess
        base = [self.exe, "--lines", "100", "--words", "8", "--seed", "1", "--threads", "1"]
        cfg = ["--config", "2:2:2:1"]
        bad = [["--reps", "-1", "--warmup", "0"] + cfg,
               ["--reps", "0"] + cfg,
               ["--warmup", "-1"] + cfg,
               ["--reps", "4294967295"] + cfg,
               ["--reps", "1x"] + cfg,
               ["--reps", ""] + cfg,
               ["--threads", "-2"] + cfg,
               ["--threads", "5000"] + cfg,
               ["--prefetch", "2"] + cfg,
               ["--nonce-base", "-1"] + cfg,
               ["--nonce-base", str(2**64 - 2)] + cfg,
               ["--config", "2:2:0:1"],
               ["--config", "2:2:2"],
               ["--config", "2:2:2:1:9"],
               ["--config", "-2:2:2:1"],
               ["--config", "2:2:2:4097"]]
        for extra in bad:
            p = subprocess.run(base + extra, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, timeout=20)
            self.assertEqual(p.returncode, 2, (extra, p.stdout[-300:], p.stderr))
            self.assertIn("mcl_cpu:", p.stderr, extra)
            self.assertNotIn("row,", p.stdout, extra)
        p = subprocess.run(base + ["--reps", "0", "--check"] + cfg, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=20)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("check,0,", p.stdout)
        self.assertNotIn("row,", p.stdout)


if __name__ == "__main__":
    unittest.main()
