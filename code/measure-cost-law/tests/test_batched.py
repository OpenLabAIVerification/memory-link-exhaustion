import csv
import ctypes
import json
import os
import re
import subprocess
import unittest
from unittest import mock

import batched_support as bs
import helpers
import test_cpu_placement_binding as binding_tests
import test_gpu_paths as gp
import test_slurm as ts
from mcl import batched, detect_batched, evidence, link, spec, support

P_GRID = ("0", "0.001", "0.003", "0.01", "0.03", "0.1")


def reference(W, M, seed, nonce, chains, rounds, nu, pkey, thr):
    dkey = spec.data_key(seed)
    finals, slows = [], []
    for i in range(chains):
        v, s = spec.chain_final(dkey, M, W, nonce, i, rounds, nu, pkey=pkey, thr=thr)
        finals.append(v)
        slows.append(s)
    return spec.answer_from_finals(finals), finals, slows


class TestCheaterInEmulator(unittest.TestCase):
    def run_cheat(self, W, M, seed, nonces, chains, rounds, nu, block, pkey, thr, dm, threads, chunk, poison=1):
        p = bs.run_emu(W, ["cheat", M, seed, ",".join(str(n) for n in nonces), chains, rounds, nu, block, pkey, thr,
                           dm, threads, chunk, poison])
        self.assertEqual(p.returncode, 0, p.stderr)
        head, runs = bs.parse_runs(p.stdout)
        self.assertEqual(len(runs), len(nonces))
        return head, runs

    def check(self, W, M, chains, rounds, nu, block, ps_list, dms, threads_list, chunk=4, seed=21, nonces=(3, 4)):
        pkey = spec.place_key(7)
        nv = [spec.nonce(seed, r) for r in nonces]
        for ps in ps_list:
            thr = spec.threshold(ps)
            refs = [reference(W, M, seed, n, chains, rounds, nu, pkey, thr) for n in nv]
            for dm in dms:
                for threads in threads_list:
                    with self.subTest(W=W, p=ps, direct_max=dm, threads=threads, nu=nu):
                        head, runs = self.run_cheat(W, M, seed, nv, chains, rounds, nu, block, pkey, thr, dm,
                                                    threads, chunk)
                        for (ans, finals, slows), got in zip(refs, runs):
                            self.assertEqual(got["answer"], ans)
                            self.assertEqual([got["final"][i] for i in range(chains)], finals)
                            self.assertEqual([got["slow"][i] for i in range(chains)], slows)
                            self.assertEqual(got["slow_total"], sum(slows))
                            self.assertEqual(got["requests"] + got["direct_reads"], sum(slows))
                            self.assertEqual(got["direct_total"], got["direct_reads"])
                            self.assertEqual(got["counters_reset"], 1)
                            self.assertEqual(got["overflow"], 0)
                            self.assertLessEqual(got["cycles"], rounds + 1)
                            self.assertEqual(got["deliveries"], got["cycles"] - 1)
                            self.assertEqual(got["bytes"], got["requests"] * 8 * W)
                            if dm == 0:
                                self.assertEqual(got["direct_reads"], 0)
                            if sum(slows) == 0:
                                self.assertEqual(got["cycles"], 1)
                        self.assertEqual(head.get("poisoned"),
                                         sum(1 for a in range(M) if spec.is_slow(a, pkey, thr)))

    def test_every_p_64B(self):
        self.check(8, 1 << 13, 24, 6, 64, 64, P_GRID + ("0.3",), (0, 4), (0, 3))

    def test_every_p_128B(self):
        self.check(16, 1 << 12, 12, 5, 64, 64, P_GRID + ("0.3",), (0, 4), (3,))

    def test_fanouts_and_shapes(self):
        self.check(8, 1 << 12, 5, 7, 8, 128, ("0.01", "0.1", "0.5"), (0, 2), (2,))
        self.check(8, 1 << 12, 3, 4, 33, 64, ("0.1", "0.5"), (0,), (0,))
        self.check(16, 1 << 11, 1, 9, 1, 32, ("0.3",), (0, 1), (0,))

    def test_256B_lines(self):
        self.check(32, 1 << 11, 4, 4, 16, 64, ("0", "0.2"), (0,), (2,))

    def test_unpoisoned_copy_gives_the_same_answer(self):
        pkey, thr = spec.place_key(7), spec.threshold("0.2")
        nv = [spec.nonce(5, 9)]
        _, a = self.run_cheat(8, 1 << 12, 5, nv, 6, 5, 16, 64, pkey, thr, 0, 2, 4, poison=1)
        _, b = self.run_cheat(8, 1 << 12, 5, nv, 6, 5, 16, 64, pkey, thr, 0, 2, 4, poison=0)
        self.assertEqual(a[0]["answer"], b[0]["answer"])
        self.assertEqual(a[0]["answer"], reference(8, 1 << 12, 5, nv[0], 6, 5, 16, pkey, thr)[0])


class TestDeliveryInEmulator(unittest.TestCase):
    def deliver(self, W, M, n, threads, chunk_lines, staging_lines, nstreams, corrupt=-1, wait=1, nonces=(11, 12)):
        p = bs.run_emu(W, ["deliver", M, 3, ",".join(str(spec.nonce(3, r)) for r in nonces), n, threads, chunk_lines,
                           staging_lines, nstreams, corrupt, wait])
        self.assertEqual(p.returncode, 0, p.stderr)
        head, runs = bs.parse_runs(p.stdout)
        return head, runs

    def test_deliveries_are_exact(self):
        for W in (8, 16, 32):
            for n, threads, cl, sl, ns in ((1, 0, 4, 64, 0), (50, 0, 8, 16, 1), (3000, 3, 32, 128, 2),
                                           (3000, 3, 32, 1024 * 8, 3), (777, 4, 7, 21, 1), (5000, 2, 64, 64, 0)):
                with self.subTest(W=W, n=n, threads=threads, chunk=cl, staging=sl, streams=ns):
                    head, runs = self.deliver(W, 1 << 12, n, threads, cl, sl, ns)
                    self.assertEqual(head["slots"], sl // cl)
                    for k, r in enumerate(runs):
                        self.assertEqual(r["bad"], 0)
                        self.assertEqual(r["host_bad"], 0)
                        self.assertEqual(r["sampled"], (n + 6) // 7)
                        self.assertEqual(r["ordered"], 1)
                        chunks = -(-n // cl)
                        self.assertEqual(r["chunks"], chunks)
                        self.assertEqual(r["by_workers"] + r["by_caller"], n)
                        if chunks > sl // cl:
                            self.assertGreater(r["ring_wraps"], 0)
                        if threads and n >= 2 * cl and chunks > 1:
                            self.assertEqual(r["by_workers"], n)
                            self.assertEqual(r["workers_allowed"], threads)
                            self.assertTrue(1 <= r["workers_used"] <= threads, r)
                            if r["pieces"]:
                                self.assertEqual(r["workers_used"], r["pieces"])
                        nonce = spec.nonce(3, (11, 12)[k])
                        for j, a in r["index"].items():
                            self.assertEqual(a, batched.index(nonce, j, 1 << 12))

    def test_not_waiting_still_delivers(self):
        _, runs = self.deliver(8, 1 << 12, 2000, 2, 16, 4096, 2, wait=0)
        self.assertEqual([r["bad"] for r in runs], [0, 0])

    def test_a_corrupted_copy_is_caught(self):
        for at in (0, 64 * 17 + 3, 64 * 999):
            with self.subTest(at=at):
                _, runs = self.deliver(8, 1 << 12, 1000, 2, 16, 256, 2, corrupt=at, nonces=(11,))
                self.assertEqual(runs[0]["bad"], 1)

    def test_bulk(self):
        for ns in (1, 2, 4):
            p = bs.run_emu(8, ["bulk", 1 << 16, ns])
            self.assertEqual(p.returncode, 0, p.stderr)
            head, _ = bs.parse_runs(p.stdout)
            self.assertEqual((head["h2d_same"], head["d2h_same"], head["refused_more_streams"]), (1, 1, 1))
            self.assertEqual(head["parts"], ns)


class TestLibraryThroughCtypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path, rec = batched.build(build_root=os.path.join(helpers.build_dir(), "batched-lib"))
        cls.rec = rec
        cls.lib = batched.Lib(path)
        emu = ctypes.CDLL(os.path.join(bs.build(), "libmclb_emu_8.so"))
        cls.emu = emu
        cls.table = batched.MclbApi()
        emu.mclb_emu_fill_api(ctypes.byref(cls.table))
        cls.lib.check(cls.lib.L.mclb_set_api(ctypes.byref(cls.table)), "set_api")

    def test_struct_fields_match_the_header(self):
        with open(batched.HEADER) as f:
            h = f.read()

        def fields(name):
            body = re.search(r"typedef struct %s \{(.*?)\} %s;" % (name, name), h, re.S).group(1)
            names = []
            for decl in body.split(";"):
                decl = re.sub(r"/\*.*?\*/", "", decl, flags=re.S).strip()
                if not decl:
                    continue
                m = re.match(r"mclb_cures \(\*(\w+)\)", decl)
                if m:
                    names.append(m.group(1))
                    continue
                decl = re.sub(r"^(uint64_t|double)\s+", "", decl)
                names += [x.strip() for x in decl.split(",")]
            return names
        self.assertEqual(fields("mclb_api"), [n for n, _ in batched.API_TYPES])
        self.assertEqual(fields("mclb_dstats"), list(batched.DSTATS_FIELDS))
        self.assertEqual(fields("mclb_cheat_cfg"), list(batched.CHEAT_CFG_FIELDS))
        self.assertEqual(fields("mclb_cheat_res"), list(batched.CHEAT_RES_FIELDS))
        self.assertEqual(fields("mclb_bulk_res"), [n for n, _ in batched.BulkRes._fields_])
        with open(batched.KERNELS_BATCHED) as f:
            k = f.read()
        body = re.search(r"struct mclb_args \{(.*?)\};", k, re.S).group(1)
        names = [x.strip() for d in body.replace("u64", "").split(";") for x in d.split(",") if x.strip()]
        self.assertEqual(names, list(batched.ARGS_FIELDS))
        self.assertEqual(ctypes.sizeof(batched.MclbArgs), 24 * 8)

    def test_build_record(self):
        self.assertEqual(self.rec["rc"], 0)
        self.assertEqual(self.rec["source_sha256"], batched.source_sha256())
        self.assertEqual(self.lib.L.mclb_version(), 5)

    def test_indices_match_python(self):
        arr = self.lib.indices(500, 12345, 9973)
        self.assertEqual([int(x) for x in arr], [batched.index(12345, j, 9973) for j in range(500)])

    def test_gather_refuses_an_index_outside_the_region(self):
        region = (ctypes.c_uint64 * 64)(*range(64))
        dst = (ctypes.c_uint64 * 16)()
        good = (ctypes.c_uint64 * 2)(3, 7)
        bad = (ctypes.c_uint64 * 2)(3, 8)
        self.assertEqual(self.lib.L.mclb_gather(ctypes.addressof(region), 8, 64, ctypes.addressof(good), 2,
                                                ctypes.addressof(dst)), 0)
        self.assertEqual(list(dst)[:8], list(range(24, 32)))
        self.assertEqual(list(dst)[8:], list(range(56, 64)))
        self.assertNotEqual(self.lib.L.mclb_gather(ctypes.addressof(region), 8, 64, ctypes.addressof(bad), 2,
                                                   ctypes.addressof(dst)), 0)

    def test_context_refusals(self):
        st = ctypes.create_string_buffer(1 << 12)
        rg = ctypes.create_string_buffer(1 << 12)
        a, s = ctypes.addressof(rg), ctypes.addressof(st)
        for args, why in (((a, 16, 100, s, 4096, 4, 1, 8, 8), "not 64, 128 or 256"),
                          ((a, 16, 64, s, 128, 4, 1, 8, 8), "holds no chunk"),
                          ((a, 16, 64, s, 4096, 4, 9, 8, 8), "copy streams")):
            self.assertFalse(self.lib.L.mclb_ctx_new(*args))
            self.assertIn(why, self.lib.error())
        with self.assertRaises(RuntimeError):
            self.lib.ctx(a, 16, 64, s, 4096, 4, 1, 8, 8, 5)

    def test_pool_spin_and_workers(self):
        self.lib.start_pool([-1, -1, -1])
        try:
            self.assertEqual(self.lib.L.mclb_pool_size(), 3)
            self.lib.spin(True)
            self.assertEqual(self.lib.L.mclb_pool_spinning(), 3)
            self.lib.spin(False)
            self.assertEqual(self.lib.L.mclb_pool_spinning(), 0)
            M, b, n = 4096, 128, 3000
            words = (ctypes.c_uint64 * (M * 16))()
            for g in range(M * 16):
                words[g] = spec.word(99, g)
            staging = ctypes.create_string_buffer(64 * 1024)
            dst = ctypes.create_string_buffer(n * b)
            x = self.lib.ctx(ctypes.addressof(words), M, b, ctypes.addressof(staging), 64 * 1024, 16, 2, n, 64, 3)
            try:
                idx = self.lib.indices(n, 777, M)
                st = x.deliver(ctypes.addressof(idx), n, ctypes.addressof(dst), wait=True)
                self.assertEqual((st.by_workers, st.workers_allowed, st.session_begun_inside), (n, 3, 1))
                self.assertTrue(1 <= st.workers_used <= 3)
                self.assertGreater(st.ring_wraps, 0)
                got = (ctypes.c_uint64 * (n * 16)).from_buffer(dst)
                for j in (0, 1, 1234, n - 1):
                    self.assertEqual(list(got[j * 16:(j + 1) * 16]), spec.line_words(99, batched.index(777, j, M), 16))
                self.lib.check(self.lib.L.mclb_ctx_set_workers(x.p, 0), "workers 0")
                st = x.deliver(ctypes.addressof(idx), n, ctypes.addressof(dst), wait=True)
                self.assertEqual((st.by_workers, st.by_caller), (0, n))
                self.assertNotEqual(self.lib.L.mclb_ctx_set_workers(x.p, 4), 0)
            finally:
                x.free()
        finally:
            self.lib.stop_pool()
        self.assertEqual(self.lib.L.mclb_pool_size(), 0)

    def test_worker_cpus(self):
        cpus, rec = batched.worker_cpus(0)
        self.assertEqual(rec["workers"], max(rec["allowed_count"] - 1, 0))
        self.assertEqual(len(cpus), rec["workers"])
        cpus2, rec2 = batched.worker_cpus(1)
        self.assertEqual(len(cpus2), min(1, rec["workers"]))


def run_dirs(out, prog):
    return sorted(os.path.join(out, d) for d in os.listdir(out) if d.startswith(prog + "-"))


def load(d):
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    rows = []
    if os.path.exists(os.path.join(d, "results.csv")):
        with open(os.path.join(d, "results.csv")) as f:
            rows = list(csv.DictReader(f))
    return meta, rows


LINK_SMALL = ["mcl.link", "--size", "64KiB", "--line-sizes", "64,128,256", "--lines", "10,200", "--threads", "0,2",
              "--chunk-bytes", "1KiB", "--streams", "1,2", "--staging-bytes", "8KiB", "--bulk-sizes", "16KiB,64KiB",
              "--bulk-streams", "1,2", "--reps", "2", "--warmup", "1", "--min-parallel-lines", "16",
              "--numa-node", "none"]
DB_SMALL = ["mcl.detect_batched", "--size", "64KiB", "--chains", "5", "--rounds", "4", "--fanout", "16",
            "--p", "0,0.05,0.3", "--reps", "2", "--warmup", "1", "--threads", "2", "--chunk-bytes", "256",
            "--block", "64", "--min-parallel-lines", "8", "--numa-node", "none"]


class TestPrograms(unittest.TestCase):
    def setUp(self):
        self.out = os.path.join(helpers.build_dir(), "batched-%s" % self._testMethodName)

    def py(self, args, extra=None, job=None):
        return gp.py(args, self.out, job=job, extra_env=bs.fake_env(extra))

    def test_link(self):
        p = self.py(LINK_SMALL)
        self.assertEqual(p.returncode, 0, (p.stdout[-2000:], p.stderr[-3000:]))
        (d,) = run_dirs(self.out, "link")
        meta, rows = load(d)
        self.assertEqual((meta["status"], meta["checks_ok"]), ("ok", True))
        self.assertEqual(meta["coverage"]["missing"], [])
        self.assertEqual(evidence.run_problems(d, "link"), [])
        self.assertIn("fake CuPy driver", meta["cuda_for_c"])
        gather = [r for r in rows if r["kind"] == "gather"]
        self.assertEqual({r["verified"] for r in gather}, {"1"})
        self.assertEqual(len({r["nonce_index"] for r in gather}), len(gather))
        for r in gather:
            self.assertAlmostEqual(float(r["lines_per_s"]), int(r["lines"]) * 1e9 / int(r["host_ns"]),
                                   delta=1e-5 * float(r["lines_per_s"]))
            self.assertEqual(int(r["host_sampled"]), -(-int(r["lines"]) // 64))
            self.assertEqual(r["bad_lines"], "0")
        self.assertEqual({r["direction"] for r in rows if r["kind"] == "bulk"}, {"h2d", "d2h"})
        self.assertTrue(meta["checks"]["bulk_content"]["ok"])
        for r in rows:
            if r["kind"] == "bulk":
                self.assertEqual((r["verified"], r["bad_lines"]), ("1", "0"))
                self.assertEqual(int(r["pre_differing"]), int(r["lines_checked"]))
                self.assertEqual(int(r["lines_checked"]), int(r["bytes"]) // 64)
        for name, note in (("summary.csv", link.SUMMARY_NOTE), ("best_observed.csv", link.BEST_NOTE)):
            with open(os.path.join(d, name)) as f:
                srows = list(csv.DictReader(f))
            self.assertTrue(srows)
            self.assertEqual({r["note"] for r in srows}, {note})
        self.assertTrue(all(r["workers_used"] != "" for r in gather))
        self.assertEqual(meta["plan"]["staging_bytes"], 8192)
        self.assertEqual(meta["workers"]["pool"]["workers"], meta["workers"]["workers"])

    def test_link_verification_failure_measures_nothing_more(self):
        args = list(LINK_SMALL)
        args[args.index("--bulk-sizes") + 1] = "16KiB"
        args[args.index("--bulk-streams") + 1] = "1"
        p = self.py(args, {"FAKE_MCLB_CORRUPT_NTH": "4", "FAKE_MCLB_CORRUPT_MIN": "640"})
        self.assertEqual(p.returncode, 3, p.stderr[-2000:])
        (d,) = run_dirs(self.out, "link")
        meta, rows = load(d)
        self.assertEqual(meta["status"], "check_failed")
        self.assertTrue(meta["checks"]["bulk_content"]["ok"])
        self.assertIn("failed its verification", meta["checks"]["deliveries"]["failure"])
        gather = [r for r in rows if r["kind"] == "gather"]
        self.assertEqual(gather[-1]["verified"], "0")
        self.assertGreaterEqual(int(gather[-1]["bad_lines"]), 1)
        self.assertTrue(all(r["verified"] == "1" for r in gather[:-1]))
        self.assertLess(len(gather), 3 * 24)
        probs = evidence.run_problems(d, "link")
        self.assertTrue(any("not verified" in x for x in probs), probs)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))

    def test_detect_batched(self):
        for b in (64, 128):
            with self.subTest(line_bytes=b):
                p = self.py(DB_SMALL + ["--line-bytes", str(b), "--run-tag", "b%d" % b])
                self.assertEqual(p.returncode, 0, (p.stdout[-2000:], p.stderr[-3000:]))
                (d,) = [x for x in run_dirs(self.out, "detect_batched") if x.endswith("b%d" % b)]
                meta, rows = load(d)
                self.assertEqual((meta["status"], meta["checks_ok"]), ("ok", True))
                self.assertEqual(meta["coverage"]["missing"], [])
                self.assertEqual(evidence.run_problems(d, "detect_batched"), [])
                cheats = [r for r in rows if r["mode"] in ("batched", "hybrid")]
                self.assertTrue(cheats)
                self.assertEqual({r["answer_ok"] for r in rows}, {"1"})
                self.assertTrue(all(r["answer"] == r["ref_answer"] == r["ref_reduced"] for r in rows))
                for r in rows:
                    self.assertLessEqual(int(r["t_prepared_ns"]), int(r["t_nonce_ns"]))
                    if r["timing"] == "response":
                        self.assertAlmostEqual(float(r["host_response_ms"]),
                                               (int(r["t_answer_ns"]) - int(r["t_nonce_ns"])) / 1e6, delta=2e-6)
                    self.assertEqual(int(r["staged_visits"]) + int(r["direct_visits"]), int(r["slow_visits"]))
                    self.assertEqual(int(r["h2d_staged_payload_bytes"]), int(r["staged_visits"]) * b)
                for r in cheats:
                    total = int(r["c_ns_total"])
                    self.assertGreater(total, 0)
                    self.assertGreaterEqual(float(r["host_response_ms"]) * 1e6 + 2000, total)
                    self.assertLessEqual(int(r["c_ns_wait_gpu"]) + int(r["c_ns_deliver"]) + int(r["c_ns_launch"]),
                                         total + 2000)
                    self.assertEqual(r["timing"], "response")
                    if r["p"] == "0":
                        self.assertEqual((r["cycles"], r["batches"]), ("1", "0"))
                    if r["mode"] == "batched":
                        self.assertEqual(r["direct_visits"], "0")
                gl = [r for r in rows if r["mode"] == "gpuload" and r["p"] != "0"]
                self.assertTrue(any(int(r["direct_visits"]) > 0 for r in gl))
                self.assertTrue(all(r["staged_visits"] == "0" for r in gl))
                big = [r for r in cheats if r["p"] == "0.3" and r["mode"] == "batched"]
                self.assertTrue(all(int(r["batches"]) >= 1 for r in big))
                self.assertTrue(meta["checks"]["placements"]["ok"])
                for ps in ("0", "0.05", "0.3"):
                    self.assertTrue(meta["checks"]["p=%s" % ps]["ok"])
                    self.assertEqual(meta["checks"]["p=%s" % ps]["placement"]["slow_lines_poisoned"],
                                     meta["realised_slow_lines"][ps]["slow_lines"])
                self.assertEqual({r["mode"] for r in rows}, {"honest", "batched", "hybrid", "gpuload", "gpuload_cycle"})
                self.assertEqual({r["timing"] for r in rows if r["mode"] == "honest"}, {"service", "response"})
                with open(os.path.join(d, "summary.csv")) as f:
                    srows = list(csv.DictReader(f))
                labels = {(r["mode"], r["p"], r["timing"]) for r in srows}
                self.assertIn(("batched", "0.3", "response"), labels)
                self.assertIn(("honest", "0", "service"), labels)
                r = [x for x in srows if (x["mode"], x["p"]) == ("batched", "0.3")][0]
                self.assertNotEqual(r["ratio_to_gpuload"], "")
                self.assertEqual(r["note"], detect_batched.TIME_NOTE)
                self.assertEqual(r["p_meaning"], detect_batched.P_NOTE)
                self.assertNotIn("slow_lines_per_s_effective", r)
                lab = {x.get("slow_visits_per_excess_s_is") for x in srows} - {"", None}
                self.assertLessEqual(lab, {detect_batched.EXCESS_FORMULA})
                self.assertEqual(meta["plan"]["pinned_explicit_bytes"]["answer_slot"], 64)

    def test_detect_batched_wrong_answer_in_a_timed_run_fails_the_run(self):
        args = DB_SMALL + ["--line-bytes", "128", "--min-parallel-lines", "100000", "--chunk-bytes", "64KiB",
                           "--streams", "0", "--modes", "batched", "--run-tag", "clean"]
        p = self.py(args)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        meta, _ = load(run_dirs(self.out, "detect_batched")[0])
        n_check = sum(meta["checks"]["p=%s" % ps]["batched"]["batches"] for ps in ("0", "0.05", "0.3"))
        args[-1] = "bad"
        p = self.py(args, {"FAKE_MCLB_CORRUPT_NTH": str(n_check + 1), "FAKE_MCLB_CORRUPT_MIN": "128"})
        self.assertEqual(p.returncode, 3, p.stderr[-2000:])
        (d,) = [x for x in run_dirs(self.out, "detect_batched") if x.endswith("bad")]
        meta, rows = load(d)
        self.assertEqual(meta["status"], "check_failed")
        self.assertTrue(all(meta["checks"]["p=%s" % ps]["ok"] for ps in ("0", "0.05", "0.3")))
        self.assertIn("the reference", meta["checks"]["runs"]["failure"])
        self.assertEqual(rows[-1]["answer_ok"], "0")
        self.assertNotEqual(rows[-1]["answer"], rows[-1]["ref_answer"])
        probs = evidence.run_problems(d, "detect_batched")
        self.assertTrue(any("not evidence" in x and "not equal" in x for x in probs), probs)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))

    def test_detect_batched_check_phase_failure(self):
        p = self.py(DB_SMALL + ["--line-bytes", "128", "--min-parallel-lines", "100000", "--chunk-bytes", "64KiB",
                                "--streams", "0"], {"FAKE_MCLB_CORRUPT_NTH": "1", "FAKE_MCLB_CORRUPT_MIN": "128"})
        self.assertEqual(p.returncode, 3, p.stderr[-2000:])
        (d,) = run_dirs(self.out, "detect_batched")
        meta, rows = load(d)
        self.assertEqual(meta["status"], "check_failed")
        self.assertEqual(rows, [])
        bad = [k for k, v in meta["checks"].items() if isinstance(v, dict) and v.get("ok") is False]
        self.assertTrue(bad)

    def test_dry_runs(self):
        for args in (LINK_SMALL, DB_SMALL):
            p = gp.py(args + ["--dry-run"], self.out)
            self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(os.path.exists(self.out) and os.listdir(self.out))

    def test_argument_refusals(self):
        for args in (["mcl.link", "--size", "64KiB", "--line-sizes", "96"],
                     ["mcl.link", "--size", "64KiB", "--chunk-bytes", "1MiB", "--staging-bytes", "64KiB"],
                     ["mcl.link", "--size", "64KiB", "--lines", "1000"],
                     ["mcl.detect_batched", "--size", "64KiB", "--modes", "magic"],
                     ["mcl.detect_batched", "--size", "64KiB", "--fanout", "2000"],
                     ["mcl.detect_batched", "--size", "64KiB", "--chunk-bytes", "100"]):
            p = gp.py(args + ["--numa-node", "none", "--dry-run"], self.out)
            self.assertNotEqual(p.returncode, 0, args)


class TestBound(binding_tests.BlockTermLauncher):
    def bound_args(self, args):
        out = list(args)
        out[out.index("--numa-node") + 1] = "near"
        return out

    def test_both_bind_near(self):
        for args, prog in ((LINK_SMALL, "link"), (DB_SMALL, "detect_batched")):
            with self.subTest(prog=prog):
                p = gp.py(self.bound_args(args), self.out, extra_env=bs.fake_env(self.env))
                self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-3000:])
                (d,) = run_dirs(self.out, prog)
                meta, _ = load(d)
                n = meta["numa"]
                self.assertIs(n["numa_bound"], True)
                self.assertIs(n["binding_verified"], True)
                self.assertEqual((n["target_node"], n["bind_cpus"]), (1, "4-5"))
                self.assertEqual(meta["checks_ok"], True)

    def test_refused_when_the_binding_cannot_be_made(self):
        env = dict(self.env, MCL_NUMACTL=os.path.join(self.root, "nope", "numactl"))
        for args, prog in ((LINK_SMALL, "link"), (DB_SMALL, "detect_batched")):
            with self.subTest(prog=prog):
                p = gp.py(self.bound_args(args), self.out, extra_env=bs.fake_env(env))
                self.assertEqual(p.returncode, 7, p.stdout[-2000:] + p.stderr[-2000:])
                self.assertIn("NOT MEASURED", p.stderr)
                self.assertEqual(run_dirs(self.out, prog) if os.path.isdir(self.out) else [], [])


class TestGateAndSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = os.path.join(helpers.build_dir(), "batched-gate")
        env = dict(gp.CAMPAIGN_ENV)
        cls.env = env
        t = unittest.TestCase()
        for job, extra in (("901", True), ("911", False)):
            gp.run_smoke_job(t, cls.out, job, report=False)
            if extra:
                for args in (LINK_SMALL, DB_SMALL):
                    p = gp.py(args + ["--run-tag", "smoke"], cls.out, job=job, extra_env=bs.fake_env(env))
                    t.assertEqual(p.returncode, 0, p.stderr[-2000:])
            p = gp.py(["mcl.smoke_report", "--job", job], cls.out, extra_env=env)
            t.assertEqual(p.returncode, 0, p.stdout[-3000:])

    def report(self, job):
        rep, _, err = evidence.load_report(self.out, job)
        self.assertIsNone(err)
        return rep

    def test_report_items(self):
        rep = self.report("901")
        self.assertEqual(rep["verdict"], "PASS")
        gating = [i for i in rep["items"] if i.get("gates")]
        self.assertEqual(sorted({(i["kind"], i["result"]) for i in gating}),
                         [("attempt/detect_batched", "PASS"), ("attempt/link", "PASS"),
                          ("batched/detect_batched", "PASS"), ("batched/link", "PASS"), ("run/detect_batched", "PASS"),
                          ("run/link", "PASS"), ("scope/detect_batched", "PASS"), ("scope/link", "PASS")])
        self.assertTrue(all(i["required"] is False for i in gating))
        self.assertEqual(evidence.gate_problems(rep, "link"), [])
        self.assertEqual(evidence.gate_problems(rep, "detect_batched"), [])
        self.assertEqual(evidence.gate_problems(rep, "detect"), [])
        link_item = [i for i in gating if i["kind"] == "batched/link"][0]
        self.assertIn("not bounds", link_item["detail"])
        self.assertTrue(any(k.startswith("link-") for k in rep["files"]))

    def test_report_without_the_batched_programs_is_unchanged_and_gates_them_closed(self):
        rep = self.report("911")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertFalse([i for i in rep["items"] if i.get("gates")])
        self.assertTrue(evidence.gate_problems(rep, "link"))
        self.assertEqual(evidence.gate_problems(rep, "chase"), [])

    def prod(self, args, smoke, job):
        env = dict(self.env, MCL_SMOKE_JOB=smoke)
        return gp.py(args, self.out, job=job, extra_env=bs.fake_env(env))

    @staticmethod
    def with_args(args, **kw):
        out = list(args)
        for k, v in kw.items():
            out[out.index("--" + k.replace("_", "-")) + 1] = v
        return out

    def test_production_gate(self):
        small = self.with_args(LINK_SMALL, line_sizes="64", threads="0", streams="1", bulk_sizes="16KiB",
                               bulk_streams="1", reps="10", warmup="0")
        p = self.prod(small, "901", "902")
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        lines, ok = evidence.job_problems(self.out, "link", "902", cluster="fakecluster", smoke_job="901")
        self.assertFalse(ok)
        self.assertTrue(any("not the promised production profile" in l for l in lines), lines)
        with mock.patch.object(evidence, "profile_problems", lambda prog, meta: []):
            lines, ok = evidence.job_problems(self.out, "link", "902", cluster="fakecluster", smoke_job="901")
            self.assertTrue(ok, lines)
            p = self.prod(self.with_args(small, reps="3"), "901", "907")
            self.assertEqual(p.returncode, 5, p.stderr[-2000:])
            lines, ok = evidence.job_problems(self.out, "link", "907", cluster="fakecluster", smoke_job="901")
            self.assertFalse(ok)
            self.assertTrue(any("insufficient support" in l for l in lines), lines)
        p = self.prod(LINK_SMALL, "911", "903")
        self.assertEqual(p.returncode, 6, p.stderr[-2000:])
        self.assertIn("no run/link item", p.stderr)
        self.assertEqual(evidence.job_dirs(self.out, "903"), [])
        p = self.prod(DB_SMALL, "911", "904")
        self.assertEqual(p.returncode, 6, p.stderr[-2000:])
        for args in ([x if x != "64KiB" else "128KiB" for x in LINK_SMALL],
                     [x if x != "64KiB" else "128KiB" for x in DB_SMALL]):
            p = self.prod(args, "901", "905")
            self.assertEqual(p.returncode, 6, p.stderr[-2000:])
            self.assertIn("pinprobe", p.stderr)
        self.assertEqual(evidence.job_dirs(self.out, "905"), [])

    def test_detect_batched_job_evidence(self):
        args = self.with_args(DB_SMALL, fanout="8", p="0", reps="85", warmup="0") + ["--modes", "batched"]
        p = self.prod(args + ["--run-tag", "nu8"], "901", "906")
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        lines, ok = evidence.job_problems(self.out, "detect_batched_64", "906", cluster="fakecluster",
                                          smoke_job="901")
        self.assertFalse(ok)
        self.assertTrue(any("not the promised production profile" in l for l in lines), lines)
        small = {"detect_batched_64": [("detect_batched", {"line_bytes": 64, "fanout": nu, "chains": 5})
                                       for nu in (64, 8)]}
        with mock.patch.object(evidence, "profile_problems", lambda prog, meta: []), \
                mock.patch.dict(evidence.JOB_VARIANTS, small):
            lines, ok = evidence.job_problems(self.out, "detect_batched_64", "906", cluster="fakecluster",
                                              smoke_job="901")
        self.assertFalse(ok)
        self.assertTrue(any(l.startswith("OK detect_batched chains=5 fanout=8 line_bytes=64") for l in lines), lines)
        self.assertTrue(any(l.startswith("PROBLEM detect_batched chains=5 fanout=64") for l in lines), lines)


class TestRules(unittest.TestCase):
    def test_support_thresholds(self):
        self.assertEqual(support.MIN_VALID_BATCHED, {"link": 10, "detect_batched": 80})
        self.assertEqual(support.needed("detect_batched", 100), 95)
        self.assertEqual(support.needed("link", 10), 10)
        self.assertEqual(support.min_valid("chase"), 40)

    def test_valid_rows(self):
        base = {"warmup": "0", "mode": "batched", "timing": "response", "host_response_ms": "1.5", "answer_ok": "1"}
        self.assertTrue(detect_batched.valid_row(base))
        self.assertFalse(detect_batched.valid_row(dict(base, answer_ok="0")))
        self.assertFalse(detect_batched.valid_row(dict(base, warmup="1")))
        self.assertFalse(detect_batched.valid_row(dict(base, host_response_ms="nan")))
        self.assertFalse(detect_batched.valid_row(dict(base, mode="gpuload", answer_ok="")))
        self.assertTrue(detect_batched.valid_row(dict(base, mode="gpuload")))
        g = {"warmup": "0", "kind": "gather", "verified": "1", "host_ns": "100"}
        self.assertTrue(link.valid_row(g))
        self.assertFalse(link.valid_row(dict(g, verified="0")))
        self.assertFalse(link.valid_row(dict(g, host_ns="0")))
        bk = {"warmup": "0", "kind": "bulk", "event_ms": "1", "host_ns": "5", "verified": "1"}
        self.assertTrue(link.valid_row(bk))
        self.assertFalse(link.valid_row(dict(bk, verified="0")))
        self.assertFalse(link.valid_row(dict(bk, event_ms="0")))

    def test_job_variants_and_groups(self):
        self.assertEqual(evidence.JOB_VARIANTS["link"], [("link", {})])
        self.assertEqual(sorted((v[1]["line_bytes"], v[1]["fanout"], v[1]["chains"])
                                for job in evidence.JOB_GROUPS["detect_batched"] for v in evidence.JOB_VARIANTS[job]),
                         [(64, 8, 1024), (64, 64, 1024), (64, 64, 131072), (128, 8, 1024), (128, 64, 1024),
                          (128, 64, 131072)])
        self.assertEqual(evidence.SMOKE_PROGRAMS, ("selfcheck", "pinprobe", "chase", "latency", "throughput",
                                                   "cpu_route", "detect"))


SLURM = os.path.join(helpers.CODE_DIR, "slurm")


class TestSlurm(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(SLURM, name)) as f:
            return f.read()

    def test_headers(self):
        for job in ("link", "detect_batched_64", "detect_batched_128"):
            text = self.read(job + ".sbatch")
            self.assertIn("#SBATCH --job-name=mcl-%s\n" % job.replace("_", "-"), text)
            for line in ("#SBATCH --open-mode=append\n", "#SBATCH --gpus=1\n",
                         "#SBATCH --cpus-per-task=32\n", "#SBATCH --mem=128G\n", "#SBATCH --time=01:00:00\n"):
                self.assertIn(line, text, (job, line))
            self.assertNotIn("--partition", text)
            self.assertNotIn("MCL_ARGS", text)
            self.assertIn('--size "$MCL_HOST_SIZE"', text)
            self.assertIn('--numa-node "$MCL_NUMA_NODE"', text)

    def variants(self, job):
        text = self.read(job + ".sbatch")
        b = re.search(r"^B=(\d+)$", text, re.M)
        out = []
        for m in re.finditer(r"^mcl (\w+) (.*?)(?<!\\)$", text.replace("\\\n", " "), re.M):
            prog, rest = m.group(1), m.group(2).replace('"$B"', b.group(1) if b else "")
            words = rest.split()
            v = {}
            if prog == "detect_batched":
                v["line_bytes"] = int(words[words.index("--line-bytes") + 1])
                v["fanout"] = int(words[words.index("--fanout") + 1]) if "--fanout" in words else 64
                v["chains"] = int(words[words.index("--chains") + 1]) if "--chains" in words else 1024
            out.append((prog, v))
        return out

    def test_scripts_make_the_collectors_variants(self):
        for job in ("link", "detect_batched_64", "detect_batched_128"):
            self.assertEqual(sorted(json.dumps(x, sort_keys=True) for x in self.variants(job)),
                             sorted(json.dumps(x, sort_keys=True) for x in evidence.JOB_VARIANTS[job]), job)

    def test_smoke_runs_them_as_optional_steps(self):
        text = self.read("smoke.sbatch")
        self.assertIn("mcl_optional link ", text)
        self.assertIn("mcl_optional detect_batched ", text)
        self.assertNotRegex(text, r"(?m)^mcl (link|detect_batched) ")
        self.assertLess(text.index("mcl_optional detect_batched"), text.index("mcl smoke_report"))

    def test_optional_step_never_fails_the_job(self):
        fn = re.search(r"(?ms)^mcl_optional\(\) \{.*?^\}", self.read("common.sh")).group(0)
        p = subprocess.run(["bash", "-c", fn + '\nPY=false; MCL_FAILED=0; mcl_optional link --x; echo "rc=$? '
                                                'failed=$MCL_FAILED"'], stdout=subprocess.PIPE,
                           universal_newlines=True)
        self.assertIn("rc=0 failed=0", p.stdout)
        self.assertIn("exit status 1 (optional step)", p.stdout)

    def test_run_all_optional_jobs(self):
        text = self.read("run_all.sh")
        self.assertIn('ALL_JOBS="smoke latency throughput detect_64 detect_128 chase cpu_route_64 cpu_route_128 '
                      'cpu_route_256"', text)
        self.assertIn('OPT_JOBS="link detect_batched_64 detect_batched_128"', text)
        self.assertIn("detect_batched) SEL_WORDS+=(detect_batched_64 detect_batched_128) ;;", text)


class TestRunAllSubmission(ts.SlurmTestBase):
    def test_smoke_link_detect_batched(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "smoke link detect_batched"')
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("not queued behind a smoke job submitted now", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])

    def test_order_and_names(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "detect_batched_128 detect smoke link"')
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("(link,detect_batched)", p.stderr)
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "detect smoke"')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([c.rsplit("/", 1)[1] for c in self.sbatch_calls()],
                         ["smoke.sbatch", "detect_64.sbatch", "detect_128.sbatch"])

    def test_without_smoke_refused(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "link"')
        self.assertEqual(p.returncode, 2)
        self.assertIn("without the smoke gate", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])


if __name__ == "__main__":
    unittest.main()
