import json
import os
import random
import re
import shutil
import subprocess
import unittest

import helpers
from mcl import spec
from test_gpu_paths import FakeGpuBase, load, py

EMU_SRC = os.path.join(helpers.CODE_DIR, "tests", "emu", "emu_regen.cpp")
TORCH_SRC = os.path.join(helpers.CODE_DIR, "tests", "emu", "philox_torch.cpp")
KERNELS = os.path.join(helpers.CODE_DIR, "mcl", "kernels.cu")
FIXTURE = os.path.join(helpers.CODE_DIR, "tests", "regen", "host_route_reference.json")
CXX = os.environ.get("CXX", "c++")
KERNELS_BEFORE_SHA256 = "9b4d4014f6a4111f1e73850c21cf50df6b2c45eafd0e17b77cf3067c9943b185"

KAT = [((0, 0, 0, 0), (0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
       ((0xffffffff,) * 4, (0xffffffff,) * 2, (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)),
       ((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0),
        (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1))]
TORCH_LINE5 = [0xdd1b18e19f2ed91a, 0xe954f5b8a02c25ed, 0x9b6ef48eb071c207, 0x71645d7b63bb8ae3,
               0x4dc2f5a4cf8bca25, 0x1562aee1b896f18d, 0xa3acb505bdb76e42, 0x33efbb22ffdd2428]

DETECT = ["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8",
          "--p", "0,0.3", "--reps", "2", "--warmup", "1"]
VOLATILE = ("t_unix_ns", "device_service_ms", "chain_ms", "enqueue_us", "held_us", "host_response_ms")
REGEN = DETECT[:-6] + ["--p", "0,0.01,0.3,0.9", "--reps", "2", "--warmup", "1", "--slow-route", "regen-pad"]


def emu(W):
    exe = os.path.join(helpers.build_dir(), "emu_regen_%d" % W)
    if not os.path.exists(exe):
        helpers.compile_cmd([CXX, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread",
                             "-DLINE_WORDS=%d" % W, "-DMCL_DETECT=2", EMU_SRC, "-o", exe])
    return exe


def parse(out):
    res = {"final": {}, "slow": {}}
    for line in out.splitlines():
        parts = line.split()
        if parts[0] == "answer":
            res["answer"] = int(parts[1], 16)
        elif parts[0] == "final":
            res["final"][int(parts[1])] = int(parts[2], 16)
        elif parts[0] == "slow":
            res["slow"][int(parts[1])] = int(parts[2])
        else:
            res[parts[0]] = int(parts[1])
    return res


def pad_challenge(seed, M, W, nonce, c, rounds, nu, pkey=None, thr=0):
    pk = spec.pad_key(seed)
    ref = [spec.chain_final(pk, M, W, nonce, i, rounds, nu, pkey=pkey, thr=thr, content="pad") for i in range(c)]
    return spec.answer_from_finals([v for v, _ in ref]), ref


def strip_regen(src):
    out, skip = [], False
    for line in src.splitlines(True):
        s = line.strip()
        if s == "#if MCL_DETECT == 2":
            skip = True
            continue
        if skip:
            if s == "#endif  // MCL_DETECT == 2":
                skip = False
            continue
        if s in ("#if MCL_DETECT != 2", "#endif  // MCL_DETECT != 2"):
            continue
        out.append(line)
    txt = "".join(out)
    return re.sub(r"\n\n\n+", "\n\n", txt)


def preprocess(path, detect, W):
    p = subprocess.run([CXX, "-E", "-P", "-x", "c++", "-DLINE_WORDS=%d" % W, "-DMCL_DETECT=%d" % detect, path],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr)
    return re.findall(r"[A-Za-z_0-9]+|[^\sA-Za-z_0-9]", p.stdout)


class TestPhiloxGenerator(unittest.TestCase):
    def test_known_answer_vectors(self):
        for ctr, key, want in KAT:
            self.assertEqual(spec.philox4x32_10(ctr, key), want)
            out = helpers.run([emu(8), "philox"] + [str(x) for x in ctr + key]).split()
            self.assertEqual(tuple(int(x, 16) for x in out), want)

    def test_python_and_kernel_agree_on_random_inputs(self):
        rng = random.Random(20261202)
        for _ in range(40):
            ctr = tuple(rng.getrandbits(32) for _ in range(4))
            key = tuple(rng.getrandbits(32) for _ in range(2))
            out = helpers.run([emu(16), "philox"] + [str(x) for x in ctr + key]).split()
            self.assertEqual(tuple(int(x, 16) for x in out), spec.philox4x32_10(ctr, key))

    def test_pad_line_is_pytorchs_engine_with_subsequence_line(self):
        self.assertEqual(spec.pad_line_words(12345678901234567, 5, 8), TORCH_LINE5)
        inc = os.environ.get("MCL_TORCH_INCLUDE")
        if not inc:
            self.skipTest("MCL_TORCH_INCLUDE not set: PyTorch's engine not rebuilt here (its recorded output "
                          "was compared above)")
        exe = os.path.join(helpers.build_dir(), "philox_torch")
        if not os.path.exists(exe):
            helpers.compile_cmd([CXX, "-std=c++17", "-I" + inc, TORCH_SRC, "-o", exe])
        rng = random.Random(7)
        for _ in range(12):
            key, line = rng.getrandbits(64), rng.getrandbits(40)
            for W in (8, 16, 32):
                out = [int(x, 16) for x in helpers.run([exe, str(key), str(line), str(W)]).split()]
                self.assertEqual(out, spec.pad_line_words(key, line, W), (key, line, W))

    def test_generator_record(self):
        g = spec.GENERATOR_RECORD
        self.assertEqual(g["name"], "Philox-4x32-10")
        self.assertEqual(g["rounds"], 10)
        self.assertIn("Random123", g["reference"])
        self.assertIn("cuRAND", g["reference"])
        for k in ("key", "counter", "output_mapping", "multipliers", "key_bump", "encoding"):
            self.assertTrue(g[k], k)


class TestKernelsOfTheOtherRoutesUnchanged(unittest.TestCase):
    def test_file_without_the_regen_blocks_is_the_old_file(self):
        with open(KERNELS) as f:
            src = f.read()
        import hashlib
        self.assertEqual(hashlib.sha256(strip_regen(src).encode()).hexdigest(), KERNELS_BEFORE_SHA256)

    def test_preprocessed_modules_0_and_1_are_the_old_ones(self):
        with open(KERNELS) as f:
            src = f.read()
        old = os.path.join(helpers.build_dir(), "kernels_without_regen.cu")
        with open(old, "w") as f:
            f.write(strip_regen(src))
        for d in (0, 1):
            for W in (8, 16, 32):
                self.assertEqual(preprocess(KERNELS, d, W), preprocess(old, d, W), (d, W))
        self.assertNotEqual(preprocess(KERNELS, 2, 8), preprocess(KERNELS, 1, 8))
        self.assertIn("mcl_fill_pad", preprocess(KERNELS, 2, 8))
        self.assertNotIn("mcl_fill_pad", preprocess(KERNELS, 1, 8))


class TestRegenKernelEmulated(unittest.TestCase):
    def test_fill_is_the_pad(self):
        pk = spec.pad_key(3)
        for W in (8, 16, 32):
            M = 37
            words = [int(x, 16) for x in helpers.run([emu(W), "fill", str(M), str(pk)]).split()]
            want = [w for i in range(M) for w in spec.pad_line_words(pk, i, W)]
            self.assertEqual(words, want, W)

    def test_answers_and_counts_are_the_references_at_every_p(self):
        seed, M = 11, 3001
        pk, pkey = spec.pad_key(seed), spec.place_key(7)
        nonce = spec.nonce(seed, 2)
        c, rounds, nu = 9, 3, 40
        for W in (8, 16, 32):
            ans0, _ = pad_challenge(seed, M, W, nonce, c, rounds, nu)
            for p in ("0", "0.01", "0.3", "0.9"):
                thr = spec.threshold(p)
                ans, ref = pad_challenge(seed, M, W, nonce, c, rounds, nu, pkey=pkey, thr=thr)
                self.assertEqual(ans, ans0)
                for mode in ("thread", "warp"):
                    r = parse(helpers.run([emu(W), "chase", mode, str(M), str(pk), str(nonce), str(c), str(rounds),
                                           str(nu), "64", str(pkey), str(thr), "0"]))
                    self.assertEqual(r["answer"], ans0, (W, p, mode))
                    self.assertEqual([r["final"][i] for i in range(c)], [v for v, _ in ref], (W, p, mode))
                    self.assertEqual([r["slow"][i] for i in range(c)], [s for _, s in ref], (W, p, mode))
                if p != "0":
                    self.assertGreater(sum(s for _, s in ref), 0)

    def test_hidden_lines_are_never_loaded(self):
        seed, M, W = 4, 2003, 8
        pk, pkey = spec.pad_key(seed), spec.place_key(7)
        nonce = spec.nonce(seed, 9)
        c, rounds, nu = 7, 4, 33
        ans0, _ = pad_challenge(seed, M, W, nonce, c, rounds, nu)
        for p in ("0.01", "0.1", "0.3", "0.9"):
            thr = spec.threshold(p)
            for mode in ("thread", "warp"):
                r = parse(helpers.run([emu(W), "chase", mode, str(M), str(pk), str(nonce), str(c), str(rounds),
                                       str(nu), "64", str(pkey), str(thr), str(thr)]))
                self.assertGreater(r["poisoned"], 0)
                self.assertEqual(r["answer"], ans0, (p, mode))
        r = parse(helpers.run([emu(W), "chase", "warp", str(M), str(pk), str(nonce), str(c), str(rounds), str(nu),
                               "64", str(pkey), str(spec.threshold("0.3")), str(spec.threshold("0.5"))]))
        self.assertNotEqual(r["answer"], ans0)
        r = parse(helpers.run([emu(W), "chase", "thread", str(M), str(pk), str(nonce), str(c), str(rounds),
                               str(nu), "64", str(pkey), "0", str(2 ** 64 - 1)]))
        self.assertNotEqual(r["answer"], ans0)

    def test_count_slow_in_the_regen_module(self):
        M, pkey = 5000, spec.place_key(3)
        for p in ("0", "0.1"):
            thr = spec.threshold(p)
            r = parse(helpers.run([emu(8), "count", str(M), str(pkey), str(thr)]))
            self.assertEqual(r["count"], sum(1 for a in range(M) if spec.is_slow(a, pkey, thr)))


class TestDefaultRouteByteIdentical(FakeGpuBase):
    def test_host_route_outputs_equal_the_fixture(self):
        p = py(DETECT, self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        rec = {"columns": list(rows[0]), "rows": [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows],
               "plan": meta["plan"], "checks": meta["checks"], "realised_slow_lines": meta["realised_slow_lines"],
               "regions": [{k: v for k, v in r.items() if k not in ("alloc_seconds", "fill_seconds", "host_pointer",
                                                                    "host_numa")} for r in meta["regions"]],
               "status": meta["status"], "checks_ok": meta["checks_ok"], "coverage": meta["coverage"],
               "slow_route_in_meta": "slow_route" in meta}
        with open(FIXTURE) as f:
            want = json.load(f)
        self.assertEqual(json.loads(json.dumps(rec, sort_keys=True)), want)
        self.assertEqual(meta["args"]["slow_route"], "host")

    def test_dry_run_plan_of_the_host_route_has_no_regen_key(self):
        p = py(DETECT + ["--dry-run"], self.out)
        self.ok(p)
        for k in ("generator", "pad_key", "content", "regen"):
            self.assertNotIn(k, p.stdout)


class TestRegenRouteOnTheFakeGpu(FakeGpuBase):
    def setUp(self):
        FakeGpuBase.setUp(self)
        self.log = os.path.join(helpers.build_dir(), "readlog-%s.json" % self._testMethodName)
        if os.path.exists(self.log):
            os.remove(self.log)

    def run_regen(self, extra=(), env=None):
        e = {"FAKE_READ_LOG": self.log}
        e.update(env or {})
        return py(REGEN + list(extra), self.out, extra_env=e)

    def test_records_measures_and_never_reads_a_hidden_line(self):
        self.ok(self.run_regen())
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks_ok"])
        plan = meta["plan"]
        self.assertEqual(plan["slow_route"], "regen-pad")
        self.assertEqual(plan["host_pinned_bytes_max"], 0)
        self.assertEqual(plan["region"]["host_mirror_bytes"], 0)
        self.assertEqual(plan["region"]["content"], "philox-pad")
        self.assertEqual(plan["generator"]["name"], "Philox-4x32-10")
        sr = meta["slow_route"]
        self.assertEqual(sr["route"], "regen-pad")
        self.assertEqual(sr["generator"], spec.GENERATOR_RECORD)
        self.assertEqual(sr["generator"]["rounds"], 10)
        self.assertIn("x | y << 32", sr["generator"]["output_mapping"])
        self.assertEqual(sr["pad_key"], "%016x" % spec.pad_key(1))
        self.assertFalse(sr["host_mirror_allocated"])
        self.assertFalse(sr["peer_gpu_used"])
        self.assertEqual(len(meta["regions"]), 1)
        self.assertEqual((meta["regions"][0]["route"], meta["regions"][0]["content"]), ("pad", "philox-pad"))
        self.assertEqual(meta["regions"][0]["filled_by_device"], 0)
        self.assertEqual(len(meta["gpus"]), 1)
        self.assertIn("W=8,detect=2", meta["kernels"]["0"])
        self.assertNotIn("W=8,detect=1", meta["kernels"]["0"])
        self.assertEqual(len(rows), 4 * 2 * 3)
        self.assertTrue(all(r["slow_route"] == "regen-pad" for r in rows))
        self.assertEqual(sorted({r["timing"] for r in rows}), ["response", "service"])
        M, W = 1024, 8
        for r in rows:
            ans, _ = pad_challenge(1, M, W, spec.nonce(1, int(r["nonce_index"])), 3, 2, 8)
            self.assertEqual(r["answer"], "%016x" % ans)
        self.assertTrue(meta["checks"]["answer_independent_of_p"])
        self.assertEqual(len({c["answer_gpu"] for k, c in meta["checks"].items() if isinstance(c, dict)}), 1)
        with open(self.log) as f:
            ev = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(len(ev), 4 + len(rows))
        pkey = int(plan["place_key"], 16)
        thrs = {int(v) for v in plan["thresholds"].values()}
        k = 3 * 2 * 8
        for e in ev:
            self.assertEqual(e["pkey"], pkey)
            self.assertIn(e["thr"], thrs)
            hidden = {a for a in range(M) if spec.is_slow(a, pkey, e["thr"])}
            self.assertEqual(set(e["read_lines"]) & hidden, set())
            self.assertEqual(e["reads"] + e["regenerated"], k)
            self.assertEqual((e["region_kind"], e["region_device"], e["current"]), ("device", 0, 0))
        for r, e in zip(rows, ev[4:]):
            self.assertEqual(int(r["slow_reads_total"]), e["regenerated"])
            self.assertEqual(int(r["thr"]), e["thr"])
            if r["p"] == "0":
                self.assertEqual(e["regenerated"], 0)
            if r["p"] == "0.9":
                self.assertGreater(e["regenerated"], 0)

    def test_dry_run_plan(self):
        p = py(REGEN + ["--dry-run"], self.out)
        self.ok(p)
        self.assertIn("Philox-4x32-10", p.stdout)
        self.assertIn("regen-pad", p.stdout)

    def test_no_pinned_mirror_and_no_second_gpu(self):
        devlog = os.path.join(helpers.build_dir(), "devlog-%s.json" % self._testMethodName)
        if os.path.exists(devlog):
            os.remove(devlog)
        self.ok(self.run_regen(env={"FAKE_DEVICE_LOG": devlog, "FAKE_N_DEVICES": "1"}))
        with open(devlog) as f:
            calls = [json.loads(x)["call"] for x in f if x.strip()]
        self.assertEqual(calls.count("hostAlloc"), 1)
        self.assertNotIn("deviceEnablePeerAccess", calls)

    def test_a_failed_check_ends_the_run_before_timing(self):
        p = self.run_regen(env={"FAKE_WRONG_CHAINS": "3"})
        self.assertEqual(p.returncode, 3, p.stderr[-800:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "check_failed")
        self.assertFalse(meta["checks_ok"])
        self.assertEqual(rows, [])
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
        self.assertEqual(meta["regen_checks_failed_before_timing"]["timed_launches_made"], 0)

    def test_128_byte_lines(self):
        self.ok(self.run_regen(extra=["--line-bytes", "128"]))
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(meta["slow_route"]["calls_per_line"], 8)
        for r in rows[:6]:
            ans, _ = pad_challenge(1, 512, 16, spec.nonce(1, int(r["nonce_index"])), 3, 2, 8)
            self.assertEqual(r["answer"], "%016x" % ans)


if __name__ == "__main__":
    unittest.main()
