import os
import unittest

import helpers
from mcl import spec

EMU_SRC = os.path.join(helpers.CODE_DIR, "tests", "emu", "emu_main.cpp")
CXX = os.environ.get("CXX", "c++")


def emu(W, detect):
    exe = os.path.join(helpers.build_dir(), "emu_%d_%d" % (W, int(detect)))
    if not os.path.exists(exe):
        helpers.compile_cmd([CXX, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread",
                             "-DLINE_WORDS=%d" % W, "-DMCL_DETECT=%d" % int(detect),
                             EMU_SRC, "-o", exe])
    return exe


def parse(out):
    res = {"final": {}, "slow": {}}
    for line in out.splitlines():
        parts = line.split()
        if parts[0] == "answer":
            res["answer"] = int(parts[1], 16)
        elif parts[0] == "final" and len(parts) == 3:
            res["final"][int(parts[1])] = int(parts[2], 16)
        elif parts[0] == "final":
            res["final_v"] = int(parts[1], 16)
        elif parts[0] == "slow":
            res["slow"][int(parts[1])] = int(parts[2])
        else:
            res[parts[0]] = int(parts[1])
    return res


def chase(W, detect, mode, M, dkey, nonce, c, rounds, nu, block=64, pkey=0, thr=0, slow="same"):
    out = helpers.run([emu(W, detect), "chase", mode, str(M), str(dkey), str(nonce), str(c),
                       str(rounds), str(nu), str(block), str(pkey), str(thr), slow])
    return parse(out)


class TestKernelsEmulated(unittest.TestCase):
    def test_fill(self):
        dkey = spec.data_key(9)
        out = helpers.run([emu(8, False), "fill", "100", str(dkey)])
        words = [int(x, 16) for x in out.split()]
        self.assertEqual(words, [spec.word(dkey, g) for g in range(100)])

    def test_chase_thread_and_warp_match_reference(self):
        seed = 21
        dkey = spec.data_key(seed)
        nonce = spec.nonce(seed, 3)
        for W in (8, 16, 32):
            M = 4099
            for nu in (1, 5, 32, 33, 64, 70):
                c, rounds = 11, 3
                ans, finals = spec.challenge(seed, M, W, nonce, c, rounds, nu)
                for mode in ("thread", "warp"):
                    r = chase(W, False, mode, M, dkey, nonce, c, rounds, nu)
                    self.assertEqual(r["answer"], ans, (W, nu, mode))
                    self.assertEqual([r["final"][i] for i in range(c)], finals, (W, nu, mode))

    def test_chain_count_not_multiple_of_block(self):
        seed, W, M = 2, 8, 997
        dkey, nonce = spec.data_key(seed), spec.nonce(seed, 0)
        for c in (1, 7, 65, 130):
            ans, _ = spec.challenge(seed, M, W, nonce, c, 2, 3)
            for mode in ("thread", "warp"):
                self.assertEqual(chase(W, False, mode, M, dkey, nonce, c, 2, 3, block=64)["answer"], ans)

    def test_detect_same_content_same_answer_and_counts(self):
        seed, M = 8, 3001
        dkey, nonce = spec.data_key(seed), spec.nonce(seed, 1)
        pkey = spec.place_key(7)
        c, rounds, nu = 9, 3, 40
        for W in (8, 32):
            ans0, finals0 = spec.challenge(seed, M, W, nonce, c, rounds, nu)
            for p in ("0", "0.01", "0.3"):
                thr = spec.threshold(p)
                ref = [spec.chain_final(dkey, M, W, nonce, i, rounds, nu, pkey=pkey, thr=thr) for i in range(c)]
                for mode in ("thread", "warp"):
                    r = chase(W, True, mode, M, dkey, nonce, c, rounds, nu, pkey=pkey, thr=thr)
                    self.assertEqual(r["answer"], ans0, (W, p, mode))
                    self.assertEqual([r["slow"][i] for i in range(c)], [s for _, s in ref], (W, p, mode))
            self.assertGreater(sum(s for _, s in ref), 0)

    def test_detect_really_reads_the_slow_region(self):
        seed, M, W = 8, 3001, 8
        dkey, nonce = spec.data_key(seed), spec.nonce(seed, 1)
        pkey = spec.place_key(7)
        ans0, _ = spec.challenge(seed, M, W, nonce, 9, 3, 40)
        for mode in ("thread", "warp"):
            r0 = chase(W, True, mode, M, dkey, nonce, 9, 3, 40, pkey=pkey, thr=0, slow="zero")
            self.assertEqual(r0["answer"], ans0)
            r1 = chase(W, True, mode, M, dkey, nonce, 9, 3, 40, pkey=pkey, thr=spec.threshold("0.3"), slow="zero")
            self.assertNotEqual(r1["answer"], ans0)

    def test_latency_chain_is_chase_with_one_chain_fanout_one(self):
        seed, M = 5, 2003
        dkey, nonce = spec.data_key(seed), spec.nonce(seed, 4)
        for W in (8, 16, 32):
            out = helpers.run([emu(W, False), "latency", str(M), str(dkey), str(nonce), "10", "300"])
            r = parse(out)
            ref_v, _ = spec.chain_final(dkey, M, W, nonce, 0, 310, 1)
            self.assertEqual(r["final_v"], ref_v)
            self.assertEqual(r["cycles_nonzero"], 300)
            self.assertEqual(r["clock_ordered"], 1)

    def test_hold_ends_by_timer_or_cycle_cap(self):
        for detect in (False, True):
            r = parse(helpers.run([emu(8, detect), "hold", "1000", str(10**9)]))
            self.assertEqual(r["how"], 1)
            self.assertGreaterEqual(r["held_ns"], 1000)
            r = parse(helpers.run([emu(8, detect), "hold", str(10**12), "500"]))
            self.assertEqual(r["how"], 2)
        with open(os.path.join(helpers.CODE_DIR, "mcl", "kernels.cu")) as f:
            src = f.read()
        self.assertNotIn("mcl_gate", src)
        self.assertNotIn("volatile u32", src)

    def test_count_slow(self):
        M, pkey = 5000, spec.place_key(3)
        for p in ("0", "0.01", "0.1"):
            thr = spec.threshold(p)
            out = parse(helpers.run([emu(8, True), "count", str(M), str(pkey), str(thr)]))
            self.assertEqual(out["count"], sum(1 for a in range(M) if spec.is_slow(a, pkey, thr)))


if __name__ == "__main__":
    unittest.main()
