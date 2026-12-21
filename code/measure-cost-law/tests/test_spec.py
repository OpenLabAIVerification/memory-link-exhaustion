import unittest

import helpers
from mcl import params, spec, stats
from mcl.detect import auc


def splitmix64_stream(seed, n):
    out, state = [], seed
    for _ in range(n):
        state = (state + spec.GOLDEN) & spec.MASK
        out.append(spec.mix(state))
    return out


class TestHash(unittest.TestCase):
    def test_splitmix64_published_sequence(self):
        self.assertEqual(splitmix64_stream(1234567, 5), [
            6457827717110365317, 3203168211198807973, 9817491932198370423,
            4593380528125082431, 16408922859458223821])

    def test_mix_is_64bit_and_bijective_on_sample(self):
        seen = set()
        for z in list(range(1000)) + [spec.MASK, spec.MASK - 1, 1 << 63]:
            m = spec.mix(z)
            self.assertTrue(0 <= m <= spec.MASK)
            seen.add(m)
        self.assertEqual(len(seen), 1003)

    def test_word_is_splitmix_stream(self):
        dkey = spec.data_key(1)
        self.assertEqual([spec.word(dkey, g) for g in range(4)], splitmix64_stream(dkey, 4))
        self.assertEqual(spec.line_words(dkey, 3, 8), [spec.word(dkey, 24 + j) for j in range(8)])


class TestAddresses(unittest.TestCase):
    def test_range_and_determinism(self):
        for M in (1, 2, 7, 1000, 10**9 + 7):
            for s in range(70):
                a = spec.slot_address(0x1234, s, M)
                self.assertTrue(0 <= a < M)
                self.assertEqual(a, spec.slot_address(0x1234, s, M))

    def test_slots_have_distinct_derivations(self):
        M = 1 << 40
        addrs = [spec.slot_address(99, s, M) for s in range(64)]
        self.assertEqual(len(set(addrs)), 64)

    def test_round1_depends_on_nonce_and_chain(self):
        n1, n2 = spec.nonce(1, 0), spec.nonce(1, 1)
        self.assertNotEqual(n1, n2)
        self.assertNotEqual(spec.chain_init(n1, 0), spec.chain_init(n1, 1))
        self.assertNotEqual(spec.chain_init(n1, 0), spec.chain_init(n2, 0))

    def test_next_round_depends_on_lines_read(self):
        dkey = spec.data_key(5)
        v1, _ = spec.chain_final(dkey, 1000, 8, 77, 0, 2, 4)
        v2, _ = spec.chain_final(spec.data_key(6), 1000, 8, 77, 0, 2, 4)
        self.assertNotEqual(v1, v2)

    def test_chain_independent_of_chain_count(self):
        a5, f5 = spec.challenge(3, 5000, 8, 11, 5, 3, 4)
        a1, f1 = spec.challenge(3, 5000, 8, 11, 1, 3, 4)
        self.assertEqual(f5[0], f1[0])
        self.assertEqual(a5, spec.answer_from_finals(f5))


class TestThreshold(unittest.TestCase):
    def test_values(self):
        self.assertEqual(spec.threshold("0"), 0)
        self.assertEqual(spec.threshold("0.5"), 1 << 63)
        self.assertEqual(spec.threshold("0.25"), 1 << 62)
        with self.assertRaises(ValueError):
            spec.threshold("1")
        with self.assertRaises(ValueError):
            spec.threshold("-0.1")

    def test_fraction_and_nesting(self):
        pkey = spec.place_key(7)
        n = 20000
        lo, hi = spec.threshold("0.01"), spec.threshold("0.1")
        s_lo = {a for a in range(n) if spec.is_slow(a, pkey, lo)}
        s_hi = {a for a in range(n) if spec.is_slow(a, pkey, hi)}
        self.assertTrue(s_lo <= s_hi)
        self.assertTrue(0.07 < len(s_hi) / n < 0.13)
        self.assertEqual({a for a in range(n) if spec.is_slow(a, pkey, 0)}, set())


class TestParams(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(params.parse_size("60GiB"), 60 * 2**30)
        self.assertEqual(params.parse_size("60GB"), 60 * 10**9)
        self.assertEqual(params.parse_size("4096"), 4096)
        self.assertEqual(params.parse_size("1.5KiB"), 1536)
        self.assertEqual(params.fmt_size(60 * 2**30), "60GiB")
        for bad in ("x", "1.3", "-5", "5QB"):
            with self.assertRaises(Exception):
                params.parse_size(bad)


class TestStats(unittest.TestCase):
    def test_quantiles(self):
        v = list(range(1, 101))
        d = stats.describe(v)
        self.assertAlmostEqual(d["median"], 50.5)
        self.assertAlmostEqual(d["p1"], 1.99)
        self.assertAlmostEqual(d["p99"], 99.01)
        self.assertEqual(d["n"], 100)

    def test_auc(self):
        self.assertEqual(auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(auc([1, 2], [3, 4]), 0.0)
        self.assertEqual(auc([1, 2], [1, 2]), 0.5)


if __name__ == "__main__":
    unittest.main()
