import csv
import hashlib
import io
import itertools
import json
import math
import os
import random
import shutil
import tarfile
import tempfile
import unittest
from fractions import Fraction

import helpers
from mcl import detect, report, spec, stats


def tmpdir(test):
    d = tempfile.mkdtemp(prefix="report-tables-", dir=helpers.build_dir())
    test.addCleanup(shutil.rmtree, d, True)
    return d


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


class FakeRun(report.Run):
    def __init__(self, path, meta, job="1", run_id="run"):
        self.bundle, self.root, self.run_id, self.meta, self.path = "b", os.path.dirname(path), run_id, meta, path
        self.env, self.program, self.job, self.job_name = {}, meta.get("program"), job, "mcl-x"
        self.smoke_job, self.role, self.args = "9", "production", meta.get("args") or {}
        self.line_bytes, self.problems = self.args.get("line_bytes"), []
        self.route, self.has_rows = "host", True


class MuL(unittest.TestCase):
    def test_closed_form_against_the_definition(self):
        for L, M, k in ((1, 2, 1), (3, 10, 7), (100, 1000, 50), (1005473, 1006632960, 4194304)):
            want = Fraction(L) * (1 - (1 - Fraction(1, M)) ** k) if k < 100 else None
            got = report.mu_L(L, M, k)
            if want is not None:
                self.assertAlmostEqual(got, float(want), delta=1e-12 * max(1.0, float(want)))
            else:
                self.assertAlmostEqual(got, L * (1 - (1 - 1.0 / M) ** k), delta=1e-6 * got)

    def test_expectation_by_enumeration(self):
        for M, L, k in ((4, 2, 3), (3, 1, 4), (5, 3, 2)):
            tot = Fraction(0)
            for seq in itertools.product(range(M), repeat=k):
                tot += len({a for a in seq if a < L})
            self.assertAlmostEqual(report.mu_L(L, M, k), float(tot / M ** k), delta=1e-12)

    def test_edges(self):
        self.assertEqual(report.mu_L(5, 10, 0), 0.0)
        self.assertEqual(report.mu_L(0, 10, 5), 0.0)
        self.assertEqual(report.mu_L(1, 1, 3), 1.0)


class ExpectedRepeats(unittest.TestCase):
    def brute(self, M, first, n):
        length = first + n
        tot = Fraction(0)
        for seq in itertools.product(range(M), repeat=length):
            tot += sum(1 for t in range(first, length) if seq[t] in seq[:t])
        return float(tot / M ** length)

    def test_by_enumeration(self):
        for M, first, n in ((3, 0, 4), (3, 2, 3), (2, 1, 4), (4, 3, 2), (1, 0, 3), (1, 2, 2)):
            self.assertAlmostEqual(report.expected_repeats(M, first, n), self.brute(M, first, n), delta=1e-12,
                                   msg=(M, first, n))

    def test_against_the_sum_at_the_runs_size(self):
        M, first, n = 16777216, 1000, 20000
        want = math.fsum(1 - (1 - 1.0 / M) ** t for t in range(first, first + n))
        self.assertAlmostEqual(report.expected_repeats(M, first, n), want, delta=1e-7 * want)
        self.assertEqual(report.expected_repeats(M, 5, 0), 0.0)

    def test_classification(self):
        lists = [([5, 1, 5, 2], 1), ([2, 7, 1, 7], 0)]
        self.assertEqual(report.classify_reads(lists),
                         [[("none", None), ("launch", 2), ("none", None)],
                          [("earlier", None), ("none", None), ("earlier", None), ("launch", 2)]])


class Auc(unittest.TestCase):
    def test_by_hand(self):
        self.assertEqual(report.auc([2, 3], [1, 2]), 3.5 / 4)
        self.assertEqual(report.auc([1, 1], [1, 1]), 0.5)
        self.assertEqual(report.auc([5], [1, 2, 3]), 1.0)
        self.assertEqual(report.auc([0], [1, 2, 3]), 0.0)
        self.assertIsNone(report.auc([], [1]))

    def test_equals_the_harness_rank_formula(self):
        rng = random.Random(4)
        for _ in range(20):
            xs = [rng.choice(range(30)) / 3.0 for _ in range(rng.randint(1, 40))]
            ys = [rng.choice(range(30)) / 3.0 for _ in range(rng.randint(1, 40))]
            self.assertAlmostEqual(report.auc(xs, ys), detect.auc(xs, ys), delta=1e-12)

    def test_share_above(self):
        self.assertEqual(report.share_above([1, 2, 3, 4], 2), 0.5)
        self.assertEqual(report.share_above([1, 2], 2), 0.0)


class References(unittest.TestCase):
    def test_latency_chain_equals_the_reference(self):
        for W in (8, 16, 32):
            seed, M, steps = 3, 1000, 50
            dkey = spec.data_key(seed)
            nonce = spec.nonce(seed, 12345)
            addrs, final = report.chain_addresses(dkey, M, W, nonce, steps)
            self.assertEqual(final, spec.chain_final(dkey, M, W, nonce, 0, steps, 1)[0])
            v, want = spec.chain_init(nonce, 0), []
            for _ in range(steps):
                a = spec.slot_address(v, 0, M)
                want.append(a)
                v = spec.mix(v ^ spec.slot_term(spec.line_digest(spec.line_words(dkey, a, W)), 0))
            self.assertEqual(addrs, want)

    def test_detect_launch_equals_the_reference(self):
        seed, M, W, c, rounds, nu = 2, 211, 8, 3, 4, 5
        nonce = spec.nonce(seed, 77)
        pkey, thr = spec.place_key(7), spec.threshold("0.3")
        ans, tot, mx = report.detect_reference((seed, M, W, nonce, c, rounds, nu, pkey, thr))
        dkey = spec.data_key(seed)
        finals = [spec.chain_final(dkey, M, W, nonce, i, rounds, nu, pkey, thr) for i in range(c)]
        self.assertEqual(ans, spec.answer_from_finals([f for f, _ in finals]))
        self.assertEqual(tot, sum(n for _, n in finals))
        self.assertEqual(mx, max(n for _, n in finals))
        self.assertEqual(ans, spec.challenge(seed, M, W, nonce, c, rounds, nu)[0])


class ChaseAndDetectTables(unittest.TestCase):
    def chase_run(self, d):
        fields = ["launch", "warmup", "mode", "chains", "rounds", "fanout", "line_bytes", "k_lines", "timing",
                  "device_service_ms", "chain_ms", "hold_ok", "host_response_ms"]
        rows, i = [], 0
        svc = [1.0 + 0.01 * j for j in range(50)]
        rsp = [2.0 + 0.02 * j for j in range(50)]
        for v in svc:
            rows.append(dict(launch=i, warmup=0, mode="warp", chains=4, rounds=2, fanout=8, line_bytes=128,
                             k_lines=64, timing="service", device_service_ms=v, chain_ms=v - 0.1, hold_ok=1,
                             host_response_ms=""))
            i += 1
        for v in rsp:
            rows.append(dict(launch=i, warmup=0, mode="warp", chains=4, rounds=2, fanout=8, line_bytes=128,
                             k_lines=64, timing="response", device_service_ms="", chain_ms="", hold_ok="",
                             host_response_ms=v))
            i += 1
        rows.append(dict(launch=i, warmup=1, mode="warp", chains=4, rounds=2, fanout=8, line_bytes=128, k_lines=64,
                         timing="service", device_service_ms=100, chain_ms=99, hold_ok=1, host_response_ms=""))
        rows.append(dict(launch=i + 1, warmup=0, mode="warp", chains=4, rounds=2, fanout=8, line_bytes=128,
                         k_lines=64, timing="service", device_service_ms=0.5, chain_ms=0.4, hold_ok=0,
                         host_response_ms=""))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        return svc, rsp

    def test_chase_spread_and_rate(self):
        d = tmpdir(self)
        svc, rsp = self.chase_run(d)
        rows = report.chase_rows(FakeRun(d, {"program": "chase", "args": {"line_bytes": 128}}))
        by = {r["timing"]: r for r in rows}
        for timing, vals in (("service", svc), ("response", rsp)):
            r = by[timing]
            s = sorted(vals)
            med = (s[24] + s[25]) / 2
            p1 = s[0] + 0.49 * (s[1] - s[0])
            p99 = s[48] + 0.51 * (s[49] - s[48])
            self.assertEqual(r["n"], 50)
            self.assertAlmostEqual(r["median_ms"], med, delta=1e-12)
            self.assertAlmostEqual(r["p1_ms"], p1, delta=1e-12)
            self.assertAlmostEqual(r["p99_ms"], p99, delta=1e-12)
            self.assertAlmostEqual(r["spread_share_of_median"], (p99 - p1) / med, delta=1e-12)
            self.assertAlmostEqual(r["k_over_median_lines_per_s"], 64 / (med / 1e3), delta=1e-6)
        self.assertEqual(by["service"]["n_hold_failures_excluded"], 1)

    def test_detect_ratios_floor_auc(self):
        d = tmpdir(self)
        fields = ["launch", "warmup", "p", "mode", "chains", "rounds", "fanout", "line_bytes", "lines_M", "k_lines",
                  "timing", "device_service_ms", "chain_ms", "hold_ok", "host_response_ms", "slow_reads_total"]
        base = [1.0, 1.1, 1.2, 1.3]
        cheat = [1.15, 1.25, 1.5, 2.0]
        rows = []
        for p, vals, slow in (("0", base, [0, 0, 0, 0]), ("0.01", cheat, [10, 12, 9, 11])):
            for v, s in zip(vals, slow):
                rows.append(dict(launch=len(rows), warmup=0, p=p, mode="warp", chains=2, rounds=5, fanout=100,
                                 line_bytes=64, lines_M=10000, k_lines=1000, timing="service", device_service_ms=v,
                                 chain_ms=v, hold_ok=1, host_response_ms="", slow_reads_total=s))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        meta = {"program": "detect", "args": {"line_bytes": 64},
                "realised_slow_lines": {"0": {"slow_lines": 0}, "0.01": {"slow_lines": 100}}}
        src = {"median_lines_per_s": 2e4, "job": "5", "run_id": "tp", "offered_parallelism": 16,
               "rate_interval": "x"}
        rows = report.detect_rows(FakeRun(d, meta), {64: [src]})
        r = [x for x in rows if x["p"] == "0.01"][0]
        med0, med1 = 1.15, 1.375
        self.assertAlmostEqual(r["median_p0_ms"], med0, delta=1e-12)
        self.assertAlmostEqual(r["median_ms"], med1, delta=1e-12)
        self.assertAlmostEqual(r["ratio_to_p0"], med1 / med0, delta=1e-12)
        self.assertAlmostEqual(r["extra_ms"], med1 - med0, delta=1e-12)
        mu = 100 * (1 - (1 - 1 / 10000.0) ** 1000)
        self.assertAlmostEqual(r["mu_L"], mu, delta=1e-9)
        self.assertAlmostEqual(r["reference_mu_over_rho_obs_ms"], mu / 2e4 * 1e3, delta=1e-9)
        self.assertAlmostEqual(r["extra_over_reference"], (med1 - med0) / (mu / 2e4 * 1e3), delta=1e-9)
        self.assertAlmostEqual(r["k_p_over_extra_median_per_s"], 10 / ((med1 - med0) / 1e3), delta=1e-6)
        self.assertAlmostEqual(r["mu_L_over_extra_median_per_s"], mu / ((med1 - med0) / 1e3), delta=1e-6)
        self.assertEqual(r["share_below_reference"], 0.0)
        r_fast = report.detect_rows(FakeRun(d, meta), {64: [dict(src, median_lines_per_s=2e3)]})
        r_fast = [x for x in r_fast if x["p"] == "0.01"][0]
        self.assertEqual(r_fast["share_below_reference"], 1.0)
        self.assertEqual(r["share_above_p0_max"], 0.5)
        self.assertEqual(r["auc_vs_p0"], report.auc(cheat, base))
        self.assertEqual(r["slow_reads_median"], 10.5)
        self.assertEqual(r["slow_reads_mean"], 10.5)
        self.assertEqual(r["k_p"], 10.0)


class LatencyTable(unittest.TestCase):
    def test_counts_against_an_independent_classification(self):
        d = tmpdir(self)
        seed, M, W, nw, nr = 1, 64, 8, 3, 40
        dkey = spec.data_key(seed)
        launches, reads = [], []
        npc, ovh = 0.5, 36
        expect_low, expect_rep = 0, 0
        prior_lines = {"hbm": set(), "host": set()}
        launch = 0
        for rep in range(2):
            for route in ("hbm", "host"):
                ni = 1000 + launch
                nonce = spec.nonce(seed, ni)
                final = spec.chain_final(dkey, M, W, nonce, 0, nw + nr, 1)[0]
                v, seq = spec.chain_init(nonce, 0), []
                for _ in range(nw + nr):
                    a = spec.slot_address(v, 0, M)
                    seq.append(a)
                    v = spec.mix(v ^ spec.slot_term(spec.line_digest(spec.line_words(dkey, a, W)), 0))
                cyc_all = []
                for k in range(nw, nw + nr):
                    repeat = seq[k] in seq[:k]
                    cy = 100 if repeat else (700 if route == "hbm" else 3000)
                    expect_rep += repeat
                    expect_low += repeat
                    cyc_all.append(cy)
                    reads.append({"launch": launch, "route": route, "size_bytes": M * 64, "rep": rep,
                                  "read_idx": k - nw, "cycles": cy, "overhead_cycles": ovh,
                                  "ns": "%.2f" % (cy * npc), "ns_net": "%.2f" % ((cy - ovh) * npc)})
                prior_lines[route].update(seq)
                launches.append({"launch": launch, "route": route, "size_bytes": M * 64, "lines_M": M,
                                 "line_bytes": 64, "rep": rep, "nonce_index": ni, "nonce": "%016x" % nonce,
                                 "n_warm": nw, "n_reads": nr, "final": "%016x" % final, "ref_checked": 1,
                                 "ref_ok": 1, "clk_cycles": sum(cyc_all) * 2, "gt_ns": sum(cyc_all),
                                 "overhead_cycles": ovh})
                launch += 1
        write_csv(os.path.join(d, "results.csv"), list(reads[0]), reads)
        write_csv(os.path.join(d, "launches.csv"), list(launches[0]), launches)
        rows = report.latency_rows(FakeRun(d, {"program": "latency", "args": {"line_bytes": 64, "seed": seed}}))
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum(r["n_below_200ns"] for r in rows), expect_low)
        self.assertEqual(sum(r["repeats_within_launch_cell_total"] for r in rows), expect_rep)
        self.assertEqual(sum(r["below_200ns_within_launch_repeats"] for r in rows), expect_low)
        self.assertEqual(sum(r["below_200ns_not_repeated"] + r["below_200ns_earlier_launch_repeats"] for r in rows),
                         0)
        for r in rows:
            self.assertTrue(r["reference_finals_equal"])
            self.assertEqual(r["n"], 2 * nr)
            slow_ns = (700 if r["route"] == "hbm" else 3000) - ovh
            self.assertAlmostEqual(r["min_repeated"], (100 - ovh) * npc, delta=1e-9)
            self.assertAlmostEqual(r["median_within_launch_repeats"], (100 - ovh) * npc, delta=1e-9)
            self.assertAlmostEqual(r["median_not_repeated"], slow_ns * npc, delta=1e-9)
            self.assertAlmostEqual(r["min_not_repeated"], slow_ns * npc, delta=1e-9)
            self.assertEqual(r["below_200ns_not_repeated_max_mib_below_top"], None)
            self.assertEqual(r["median_ns_net_without_all_below_200"], slow_ns * npc)
            want = report.expected_repeats(M, nw, nr) * 2
            self.assertAlmostEqual(r["expected_repeats_within_launch_cell_total"], want, delta=1e-9)
            want_any = report.expected_repeats(M, nw, nr) + report.expected_repeats(M, nw + nr + nw, nr)
            self.assertAlmostEqual(r["expected_repeats_any_earlier_read_cell_total"], want_any, delta=1e-9)
        host = [r for r in rows if r["route"] == "host"][0]
        hbm = [r for r in rows if r["route"] == "hbm"][0]
        self.assertAlmostEqual(host["t_slow_median_ns_net"], host["median_ns_net"] - hbm["median_ns_net"],
                               delta=1e-9)
        self.assertAlmostEqual(host["t_slow_p99_ns_net"], host["p99_ns_net"] - hbm["p99_ns_net"], delta=1e-9)
        self.assertIsNone(hbm["t_slow_median_ns_net"])

    def test_a_wrong_final_is_reported(self):
        d = tmpdir(self)
        seed, M, W = 1, 64, 8
        nonce = spec.nonce(seed, 5)
        write_csv(os.path.join(d, "launches.csv"),
                  ["launch", "route", "size_bytes", "lines_M", "line_bytes", "rep", "nonce_index", "nonce", "n_warm",
                   "n_reads", "final", "ref_checked", "ref_ok", "clk_cycles", "gt_ns", "overhead_cycles"],
                  [{"launch": 0, "route": "hbm", "size_bytes": 4096, "lines_M": M, "line_bytes": 64, "rep": 0,
                    "nonce_index": 5, "nonce": "%016x" % nonce, "n_warm": 0, "n_reads": 2, "final": "0" * 16,
                    "ref_checked": 0, "ref_ok": "", "clk_cycles": 4000, "gt_ns": 2000, "overhead_cycles": 0}])
        write_csv(os.path.join(d, "results.csv"),
                  ["launch", "route", "size_bytes", "rep", "read_idx", "cycles", "overhead_cycles", "ns", "ns_net"],
                  [{"launch": 0, "route": "hbm", "size_bytes": 4096, "rep": 0, "read_idx": i, "cycles": 600,
                    "overhead_cycles": 0, "ns": "300.00", "ns_net": "300.00"} for i in range(2)])
        rows = report.latency_rows(FakeRun(d, {"program": "latency", "args": {"line_bytes": 64, "seed": seed}}))
        self.assertFalse(rows[0]["reference_finals_equal"])


class ThroughputLimitsCostlaw(unittest.TestCase):
    def test_best_observed_and_bytes(self):
        d = tmpdir(self)
        fields = ["launch", "route", "size_bytes", "lines_M", "line_bytes", "offered_parallelism", "chains", "rounds",
                  "fanout", "group", "threads", "rep", "warmup", "timing", "device_service_ms", "chain_ms", "hold_ok",
                  "cpu_seconds", "logical_lines_per_s", "rate_interval", "config_check"]
        rows = []
        checks = {}
        for c, rates in ((32, [1e6, 2e6, 3e6]), (64, [5e6, 4e6, 6e6])):
            checks["host/4096/c=%d" % c] = {"ok": True, "chains": c, "rounds": 8, "fanout": 1}
            for v in rates:
                rows.append(dict(launch=len(rows), route="host", size_bytes=4096, lines_M=64, line_bytes=64,
                                 offered_parallelism=c, chains=c, rounds=8, fanout=1, group="", threads="", rep=0,
                                 warmup=0, timing="service", device_service_ms=1, chain_ms=1, hold_ok=1,
                                 cpu_seconds="", logical_lines_per_s=v, rate_interval="gpu", config_check="passed"))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        out = report.throughput_rows(FakeRun(d, {"program": "throughput", "args": {"line_bytes": 64},
                                                 "checks": checks}))
        self.assertEqual([(x["offered_parallelism"], x["median_lines_per_s"], x["best_observed"]) for x in out],
                         [(32, 2e6, False), (64, 5e6, True)])
        self.assertEqual(out[1]["median_logical_bytes_per_s"], 5e6 * 64)
        self.assertEqual(out[1]["note"], report.THROUGHPUT_NOTE)
        rates = report.best_rates(out, [])
        lim = report.limit_rows([{"bundle": "b", "job": "1", "run_id": "c", "mode": "warp", "chains": 2,
                                  "rounds": 2, "fanout": 2, "line_bytes": 64, "k_lines": 1000, "timing": "service",
                                  "median_ms": 0.01}], [], rates)
        self.assertEqual(len(lim), 1)
        self.assertAlmostEqual(lim[0]["rho_H_stand_in_lines_per_s"], 1e8, delta=1e-3)
        self.assertAlmostEqual(lim[0]["rho_over_rho_H"], 5e6 / 1e8, delta=1e-15)

    def test_cpu_route_rates_for_later_bundles(self):
        d = tmpdir(self)
        fields = ["launch", "config_idx", "rep", "warmup", "chains", "rounds", "fanout", "group", "threads", "prefetch",
                  "line_bytes", "lines_M", "k_lines", "nonce_index", "nonce", "seconds", "host_response_ms",
                  "lines_per_s", "answer"]
        rows = []
        for g, secs in ((1, [0.004, 0.002, 0.003]), (8, [0.001, 0.0015, 0.002])):
            for s in secs:
                rows.append(dict(launch=len(rows), config_idx=g, rep=0, warmup=0, chains=64, rounds=8, fanout=1,
                                 group=g, threads=16, prefetch=1, line_bytes=64, lines_M=100, k_lines=512,
                                 nonce_index=len(rows), nonce="0", seconds=s, host_response_ms=s * 1e3,
                                 lines_per_s=1, answer="0"))
        rows.append(dict(rows[0], launch=99, warmup=1, seconds=1e-9))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        r = FakeRun(d, {"program": "cpu_route", "args": {"line_bytes": 64},
                        "cpu_placement": {"scope": "CPU placement whole-server (224 of 224)"}})
        rates = report.cpu_route_rates(r)
        self.assertEqual([(x["group"], x["n"], x["offered_parallelism"]) for x in rates], [(1, 3, 16), (8, 3, 128)])
        self.assertAlmostEqual(rates[0]["rate"], 512 / 0.003, delta=1e-6)
        self.assertAlmostEqual(rates[1]["rate"], 512 / 0.0015, delta=1e-6)
        best = report.best_rates([], [r])[("cpu", 64)]
        self.assertEqual(len(best), 1)
        self.assertAlmostEqual(best[0]["median_lines_per_s"], 512 / 0.0015, delta=1e-6)
        self.assertIn("whole-server (224 of 224)", best[0]["label"])
        self.assertIn(report.THROUGHPUT_NOTE, best[0]["label"])

    def test_costlaw_columns(self):
        det = []
        for p, ratio_, fl in (("0", 1.0, 0.0), ("0.01", 3.0, 0.4)):
            det.append({"line_bytes": 64, "fanout": 8, "timing": "service", "job": "1", "rho_job": "2", "p": p,
                        "ratio_to_p0": ratio_, "reference_mu_over_rho_obs_ms": fl, "median_p0_ms": 0.2,
                        "rho_host_lines_per_s": 3e7})
        fields, rows, key = report.costlaw_table(det)
        self.assertEqual(fields, ["p", "p_percent", "ratio_b64_nu8_service", "reference_ratio_b64_nu8_service",
                                  "additive_no_overlap_illustration_b64_nu8_service"])
        self.assertEqual(rows[1]["ratio_b64_nu8_service"], 3.0)
        self.assertAlmostEqual(rows[1]["reference_ratio_b64_nu8_service"], 2.0, delta=1e-12)
        self.assertAlmostEqual(rows[1]["additive_no_overlap_illustration_b64_nu8_service"], 3.0, delta=1e-12)
        self.assertEqual(rows[1]["p_percent"], 1.0)
        self.assertEqual([k["series"] for k in key], ["b64_nu8_service"])
        self.assertIn("not a prediction of 1T", key[0]["illustration_basis"])
        self.assertIn("model-based reference", key[0]["reference_basis"])
        self.assertIn("device-service time; measured", key[0]["ratio_basis"])


class Parsing(unittest.TestCase):
    def test_smi(self):
        text = ("GPU 00000000:01:00.0\n    Performance State : P0\n    Clocks Event Reasons\n"
                "        Idle                                           : Not Active\n"
                "        SW Power Cap                                   : Active\n"
                "        HW Slowdown                                    : Not Active\n"
                "    Clocks Event Reasons Counters\n"
                "        SW Power Capping                               : 123 us\n")
        rec = {"query": {"out": "index, pstate, clocks.current.sm [MHz], clocks.max.sm [MHz], temperature.gpu\n"
                                "0, P0, 1980 MHz, 1980 MHz, 35\n"},
               "query_extra": {"out": "clocks_event_reasons.active\n0x0000000000000004\n"},
               "q_clock_power_perf": {"out": text}}
        f = report.smi_fields(rec)
        self.assertEqual((f["pstate"], f["sm_mhz"], f["sm_max_mhz"], f["temp_c"]), ("P0", "1980", "1980", "35"))
        self.assertEqual(f["reasons_hex"], "0x0000000000000004")
        self.assertEqual(f["reasons_active"], "SW Power Cap")
        self.assertEqual(f["sw_power_cap_us"], 123)

    def test_overlaps(self):
        self.assertEqual(report.overlaps([(0, 10, "a"), (11, 20, "b")]), [])
        self.assertEqual(report.overlaps([(0, 10, "a"), (10, 20, "b")]), [("a", "b")])

    def test_fnum(self):
        self.assertEqual([report.fnum(x) for x in (None, True, 3, 0.1 + 0.2, float("nan"), "x")],
                         ["", "1", "3", "0.3", "", "x"])


class Import(unittest.TestCase):
    def bundle(self, d, members, good_hash=True):
        p = os.path.join(d, "b.tar.gz")
        with tarfile.open(p, "w:gz") as tf:
            for name, data in members:
                ti = tarfile.TarInfo(name)
                if data is None:
                    ti.type = tarfile.DIRTYPE
                    tf.addfile(ti)
                elif data == "LINK":
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = "/etc/passwd"
                    tf.addfile(ti)
                else:
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
        with open(p, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        with open(p + ".sha256", "w") as f:
            f.write("%s  /somewhere/b.tar.gz\n" % (h if good_hash else "0" * 64))
        return p

    def members(self):
        meta = json.dumps({"program": "chase", "host": {"hostname": "n1", "env": {"SLURM_JOB_ID": "7"}},
                           "code_tree_sha256": "abc", "git": {"commit": "c1"}}).encode()
        pre = report.BUNDLE_PREFIX
        return [(pre, None), (pre + "chase-x-j7/", None), (pre + "chase-x-j7/meta.json", meta),
                (pre + "chase-x-j7/results.csv", b"a,b\r\n1,2\r\n"),
                (pre + "bundles/b/collect-report.txt", b"status: COMPLETE\n")]

    def test_extracts_unchanged_and_records(self):
        d = tmpdir(self)
        p = self.bundle(d, self.members())
        cot = os.path.join(d, "cot.txt")
        with open(cot, "w") as f:
            f.write("7779  someone  job  Unknown\n")
        dest = os.path.join(d, "runs", "r1")
        os.makedirs(os.path.dirname(dest))
        self.assertEqual(report.import_bundle(p, dest, cot), 0)
        with open(os.path.join(dest, "chase-x-j7", "results.csv"), "rb") as f:
            self.assertEqual(f.read(), b"a,b\r\n1,2\r\n")
        with open(dest + ".sha256") as f:
            lines = f.read().splitlines()
        self.assertEqual([x.split("  ")[1] for x in lines],
                         ["bundles/b/collect-report.txt", "chase-x-j7/meta.json", "chase-x-j7/results.csv"])
        self.assertEqual(lines[2].split("  ")[0], hashlib.sha256(b"a,b\r\n1,2\r\n").hexdigest())
        with open(dest + ".provenance.md") as f:
            prov = f.read()
        self.assertIn("7779  someone  job  Unknown", prov)
        self.assertIn("status: COMPLETE", prov)
        with open(p, "rb") as f:
            self.assertIn(hashlib.sha256(f.read()).hexdigest(), prov)
        rows = report.check_rows([], [dest], [], [])
        self.assertEqual([x["result"] for x in rows if x["id"] == "C01"], ["PASS"])
        with open(os.path.join(dest, "chase-x-j7", "results.csv"), "ab") as f:
            f.write(b"3,4\r\n")
        rows = report.check_rows([], [dest], [], [])
        self.assertEqual([x["result"] for x in rows if x["id"] == "C01"], ["FAIL"])

    def test_refusals(self):
        d = tmpdir(self)
        p = self.bundle(d, self.members(), good_hash=False)
        with self.assertRaises(SystemExit):
            report.import_bundle(p, os.path.join(d, "r-hash"))
        self.assertFalse(os.path.exists(os.path.join(d, "r-hash")))
        for bad in ((report.BUNDLE_PREFIX + "../evil", b"x"), ("other/x", b"x"),
                    (report.BUNDLE_PREFIX + "link", "LINK"), ("/abs/x", b"x")):
            sub = tmpdir(self)
            p = self.bundle(sub, self.members() + [bad])
            with self.assertRaises(SystemExit):
                report.import_bundle(p, os.path.join(sub, "r"))
            self.assertFalse(os.path.exists(os.path.join(sub, "r")), bad[0])
        sub = tmpdir(self)
        p = self.bundle(sub, self.members())
        os.makedirs(os.path.join(sub, "exists"))
        with self.assertRaises(SystemExit):
            report.import_bundle(p, os.path.join(sub, "exists"))


class Labels(unittest.TestCase):
    def detect_run(self, d):
        fields = ["launch", "warmup", "p", "mode", "chains", "rounds", "fanout", "line_bytes", "lines_M", "k_lines",
                  "timing", "device_service_ms", "chain_ms", "hold_ok", "host_response_ms", "slow_reads_total"]
        rows = []
        for p, timing, vals in (("0", "service", [1.0, 1.1, 1.2, 1.3]), ("0.01", "service", [1.5, 1.6, 1.7, 1.8]),
                                ("0", "response", [2.0, 2.1, 2.2, 2.3]), ("0.01", "response", [2.6, 2.7, 2.8])):
            for v in vals:
                svc = timing == "service"
                rows.append(dict(launch=len(rows), warmup=0, p=p, mode="warp", chains=2, rounds=5, fanout=100,
                                 line_bytes=64, lines_M=10000, k_lines=1000, timing=timing,
                                 device_service_ms=v if svc else "", chain_ms=v if svc else "",
                                 hold_ok=1 if svc else "", host_response_ms="" if svc else v,
                                 slow_reads_total=0 if p == "0" else 10))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        return FakeRun(d, {"program": "detect", "args": {"line_bytes": 64},
                           "realised_slow_lines": {"0": {"slow_lines": 0}, "0.01": {"slow_lines": 100}}})

    def test_detect_label_columns(self):
        r = self.detect_run(tmpdir(self))
        src = {"bundle": "tpb", "job": "5", "run_id": "tp", "size_bytes": 4096, "median_lines_per_s": 2e4,
               "offered_parallelism": 16, "rate_interval": "x"}
        rows = report.detect_rows(r, {64: [src]})
        self.assertEqual(len(rows), 4)
        for x in rows:
            self.assertEqual(x["p_basis"], report.P_BASIS)
            self.assertIn("mirrored benchmark", x["p_basis"])
            self.assertIn("no GPU memory is freed", x["p_basis"])
            self.assertIn("model-based reference", x["reference_basis"])
            self.assertIn("not 1T's per-answer floor", x["reference_basis"])
            self.assertIn("not fetch rates", x["quotient_basis"])
            self.assertIn("not a calibrated detection probability", x["separation_basis"])
            self.assertEqual((x["rho_bundle"], x["rho_run_id"], x["rho_size_bytes"]), ("tpb", "tp", 4096))
            self.assertTrue(x["rho_note"].startswith("rho_obs: host route, best observed median logical rate"))
        by = {(x["timing"], x["p"]): x for x in rows}
        self.assertIn("excess median device-service time", by[("service", "0.01")]["quotient_basis"])
        self.assertIn("excess median warm host-response time", by[("response", "0.01")]["quotient_basis"])
        self.assertTrue(by[("service", "0.01")]["separation_basis"].startswith(
            "device-service time; 4 runs at this p against the 4 runs at p = 0"))
        self.assertTrue(by[("response", "0.01")]["separation_basis"].startswith(
            "warm host-response time; 3 runs at this p against the 4 runs at p = 0"))
        none = report.detect_rows(r, {})
        self.assertTrue(all(x["reference_mu_over_rho_obs_ms"] is None and x["reference_basis"] is None
                            for x in none))
        self.assertEqual(set(rows[0]), set(report.DET_FIELDS))
        for old in ("floor_ms", "extra_over_floor", "share_below_floor", "k_p_over_extra_lines_per_s",
                    "mu_L_over_extra_lines_per_s"):
            self.assertNotIn(old, report.DET_FIELDS)

    def test_limits_denominator_ratio_basis_and_peer_name(self):
        self.assertEqual(report.ROUTE_NAME["peer"], "peer GPU (NVLink available; fabric not observed)")
        p0 = {"bundle": "b", "job": "7", "run_id": "det", "mode": "warp", "chains": 1024, "rounds": 64, "fanout": 64,
              "line_bytes": 64, "k_lines": 4194304, "timing": "service", "median_ms": 0.218128}
        ch = dict(p0, run_id="ch", chains=16384, fanout=8, k_lines=8388608, timing="response", median_ms=1.5)
        rates = {(route, 64): [{"bundle": "tb", "job": "8", "run_id": "tp-" + route, "size_bytes": 1 << 30,
                                "median_lines_per_s": v, "offered_parallelism": 16, "label": "L"}]
                 for route, v in (("host", 3e7), ("peer", 4e9), ("cpu", 4e8))}
        lim = report.limit_rows([ch], [p0], rates)
        self.assertEqual(len(lim), 6)
        det = [x for x in lim if x["source"] == "detect p=0"]
        self.assertEqual([x["route"] for x in det], ["host (PCIe, GPU loads)",
                                                     "peer GPU (NVLink available; fabric not observed)", "CPU"])
        self.assertEqual(det[0]["denominator"], "detect p=0, 64 B, nu = 64, warp, 1024 chains x 64 rounds: "
                                                "k = 4194304 / median device-service time 0.218128 ms")
        chs = [x for x in lim if x["source"] == "chase"]
        self.assertEqual(chs[0]["denominator"], "chase, 64 B, nu = 8, warp, 16384 chains x 64 rounds: "
                                                "k = 8388608 / median warm host-response time 1.5 ms")
        for x in lim:
            self.assertEqual(x["ratio_basis"], report.RATIO_BASIS)
            self.assertEqual((x["rho_bundle"], x["rho_size_bytes"]), ("tb", 1 << 30))
        self.assertIn("plug-in scale", report.RATIO_BASIS)
        self.assertIn("not an observed detection threshold", report.RATIO_BASIS)
        self.assertIn("not a freed-memory result", report.RATIO_BASIS)

    def test_latency_columns_and_first_time_only_median(self):
        import statistics
        d = tmpdir(self)
        seed, M, W, nw, nr, npc, ovh = 2, 64, 8, 3, 40, 0.5, 36
        dkey = spec.data_key(seed)
        launches, reads, seen, vals, kinds = [], [], set(), [], []
        for launch in range(2):
            nonce = spec.nonce(seed, 500 + launch)
            v, seq = spec.chain_init(nonce, 0), []
            for _ in range(nw + nr):
                a = spec.slot_address(v, 0, M)
                seq.append(a)
                v = spec.mix(v ^ spec.slot_term(spec.line_digest(spec.line_words(dkey, a, W)), 0))
            cyc = []
            for k in range(nw, nw + nr):
                kind = "launch" if seq[k] in seq[:k] else ("earlier" if seq[k] in seen else "first")
                fast = kind != "first" or k % 3 == 0
                cy = 100 if fast else 700
                cyc.append(cy)
                vals.append((cy - ovh) * npc)
                kinds.append(kind)
                reads.append({"launch": launch, "route": "hbm", "size_bytes": M * 64, "rep": launch,
                              "read_idx": k - nw, "cycles": cy, "overhead_cycles": ovh, "ns": "%.2f" % (cy * npc),
                              "ns_net": "%.2f" % ((cy - ovh) * npc)})
            seen.update(seq)
            launches.append({"launch": launch, "route": "hbm", "size_bytes": M * 64, "lines_M": M, "line_bytes": 64,
                             "rep": launch, "nonce_index": 500 + launch, "nonce": "%016x" % nonce, "n_warm": nw,
                             "n_reads": nr, "final": "%016x" % v, "ref_checked": 1, "ref_ok": 1,
                             "clk_cycles": sum(cyc) * 2, "gt_ns": sum(cyc), "overhead_cycles": ovh})
        write_csv(os.path.join(d, "results.csv"), list(reads[0]), reads)
        write_csv(os.path.join(d, "launches.csv"), list(launches[0]), launches)
        r = report.latency_rows(FakeRun(d, {"program": "latency", "args": {"line_bytes": 64, "seed": seed}}))[0]
        fast_first = sum(1 for v, k in zip(vals, kinds) if k == "first" and v < 200)
        fast_rep = sum(1 for v, k in zip(vals, kinds) if k != "first" and v < 200)
        self.assertGreater(fast_first, 0)
        self.assertGreater(fast_rep, 0)
        self.assertEqual(r["median_ns_net_without_all_below_200"], statistics.median([v for v in vals if v >= 200]))
        self.assertEqual(r["median_ns_net_without_first_time_below_200"],
                         statistics.median([v for v, k in zip(vals, kinds) if not (k == "first" and v < 200)]))
        self.assertNotEqual(r["median_ns_net_without_all_below_200"],
                            r["median_ns_net_without_first_time_below_200"])
        self.assertEqual(r["below_200ns_not_repeated"], fast_first)
        self.assertEqual(r["repeats_within_launch_cell_total"], kinds.count("launch"))
        self.assertEqual(r["repeats_of_earlier_launch_cell_total"], kinds.count("earlier"))
        self.assertEqual(r["median_ns_net"], statistics.median(vals))
        self.assertEqual((r["value"], r["launches"]), ("ns_net", 2))
        self.assertIn("ESTIMATE", r["basis"])
        for f in ("min", "p1", "median", "p99", "p99_9", "max"):
            self.assertIn(f + "_ns_net", report.LAT_FIELDS)
            self.assertNotIn(f, report.LAT_FIELDS)

    def test_throughput_bytes_are_logical(self):
        self.assertIn("median_logical_bytes_per_s", report.TP_FIELDS)
        self.assertNotIn("median_bytes_per_s", report.TP_FIELDS)


class Checks(unittest.TestCase):
    def checks(self, runs, env=()):
        return {x["id"]: x for x in report.check_rows(runs, [], list(env), [])}

    def test_c07_counts_csv_and_meta_hold_separately(self):
        d = tmpdir(self)
        a = os.path.join(d, "chase")
        os.makedirs(a)
        rows = [dict(launch=i, warmup=0, timing="service", hold_ok=1) for i in range(3)]
        rows += [dict(launch=3, warmup=1, timing="service", hold_ok=0), dict(launch=4, warmup=0, timing="response",
                                                                              hold_ok="")]
        write_csv(os.path.join(a, "results.csv"), ["launch", "warmup", "timing", "hold_ok"], rows)
        b = os.path.join(d, "selfcheck")
        os.makedirs(b)
        hold = {"service_launches": 78, "hold_failures": 0}
        runs = [FakeRun(a, {"program": "chase"}, run_id="chase"),
                FakeRun(b, {"program": "selfcheck", "hold": hold}, run_id="selfcheck")]
        c = self.checks(runs)
        self.assertEqual(c["C07"]["result"], "PASS")
        self.assertEqual(c["C07"]["detail"], "1 of 4 service launches in results.csv files (measured: 0, warm-up: 1)")
        self.assertIn("in the results.csv files of the chase, detect and throughput runs", c["C07"]["check"])
        self.assertEqual(c["C07b"]["result"], "PASS")
        self.assertEqual(c["C07b"]["detail"], "0 of 78 service launches (selfcheck: 0 of 78); with C07's: 1 of 82")
        hold["hold_failures"] = 2
        self.assertEqual(self.checks(runs)["C07b"]["result"], "FAIL")
        c = self.checks(runs[:1])
        self.assertEqual((c["C07b"]["result"], c["C07b"]["detail"]), ("INFO", "no such run"))

    def test_c09a_temperature_scopes(self):
        def g(role, gpu_role, t0, t1):
            return {"bundle": "b", "host": "n1", "run_id": "r", "role": role, "gpu_role": gpu_role,
                    "gpu_uuid": "GPU-" + gpu_role,
                    "start_temp_c": t0, "end_temp_c": t1, "start_pstate": "P0", "end_pstate": "P0",
                    "start_sm_mhz": "1980", "end_sm_mhz": "1980", "sm_max_mhz": "1980",
                    "start_throttle_reasons_hex": "0x0", "end_throttle_reasons_hex": "0x0",
                    "start_throttle_reasons_active": "none", "end_throttle_reasons_active": "none"}
        env = [g("production", "measuring", "40", "51"), g("production", "peer", "31", "32"),
               g("smoke or unbound", "peer", "30", "30"), g("smoke or unbound", "measuring", "33", "")]
        want = ("all runs, both GPUs 30-51 C; production runs, both GPUs 31-51 C; measuring GPU, all runs 33-51 C; "
                "peer GPU, all runs 30-32 C")
        self.assertEqual(report.temperature_scopes(env), want)
        c = self.checks([], env)["C09a"]
        self.assertEqual(c["result"], "PASS")
        self.assertIn("sampled times, not continuous monitoring", c["check"])
        self.assertIn("temperature at those times: " + want, c["detail"])
        self.assertIn("(measuring GPU, at the sampled launches, all runs)", self.checks([], env)["C09b"]["detail"])

    def test_c10_counts_reserved_indices_and_never_the_check_nonce(self):
        d = tmpdir(self)
        seed = 3
        rows = [{"launch": i, "nonce_index": 100 + i, "nonce": "%016x" % spec.nonce(seed, 100 + i)} for i in range(2)]
        write_csv(os.path.join(d, "results.csv"), ["launch", "nonce_index", "nonce"], rows)
        meta = {"program": "chase", "nonce_range": {"first": 100, "last_usable": 199}, "args": {"seed": seed}}
        c = self.checks([FakeRun(d, meta)])["C10"]
        self.assertEqual(c["result"], "PASS")
        self.assertIn("every launch with a reserved nonce index", c["check"])
        self.assertIn("spec.CHECK_NONCE_INDEX", c["check"])
        self.assertEqual(c["detail"], "1 runs with a range, 2 launches with reserved indices; 0 overlapping pairs")
        rows.append({"launch": 2, "nonce_index": spec.CHECK_NONCE_INDEX,
                     "nonce": "%016x" % spec.nonce(seed, spec.CHECK_NONCE_INDEX)})
        write_csv(os.path.join(d, "results.csv"), ["launch", "nonce_index", "nonce"], rows)
        c = self.checks([FakeRun(d, meta)])["C10"]
        self.assertEqual(c["result"], "FAIL")
        self.assertIn("outside [100, 199]", c["detail"])

    def test_c12_binding_is_a_policy_and_c15_gives_the_cpu_placement(self):
        d = tmpdir(self)
        binder = FakeRun(d, {"program": "latency", "numa": {"program_binds": True, "numa_bound": True,
                                                             "binding_verified": True, "target_node": 1,
                                                             "gpu_numa_node": 1, "allowed_cpus": "56-59"}},
                         run_id="lat")
        cpu = FakeRun(d, {"program": "throughput",
                          "numa": {"program_binds": False, "numa_bound": False, "allowed_cpus": "56-71"},
                          "cpu_placement": {"coverage": "partial", "allowed_cpus": "56-71", "mempolicy": "default",
                                            "mems_allowed_list": "0-1", "region_placement": "first touch"}},
                      run_id="tp-cpu")
        c = self.checks([binder, cpu])
        self.assertEqual(c["C12"]["result"], "PASS")
        self.assertIn("a memory policy; where the pages are was not observed", c["C12"]["check"])
        self.assertEqual(c["C12"]["detail"], "1 binding runs (latency 1); nodes 1; CPU masks of all runs 56-59,56-71")
        self.assertEqual(c["C15"]["result"], "INFO")
        self.assertEqual(c["C15"]["detail"], "tp-cpu: partial; CPUs 56-71; memory not bound; memory policy default; "
                                             "memory nodes 0-1; region: first touch")


class PlotKeying(unittest.TestCase):
    def row(self, **kw):
        x = {"bundle": "20261129-j7825", "job": "7828", "run_id": "detect-20261129T002444-gpu-server-j7828-b64",
             "line_bytes": 64, "fanout": 64, "mode": "warp", "chains": 1024, "rounds": 64, "k_lines": 4194304,
             "timing": "service", "rho_bundle": "20261129-j7825", "rho_job": "7827",
             "rho_run_id": "throughput-20261129T001836-gpu-server-j7827", "rho_size_bytes": 64424509440,
             "rho_at_offered_parallelism": 16384, "rho_host_lines_per_s": 30557210, "p": "0.01",
             "ratio_to_p0": 8.15814568, "reference_mu_over_rho_obs_ms": 1.3695552, "median_p0_ms": 0.218128}
        x.update(kw)
        return x

    def test_two_inputs_sharing_job_numbers_stay_two_series(self):
        a = self.row()
        b = self.row(bundle="later-bundle", run_id="detect-20261206T010203-gpu-server-j7828-b64",
                     rho_bundle="later-bundle", rho_run_id="throughput-20261206T005000-gpu-server-j7827",
                     ratio_to_p0=2.0)
        out1, out2 = report.costlaw_table([a, b]), report.costlaw_table([b, a])
        self.assertEqual(out1, out2)
        fields, rows, key = out1
        self.assertEqual(fields, ["p", "p_percent"] + [c % s for s in ("b64_nu64_service_s1", "b64_nu64_service_s2")
                                                       for c in ("ratio_%s", "reference_ratio_%s",
                                                                 "additive_no_overlap_illustration_%s")])
        self.assertEqual(rows[0]["ratio_b64_nu64_service_s1"], 8.15814568)
        self.assertEqual(rows[0]["ratio_b64_nu64_service_s2"], 2.0)
        self.assertEqual([(k["series"], k["bundle"], k["run_id"]) for k in key],
                         [("b64_nu64_service_s1", a["bundle"], a["run_id"]),
                          ("b64_nu64_service_s2", b["bundle"], b["run_id"])])
        self.assertEqual(report.costlaw_table([a])[0][2], "ratio_b64_nu64_service")

    def test_one_run_two_rate_sources_of_the_same_job(self):
        a = self.row()
        b = self.row(rho_run_id="throughput-20261129T001948-gpu-server-j7827", rho_host_lines_per_s=2e7,
                     reference_mu_over_rho_obs_ms=2.0)
        fields, rows, key = report.costlaw_table([a, b])
        self.assertEqual(len(key), 2)
        self.assertEqual(sorted(k["rho_run_id"] for k in key), sorted([a["rho_run_id"], b["rho_run_id"]]))
        self.assertEqual({rows[0]["reference_ratio_" + k["series"]] for k in key},
                         {1.3695552 / 0.218128, 2.0 / 0.218128})

    def test_the_same_identity_twice_is_refused(self):
        with self.assertRaises(SystemExit):
            report.costlaw_table([self.row(), self.row()])

    def test_runs_directories_with_one_name_are_refused(self):
        d = tmpdir(self)
        for sub in ("x", "y"):
            os.makedirs(os.path.join(d, sub, "runs"))
        out = os.path.join(d, "out")
        with self.assertRaises(SystemExit):
            report.tables([os.path.join(d, "x", "runs"), os.path.join(d, "y", "runs")], out)
        self.assertFalse(os.path.exists(out))

    def test_honest_p0_keeps_each_bundle(self):
        r = {"job": "7828", "run_id": "det", "mode": "warp", "chains": 1, "rounds": 1, "fanout": 8, "line_bytes": 64,
             "k_lines": 8, "timing": "service", "median_ms": 0.1, "p": "0"}
        det = [dict(r, bundle="A"), dict(r, bundle="A", rho_job="other"), dict(r, bundle="B", median_ms=0.2),
               dict(r, bundle="B", p="0.01")]
        self.assertEqual([(x["bundle"], x["median_ms"]) for x in report.honest_p0(det)], [("A", 0.1), ("B", 0.2)])


if __name__ == "__main__":
    unittest.main()
