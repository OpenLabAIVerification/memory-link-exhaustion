"""Tests of the analysis modules on small hand-made records.

Run from the repository root: python3 -m unittest discover -s analysis
"""
import gzip
import os
import shutil
import tempfile
import unittest

import launches
import link_stream
import outside
import records


def svc(p, ms, mode="warp", hold="1", warmup="0"):
    return {"p": p, "timing": "service", "device_service_ms": str(ms), "chain_ms": str(ms), "hold_ok": hold,
            "warmup": warmup, "mode": mode, "host_response_ms": ""}


def rsp(p, ms, mode="batched", ok="1", warmup="0"):
    return {"p": p, "timing": "response", "host_response_ms": str(ms), "device_service_ms": "", "chain_ms": "",
            "hold_ok": "", "warmup": warmup, "mode": mode, "answer_ok": ok}


class Statistics(unittest.TestCase):
    def test_median_of_an_even_count_is_the_mean_of_the_two_middle_values(self):
        self.assertEqual(records.median([4.0, 1.0, 3.0, 2.0]), 2.5)
        self.assertEqual(records.median([0.218, 0.219]), (0.218 + 0.219) / 2)

    def test_median_of_an_odd_count_is_the_middle_value(self):
        self.assertEqual(records.median([5.0, 1.0, 3.0]), 3.0)

    def test_quantile_interpolates_at_q_times_n_minus_one(self):
        v = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertEqual(records.quantile(v, 0.0), 10.0)
        self.assertEqual(records.quantile(v, 0.25), 20.0)
        self.assertAlmostEqual(records.quantile(v, 0.1), 14.0)
        self.assertEqual(records.quantile(v, 1.0), 50.0)

    def test_detection_rule_needs_every_answer_slower_than_every_honest_answer(self):
        self.assertTrue(records.separated([3.0, 4.0], [1.0, 2.9]))
        self.assertFalse(records.separated([3.0, 4.0], [1.0, 3.0]), "a tie is not slower")
        self.assertFalse(records.separated([2.0, 9.0], [1.0, 2.5]), "one fast answer is enough to miss")


class Launches(unittest.TestCase):
    def rows(self):
        out = [svc("0", x) for x in (0.20, 0.21, 0.22)]
        out += [svc("0.001", x) for x in (0.215, 0.30, 0.31)]   # one answer below the slowest honest answer
        out += [svc("0.003", x) for x in (0.23, 0.40, 0.41)]
        out += [svc("0.01", x) for x in (0.50, 0.60, 0.70)]
        out.append(svc("0.003", 0.01, hold="0"))                 # hold missed: not counted
        out.append(svc("0.003", 0.01, warmup="1"))               # warm-up: not counted
        return out

    def test_only_counted_launches_enter_a_cell(self):
        self.assertEqual(sorted(launches.cell(self.rows(), "0.003", "service")), [0.23, 0.40, 0.41])

    def test_first_detected_share(self):
        self.assertEqual(launches.first_detected(self.rows(), "service"), "0.003")
        self.assertEqual(launches.detected_shares(self.rows(), "service"), ["0.003", "0.01"])

    def test_batched_answers_must_match_the_reference(self):
        rows = [rsp("0", 1.0), rsp("0", 1.1), rsp("0.01", 2.0), rsp("0.01", 0.5, ok="0")]
        self.assertEqual(launches.cell(rows, "0.01", "response", "batched", batched=True), [2.0])
        self.assertEqual(launches.first_detected(rows, "response", "batched", batched=True), "0.01")

    def test_best_rate_is_the_largest_configuration_median(self):
        checks = {"host/64/c=16": {"ok": True, "chains": 16, "rounds": 1, "fanout": 1},
                  "host/64/c=32": {"ok": True, "chains": 32, "rounds": 1, "fanout": 1}}
        base = {"route": "host", "size_bytes": "64", "line_bytes": "64", "group": "", "fanout": "1", "rounds": "1",
                "rate_interval": "x", "warmup": "0", "config_check": "passed", "timing": "service", "hold_ok": "1",
                "device_service_ms": "1", "chain_ms": "1"}
        rows = []
        for chains, rates in (("16", (5, 6, 7, 100)), ("32", (8, 9, 10))):
            for i, r in enumerate(rates):
                row = dict(base, chains=chains, offered_parallelism=chains, logical_lines_per_s=str(r))
                if r == 100:
                    row["warmup"] = "1"
                rows.append(row)
        rate, key, n = launches.best_rate({"checks": checks}, rows, "host")
        self.assertEqual((rate, key[4], n), (9.0, "32", 3))
        checks["host/64/c=32"]["ok"] = False
        self.assertEqual(launches.best_rate({"checks": checks}, rows, "host")[0], 6.0)


class GroupRule(unittest.TestCase):
    def block(self, b, p, values, t0):
        return {"block": b, "p": p, "t0": t0, "values": values}

    def test_group_medians_of_ten(self):
        v = list(range(1, 21))
        self.assertEqual(outside.group_medians(v, 10), [5.5, 15.5])
        with self.assertRaises(ValueError):
            outside.group_medians(list(range(15)), 10)

    def test_caught_when_every_group_median_exceeds_the_largest_honest_group_median(self):
        honest = [self.block(0, "0", [1.0] * 9 + [9.0], 0), self.block(1, "0", [1.0, 2.0] * 5, 1)]
        # honest group medians with k = 5: block 0 gives 1 and 1, block 1 gives 1 and 2; the threshold is 2
        slow = [self.block(2, "0.01", [3.0] * 10, 2), self.block(3, "0.03", [3.0] * 5 + [1.5] * 5, 3)]
        ev = outside.evaluate(honest + slow, 5)
        self.assertEqual(ev["threshold"], 2.0)
        self.assertEqual(ev["per_p"]["0.01"]["caught"], 2)
        self.assertEqual(ev["per_p"]["0.03"]["caught"], 1)
        self.assertEqual(ev["first_all_caught"], "0.01")
        self.assertEqual(ev["per_p"]["0.03"]["min"], 1.5)

    def test_a_tie_with_the_honest_maximum_is_not_caught(self):
        ev = outside.evaluate([self.block(0, "0", [2.0] * 10, 0), self.block(1, "0.1", [2.0] * 10, 1)], 10)
        self.assertEqual(ev["per_p"]["0.1"]["caught"], 0)
        self.assertIsNone(ev["first_all_caught"])


class Stretches(unittest.TestCase):
    def test_at_least_ten_delayed_answers_with_at_most_five_others_between(self):
        seqs = list(range(40))
        delayed = [False] * 40
        for k in list(range(2, 7)) + list(range(12, 17)):      # two runs of 5, five others between them
            delayed[k] = True
        self.assertEqual(outside.find_stretches(seqs, delayed), [(2, 16, 10)])
        delayed[12] = False                                      # 9 delayed answers: no stretch
        self.assertEqual(outside.find_stretches(seqs, delayed), [])

    def test_six_others_between_split_the_cluster(self):
        seqs = list(range(40))
        delayed = [False] * 40
        for k in list(range(0, 10)) + list(range(16, 26)):
            delayed[k] = True
        self.assertEqual(outside.find_stretches(seqs, delayed), [(0, 9, 10), (16, 25, 10)])

    def test_a_missing_seq_counts_as_another_answer(self):
        seqs = list(range(10)) + list(range(16, 26))             # seq 10-15 missing
        delayed = [True] * 20
        self.assertEqual(outside.find_stretches(seqs, delayed), [(0, 9, 10), (10, 19, 10)])


class Join(unittest.TestCase):
    def test_times_from_both_clocks(self):
        aud = [{"seq": "1", "block": "0", "p": "0", "nonce": "a", "answer": "x", "t_send_ns": "1000",
                "t_recv_ns": "5000"}]
        job = [{"seq": "1", "block": "0", "p": "0", "nonce": "a", "answer": "x", "t_recv_ns": "100",
                "t_sent_ns": "600", "gpu_span_ms": "0.4"}]
        r = outside.join(job, aud)[0]
        self.assertEqual((r["arrival_ns"], r["residence_ns"], r["net_ns"]), (4000, 500, 3500))
        job[0]["answer"] = "y"
        with self.assertRaises(ValueError):
            outside.join(job, aud)


class LinkStream(unittest.TestCase):
    def test_delivered_rate_pools_the_launch_periods_of_the_mode(self):
        stream = [{"publish_ns": str(t), "bytes": "100"} for t in (10, 20, 30, 40, 50, 60)]
        blocks = [{"mode": "honest", "ready_ns": "5", "launches_end_ns": "35", "end_ns": "45"},
                  {"mode": "honest", "ready_ns": "45", "launches_end_ns": "65", "end_ns": "70"},
                  {"mode": "nostream", "ready_ns": "0", "launches_end_ns": "70", "end_ns": "70"}]
        # honest: chunks published at 10, 20, 30 (block 1) and 50, 60 (block 2) over 30 + 20 ns
        self.assertEqual(link_stream.delivered_rate(stream, blocks, "honest"), 500 * 1e9 / 50)

    def test_answers_with_a_skipped_chunk_readable(self):
        def lp(mode, ms, seen, valid="1"):
            return dict(svc("", ms, mode=mode), fanout="64", valid=valid, readable_withheld=str(seen))
        rows = [lp("honest", 1.0, 0), lp("honest", 1.2, 0), lp("withhold:0.01", 1.1, 0), lp("withhold:0.01", 1.5, 2),
                lp("withhold:0.01", 1.6, 1), lp("withhold:0.01", 9.0, 1, valid="0")]
        s = link_stream.summary(rows, 64, "withhold:0.01")
        self.assertEqual((s["n"], s["n_withheld_in_view"], s["above_honest_max_withheld_in_view"],
                          s["above_honest_max_nothing_in_view"]), (3, 2, 2, 0))
        self.assertEqual(s["median_withheld_in_view"], 1.55)

    def test_bulk_rate_is_the_best_configuration_median(self):
        def bulk(nbytes, streams, ms, verified="1"):
            return {"kind": "bulk", "direction": "h2d", "warmup": "0", "verified": verified, "bytes": str(nbytes),
                    "streams": str(streams), "event_ms": str(ms), "host_ns": "1"}
        rows = [bulk(1000, 1, 1.0), bulk(1000, 1, 2.0), bulk(1000, 1, 4.0), bulk(2000, 1, 1.0, verified="0")]
        self.assertEqual(link_stream.bulk_rate(rows)[0], 1000 / 2e-3)


class Scripts(unittest.TestCase):
    def test_the_three_scripts_write_into_one_existing_folder(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "out")
            os.makedirs(out)
            for mod in (outside, launches, link_stream):
                mod.main([mod.__name__ + ".py", out])
            self.assertEqual(sorted(os.listdir(out)),
                             ["detect.csv", "groups.csv", "link_stream.csv", "stretches.csv"])
            for name in os.listdir(out):
                self.assertGreater(os.path.getsize(os.path.join(out, name)), 0, name)
        finally:
            shutil.rmtree(tmp)


class Reading(unittest.TestCase):
    def test_a_compressed_csv_is_read_under_its_plain_name(self):
        tmp = tempfile.mkdtemp()
        try:
            with gzip.open(os.path.join(tmp, "results.csv.gz"), "wb") as f:
                f.write(b"a,b\r\n1,2\r\n")
            self.assertEqual(records.read_rows(os.path.join(tmp, "results.csv")), [{"a": "1", "b": "2"}])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
