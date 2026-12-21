import copy
import os
import shutil
import tempfile
import unittest

import helpers
from mcl import report
from test_report_tables import FakeRun, write_csv


def tmpdir(test):
    d = tempfile.mkdtemp(prefix="report-tables-1201-checks-", dir=helpers.build_dir())
    test.addCleanup(shutil.rmtree, d, True)
    return d


def check(rows, cid):
    return [x for x in rows if x["id"] == cid]


class ThroughputNote(unittest.TestCase):
    def test_only_the_winner_of_the_sweep_is_called_fastest(self):
        d = tmpdir(self)
        fields = ["launch", "route", "size_bytes", "lines_M", "line_bytes", "offered_parallelism", "chains", "rounds",
                  "fanout", "group", "threads", "rep", "warmup", "timing", "device_service_ms", "chain_ms", "hold_ok",
                  "cpu_seconds", "logical_lines_per_s", "rate_interval", "config_check"]
        rows, checks = [], {}
        for c, rates in ((32, [1e6, 2e6, 3e6]), (64, [5e6, 4e6, 6e6]), (128, [1e6, 1e6, 1e6])):
            checks["host/4096/c=%d" % c] = {"ok": True, "chains": c, "rounds": 8, "fanout": 1}
            for v in rates:
                rows.append(dict(launch=len(rows), route="host", size_bytes=4096, lines_M=64, line_bytes=64,
                                 offered_parallelism=c, chains=c, rounds=8, fanout=1, group="", threads="", rep=0,
                                 warmup=0, timing="service", device_service_ms=1, chain_ms=1, hold_ok=1,
                                 cpu_seconds="", logical_lines_per_s=v, rate_interval="gpu", config_check="passed"))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        out = report.throughput_rows(FakeRun(d, {"program": "throughput", "args": {"line_bytes": 64},
                                                 "checks": checks}))
        self.assertEqual([(x["offered_parallelism"], x["best_observed"]) for x in out],
                         [(32, False), (64, True), (128, False)])
        win = [x for x in out if x["best_observed"]]
        self.assertEqual([x["note"] for x in win], [report.THROUGHPUT_NOTE])
        self.assertIn("fastest observed", report.THROUGHPUT_NOTE)
        self.assertIn("not an upper bound", report.THROUGHPUT_NOTE)
        for x in out:
            if not x["best_observed"]:
                self.assertEqual(x["note"], report.THROUGHPUT_CELL_NOTE)
        self.assertNotIn("fastest", report.THROUGHPUT_CELL_NOTE)
        self.assertIn("median", report.THROUGHPUT_CELL_NOTE)
        self.assertIn("not an upper bound", report.THROUGHPUT_CELL_NOTE)


class ShareBelowReference(unittest.TestCase):
    def test_it_counts_total_times_not_extra_times(self):
        d = tmpdir(self)
        fields = ["launch", "warmup", "p", "mode", "chains", "rounds", "fanout", "line_bytes", "lines_M", "k_lines",
                  "timing", "device_service_ms", "chain_ms", "hold_ok", "host_response_ms", "slow_reads_total"]
        base, cheat = [1.0, 1.1, 1.2, 1.3], [1.15, 1.25, 1.5, 2.0]
        rows = []
        for p, vals, slow in (("0", base, [0] * 4), ("0.01", cheat, [10, 12, 9, 11])):
            for v, s in zip(vals, slow):
                rows.append(dict(launch=len(rows), warmup=0, p=p, mode="warp", chains=2, rounds=5, fanout=100,
                                 line_bytes=64, lines_M=10000, k_lines=1000, timing="service", device_service_ms=v,
                                 chain_ms=v, hold_ok=1, host_response_ms="", slow_reads_total=s))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        meta = {"program": "detect", "args": {"line_bytes": 64},
                "realised_slow_lines": {"0": {"slow_lines": 0}, "0.01": {"slow_lines": 100}}}
        mu = 100 * (1 - (1 - 1 / 10000.0) ** 1000)
        rho = mu / 0.4 * 1e3
        src = {"median_lines_per_s": rho, "job": "5", "run_id": "tp", "offered_parallelism": 16, "rate_interval": "x",
               "bundle": "b"}
        r = [x for x in report.detect_rows(FakeRun(d, meta), {64: [src]}) if x["p"] == "0.01"][0]
        self.assertAlmostEqual(r["reference_mu_over_rho_obs_ms"], 0.4, delta=1e-9)
        med0 = r["median_p0_ms"]
        by_extra = sum(1 for v in cheat if v - med0 < 0.4) / 4.0
        by_total = sum(1 for v in cheat if v < 0.4) / 4.0
        self.assertEqual((by_total, by_extra), (0.0, 0.75))
        self.assertEqual(r["share_below_reference"], by_total)


NUMA_BOUND = {"allowed_cpus": "0-51,56-107,112-163,168-219", "allowed_cpu_count": 208,
              "allowed_cpus_now": "0-51,112-163", "mempolicy_now": "bind:0", "binding_verified": True,
              "numa_bound": True, "mode": "near", "target_node": 0, "gpu_numa_node": 0}
NUMA_PLAIN = {"allowed_cpus": "56-59,168-171", "allowed_cpu_count": 8, "allowed_cpus_now": "56-59,168-171",
              "mempolicy_now": "bind:1", "binding_verified": True, "numa_bound": True, "mode": "near",
              "target_node": 1, "gpu_numa_node": 1}


class EffectiveCpuMask(unittest.TestCase):
    def run_with(self, numa, name):
        d = tmpdir(self)
        return FakeRun(os.path.join(d, name), {"program": "latency", "numa": numa, "args": {}}, run_id=name)

    def test_the_mask_in_force_at_the_measurement_is_the_mask_and_the_count(self):
        self.assertEqual(report.effective_cpus(NUMA_BOUND), ("0-51,112-163", 104))
        self.assertEqual(report.effective_cpus(NUMA_PLAIN), ("56-59,168-171", 8))
        self.assertEqual(report.effective_cpus({"allowed_cpus": "0-3", "allowed_cpu_count": 4}), ("0-3", 4))
        self.assertEqual(report.effective_cpus({}), (None, None))

    def test_environment_rows_report_the_effective_mask_and_keep_the_allocated_one_apart(self):
        (row,) = report.environment_rows([self.run_with(NUMA_BOUND, "lat")])
        self.assertEqual((row["cpu_mask"], row["cpu_count"]), ("0-51,112-163", 104))
        self.assertEqual((row["cpu_mask_before_bind"], row["cpu_count_before_bind"]),
                         ("0-51,56-107,112-163,168-219", 208))
        self.assertEqual((row["mempolicy"], row["numa_bound"]), ("bind:0", True))

    def test_the_two_columns_exist_only_when_some_run_re_bound(self):
        rebound = report.environment_rows([self.run_with(NUMA_BOUND, "a"), self.run_with(NUMA_PLAIN, "b")])
        self.assertEqual(report.env_fields(rebound),
                         report.ENV_FIELDS[:report.ENV_FIELDS.index("cpu_count") + 1] + report.ENV_BIND_FIELDS
                         + report.ENV_FIELDS[report.ENV_FIELDS.index("cpu_count") + 1:])
        same = report.environment_rows([self.run_with(NUMA_PLAIN, "b")])
        self.assertEqual(report.env_fields(same), report.ENV_FIELDS)

    def test_c12_names_the_effective_masks_and_the_allocated_one_where_they_differ(self):
        a, b = self.run_with(NUMA_BOUND, "a"), self.run_with(NUMA_PLAIN, "b")
        for r in (a, b):
            r.meta["numa"]["program_binds"] = True
        c = check(report.check_rows([a, b], [], [], []), "C12")[0]
        self.assertEqual(c["result"], "PASS")
        self.assertIn("CPU masks of all runs 0-51,112-163,56-59,168-171;", c["detail"])
        self.assertIn("allocated to the jobs before the bind: 0-51,56-107,112-163,168-219,56-59,168-171", c["detail"])
        c = check(report.check_rows([b], [], [], []), "C12")[0]
        self.assertNotIn("allocated", c["detail"])


class CrossBundleLabel(unittest.TestCase):
    def test_note(self):
        self.assertIsNone(report.cross_bundle_note("a", "a"))
        self.assertIsNone(report.cross_bundle_note("a", None))
        n = report.cross_bundle_note("day1", "day2")
        self.assertIn("CROSS-BUNDLE", n)
        self.assertIn("timed run is of bundle day1", n)
        self.assertIn("reference rate of bundle day2", n)
        self.assertIn("select bundle = rho_bundle", n)

    def detect_run(self, d):
        fields = ["launch", "warmup", "p", "mode", "chains", "rounds", "fanout", "line_bytes", "lines_M", "k_lines",
                  "timing", "device_service_ms", "chain_ms", "hold_ok", "host_response_ms", "slow_reads_total"]
        rows = []
        for p, vals in (("0", [1.0, 1.1]), ("0.01", [1.5, 1.6])):
            for v in vals:
                rows.append(dict(launch=len(rows), warmup=0, p=p, mode="warp", chains=2, rounds=5, fanout=100,
                                 line_bytes=64, lines_M=10000, k_lines=1000, timing="service", device_service_ms=v,
                                 chain_ms=v, hold_ok=1, host_response_ms="", slow_reads_total=10))
        write_csv(os.path.join(d, "results.csv"), fields, rows)
        meta = {"program": "detect", "args": {"line_bytes": 64},
                "realised_slow_lines": {"0": {"slow_lines": 0}, "0.01": {"slow_lines": 100}}}
        return FakeRun(d, meta)

    def test_detect_rows_label_a_rate_of_another_bundle_and_only_that(self):
        d = tmpdir(self)
        run = self.detect_run(d)
        src = lambda b: {"median_lines_per_s": 2e4, "job": "5", "run_id": "tp", "offered_parallelism": 16,
                         "rate_interval": "x", "bundle": b}
        own = [x for x in report.detect_rows(run, {64: [src("b")]}) if x["p"] == "0.01"][0]
        other = [x for x in report.detect_rows(run, {64: [src("c")]}) if x["p"] == "0.01"][0]
        self.assertNotIn("CROSS-BUNDLE", own["rho_note"])
        self.assertIn("CROSS-BUNDLE pairing: the timed run is of bundle b, the reference rate of bundle c",
                      other["rho_note"])
        self.assertEqual((own["rho_bundle"], other["rho_bundle"]), ("b", "c"))
        brw = [x for x in report.detect_rows(run, {64: [dict(src("c"), borrowed="BORROWED from c")]}, route="peer")
               if x["p"] == "0.01"][0]
        self.assertIn("BORROWED from c", brw["rho_note"])
        self.assertNotIn("CROSS-BUNDLE", brw["rho_note"])

    def test_limits_and_series_are_labelled_too(self):
        d = tmpdir(self)
        run = self.detect_run(d)
        rate = lambda b: {"bundle": b, "job": "5", "run_id": "tp", "size_bytes": 1, "median_lines_per_s": 2e4,
                          "offered_parallelism": 16, "label": "L", "rate_interval": "x"}
        hon = {"bundle": "b", "job": "1", "run_id": "c", "mode": "warp", "chains": 2, "rounds": 2, "fanout": 2,
               "line_bytes": 64, "k_lines": 1000, "timing": "service", "median_ms": 1.0}
        lim = report.limit_rows([], [hon], {("host", 64): [rate("b"), rate("c")]})
        self.assertEqual({x["rho_bundle"]: x["rho_label"] for x in lim},
                         {"b": "L", "c": "L; " + report.cross_bundle_note("b", "c")})
        det = []
        for rho_b in ("b", "c"):
            for x in report.detect_rows(run, {64: [dict(rate(rho_b), median_lines_per_s=2e4)]}):
                det.append(x)
        fields, rows, key = report.costlaw_table(det)
        basis = {k["rho_bundle"]: k["reference_basis"] for k in key}
        self.assertNotIn("CROSS-BUNDLE", basis["b"])
        self.assertIn("CROSS-BUNDLE pairing: the timed run is of bundle b, the reference rate of bundle c", basis["c"])


def peer_record(path, host, meas, peers, name):
    gpus = [{"device_index": 0, "uuid": meas}] if meas else []
    gpus += [{"device_index": 1 + i, "uuid": u} for i, u in enumerate(peers)]
    d = os.path.join(path, name)
    os.makedirs(d, exist_ok=True)
    meta = {"program": "detect", "args": {"device": 0}, "gpus": gpus, "start_time": "t"}
    if host:
        meta["host"] = {"hostname": host}
    return report.Run("b-" + name, path, name, meta)


class C20MissingIdentity(unittest.TestCase):
    def runs(self, **kw):
        d = tmpdir(self)
        a = peer_record(d, kw.get("ha", "n1"), kw.get("ma", "GPU-m"), kw.get("pa", ["GPU-p"]), "a")
        b = peer_record(d, kw.get("hb", "n1"), kw.get("mb", "GPU-m"), kw.get("pb", ["GPU-p"]), "b")
        a.problems = b.problems = []
        return a, b

    def test_complete_equal_identities_are_the_same(self):
        a, b = self.runs()
        self.assertEqual(report.pair_identity(a, b), ("SAME", "SAME", "SAME"))

    def test_two_records_without_peer_and_node_are_not_the_same(self):
        a, b = self.runs(ha=None, hb=None, pa=[], pb=[])
        self.assertEqual(report.pair_identity(a, b), ("UNKNOWN", "SAME", "UNKNOWN"))
        note = report.borrowed_note([a, b], b, {"bundle": a.bundle, "job": "1", "run_id": "a"})
        self.assertIn("node UNKNOWN, measuring GPU SAME, peer GPU UNKNOWN", note)
        self.assertNotIn("node SAME", note)
        self.assertNotIn("peer GPU SAME", note)
        c = report.peer_reference_check([a, b], [(b, {"bundle": a.bundle, "job": "1", "run_id": "a"})])
        self.assertEqual(c["result"], "FAIL")
        self.assertIn("NOT VERIFIED", c["detail"])

    def test_each_missing_identity_alone_is_unknown(self):
        for kw, want in (({"ha": ""}, ("UNKNOWN", "SAME", "SAME")),
                         ({"mb": None}, ("SAME", "UNKNOWN", "SAME")),
                         ({"pa": [None]}, ("SAME", "SAME", "UNKNOWN")),
                         ({"pb": ["GPU-m"]}, ("SAME", "SAME", "UNKNOWN"))):
            a, b = self.runs(**kw)
            self.assertEqual(report.pair_identity(a, b), want, kw)

    def test_differing_identities_are_different(self):
        a, b = self.runs(hb="n2", mb="GPU-x", pb=["GPU-y"])
        self.assertEqual(report.pair_identity(a, b), ("DIFFERENT", "DIFFERENT", "DIFFERENT"))
        c = report.peer_reference_check([a, b], [(b, {"bundle": a.bundle, "job": "1", "run_id": "a"})])
        self.assertEqual(c["result"], "FAIL")
        self.assertIn("NOT the same node or GPUs", c["detail"])

    def test_the_real_pairings_still_pass(self):
        a, b = self.runs()
        c = report.peer_reference_check([a, b], [(b, {"bundle": a.bundle, "job": "1", "run_id": "a"})])
        self.assertEqual(c["result"], "PASS")
        self.assertTrue(c["detail"].endswith("a: same node, measuring GPU and peer GPU"), c["detail"])


class C11cScope(unittest.TestCase):
    def test_no_tabulated_latency_is_not_a_pass(self):
        c = check(report.check_rows([], [], [], []), "C11c")[0]
        self.assertEqual(c["result"], "INFO")
        self.assertIn("not applicable: 0 cells, 0 launches", c["detail"])
        self.assertIn("not tabulated and were not replayed", c["detail"])

    def test_tabulated_latency_is_checked_as_before(self):
        ok = {"run_id": "r", "route": "hbm", "size_bytes": 1, "launches": 6, "reference_finals_equal": True}
        c = check(report.check_rows([], [], [], [ok]), "C11c")[0]
        self.assertEqual((c["result"], c["detail"]), ("PASS", "1 cells, 6 launches"))
        c = check(report.check_rows([], [], [], [dict(ok, reference_finals_equal=False)]), "C11c")[0]
        self.assertEqual((c["result"], c["detail"]), ("FAIL", "1 cells, 6 launches: r hbm 1"))


class GateItems(unittest.TestCase):
    def test_programs_without_a_gate_need_no_items(self):
        r = report.Run("p", "/x", "chase-1", {"program": "chase", "code_tree_sha256": "t"})
        self.assertEqual(report.run_gate_problems([r], {"binding": {"code_tree_sha256": "t"}, "items": []}), [])


class RecheckCompares(unittest.TestCase):
    def test_gate_fields_are_compared(self):
        rep = {"format": 4, "job": "1", "items": [{"kind": "run/detect_peer", "what": "w", "result": "PASS",
                                                    "required": False, "gates": ["detect_peer"]}],
               "optional_steps": {"detect_peer_run": True}}
        self.assertEqual(report.smoke_report_diffs(rep, copy.deepcopy(rep)), [])
        rec = copy.deepcopy(rep)
        rec["optional_steps"]["detect_peer_run"] = False
        self.assertEqual(report.smoke_report_diffs(rep, rec), ["optional_steps"])
        rec = copy.deepcopy(rep)
        rec["items"][0]["gates"] = []
        self.assertEqual(report.smoke_report_diffs(rep, rec), ["items (kind, what, result, required, gates)"])
        rec = copy.deepcopy(rep)
        rec["items"][0]["detail"] = "free text differs"
        rec["made_on"] = "another host"
        self.assertEqual(report.smoke_report_diffs(rep, rec), [])


if __name__ == "__main__":
    unittest.main()
