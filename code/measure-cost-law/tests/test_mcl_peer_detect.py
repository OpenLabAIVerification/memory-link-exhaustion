import csv
import json
import os
import unittest

import helpers
from test_gpu_paths import CAMPAIGN_ENV, FakeGpuBase, load, py

HOST_ROUTE_FIELDS = ["launch", "rep", "warmup", "order_pos", "p", "thr", "mode", "chains", "rounds", "fanout",
                 "line_bytes", "lines_M", "k_lines", "nonce_index", "nonce", "timing", "device_service_ms",
                 "chain_ms", "hold_ok", "enqueue_us", "held_us", "host_response_ms", "slow_reads_total",
                 "slow_reads_max_chain", "slow_frac_reads", "answer", "t_unix_ns", "sm_mhz_before", "mem_mhz_before",
                 "temp_c_before", "power_w_before", "clock_reasons_before", "sm_mhz_after", "mem_mhz_after",
                 "temp_c_after", "power_w_after", "clock_reasons_after"]
HOST_ROUTE_PLAN_KEYS = {"region", "host_pinned_bytes_max", "p", "thresholds", "timings", "placement_seed", "place_key",
                    "chains", "rounds", "fanout", "mode", "k_lines", "reps", "warmup", "launches", "seed"}

DETECT = ["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8",
          "--p", "0,0.3", "--reps", "2", "--warmup", "1"]
PEER = DETECT + ["--slow-route", "peer"]


def run_one(test, argv, out, **kw):
    p = py(argv, out, **kw)
    return p


class TestHostRouteIsTheEarlierRuns(FakeGpuBase):
    def test_default_and_explicit_host_are_the_same_run(self):
        a, b = self.out + "-a", self.out + "-b"
        self.ok(py(DETECT, a))
        self.ok(py(DETECT + ["--slow-route", "host"], b))
        (da,), (db,) = self.runs(a), self.runs(b)
        ma, ra = load(da)
        mb, rb = load(db)
        self.assertEqual(list(ra[0]), HOST_ROUTE_FIELDS)
        self.assertEqual(list(rb[0]), HOST_ROUTE_FIELDS)
        self.assertEqual(set(ma["plan"]), HOST_ROUTE_PLAN_KEYS)
        self.assertEqual(ma["plan"], mb["plan"])
        self.assertEqual(ma["plan"]["host_pinned_bytes_max"], 64 * 1024)
        self.assertEqual(ma["plan"]["region"]["host_mirror_bytes"], 64 * 1024)
        self.assertNotIn("slow_route", ma)
        self.assertEqual([r["route"] for r in ma["regions"]], ["hbm", "host"])
        self.assertEqual(len(ma["gpus"]), 1)
        drop = ("t_unix_ns", "device_service_ms", "chain_ms", "enqueue_us", "held_us", "host_response_ms")
        self.assertEqual([{k: v for k, v in r.items() if k not in drop} for r in ra],
                         [{k: v for k, v in r.items() if k not in drop} for r in rb])
        self.assertEqual({x: y for x, y in ma["args"].items() if x != "out_root"},
                         {x: y for x, y in mb["args"].items() if x != "out_root"})
        self.assertEqual(ma["args"]["slow_route"], "host")
        self.assertEqual(ma["args"]["peer_device"], 1)
        self.assertEqual(ma["checks_status"], "passed")


class TestPeerRoute(FakeGpuBase):
    def setUp(self):
        FakeGpuBase.setUp(self)
        self.log = os.path.join(helpers.build_dir(), "devlog-%s.json" % self._testMethodName)
        if os.path.exists(self.log):
            os.remove(self.log)

    def run_peer(self, extra=(), env=None):
        e = {"FAKE_DEVICE_LOG": self.log, "FAKE_DEVICE_STRICT": "1"}
        e.update(env or {})
        return py(PEER + list(extra), self.out, extra_env=e)

    def test_peer_run_records_and_measures(self):
        p = self.run_peer()
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["checks_ok"])
        self.assertEqual(meta["plan"]["slow_route"], "peer")
        self.assertEqual(meta["plan"]["host_pinned_bytes_max"], 0)
        self.assertEqual(meta["plan"]["region"]["host_mirror_bytes"], 0)
        self.assertEqual(meta["plan"]["region"]["peer_mirror_bytes"], 64 * 1024)
        self.assertEqual([r["route"] for r in meta["regions"]], ["hbm", "peer"])
        peer = meta["regions"][1]
        self.assertEqual(peer["peer_device"], 1)
        self.assertEqual(peer["filled_by_device"], 1)
        self.assertNotIn("pinned_bytes", peer)
        self.assertNotIn("host_pointer", peer)
        sr = meta["slow_route"]
        self.assertEqual(sr["route"], "peer")
        self.assertEqual({g["device_index"] for g in meta["gpus"]}, {0, 1})
        self.assertEqual(sr["measuring_uuid"], meta["gpus"][0]["uuid"])
        self.assertEqual(sr["peer_uuid"], meta["gpus"][1]["uuid"])
        self.assertNotEqual(sr["measuring_uuid"], sr["peer_uuid"])
        self.assertIsNotNone(sr["path_between"])
        self.assertEqual(sr["path_between"], meta["node_gpu_facts"]["topo_path"])
        self.assertTrue(sr["peer_access_enabled_before_any_launch"])
        self.assertFalse(sr["host_mirror_allocated"])
        self.assertIn("best case", sr["peer_gpu_otherwise_idle"]["claim_under_test"])
        self.assertNotIn("claim", sr["peer_gpu_otherwise_idle"])
        for key in ("observed_at", "scope", "this_process_pid", "state", "best_case_supported"):
            self.assertIn(key, sr["peer_gpu_otherwise_idle"])
        self.assertIn("compute_apps_before_allocation", sr["peer_gpu_otherwise_idle"])
        self.assertTrue(all(v.get("live") in (0, None) for v in meta["pinned_host_memory"].values()))
        self.assertEqual(len(rows), 2 * 2 * 3)
        for r in rows:
            self.assertEqual(r["slow_route"], "peer")
            for c in ("peer_sm_mhz_before", "peer_sm_mhz_after", "peer_temp_c_before", "peer_power_w_after",
                      "peer_clock_reasons_before", "peer_clock_reasons_after"):
                self.assertIn(c, r)
        self.assertTrue(meta["slow_route"]["peer_access_enabled_before_any_launch"])
        from mcl import spec
        for r in rows:
            ans, _ = spec.challenge(1, 1024, 8, spec.nonce(1, int(r["nonce_index"])), 3, 2, 8)
            self.assertEqual(r["answer"], "%016x" % ans)
        for k, c in meta["checks"].items():
            if k.startswith("answer"):
                self.assertTrue(c)
            else:
                self.assertTrue(c["ok"], k)
        by_p = {}
        for r in rows:
            by_p.setdefault(r["p"], []).append(int(r["slow_reads_total"]))
        self.assertTrue(all(x == 0 for x in by_p["0"]))
        self.assertTrue(all(x > 0 for x in by_p["0.3"]))

    def test_peer_access_enabled_before_any_launch_and_no_host_alloc(self):
        self.ok(self.run_peer())
        with open(self.log) as f:
            calls = [json.loads(x)["call"] for x in f if x.strip()]
        self.assertEqual(calls.count("hostAlloc"), 1)
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertEqual(meta["pinned_host_memory"]["0"]["allocated"], meta["pinned_host_memory"]["0"]["freed"])

    def test_the_slow_pointer_is_the_peer_regions(self):
        slow_log = os.path.join(helpers.build_dir(), "slowlog-%s.json" % self._testMethodName)
        if os.path.exists(slow_log):
            os.remove(slow_log)
        self.ok(self.run_peer(env={"FAKE_SLOW_LOG": slow_log}))
        with open(slow_log) as f:
            ev = [json.loads(x) for x in f if x.strip()]
        self.assertGreater(len(ev), 12)
        for e in ev:
            self.assertEqual((e["slow_kind"], e["slow_device"]), ("device", 1))
            self.assertEqual((e["region_kind"], e["region_device"], e["current"]), ("device", 0, 0))
        slow_log2 = slow_log + ".host"
        if os.path.exists(slow_log2):
            os.remove(slow_log2)
        self.ok(py(DETECT, self.out + "-h", extra_env={"FAKE_SLOW_LOG": slow_log2}))
        with open(slow_log2) as f:
            ev = [json.loads(x) for x in f if x.strip()]
        self.assertTrue(ev and all(e["slow_kind"] == "host" for e in ev))

    def test_missing_peer_is_job_wide_not_measured_and_no_fallback(self):
        p = self.run_peer(env={"FAKE_N_DEVICES": "1"})
        self.assertEqual(p.returncode, 10, p.stderr[-800:])
        self.assertIn("NOT MEASURED", p.stderr)
        self.assertIn("peer device 1 not visible", p.stderr)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "not_measured")
        self.assertEqual(rows, [])
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
        self.assertEqual(meta["stopped_before_measuring"]["exit_status"], 10)
        self.assertEqual(meta["stopped_before_measuring"]["slow_route"], "peer")
        self.assertNotIn("regions", meta)

    def test_peer_device_equal_to_the_measuring_device_is_not_a_peer(self):
        p = self.run_peer(extra=["--peer-device", "0"])
        self.assertEqual(p.returncode, 10, p.stderr[-800:])

    def test_refused_peer_access_is_the_same_status(self):
        p = self.run_peer(env={"FAKE_PEER_ACCESS": "0"})
        self.assertEqual(p.returncode, 10, p.stderr[-800:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "not_measured")
        self.assertIn("cannot be enabled", meta["error"])
        self.assertEqual(rows, [])
        self.assertNotIn("regions", meta)

    def test_peer_dry_run_plan(self):
        p = py(PEER + ["--dry-run"], self.out)
        self.ok(p)
        self.assertIn("peer_mirror_bytes", p.stdout)


if __name__ == "__main__":
    unittest.main()
