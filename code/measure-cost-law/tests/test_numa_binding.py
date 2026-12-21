import json
import os
import re
import stat
import sys
import tempfile
import unittest

import helpers
from helpers import CODE_DIR

from mcl import evidence, numa
import test_gpu_paths as T
from test_gpu_paths import FakeGpuBase, SMALL_CHASE, load, py


FAKE_NUMACTL = """#!/bin/sh
# fake numactl: logs its arguments, drops its own options (applying --physcpubind to the mocked CPU mask), runs the
# command
echo "$*" >> "$FAKE_NUMACTL_LOG"
while [ $# -gt 0 ]; do
  case "$1" in
    --physcpubind=*) MCL_TEST_ALLOWED_CPUS="${1#--physcpubind=}"; export MCL_TEST_ALLOWED_CPUS; shift ;;
    --*) shift ;;
    *) break ;;
  esac
done
exec "$@"
"""


def mock_machine(root, gpu_node=1, nodes=((0, "0-3"), (1, "4-7")), mems="0-1", numa_maps=None):
    sysfs, proc = os.path.join(root, "sys"), os.path.join(root, "proc")
    dev = os.path.join(sysfs, "bus", "pci", "devices", "0000:18:00.0")
    os.makedirs(dev)
    with open(os.path.join(dev, "numa_node"), "w") as f:
        f.write("%d\n" % gpu_node)
    for n, cl in nodes:
        d = os.path.join(sysfs, "devices", "system", "node", "node%d" % n)
        os.makedirs(d)
        with open(os.path.join(d, "cpulist"), "w") as f:
            f.write(cl + "\n")
    os.makedirs(os.path.join(proc, "self"))
    with open(os.path.join(proc, "self", "status"), "w") as f:
        f.write("Name:\tpython\nCpus_allowed_list:\t0-7\nMems_allowed_list:\t%s\n" % mems)
    if numa_maps is not None:
        with open(os.path.join(proc, "self", "numa_maps"), "w") as f:
            f.write(numa_maps)
    return sysfs, proc


def fake_numactl(root):
    d = os.path.join(root, "bin")
    os.makedirs(d)
    p = os.path.join(d, "numactl")
    with open(p, "w") as f:
        f.write(FAKE_NUMACTL)
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    return p


class Lists(unittest.TestCase):
    def test_cpulist_round_trip(self):
        self.assertEqual(numa.parse_cpulist("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(numa.format_cpulist([0, 1, 2, 3, 8, 10, 11]), "0-3,8,10-11")
        self.assertEqual(numa.parse_cpulist(""), [])
        for bad in ("a", "3-1", "1,,x"):
            self.assertRaises(ValueError, numa.parse_cpulist, bad)


class NumaPlan(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = self.t.name
        self.sysfs, self.proc = mock_machine(self.root)

    def tearDown(self):
        self.t.cleanup()

    def plan(self, mode="near", allowed=(2, 3, 4, 5), **kw):
        kw.setdefault("numactl", "/usr/bin/numactl")
        return numa.plan("0000:18:00.0", mode, True, sysfs=self.sysfs, proc=self.proc, allowed=allowed, **kw)

    def test_near_binds_node_cpus_that_the_job_has(self):
        r = self.plan()
        self.assertEqual(r["gpu_numa_node"], 1)
        self.assertEqual(r["mems_allowed_list"], "0-1")
        self.assertEqual(r["allowed_cpus"], "2-5")
        self.assertTrue(r["numa_bound"])
        self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=1"])
        self.assertEqual(r["bind_cpus"], "4-5")

    def test_far_keeps_cpus_on_the_gpu_node_and_moves_the_memory(self):
        r = self.plan("far")
        self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=0"])
        self.assertEqual(r["target_node"], 0)

    def test_unbound_and_why(self):
        r = self.plan(allowed=(0, 1, 2, 3))
        self.assertFalse(r["numa_bound"])
        self.assertIn("no CPU of node 1", r["numa_bound_reason"])
        self.assertIsNone(r["bind_prefix"])
        r = self.plan(numactl="")
        self.assertFalse(r["numa_bound"])
        self.assertIn("numactl is not available", r["numa_bound_reason"])
        r = self.plan("none")
        self.assertFalse(r["numa_bound"])
        self.assertTrue(r["numa_bound_reason"].startswith("disabled by option"), r["numa_bound_reason"])
        r = numa.plan(None, "near", True, sysfs=self.sysfs, proc=self.proc, allowed=(4,), numactl="/x/numactl")
        self.assertFalse(r["numa_bound"])
        self.assertIn("unknown", r["numa_bound_reason"])
        r = numa.plan("0000:18:00.0", "near", False, sysfs=self.sysfs, proc=self.proc, allowed=(4,),
                      numactl="/x/numactl")
        self.assertFalse(r["numa_bound"])
        self.assertIn("does not use host memory", r["numa_bound_reason"])

    def test_node_minus_one_and_node_outside_mems_allowed(self):
        with open(os.path.join(self.sysfs, "bus", "pci", "devices", "0000:18:00.0", "numa_node"), "w") as f:
            f.write("-1\n")
        r = self.plan()
        self.assertFalse(r["numa_bound"])
        self.assertIsNone(r["gpu_numa_node"])
        self.assertIn("-1", r["gpu_numa_node_reason"])
        with open(os.path.join(self.sysfs, "bus", "pci", "devices", "0000:18:00.0", "numa_node"), "w") as f:
            f.write("1\n")
        with open(os.path.join(self.proc, "self", "status"), "w") as f:
            f.write("Mems_allowed_list:\t0\n")
        r = self.plan()
        self.assertFalse(r["numa_bound"])
        self.assertIn("not in Mems_allowed_list", r["numa_bound_reason"])

    def test_buffer_nodes_from_numa_maps(self):
        nmaps = ("7f0000000000 default anon=1 dirty=1 N0=1 kernelpagesize_kB=4\n"
                 "7f0100000000 bind:1 anon=2048 dirty=2048 N1=2048 kernelpagesize_kB=4\n"
                 "7f0200000000 default N0=5 kernelpagesize_kB=4\n")
        maps = ("7f0000000000-7f0000001000 rw-p 00000000 00:00 0\n"
                "7f0100000000-7f0100800000 rw-s 00000000 00:05 9 /dev/nvidiactl\n"
                "7f0200000000-7f0200005000 rw-p 00000000 00:00 0\n")
        with open(os.path.join(self.proc, "self", "numa_maps"), "w") as f:
            f.write(nmaps)
        with open(os.path.join(self.proc, "self", "maps"), "w") as f:
            f.write(maps)
        r = numa.buffer_placement(0x7f0100000000, 2048 * 4096, proc=self.proc, binding={})
        self.assertEqual(r["placement"], "unknown")
        self.assertNotIn("pages_by_node", r)
        r = numa.buffer_placement(0x7f0100000000, 2048 * 4096, proc=self.proc,
                                  binding={"numa_bound": True, "reexec_under_numactl": True, "target_node": 1})
        self.assertEqual((r["placement"], r["target_node"]), ("bound", 1))
        r = numa.buffer_placement(0x1000, 4096, proc=os.path.join(self.root, "nowhere"), binding={})
        self.assertEqual(r["placement"], "unknown")
        self.assertTrue(r["reason"])


class NumaEndToEnd(FakeGpuBase):
    def setUp(self):
        FakeGpuBase.setUp(self)
        self.t = tempfile.TemporaryDirectory()
        self.root = self.t.name
        self.maps = ("7f0100000000 bind:1 anon=2048 N1=2048 kernelpagesize_kB=4\n")
        self.sysfs, self.proc = mock_machine(self.root, numa_maps=self.maps)
        self.numactl = fake_numactl(self.root)
        self.log = os.path.join(self.root, "numactl.log")
        self.env = {"MCL_SYSFS_ROOT": self.sysfs, "MCL_PROC_ROOT": self.proc, "MCL_TEST_ALLOWED_CPUS": "2-5",
                    "MCL_NUMACTL": self.numactl, "FAKE_NUMACTL_LOG": self.log}

    def tearDown(self):
        self.t.cleanup()

    DETECT = ["mcl.detect", "--size", "64KiB", "--chains", "5", "--rounds", "2", "--fanout", "3",
              "--p", "0,0.3", "--reps", "1", "--warmup", "0"]

    def test_detect_is_bound_and_the_record_says_so(self):
        p = py(self.DETECT, self.out, extra_env=self.env)
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        n = meta["numa"]
        self.assertTrue(n["numa_bound"], n)
        self.assertTrue(n["reexec_under_numactl"])
        self.assertEqual(n["gpu_numa_node"], 1)
        self.assertEqual(n["gpu_pci_bus_id"], "0000:18:00.0")
        self.assertEqual(n["allowed_cpus"], "2-5")
        self.assertEqual(n["mems_allowed_list"], "0-1")
        self.assertEqual(n["mems_allowed_list_now"], "0-1")
        self.assertEqual(n["bind_prefix"][1:], ["--physcpubind=4-5", "--membind=1"])
        with open(self.log) as f:
            lines = f.read().splitlines()
        self.assertEqual(len(lines), 1, lines)
        self.assertRegex(lines[0], r"^--physcpubind=4-5 --membind=1 %s -m mcl\.numa --bound-child \d+,\d+,[0-9a-f]{32} "
                                   r"mcl\.detect %s --out-root " % (re.escape(helpers.gpu_python()),
                                                                    re.escape(" ".join(self.DETECT[1:]))))
        host = [r for r in meta["regions"] if r["route"] == "host"][0]
        self.assertEqual((host["host_numa"]["placement"], host["host_numa"]["target_node"]), ("bound", 1))
        self.assertNotIn("nodes", host["host_numa"])
        self.assertEqual(meta["args"]["numa_node"], "near")
        self.assertTrue(rows)

    def test_far_and_none(self):
        p = py(self.DETECT + ["--numa-node", "far"], self.out, extra_env=self.env)
        self.ok(p)
        with open(self.log) as f:
            self.assertIn("--physcpubind=4-5 --membind=0 ", f.read())
        out2 = self.out + "-none"
        p = py(self.DETECT + ["--numa-node", "none"], out2, extra_env=self.env)
        self.ok(p)
        (d,) = self.runs(out2)
        meta, _ = load(d)
        self.assertFalse(meta["numa"]["numa_bound"])
        self.assertTrue(meta["numa"]["numa_bound_reason"].startswith("disabled by option"))
        with open(self.log) as f:
            self.assertEqual(len(f.read().splitlines()), 1)

    def test_dry_run_does_not_bind(self):
        p = py(self.DETECT + ["--dry-run"], self.out, extra_env=self.env)
        self.ok(p)
        self.assertFalse(os.path.exists(self.log))

    def refused(self, p):
        self.assertEqual(p.returncode, 7, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertEqual(self.runs(), [])
        m = re.search(r"^mcl\.numa: numa record \(not measured\): (\{.*\})$", p.stderr, re.M)
        self.assertIsNotNone(m, p.stderr[-2000:])
        rec = json.loads(m.group(1))
        self.assertIs(rec["numa_bound"], False)
        return rec

    def test_numactl_missing_runs_unbound_and_records_it(self):
        env = dict(self.env, MCL_NUMACTL="/nonexistent/numactl")
        p = py(self.DETECT, self.out, extra_env=env)
        rec = self.refused(p)
        self.assertIn("numactl could not be started", rec["numa_bound_reason"])
        self.assertEqual(rec["gpu_numa_node"], 1)

    def test_node_unknown_runs_unbound(self):
        with open(os.path.join(self.sysfs, "bus", "pci", "devices", "0000:18:00.0", "numa_node"), "w") as f:
            f.write("-1\n")
        p = py(self.DETECT, self.out, extra_env=self.env)
        rec = self.refused(p)
        self.assertIn("unknown", rec["numa_bound_reason"])
        self.assertIsNone(rec["gpu_numa_node"])
        self.assertFalse(os.path.exists(self.log))

    def test_every_program_records_cpus_and_mems(self):
        p = py(SMALL_CHASE, self.out, extra_env=self.env)
        self.ok(p)
        (d,) = self.runs()
        meta, _ = load(d)
        n = meta["numa"]
        self.assertFalse(n["numa_bound"])
        self.assertEqual(n["allowed_cpus_now"], "2-5")
        self.assertEqual(n["mems_allowed_list_now"], "0-1")
        self.assertEqual(n["gpu_numa_node"], 1)
        self.assertEqual(n["gpu_pci_bus_id"], "0000:18:00.0")
        self.assertFalse(os.path.exists(self.log))

    def test_latency_binds_only_with_a_host_route(self):
        lat = ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--warm-reads", "2", "--reps", "1"]
        self.ok(py(lat + ["--routes", "hbm,peer"], self.out, extra_env=self.env))
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertFalse(meta["numa"]["numa_bound"])
        self.assertIn("does not use host memory", meta["numa"]["numa_bound_reason"])
        out2 = self.out + "-host"
        self.ok(py(lat + ["--routes", "hbm,host"], out2, extra_env=self.env))
        (d2,) = self.runs(out2)
        meta2, _ = load(d2)
        self.assertTrue(meta2["numa"]["numa_bound"])

    def test_throughput_cpu_route_keeps_its_own_placement(self):
        thr = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "4", "--target-reads", "40",
               "--max-rounds", "20", "--routes", "host,cpu", "--cpu-groups", "1", "--cpu-threads", "2",
               "--cpu-target-reads", "40", "--reps", "1", "--warmup", "0"]
        self.ok(py(thr, self.out, extra_env=self.env))
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertFalse(meta["numa"]["numa_bound"])
        self.assertIn("CPU route", meta["numa"]["numa_bound_reason"])
        self.assertEqual({r["route"] for r in rows}, {"host", "cpu"})
        self.assertFalse(os.path.exists(self.log))
        self.assertTrue(all("numactl" not in c["cmd"] for c in meta["cpu_runs"]))


class UncheckedRuns(FakeGpuBase):
    def test_no_check_chase_is_recorded_unchecked_and_refused(self):
        p = py(SMALL_CHASE + ["--no-check"], self.out)
        self.ok(p)
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertIsNone(meta["checks_ok"])
        self.assertEqual(meta["checks_status"], "unchecked")
        self.assertEqual(meta["checks_level"], "none")
        self.assertEqual(meta["checks"], {})
        probs = evidence.run_problems(d, "chase")
        self.assertTrue(any("checks_ok=None" in x for x in probs), probs)
        self.assertTrue(any("unchecked" in x for x in probs), probs)
        self.assertTrue(any("no correctness check recorded" in x for x in probs), probs)
        self.assertTrue(any("--no-check" in x for x in probs), probs)

    def test_checked_chase_is_accepted_with_or_without_the_cpu_route(self):
        self.ok(py(SMALL_CHASE, self.out))
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertIs(meta["checks_ok"], True)
        self.assertEqual(meta["checks_status"], "passed")
        self.assertEqual(meta["checks_level"], "python_reference")
        self.assertEqual(evidence.run_problems(d, "chase"), [])
        out2 = self.out + "-cpu"
        self.ok(py(SMALL_CHASE + ["--check-cpu"], out2))
        (d2,) = self.runs(out2)
        meta2, _ = load(d2)
        self.assertEqual(meta2["checks_level"], "python_reference+cpu_route")
        self.assertEqual(evidence.run_problems(d2, "chase"), [])

    def test_latency_ref_check_none_is_unchecked(self):
        lat = ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--warm-reads", "2", "--reps", "1",
               "--routes", "hbm"]
        self.ok(py(lat + ["--ref-check", "none"], self.out))
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertIsNone(meta["checks_ok"])
        self.assertEqual(meta["checks_status"], "unchecked")
        probs = evidence.run_problems(d, "latency")
        self.assertTrue(any("ref-check none" in x for x in probs), probs)
        out2 = self.out + "-first"
        self.ok(py(lat, out2))
        (d2,) = self.runs(out2)
        self.assertEqual(evidence.run_problems(d2, "latency"), [])

    def test_a_tampered_meta_is_refused(self):
        self.ok(py(SMALL_CHASE, self.out))
        (d,) = self.runs()
        m, _ = load(d)
        for key, val, expect in (("checks", {}, "no correctness check recorded"),
                                 ("checks_ok", None, "checks_ok=None"),
                                 ("checks_status", "unchecked", "unchecked")):
            m2 = dict(m)
            m2[key] = val
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(m2, f)
            self.assertTrue(any(expect in x for x in evidence.run_problems(d, "chase")), (key, val))
        m2 = dict(m, args=dict(m["args"], no_check=True))
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(m2, f)
        self.assertTrue(any("--no-check" in x for x in evidence.run_problems(d, "chase")))


class ThroughputChecksEveryConfiguration(FakeGpuBase):
    THR = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "1,40", "--target-reads", "100",
           "--max-rounds", "20", "--routes", "hbm,host", "--reps", "2", "--warmup", "1"]

    def test_each_timed_configuration_has_its_check(self):
        self.ok(py(self.THR, self.out))
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertTrue(meta["checks_ok"])
        for route in ("hbm", "host"):
            for c in (1, 40):
                ck = meta["checks"]["%s/65536/c=%d" % (route, c)]
                self.assertTrue(ck["ok"])
                self.assertEqual(ck["chains"], c)
                self.assertIn("rounds", ck)
                self.assertEqual(ck["fanout"], 1)
        self.assertEqual(meta["dropped_configs"], [])
        self.assertTrue(all(r["config_check"] == "passed" and r["rate_basis"].startswith("nominal") for r in rows))
        self.assertEqual(evidence.run_problems(d, "throughput"), [])

    def test_a_wrong_answer_in_one_configuration_drops_its_rows(self):
        p = py(self.THR, self.out, extra_env={"FAKE_WRONG_CHAINS": "40"})
        self.assertEqual(p.returncode, 3, p.stdout[-2000:] + p.stderr[-2000:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertFalse(meta["checks_ok"])
        self.assertEqual(meta["checks_status"], "failed")
        for route in ("hbm", "host"):
            self.assertFalse(meta["checks"]["%s/65536/c=40" % route]["ok"])
            self.assertTrue(meta["checks"]["%s/65536/c=1" % route]["ok"])
        self.assertEqual(sorted((x["route"], x["chains"]) for x in meta["dropped_configs"]),
                         [("hbm", 40), ("host", 40)])
        self.assertTrue(rows)
        self.assertEqual({r["chains"] for r in rows}, {"1"})
        self.assertTrue(evidence.run_problems(d, "throughput"))
        self.assertTrue(any("c=40" in m for m in meta["coverage"]["missing"]) or meta["status"] == "check_failed")


if __name__ == "__main__":
    unittest.main()
