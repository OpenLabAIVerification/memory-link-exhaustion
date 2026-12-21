import csv
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest

import helpers
from helpers import CODE_DIR

from mcl import evidence, numa
from test_gpu_paths import FakeGpuBase, SMALL_CHASE, load, py

FAKE_NUMACTL_PY = r'''
import os, re, shutil, sys, tempfile

def parse(text):
    out = set()
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)(?:-(\d+))?$", part)
        if not m:
            raise ValueError(text)
        out.update(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    return out

args = sys.argv[1:]
log = os.environ.get("FAKE_NUMACTL_LOG")
if log:
    with open(log, "a") as f:
        f.write(" ".join(args) + "\n")
opts = {}
while args and args[0].startswith("--"):
    k, _, v = args.pop(0)[2:].partition("=")
    opts[k] = v

def die(msg):
    sys.stderr.write("numactl: %s\n" % msg)
    sys.exit(1)

if os.environ.get("FAKE_NUMACTL_REJECT") == "1":          # e.g. sched_setaffinity / set_mempolicy refused
    die("set_mempolicy: Invalid argument")
env = dict(os.environ)
proc = os.environ.get("MCL_PROC_ROOT") or "/proc"
status = open(os.path.join(proc, "self", "status")).read()
if "physcpubind" in opts:
    cur = parse(os.environ.get("MCL_TEST_ALLOWED_CPUS", ""))
    want = parse(opts["physcpubind"])
    if not want or not want <= cur:                       # libnuma: a CPU outside the task's mask is invalid
        die("invalid physical CPU list %s (task mask %s)" % (opts["physcpubind"], os.environ.get("MCL_TEST_ALLOWED_CPUS")))
    env["MCL_TEST_ALLOWED_CPUS"] = opts["physcpubind"]
policy = None
if "membind" in opts:
    m = re.search(r"^Mems_allowed_list:\s*(\S+)", status, re.M)
    if m is None or not parse(opts["membind"]) <= parse(m.group(1)):
        die("invalid node list %s" % opts["membind"])
    policy = "bind:%s" % opts["membind"]
if "localalloc" in opts:
    policy = "local"
if policy is not None or "physcpubind" in opts:
    new = tempfile.mkdtemp(prefix="fakeproc-", dir=os.environ.get("FAKE_NUMACTL_STATE"))
    shutil.copytree(proc, os.path.join(new, "p"))
    nproc = os.path.join(new, "p")
    nm = os.path.join(nproc, "self", "numa_maps")
    if policy is not None and os.path.exists(nm):
        lines = []
        for line in open(nm).read().splitlines():
            w = line.split()
            if len(w) > 1 and "stack" in w:
                w[1] = policy
            lines.append(" ".join(w))
        open(nm, "w").write("\n".join(lines) + "\n")
    env["MCL_PROC_ROOT"] = nproc
os.execvpe(args[0], args, env)
'''

MAPS = ("00400000-00500000 r-xp 00000000 08:01 1 /usr/bin/python3\n"
        "7f0100000000-7f0100800000 rw-s 00000000 00:05 9 /dev/nvidiactl\n"
        "7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]\n")
NUMA_MAPS = ("00400000 default file=/usr/bin/python3 mapped=10 N0=10 kernelpagesize_kB=4\n"
             "7f0100000000 bind:1 file=/dev/nvidiactl dirty=2048 N1=2048 kernelpagesize_kB=4\n"
             "7ffd00000000 default stack anon=3 dirty=3 N0=3 kernelpagesize_kB=4\n")


def mock_machine(root, gpu_node=1, nodes=((0, "0-3"), (1, "4-7")), mems="0-1", numa_maps=NUMA_MAPS, maps=MAPS):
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
    if maps is not None:
        with open(os.path.join(proc, "self", "maps"), "w") as f:
            f.write(maps)
    return sysfs, proc


def fake_numactl(root):
    d = os.path.join(root, "bin")
    os.makedirs(d)
    pyf = os.path.join(d, "numactl.py")
    with open(pyf, "w") as f:
        f.write(FAKE_NUMACTL_PY)
    p = os.path.join(d, "numactl")
    with open(p, "w") as f:
        f.write("#!/bin/sh\nexec '%s' '%s' \"$@\"\n" % (sys.executable, pyf))
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    return p


class PlacementBase(FakeGpuBase):
    def setUp(self):
        FakeGpuBase.setUp(self)
        self.out = os.path.join(helpers.build_dir(), "placement-%s-%s" % (type(self).__name__, self._testMethodName))


class Machine(PlacementBase):
    def setUp(self):
        PlacementBase.setUp(self)
        self.t = tempfile.TemporaryDirectory()
        self.root = self.t.name
        self.sysfs, self.proc = mock_machine(self.root)
        self.numactl = fake_numactl(self.root)
        self.log = os.path.join(self.root, "numactl.log")
        os.makedirs(os.path.join(self.root, "state"))
        self.env = {"MCL_SYSFS_ROOT": self.sysfs, "MCL_PROC_ROOT": self.proc, "MCL_TEST_ALLOWED_CPUS": "2-5",
                    "MCL_NUMACTL": self.numactl, "FAKE_NUMACTL_LOG": self.log,
                    "FAKE_NUMACTL_STATE": os.path.join(self.root, "state")}

    def tearDown(self):
        self.t.cleanup()

    def calls(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return f.read().splitlines()


DETECT = ["mcl.detect", "--size", "64KiB", "--chains", "5", "--rounds", "2", "--fanout", "3",
          "--p", "0,0.3", "--reps", "1", "--warmup", "0"]


class RejectedBinding(Machine):
    def test_the_stand_in_refuses_widening_and_starts_a_subset(self):
        env = dict(os.environ, **self.env)
        p = subprocess.run([self.numactl, "--physcpubind=1-5", "--membind=1", "true"], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("invalid physical CPU list", p.stderr)
        p = subprocess.run([self.numactl, "--physcpubind=4-5", "--membind=1", "sh", "-c",
                            "echo $MCL_TEST_ALLOWED_CPUS"], env=env, stdout=subprocess.PIPE,
                           universal_newlines=True)
        self.assertEqual((p.returncode, p.stdout.strip()), (0, "4-5"))

    def test_rejected_policy_gives_exactly_one_unbound_run(self):
        p = py(DETECT, self.out, extra_env=dict(self.env, FAKE_NUMACTL_REJECT="1"))
        self.assertEqual(p.returncode, 7, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertEqual(self.runs(), [])
        m = re.search(r"^mcl\.numa: numa record \(not measured\): (\{.*\})$", p.stderr, re.M)
        self.assertIsNotNone(m, p.stderr[-2000:])
        n = json.loads(m.group(1))
        self.assertIs(n["numa_bound"], False)
        self.assertIn("before the program started", n["numa_bound_reason"])
        self.assertIn("status 1", n["numa_bound_reason"])
        self.assertFalse(n["reexec_under_numactl"])
        self.assertEqual(len(self.calls()), 1)

    def test_failure_inside_a_started_measurement_is_propagated(self):
        p = py(DETECT, self.out, extra_env=dict(self.env, FAKE_WRONG_CHAINS="5"))
        self.assertEqual(p.returncode, 3, p.stdout[-2000:] + p.stderr[-2000:])
        runs = self.runs()
        self.assertEqual(len(runs), 1, runs)
        meta, _ = load(runs[0])
        self.assertIs(meta["numa"]["numa_bound"], True)
        self.assertIs(meta["numa"]["reexec_under_numactl"], True)
        self.assertEqual(meta["status"], "check_failed")
        self.assertEqual(len(self.calls()), 1)
        out2 = self.out + "-crash"
        p = py(DETECT, out2, extra_env=dict(self.env, FAKE_PINNED_LIMIT="1024"))
        self.assertNotEqual(p.returncode, 0)
        runs = self.runs(out2)
        self.assertEqual(len(runs), 1, runs)
        meta, _ = load(runs[0])
        self.assertEqual(meta["status"], "failed")
        self.assertIs(meta["numa"]["numa_bound"], True)
        self.assertEqual(len(self.calls()), 2)


THR_HOST_CPU = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "4", "--target-reads", "40",
                "--max-rounds", "20", "--routes", "host,cpu", "--cpu-groups", "1,2", "--cpu-target-reads", "40",
                "--reps", "1", "--warmup", "0"]


class CpuRoutePlacement(Machine):
    def test_host_and_cpu_routes_never_request_cpus_outside_the_mask(self):
        p = py(THR_HOST_CPU + ["--cpu-threads", "2"], self.out, extra_env=self.env)
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual({r["route"] for r in rows}, {"host", "cpu"})
        self.assertEqual(self.calls(), [])
        n = meta["numa"]
        self.assertIs(n["numa_bound"], False)
        self.assertIn("CPU route", n["numa_bound_reason"])
        self.assertEqual(n["allowed_cpus_now"], "2-5")
        self.assertIn("original placement", meta["cpu_route_placement"])
        for cr in meta["cpu_runs"]:
            self.assertNotIn("numactl", cr["cmd"])

    def test_host_route_alone_is_bound_to_the_subset(self):
        thr = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "4", "--target-reads", "40",
               "--max-rounds", "20", "--routes", "hbm,host", "--reps", "1", "--warmup", "0"]
        p = py(thr, self.out, extra_env=self.env)
        self.ok(p)
        (d,) = self.runs()
        meta, _ = load(d)
        n = meta["numa"]
        self.assertIs(n["numa_bound"], True)
        self.assertEqual((n["allowed_cpus"], n["allowed_cpus_now"], n["bind_cpus"]), ("2-5", "4-5", "4-5"))
        self.assertEqual(n["mempolicy_now"], "bind:1")
        self.assertIs(n["binding_verified"], True)
        self.assertEqual(len(self.calls()), 1)
        self.assertTrue(self.calls()[0].startswith("--physcpubind=4-5 --membind=1 "))


class CpuPlanFromTheJob(Machine):
    def plan_and_cmds(self, routes, out):
        argv = [a for a in THR_HOST_CPU]
        argv[argv.index("host,cpu")] = routes
        p = py(argv, out, extra_env=self.env)
        self.ok(p)
        (d,) = self.runs(out)
        meta, rows = load(d)
        cmds = []
        for cr in meta["cpu_runs"]:
            w = cr["cmd"].split()
            i = w.index("--nonce-base")
            cmds.append(w[:i] + w[i + 2:])
        cpu_rows = [{k: r[k] for k in ("chains", "rounds", "fanout", "group", "threads")} for r in rows
                    if r["route"] == "cpu"]
        return meta["plan"], cmds, cpu_rows

    def test_default_threads_and_chains_are_the_jobs(self):
        plan_hc, cmds_hc, rows_hc = self.plan_and_cmds("host,cpu", self.out)
        plan_c, cmds_c, rows_c = self.plan_and_cmds("cpu", self.out + "-cpu")
        self.assertEqual(plan_hc["cpu_threads"], 4)
        self.assertEqual(plan_hc["cpu_threads"], plan_c["cpu_threads"])
        self.assertEqual(plan_hc["cpu_configs"], plan_c["cpu_configs"])
        self.assertEqual([cf["chains"] for cf in plan_hc["cpu_configs"]], [4, 8])
        self.assertEqual(cmds_hc, cmds_c)
        self.assertIn("--threads", cmds_hc[0])
        self.assertEqual(cmds_hc[0][cmds_hc[0].index("--threads") + 1], "4")
        self.assertEqual(rows_hc, rows_c)


class FailedCpuConfiguration(unittest.TestCase):
    def test_mixed_pass_fail_cpu_sweep(self):
        from mcl import cpu, throughput
        out = os.path.join(helpers.build_dir(), "failed-cpu-mixed")
        real_run, real_build = cpu.run, cpu.build
        seen = {}

        def run(*a, **k):
            o = real_run(*a, **k)
            o["checks"][1] = "%016x" % (int(o["checks"][1], 16) ^ 1)
            seen["rows"] = [dict(r) for r in o["rows"]]
            return o

        def build(build_root=None, defines=()):
            return real_build(build_root=os.path.join(helpers.build_dir(), "failed-cpu-build"), defines=defines)

        cpu.run, cpu.build = run, build
        try:
            rc = throughput.main(["--routes", "cpu", "--sizes", "64KiB", "--cpu-groups", "1,2", "--cpu-threads",
                                  "2", "--cpu-target-reads", "40", "--max-rounds", "20", "--reps", "2",
                                  "--warmup", "1", "--out-root", out])
        finally:
            cpu.run, cpu.build = real_run, real_build
        self.assertEqual(rc, 3)
        (d,) = [os.path.join(out, x) for x in os.listdir(out) if x.startswith("throughput-")]
        meta, rows = load(d)
        self.assertEqual(meta["checks"]["cpu/65536"]["configs"][0]["ok"], True)
        self.assertEqual(meta["checks"]["cpu/65536"]["configs"][1]["ok"], False)
        self.assertEqual({r["group"] for r in rows}, {"1"})
        self.assertTrue(all(r["config_check"] == "passed" for r in rows))
        self.assertNotIn("cpu/64KiB/G=2", meta["coverage"]["rows"])
        self.assertIn("cpu/64KiB/G=2", meta["coverage"]["missing"])
        self.assertEqual([(x["route"], x["group"]) for x in meta["dropped_configs"]], [("cpu", 2)])
        with open(os.path.join(d, "results_failed_check.csv")) as f:
            diag = list(csv.DictReader(f))
        self.assertEqual({r["group"] for r in diag}, {"2"})
        self.assertTrue(all(r["config_check"] == "failed" for r in diag))
        c2 = [r for r in seen["rows"] if r["group"] == "2"]
        self.assertEqual(sorted(r["seconds"] for r in c2), sorted(r["cpu_seconds"] for r in diag))
        for r in diag:
            self.assertEqual(int(r["logical_lines"]), int(r["chains"]) * int(r["rounds"]) * int(r["fanout"]))

        def groups(name):
            with open(os.path.join(d, name)) as f:
                return {r.get("group") or r.get("at_group") for r in csv.DictReader(f)}
        for name in ("summary.csv", "best_observed.csv"):
            self.assertFalse(os.path.exists(os.path.join(d, name)), name)
        self.assertTrue(os.path.exists(os.path.join(d, "summary-withheld.json")))
        q = subprocess.run([sys.executable, "-m", "mcl.summarize", d], cwd=helpers.run_dir(), stdout=subprocess.PIPE,
                           universal_newlines=True)
        self.assertEqual(q.returncode, 1, q.stdout)
        self.assertIn("WITHHELD", q.stdout)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.csv")))
        throughput.write_summary(d)
        self.assertEqual(groups("summary.csv"), {"1"})
        self.assertEqual(groups("best_observed.csv"), {"1"})
        self.assertTrue(evidence.run_problems(d, "throughput"))


class OldThroughputRecords(PlacementBase):
    THR = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "1,4", "--target-reads", "40",
           "--max-rounds", "20", "--routes", "hbm", "--reps", "1", "--warmup", "0"]

    def summary_chains(self, d):
        from mcl import throughput
        throughput.write_summary(d)
        with open(os.path.join(d, "summary.csv")) as f:
            return sorted(r["chains"] for r in csv.DictReader(f) if r.get("median") not in ("", None))

    def test_current_complete_record_is_accepted(self):
        self.ok(py(self.THR, self.out))
        (d,) = self.runs()
        self.assertEqual(evidence.run_problems(d, "throughput"), [])
        self.assertEqual(self.summary_chains(d), ["1", "4"])

    def test_previous_format_is_diagnostic(self):
        self.ok(py(self.THR, self.out))
        (d,) = self.runs()
        meta, _ = load(d)
        meta["checks"] = {k: v for k, v in meta["checks"].items() if "/c=" not in k}
        meta.pop("dropped_configs", None)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f)

        def old(r):
            r = dict(r)
            r.pop("rate_basis")
            r.pop("config_check")
            return r
        path = os.path.join(d, "results.csv")
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            fields = [x for x in rd.fieldnames if x not in ("rate_basis", "config_check")]
            rows = [old(r) for r in rd]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        probs = evidence.run_problems(d, "throughput")
        self.assertTrue(any("configuration" in x and "check" in x for x in probs), probs)
        self.assertEqual(self.summary_chains(d), [])

    def test_check_of_another_configuration_does_not_count(self):
        self.ok(py(self.THR, self.out))
        (d,) = self.runs()
        meta, _ = load(d)
        meta["checks"]["hbm/65536/c=4"]["rounds"] += 1
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f)
        probs = evidence.run_problems(d, "throughput")
        self.assertTrue(any("c=4" in x for x in probs), probs)
        self.assertEqual(self.summary_chains(d), ["1"])


class SkippedOnly(PlacementBase):
    def check(self, argv):
        p = py(argv, self.out, extra_env={"FAKE_N_DEVICES": "1"})
        self.assertEqual(p.returncode, 5, p.stdout[-2000:] + p.stderr[-2000:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "incomplete")
        self.assertIsNone(meta["checks_ok"])
        self.assertEqual(meta["checks_status"], "unchecked")
        self.assertTrue(evidence.run_problems(d))
        return meta

    def test_latency(self):
        meta = self.check(["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--reps", "1", "--routes", "peer"])
        self.assertIsNone(meta["checks"]["ref_ok_all"])
        self.assertEqual(meta["checks"]["ref_checks_run"], 0)

    def test_throughput(self):
        self.check(["mcl.throughput", "--sizes", "64KiB", "--concurrency", "4", "--target-reads", "40",
                    "--max-rounds", "20", "--routes", "peer", "--reps", "1", "--warmup", "0"])

    def test_checked_and_incomplete_are_independent(self):
        p = py(["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--reps", "1", "--routes", "hbm,peer"],
               self.out, extra_env={"FAKE_N_DEVICES": "1"})
        self.assertEqual(p.returncode, 5)
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertEqual((meta["status"], meta["checks_status"], meta["checks_ok"]), ("incomplete", "passed", True))


class FarNode(unittest.TestCase):
    def plan(self, mems, mode="far"):
        with tempfile.TemporaryDirectory() as t:
            sysfs, proc = mock_machine(t, nodes=((0, "0-3"), (1, "4-7"), (2, "8-11")), mems=mems)
            return numa.plan("0000:18:00.0", mode, True, sysfs=sysfs, proc=proc, allowed=(4, 5),
                             numactl="/usr/bin/numactl")

    def test_three_nodes_job_mems_1_2(self):
        r = self.plan("1-2")
        self.assertTrue(r["numa_bound"], r)
        self.assertEqual(r["target_node"], 2)
        self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=2"])

    def test_no_eligible_other_node(self):
        r = self.plan("1")
        self.assertFalse(r["numa_bound"])
        self.assertIn("no other NUMA node", r["numa_bound_reason"])
        self.assertIn("Mems_allowed_list", r["numa_bound_reason"])
        self.assertIsNone(r["bind_prefix"])

    def test_near_unchanged(self):
        r = self.plan("1-2", mode="near")
        self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=1"])


class Schema(Machine):
    def numa_of(self, argv, out):
        self.ok(py(argv, out, extra_env=self.env))
        (d,) = self.runs(out)
        meta, _ = load(d)
        return meta

    def test_same_fields_in_every_program(self):
        progs = {
            "chase": SMALL_CHASE,
            "cpu_route": ["mcl.cpu_route", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "2",
                          "--groups", "1", "--threads", "2", "--reps", "1", "--warmup", "0"],
            "pinprobe": ["mcl.pinprobe", "--size", "64KiB"],
            "selfcheck": ["mcl.selfcheck", "--size", "32KiB", "--chains", "3", "--rounds", "2", "--fanouts", "1"],
            "detect": DETECT,
            "latency": ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--warm-reads", "2", "--reps", "1",
                        "--routes", "hbm,host"],
            "throughput": THR_HOST_CPU + ["--cpu-threads", "2"],
        }
        metas = {k: self.numa_of(v, self.out + "-" + k) for k, v in progs.items()}
        for prog, meta in metas.items():
            n = meta["numa"]
            self.assertEqual(sorted(n), sorted(numa.RECORD_KEYS), prog)
            for k in ("allowed_cpus", "allowed_cpus_now", "mems_allowed_list", "mems_allowed_list_now"):
                self.assertIsNotNone(n[k], (prog, k))
            if n["gpu_numa_node"] is None:
                self.assertTrue(n["gpu_numa_node_reason"], prog)
            if not n["numa_bound"]:
                self.assertTrue(n["numa_bound_reason"], prog)
        self.assertEqual(metas["chase"]["numa"]["allowed_cpus"], "2-5")
        self.assertIsNone(metas["cpu_route"]["numa"]["gpu_numa_node"])
        self.assertIn("no GPU", metas["cpu_route"]["numa"]["gpu_numa_node_reason"])
        self.assertEqual(metas["detect"]["numa"]["allowed_cpus"], "2-5")
        self.assertEqual(metas["detect"]["numa"]["allowed_cpus_now"], "4-5")
        keys = ("placement", "target_node", "basis", "reason", "buffer", "snapshots")
        for prog in ("pinprobe", "selfcheck", "detect", "latency", "throughput"):
            hosts = [r for r in metas[prog].get("regions", []) if r.get("route") == "host"]
            self.assertTrue(hosts, prog)
            for r in hosts:
                h = r["host_numa"]
                self.assertEqual(sorted(h), sorted(keys), prog)
                if prog in ("detect", "latency"):
                    self.assertEqual((h["placement"], h["target_node"]), ("bound", 1), prog)
                else:
                    self.assertEqual((h["placement"], h["target_node"]), ("unknown", None), prog)
                    self.assertTrue(h["reason"], prog)
        self.assertNotIn("regions", metas["chase"])
        self.assertNotIn("regions", metas["cpu_route"])


if __name__ == "__main__":
    unittest.main()
