import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import helpers
from helpers import CODE_DIR

import test_cpu_placement as placement_tests
import test_cpu_placement_launcher as launcher_tests
import test_slurm as TS
from mcl import numa
from test_gpu_paths import FAKE, RUN_DIR, load, py

REFUSED = 7
TERM_STATUS = 128 + signal.SIGTERM
PLACEMENT_KEYS = ("placement", "target_node", "basis", "reason", "buffer", "snapshots")
REMOVED_KEYS = ("nodes", "observation", "pages_by_node", "mapping_pages_by_node", "resident_pages", "buffer_pages",
                "vmas", "sources", "note")
SNAPSHOT_FILE = "host_numa_snapshots.json"
NUMA_PY = os.path.join(CODE_DIR, "mcl", "numa.py")

_EXEC = "os.execvpe(args[0], args, env)\n"
_BLOCK_TERM = '''if os.environ.get("FAKE_NUMACTL_BLOCK_TERM") == "1":
    import signal as _signal
    _signal.pthread_sigmask(_signal.SIG_BLOCK, {_signal.SIGTERM})
''' + _EXEC
assert launcher_tests.NUMACTL_STANDIN_EPILOGUE.count(_EXEC) == 1
NUMACTL_STANDIN_BLOCK_TERM = launcher_tests.NUMACTL_STANDIN_EPILOGUE.replace(_EXEC, _BLOCK_TERM)

DETECT = placement_tests.DETECT


def refusal_record(stderr):
    m = re.search(r"^mcl\.numa: numa record \(not measured\): (\{.*\})$", stderr, re.M)
    if m is None:
        return None
    return json.loads(m.group(1))


class BlockTermLauncher(placement_tests.Machine):
    def setUp(self):
        placement_tests.Machine.setUp(self)
        with open(os.path.join(self.root, "bin", "numactl.py"), "w") as f:
            f.write(NUMACTL_STANDIN_BLOCK_TERM)

    def detect(self, out, *extra, **env):
        return py(DETECT + list(extra), out, extra_env=dict(self.env, **env))

    def assertRefused(self, p, why, out=None):
        self.assertEqual(p.returncode, REFUSED, p.stdout[-2000:] + p.stderr[-3000:])
        self.assertEqual(self.runs(out), [])
        self.assertIn("NOT MEASURED", p.stderr)
        self.assertIn("--numa-node none", p.stderr)
        rec = refusal_record(p.stderr)
        self.assertIsNotNone(rec, p.stderr[-3000:])
        self.assertIs(rec["numa_bound"], False)
        self.assertIn(why, rec["numa_bound_reason"])
        return rec


class NoFallback(BlockTermLauncher):
    def test_absent_executable(self):
        p = self.detect(self.out, MCL_NUMACTL=os.path.join(self.root, "no-such-dir", "numactl"))
        rec = self.assertRefused(p, "could not be started")
        self.assertEqual(rec["target_node"], 1)
        self.assertEqual(self.calls(), [])

    def test_policy_refused(self):
        p = self.detect(self.out, FAKE_NUMACTL_REJECT="1")
        self.assertRefused(p, "status 1")
        self.assertIn("set_mempolicy", p.stderr)
        self.assertEqual(len(self.calls()), 1)

    def test_lost_descriptors(self):
        for mode in ("close", "reuse"):
            out = "%s-%s" % (self.out, mode)
            p = self.detect(out, FAKE_NUMACTL_FDS=mode, FAKE_NUMACTL_CHILD_ENV="FAKE_WRONG_CHAINS=5")
            self.assertRefused(p, "handshake", out)
            self.assertIn("could not complete the start-up handshake", p.stderr)
        self.assertEqual(len(self.calls()), 2)

    def test_no_binding_can_be_planned(self):
        empty = os.path.join(self.root, "empty-bin")
        os.makedirs(empty)
        p = self.detect(self.out, MCL_NUMACTL="", PATH=empty)
        self.assertRefused(p, "numactl is not available")
        with open(os.path.join(self.sysfs, "bus", "pci", "devices", "0000:18:00.0", "numa_node"), "w") as f:
            f.write("-1\n")
        out = self.out + "-node"
        p = self.detect(out)
        self.assertRefused(p, "unknown", out)
        self.assertEqual(self.calls(), [])
        out = self.out + "-far"
        p = self.detect(out, "--numa-node", "far")
        self.assertRefused(p, "unknown", out)

    def test_disabled_by_option_runs_unbound_once(self):
        p = self.detect(self.out, "--numa-node", "none")
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        (d,) = self.runs()
        meta, rows = load(d)
        n = meta["numa"]
        self.assertIs(n["numa_bound"], False)
        self.assertTrue(n["numa_bound_reason"].startswith("disabled by option"), n["numa_bound_reason"])
        self.assertEqual(n["allowed_cpus_now"], "2-5")
        self.assertEqual(self.calls(), [])
        self.assertTrue(rows)

    def test_bound_success_control(self):
        p = self.detect(self.out)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        (d,) = self.runs()
        meta, rows = load(d)
        n = meta["numa"]
        self.assertIs(n["numa_bound"], True)
        self.assertIs(n["reexec_under_numactl"], True)
        self.assertIs(n["binding_verified"], True)
        self.assertEqual((n["allowed_cpus_now"], n["mempolicy_now"]), ("4-5", "bind:1"))
        self.assertEqual(len(self.calls()), 1)
        self.assertTrue(rows)
        self.assertNotIn("NOT MEASURED", p.stderr)


TRACER = r'''
import json, os, runpy, signal, sys
mode, line, out, module = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.argv = [module] + sys.argv[5:]
seen, fired = [], []


def local(frame, event, arg):
    if event == "line":
        ln = frame.f_lineno
        if mode == "record":
            if ln not in seen:
                seen.append(ln)
        elif not fired and ln == line:
            fired.append(ln)
            os.kill(os.getpid(), signal.SIGTERM)
    return local


def glob(frame, event, arg):
    co = frame.f_code
    if event == "call" and co.co_name == "_run_bound" and co.co_filename.endswith(os.path.join("mcl", "numa.py")):
        return local
    return None


sys.settrace(glob)
try:
    runpy.run_module(module, run_name="__main__", alter_sys=True)
finally:
    sys.settrace(None)
    with open(out, "w") as f:
        json.dump({"seen": seen, "fired": fired}, f)
'''


def marker_line(text):
    with open(NUMA_PY) as f:
        hits = [i + 1 for i, l in enumerate(f.read().splitlines()) if text in l]
    assert len(hits) == 1, (text, hits)
    return hits[0]


class CancellationOrder(BlockTermLauncher):
    def setUp(self):
        BlockTermLauncher.setUp(self)
        self.tracer = os.path.join(self.root, "tracer.py")
        with open(self.tracer, "w") as f:
            f.write(TRACER)

    def trace(self, mode, line, out, env):
        info = os.path.join(self.root, "trace-%s-%d.json" % (mode, line))
        e = dict(os.environ, PYTHONPATH=FAKE + os.pathsep + RUN_DIR, **env)
        for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB", "MCL_HOST_SIZE", "MCL_CONSTRAINT", "SLURM_CLUSTER_NAME"):
            e.pop(k, None)
        p = subprocess.run([helpers.gpu_python(), self.tracer, mode, str(line), info] + DETECT + ["--out-root", out],
                           cwd=RUN_DIR, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=300)
        got = None
        if os.path.exists(info):
            with open(info) as f:
                got = json.load(f)
        return p, got

    def lines_of(self, env, want_status, want_runs):
        out = self.out + "-record"
        p, got = self.trace("record", 0, out, env)
        self.assertEqual(p.returncode, want_status, p.stdout[-2000:] + p.stderr[-3000:])
        self.assertEqual(len(self.runs(out)), want_runs)
        self.assertTrue(got and got["seen"], got)
        return got["seen"]

    def test_failed_launch_any_line(self):
        env = dict(self.env, MCL_NUMACTL=os.path.join(self.root, "no-such-dir", "numactl"))
        seen = self.lines_of(env, REFUSED, 0)
        for ln in seen:
            out = "%s-L%d" % (self.out, ln)
            p, got = self.trace("inject", ln, out, env)
            self.assertEqual(got["fired"], [ln])
            self.assertEqual(p.returncode, TERM_STATUS, (ln, p.stdout[-2000:] + p.stderr[-3000:]))
            self.assertEqual(self.runs(out), [], ln)
            self.assertIn("cancel", p.stderr, ln)
            self.assertNotIn("NOT MEASURED", p.stderr, ln)

    def test_acknowledged_launch_order(self):
        env = dict(self.env, FAKE_NUMACTL_BLOCK_TERM="1")
        seen = self.lines_of(env, 0, 1)
        go = marker_line("# the go is written here")
        self.assertIn(go, seen)
        before = seen[:seen.index(go)]
        self.assertTrue(before)
        for ln in seen:
            out = "%s-L%d" % (self.out, ln)
            calls = len(self.calls())
            p, got = self.trace("inject", ln, out, env)
            self.assertEqual(got["fired"], [ln])
            msg = (ln, p.stdout[-1500:] + p.stderr[-3000:])
            self.assertIn(len(self.calls()) - calls, (0, 1), msg)
            self.assertEqual(p.returncode, TERM_STATUS, msg)
            runs = self.runs(out)
            if ln in before:
                self.assertEqual(runs, [], msg)
            else:
                self.assertEqual(len(runs), 1, msg)
                meta, _ = load(runs[0])
                self.assertIs(meta["numa"]["numa_bound"], True, msg)
                self.assertEqual(meta["status"], "ok", msg)


class PlacementFromTheBinding(unittest.TestCase):
    BOUND = {"numa_bound": True, "reexec_under_numactl": True, "target_node": 1, "mempolicy_now": "bind:1"}
    TWO = "00010000-00011000 rw-p 00000000 00:00 0\n00011000-00012000 rw-p 00000000 00:00 0\n"
    CASES = [
        (TWO, "00010000 default anon=2 N0=1 N1=1 kernelpagesize_kB=4\n", 0x10000, 0x1000),
        (TWO, "00010000 default anon=1 N0=1 kernelpagesize_kB=4\n", 0x10000, 0x1000),
        (TWO, "00010000 default anon=1 dirty=1 N1=1 kernelpagesize_kB=4\n", 0x10000, 0x2000),
        (TWO, "00010000 default anon=1 N1=1 kernelpagesize_kB=4\n00011000 default anon=1 N1=1 kernelpagesize_kB=4\n",
         0x10000, 0x2000),
        ("00010000-00011000 rw-p 00000000 00:00 0\n00012000-00013000 rw-p 00000000 00:00 0\n",
         "00010000 default N1=1 kernelpagesize_kB=4\n00012000 default N1=1 kernelpagesize_kB=4\n", 0x10000, 0x3000),
        ("00010000-00014000 rw-p 00000000 00:00 0\n",
         "00010000 default N1=2 kernelpagesize_kB=4\n00012000 default N0=2 kernelpagesize_kB=4\n", 0x10000, 0x4000),
        ("00010000-00012000 rw-p 00000000 00:00 0\n", "00010000 default N1=2\n", 0x10000, 0x2000),
        ("00010000-00012000 rw-p 00000000 00:00 0\n", "00010000 default anon=2 dirty=2 N1=2 kernelpagesize_kB=4\n",
         0x10800, 0x1000),
        ("00200000-00600000 rw-p 00000000 00:00 0\n", "00200000 default huge anon=2 dirty=2 N0=2 kernelpagesize_kB=2048\n",
         0x3ff000, 0x2000),
        ("7f0100000000-7f0100800000 rw-s 00000000 00:05 9 /dev/nvidiactl\n",
         "7f0100000000 bind:1 file=/dev/nvidiactl dirty=2048 N1=2048 kernelpagesize_kB=4\n", 0x7f0100000000, 2048 * 4096),
        ("00010000-00014000 rw-p 00000000 00:00 0\n", "00010000 default anon=1 dirty=1 N1=1 kernelpagesize_kB=4\n",
         0x13000, 0x1000),
        ("00020000-00040000 rw-p 00000000 00:00 0\n", "00020000 default anon=32 N0=16 N1=16 kernelpagesize_kB=4\n",
         0x20000, 0x10000),
        ("00020000-00040000 rw-p 00000000 00:00 0\n", "00020000 bind:1 anon=0 kernelpagesize_kB=4\n", 0x20000, 0x10000),
        ("00020000-00040000 rw-p 00000000 00:00 0\n", None, 0x20000, 0x10000),
        (None, "00020000 default N1=4 kernelpagesize_kB=4\n", 0x20000, 0x10000),
        ("00900000-00a00000 rw-p 00000000 00:00 0\n", "00900000 default N1=4 kernelpagesize_kB=4\n", 0x20000, 0x10000),
        ("00020000-00030000 rw-s 00000000 00:05 9 /dev/nvidiactl\n7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]\n",
         "00020000 bind:0 file=/dev/nvidiactl\n7ffd00000000 bind:1 stack anon=3 dirty=3 N1=3 kernelpagesize_kB=4\n",
         0x20000, 0x10000),
    ]

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.proc = os.path.join(self.t.name, "proc")
        self.run_dir = os.path.join(self.t.name, "run")
        os.makedirs(os.path.join(self.proc, "self"))
        os.makedirs(self.run_dir)

    def tearDown(self):
        self.t.cleanup()

    def files(self, maps, numa_maps):
        for name, text in (("maps", maps), ("numa_maps", numa_maps)):
            path = os.path.join(self.proc, "self", name)
            if text is None:
                if os.path.exists(path):
                    os.remove(path)
            else:
                with open(path, "w") as f:
                    f.write(text)

    def place(self, addr, nbytes, binding):
        return numa.buffer_placement(addr, nbytes, proc=self.proc, binding=binding, run_dir=self.run_dir)

    def snapshots(self):
        with open(os.path.join(self.run_dir, SNAPSHOT_FILE)) as f:
            return json.load(f)

    def test_every_earlier_input_gives_no_buffer_wide_value(self):
        for maps, nmaps, addr, n in self.CASES:
            self.files(maps, nmaps)
            for binding in ({}, self.BOUND):
                r = self.place(addr, n, binding)
                what = (maps, nmaps, hex(addr), n, binding, r)
                self.assertEqual(sorted(r), sorted(PLACEMENT_KEYS), what)
                for k in REMOVED_KEYS:
                    self.assertNotIn(k, r, what)
                if binding:
                    self.assertEqual((r["placement"], r["target_node"]), ("bound", 1), what)
                    self.assertIn("--membind=1", r["basis"], what)
                    self.assertIn("not an observation", r["basis"], what)
                else:
                    self.assertEqual((r["placement"], r["target_node"]), ("unknown", None), what)
                    self.assertTrue(r["reason"], what)
                self.assertEqual(r["buffer"], {"start": "0x%x" % addr, "bytes": n}, what)

    def test_bound_means_requested_and_accepted(self):
        self.files(*self.CASES[0][:2])
        for binding in ({"numa_bound": True, "reexec_under_numactl": False, "target_node": 1},
                        {"numa_bound": False, "reexec_under_numactl": False, "target_node": 1,
                         "numa_bound_reason": "disabled by option (--numa-node none)"},
                        {"numa_bound": True, "reexec_under_numactl": True, "target_node": None}):
            r = self.place(0x10000, 0x1000, binding)
            self.assertEqual((r["placement"], r["target_node"]), ("unknown", None), (binding, r))

    def test_raw_lines_kept_and_labelled(self):
        maps = ("00400000-00500000 r-xp 00000000 08:01 1 /usr/bin/python3\n"
                "00010000-00011000 rw-p 00000000 00:00 0\n"
                "00011000-00012000 rw-p 00000000 00:00 0\n"
                "7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]\n")
        nmaps = ("00010000 default anon=2 N0=1 N1=1 kernelpagesize_kB=4\n"
                 "00400000 default file=/usr/bin/python3 mapped=10 N0=10 kernelpagesize_kB=4\n"
                 "7ffd00000000 default stack anon=3 dirty=3 N0=3 kernelpagesize_kB=4\n")
        self.files(maps, nmaps)
        r = self.place(0x10000, 0x1000, self.BOUND)
        self.assertEqual(r["snapshots"]["file"], SNAPSHOT_FILE)
        self.assertEqual(r["snapshots"]["entry"], 0)
        s = self.snapshots()
        self.assertIn("two non-atomic snapshots", s["label"])
        self.assertIn("DIAGNOSTIC", s["label"])
        (e,) = s["entries"]
        self.assertEqual(e["buffer"], {"start": "0x10000", "bytes": 0x1000})
        self.assertEqual(e["maps"]["lines"], ["00010000-00011000 rw-p 00000000 00:00 0"])
        self.assertEqual(e["numa_maps"]["lines"], ["00010000 default anon=2 N0=1 N1=1 kernelpagesize_kB=4"])
        self.assertIsNone(e["maps"]["error"])
        r = self.place(0x10800, 0x1000, {})
        self.assertEqual(r["snapshots"]["entry"], 1)
        e = self.snapshots()["entries"][1]
        self.assertEqual(e["maps"]["lines"], ["00010000-00011000 rw-p 00000000 00:00 0",
                                              "00011000-00012000 rw-p 00000000 00:00 0"])
        self.files(None, None)
        r = self.place(0x10000, 0x1000, self.BOUND)
        self.assertEqual(r["placement"], "bound")
        e = self.snapshots()["entries"][2]
        self.assertIsNone(e["maps"]["lines"])
        self.assertIn("cannot read", e["maps"]["error"])
        self.assertIsNone(e["numa_maps"]["lines"])


class PlacementBoundAndDisabled(BlockTermLauncher):
    def setUp(self):
        BlockTermLauncher.setUp(self)
        with open(os.path.join(self.proc, "self", "maps"), "w") as f:
            f.write("00001000-7ffc00000000 rw-p 00000000 00:00 0\n"
                    "7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]\n")
        with open(os.path.join(self.proc, "self", "numa_maps"), "w") as f:
            f.write("00001000 default anon=4 N0=2 N1=2 kernelpagesize_kB=4\n"
                    "7ffd00000000 default stack anon=3 dirty=3 N0=3 kernelpagesize_kB=4\n")

    def host(self, out, *extra):
        p = self.detect(out, *extra)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        (d,) = self.runs(out)
        meta, _ = load(d)
        return d, meta, [r for r in meta["regions"] if r["route"] == "host"][0]["host_numa"]

    def test_bound_and_disabled(self):
        d, meta, h = self.host(self.out)
        self.assertIs(meta["numa"]["numa_bound"], True)
        self.assertEqual(sorted(h), sorted(PLACEMENT_KEYS))
        self.assertEqual((h["placement"], h["target_node"]), ("bound", 1))
        with open(os.path.join(d, SNAPSHOT_FILE)) as f:
            s = json.load(f)
        self.assertIn("two non-atomic snapshots", s["label"])
        self.assertEqual(s["entries"][h["snapshots"]["entry"]]["maps"]["lines"],
                         ["00001000-7ffc00000000 rw-p 00000000 00:00 0"])
        d, meta, h = self.host(self.out + "-none", "--numa-node", "none")
        self.assertEqual((h["placement"], h["target_node"]), ("unknown", None))
        self.assertIn("disabled by option", h["reason"])
        self.assertTrue(os.path.exists(os.path.join(d, SNAPSHOT_FILE)))


class KernelListSyntax(unittest.TestCase):
    def plan(self, value, mode):
        return launcher_tests.UnknownMemoryMask.plan(self, "Name:\tpython\nMems_allowed_list:\t%s\n" % value, mode)

    def assertNoRequest(self, r, value):
        self.assertFalse(r["numa_bound"], (value, r))
        self.assertIsNone(r["bind_prefix"], (value, r))
        self.assertIsNone(r["target_node"], (value, r))
        self.assertIn("Mems_allowed_list", r["numa_bound_reason"])
        self.assertIn("malformed", r["numa_bound_reason"])

    def test_empty_elements_and_edge_commas(self):
        for value in ("1,,2", ",1-2", "1-2,", ",", ",,", "1,,", ",,2", "1-2,,"):
            for mode in ("near", "far"):
                self.assertNoRequest(self.plan(value, mode), value)

    def test_other_departures_from_the_list_syntax(self):
        for value in ("01", "1 ,2", "1, 2", "1-2-3", "-1", "1-", "2-1", "1--2", "+1", "1-+2", "1;2", "0x1"):
            for mode in ("near", "far"):
                self.assertNoRequest(self.plan(value, mode), value)

    def test_known_nonempty_controls(self):
        for value in ("1-2", "1,2", "0-2", "1-1,2"):
            r = self.plan(value, "near")
            self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=1"], value)
        for value, far in (("1-2", 2), ("1,2", 2), ("0-2", 0), ("1-1,2", 2)):
            r = self.plan(value, "far")
            self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=%d" % far], value)


class CampaignBindingOff(TS.SlurmTestBase):
    site = TS.TestJobImports.site
    package = TS.TestJobImports.package
    pinned_venv = TS.TestJobImports.pinned_venv
    PROBE = ('#!/bin/bash\nsource "$MCL_ROOT/code/measure-cost-law/slurm/common.sh"\n'
             'echo "NUMA-NODE=$MCL_NUMA_NODE"\nmcl_finish\n')

    def manifest_text(self):
        return "".join(self.read(m) for m in self.manifests())

    def test_default_near_inherited_ignored_and_none_by_option(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", MCL_NUMA_NODE="none")
        self.assertEqual(p.returncode, 0, p.stderr)
        n = len(TS.JOBS)
        self.assertEqual([e.get("MCL_NUMA_NODE") for e in self.sbatch_envs()], ["near"] * n)
        self.assertIn("numa_node=near", self.manifest_text())
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --numa-node none")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([e.get("MCL_NUMA_NODE") for e in self.sbatch_envs()][n:], ["none"] * n)
        self.assertIn("numa_node=none", self.manifest_text())
        self.assertIn("MCL_NUMA_NODE=none", self.manifest_text())
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run --numa-node none")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("MCL_NUMA_NODE=none", p.stdout)

    def test_other_values_refused_unechoed(self):
        for bad in ("far", "NONE", "SECRET42", "none,near"):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --numa-node %s" % bad)
            self.assertEqual(p.returncode, 2, (bad, p.stderr))
            self.assertIn("--numa-node", p.stderr)
            self.assertNotIn("SECRET42", p.stdout + p.stderr)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --numa-node")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])

    def test_job_scripts_pass_the_mode_to_the_programs_that_bind(self):
        want = '--numa-node "$MCL_NUMA_NODE"'
        for job in TS.JOBS:
            with open(os.path.join(TS.SLURM_SRC, job + ".sbatch")) as f:
                lines = [l for l in f.read().splitlines() if re.match(r"^\s*mcl \w+", l)]
            for l in lines:
                prog = re.match(r"^\s*mcl (\w+)", l).group(1)
                if prog in ("latency", "throughput", "detect"):
                    self.assertIn(want, l, (job, l))
                else:
                    self.assertNotIn("--numa-node", l, (job, l))

    def test_common_sh_takes_near_or_none_only(self):
        self.pinned_venv()
        path = os.path.join(self.base, "probe.sbatch")
        with open(path, "w") as f:
            f.write(self.PROBE)
        line = "MCL_ROOT=%s bash %s" % (self.root, path)
        p = self.sh(line)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("NUMA-NODE=near", p.stdout)
        p = self.sh(line, MCL_NUMA_NODE="none")
        self.assertIn("NUMA-NODE=none", p.stdout)
        p = self.sh(line, MCL_NUMA_NODE="far")
        self.assertEqual(p.returncode, 2, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertNotIn("NUMA-NODE=", p.stdout)


class MemoryMaskEmptyElement(BlockTermLauncher):
    def test_detect_with_an_empty_element_measures_nothing(self):
        with open(os.path.join(self.proc, "self", "status"), "w") as f:
            f.write("Name:\tpython\nCpus_allowed_list:\t0-7\nMems_allowed_list:\t0,,1\n")
        p = self.detect(self.out)
        rec = self.assertRefused(p, "malformed")
        self.assertIn("Mems_allowed_list", rec["numa_bound_reason"])
        self.assertIsNone(rec["bind_prefix"])
        self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
