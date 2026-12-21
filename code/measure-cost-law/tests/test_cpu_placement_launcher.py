import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import helpers
from helpers import CODE_DIR

import test_cpu_placement as placement_tests
from mcl import evidence, numa, throughput
from test_gpu_paths import FAKE, RUN_DIR, edit_csv, load, py

_EXEC = "os.execvpe(args[0], args, env)\n"
_EPILOGUE = r'''
import time as _time
if os.environ.get("FAKE_NUMACTL_ALL_VMAS") == "1" and policy is not None:
    _nm = os.path.join(nproc, "self", "numa_maps")
    _lines = []
    for _line in open(_nm).read().splitlines():
        _w = _line.split()
        if len(_w) > 1 and _w[1] == "default":
            _w[1] = policy
        _lines.append(" ".join(_w))
    open(_nm, "w").write("\n".join(_lines) + "\n")
if os.environ.get("FAKE_NUMACTL_STARTED_FILE"):
    open(os.environ["FAKE_NUMACTL_STARTED_FILE"], "a").close()
if os.environ.get("FAKE_NUMACTL_SLEEP"):
    _time.sleep(float(os.environ["FAKE_NUMACTL_SLEEP"]))
for _kv in [x for x in os.environ.get("FAKE_NUMACTL_CHILD_ENV", "").split(";") if x]:
    _k, _, _v = _kv.partition("=")
    env[_k] = _v
_mode = os.environ.get("FAKE_NUMACTL_FDS")
if _mode in ("close", "reuse"):
    _state = os.environ.get("FAKE_NUMACTL_STATE") or tempfile.gettempdir()
    for _fd in range(3, 256):
        try:
            os.fstat(_fd)
        except OSError:
            continue
        os.close(_fd)
        if _mode == "reuse":
            _f = os.open(os.path.join(_state, "reused-%d" % _fd), os.O_RDWR | os.O_CREAT, 0o600)
            if _f != _fd:
                os.dup2(_f, _fd)
                os.close(_f)
            os.set_inheritable(_fd, True)
''' + _EXEC
assert placement_tests.FAKE_NUMACTL_PY.count(_EXEC) == 1
NUMACTL_STANDIN_EPILOGUE = placement_tests.FAKE_NUMACTL_PY.replace(_EXEC, _EPILOGUE)

DETECT = placement_tests.DETECT


class Launcher(placement_tests.Machine):
    def setUp(self):
        placement_tests.Machine.setUp(self)
        with open(os.path.join(self.root, "bin", "numactl.py"), "w") as f:
            f.write(NUMACTL_STANDIN_EPILOGUE)

    def detect(self, out, **env):
        return py(DETECT, out, extra_env=dict(self.env, **env))


class LostAcknowledgement(Launcher):
    WRONG_IN_CHILD = "FAKE_WRONG_CHAINS=5"

    def test_control_descriptors_preserved(self):
        p = self.detect(self.out, FAKE_NUMACTL_CHILD_ENV=self.WRONG_IN_CHILD)
        self.assertEqual(p.returncode, 3, p.stdout[-2000:] + p.stderr[-2000:])
        runs = self.runs()
        self.assertEqual(len(runs), 1, runs)
        meta, _ = load(runs[0])
        self.assertIs(meta["numa"]["numa_bound"], True)
        self.assertIs(meta["numa"]["reexec_under_numactl"], True)
        self.assertEqual(meta["status"], "check_failed")
        self.assertEqual(len(self.calls()), 1)

    def lost(self, mode):
        p = self.detect(self.out, FAKE_NUMACTL_CHILD_ENV=self.WRONG_IN_CHILD, FAKE_NUMACTL_FDS=mode)
        self.assertEqual(self.runs(), [], p.stderr[-3000:])
        self.assertEqual(p.returncode, 7, p.stdout[-2000:] + p.stderr[-2000:])
        m = re.search(r"^mcl\.numa: numa record \(not measured\): (\{.*\})$", p.stderr, re.M)
        self.assertIsNotNone(m, p.stderr[-2000:])
        n = json.loads(m.group(1))
        self.assertIs(n["numa_bound"], False)
        self.assertFalse(n["reexec_under_numactl"])
        self.assertIn("handshake", n["numa_bound_reason"])
        self.assertEqual(len(self.calls()), 1)
        self.assertIn("handshake", p.stderr)

    def test_launcher_closes_the_extra_descriptors(self):
        self.lost("close")

    def test_launcher_reuses_the_extra_descriptor_numbers(self):
        self.lost("reuse")

    def test_bound_child_without_a_handshake_runs_nothing(self):
        out = self.out + "-direct"
        token = "0123456789abcdef0123456789abcdef"
        env = dict(os.environ, PYTHONPATH=FAKE + os.pathsep + RUN_DIR, **self.env)
        cmd = [helpers.gpu_python(), "-m", "mcl.numa", "--bound-child", "900,901,%s" % token] + DETECT + ["--out-root", out]
        p = subprocess.run(cmd, cwd=RUN_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        self.assertEqual(p.returncode, numa.NOACK_STATUS, p.stderr[-2000:])
        self.assertIn("handshake", p.stderr)
        self.assertEqual(self.runs(out), [])
        ack_r, ack_w = os.pipe()
        go_r, go_w = os.pipe()
        cmd[cmd.index("--bound-child") + 1] = "%d,%d,%s" % (ack_w, go_r, token)
        c = subprocess.Popen(cmd, cwd=RUN_DIR, env=env, pass_fds=(ack_w, go_r), stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, universal_newlines=True)
        os.close(ack_w)
        os.close(go_r)
        got = b""
        while len(got) < 33:
            chunk = os.read(ack_r, 33 - len(got))
            if not chunk:
                break
            got += chunk
        os.close(ack_r)
        self.assertEqual(got, b"S" + token.encode())
        os.write(go_w, b"G" + b"f" * 32 + b"\n{}")
        os.close(go_w)
        _, err = c.communicate(timeout=120)
        self.assertEqual(c.returncode, numa.NOACK_STATUS, err[-2000:])
        self.assertEqual(self.runs(out), [])


class Cancellation(Launcher):
    def test_term_before_the_start_ends_without_a_run(self):
        marker = os.path.join(self.root, "launcher-started")
        p = py(DETECT, self.out, extra_env=dict(self.env, FAKE_NUMACTL_SLEEP="60", FAKE_NUMACTL_STARTED_FILE=marker),
               popen=True)
        try:
            deadline = time.time() + 120
            while not os.path.exists(marker):
                if p.poll() is not None or time.time() > deadline:
                    self.fail("the launcher did not start: %r" % (p.communicate(timeout=60),))
                time.sleep(0.05)
            time.sleep(0.3)
            p.send_signal(signal.SIGTERM)
            out, err = p.communicate(timeout=120)
        finally:
            if p.poll() is None:
                p.kill()
                p.communicate()
        self.assertEqual(p.returncode, 128 + signal.SIGTERM, out[-2000:] + err[-2000:])
        self.assertEqual(self.runs(), [])
        self.assertEqual(len(self.calls()), 1)
        self.assertIn("cancel", err)


class UnknownMemoryMask(unittest.TestCase):
    def plan(self, status=None, mode="far", remove=False, chmod=None):
        with tempfile.TemporaryDirectory() as t:
            sysfs, proc = placement_tests.mock_machine(t, nodes=((0, "0-3"), (1, "4-7"), (2, "8-11")), mems="1-2")
            path = os.path.join(proc, "self", "status")
            if status is not None:
                with open(path, "w") as f:
                    f.write(status)
            if remove:
                os.remove(path)
            if chmod is not None:
                os.chmod(path, chmod)
            try:
                return numa.plan("0000:18:00.0", mode, True, sysfs=sysfs, proc=proc, allowed=(4, 5),
                                 numactl="/usr/bin/numactl")
            finally:
                if chmod is not None:
                    os.chmod(path, 0o600)

    def assertNoRequest(self, r, why):
        self.assertFalse(r["numa_bound"], r)
        self.assertIsNone(r["bind_prefix"], r)
        self.assertIsNone(r["target_node"], r)
        self.assertIn("Mems_allowed_list", r["numa_bound_reason"])
        self.assertIn(why, r["numa_bound_reason"])

    def test_field_missing(self):
        for mode in ("near", "far"):
            self.assertNoRequest(self.plan("Name:\tpython\nCpus_allowed_list:\t0-11\n", mode), "no Mems_allowed_list")

    def test_status_unreadable_or_absent(self):
        for mode in ("near", "far"):
            self.assertNoRequest(self.plan(mode=mode, remove=True), "cannot read")
            if os.geteuid() != 0:
                self.assertNoRequest(self.plan(mode=mode, chmod=0), "cannot read")

    def test_malformed(self):
        for bad in ("1-x", "2-1", "abc", "1;2"):
            for mode in ("near", "far"):
                self.assertNoRequest(self.plan("Mems_allowed_list:\t%s\n" % bad, mode), "malformed")
        for mode in ("near", "far"):
            self.assertNoRequest(self.plan("Mems_allowed_list:\t1\nMems_allowed_list:\t2\n", mode), "malformed")

    def test_empty(self):
        for mode in ("near", "far"):
            self.assertNoRequest(self.plan("Mems_allowed_list:\t\n", mode), "empty")

    def test_known_nonempty_mask_still_binds(self):
        r = self.plan("Mems_allowed_list:\t1-2\n", "near")
        self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=1"])
        r = self.plan("Mems_allowed_list:\t1-2\n", "far")
        self.assertEqual(r["bind_prefix"], ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=2"])


class MemoryMaskEndToEnd(Launcher):
    def test_detect_with_the_field_missing_runs_unbound_once(self):
        with open(os.path.join(self.proc, "self", "status"), "w") as f:
            f.write("Name:\tpython\nCpus_allowed_list:\t0-7\n")
        p = self.detect(self.out)
        self.assertEqual(p.returncode, 7, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertEqual(self.runs(), [])
        m = re.search(r"^mcl\.numa: numa record \(not measured\): (\{.*\})$", p.stderr, re.M)
        self.assertIsNotNone(m, p.stderr[-2000:])
        n = json.loads(m.group(1))
        self.assertIs(n["numa_bound"], False)
        self.assertIn("Mems_allowed_list", n["numa_bound_reason"])
        self.assertIsNone(n["bind_prefix"])
        self.assertEqual(self.calls(), [])


THR1 = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "4", "--target-reads", "40", "--max-rounds", "20",
        "--routes", "hbm", "--reps", "1", "--warmup", "0"]
LABEL = "hbm/64KiB/c=4"

WRITER = r'''
import sys
from mcl import common, throughput
real = common.timing_fields
mode = sys.argv[1]


def patched(r):
    f = real(r)
    if mode == "blank":
        f["timing"] = ""
    elif mode == "response":
        f["timing"] = "response"
    elif mode == "drop":
        f.pop("timing")
    return f


common.timing_fields = patched
sys.exit(throughput.main(sys.argv[2:]))
'''


class ServiceInterval(placement_tests.PlacementBase):
    def summary(self, d):
        throughput.write_summary(d)
        with open(os.path.join(d, "summary.csv")) as f:
            s = [r for r in csv.DictReader(f) if r.get("route") == "hbm" and r.get("median") not in ("", None)]
        with open(os.path.join(d, "best_observed.csv")) as f:
            b = [r for r in csv.DictReader(f) if r.get("route") == "hbm"]
        return s, b

    def test_the_rule(self):
        checks = {"hbm/65536/c=4": {"ok": True, "chains": 4, "rounds": 10, "fanout": 1}}
        good = {"route": "hbm", "size_bytes": "65536", "chains": "4", "rounds": "10", "fanout": "1", "warmup": "0",
                "config_check": "passed", "logical_lines_per_s": "1.0e+09", "timing": "service", "hold_ok": "1",
                "device_service_ms": "0.5", "chain_ms": "0.4"}
        self.assertTrue(throughput.eligible(good, checks))
        self.assertTrue(throughput.eligible(dict(good, hold_ok=1), checks))
        for change in ({"timing": ""}, {"timing": "response"}, {"timing": None}, {"timing": "Service"},
                       {"hold_ok": "0"}, {"hold_ok": ""}, {"device_service_ms": "0"}, {"device_service_ms": "nan"},
                       {"chain_ms": ""}, {"chain_ms": "inf"}, {"logical_lines_per_s": "0"},
                       {"logical_lines_per_s": "nan"}):
            self.assertFalse(throughput.eligible(dict(good, **change), checks), change)
        r = dict(good)
        del r["timing"]
        self.assertFalse(throughput.eligible(r, checks))

    def test_reader_missing_or_non_service_timing_counts_nowhere(self):
        self.ok(py(THR1, self.out))
        (d,) = self.runs()
        self.assertEqual(evidence.run_problems(d, "throughput"), [])
        s, b = self.summary(d)
        self.assertEqual([(r["chains"], r["n"], r["n_hold_failures_excluded"]) for r in s], [("4", "1", "0")])
        self.assertEqual(len(b), 1)
        meta, rows = load(d)
        self.assertEqual(evidence.raw_counts("throughput", rows, None, meta), {LABEL: 1})
        for name, change in (("blank", lambda r: dict(r, timing="")), ("response", lambda r: dict(r, timing="response")),
                             ("drop", None)):
            d2 = d + "-" + name
            shutil.copytree(d, d2)
            path = os.path.join(d2, "results.csv")
            if change is not None:
                edit_csv(path, change)
            else:
                with open(path, newline="") as f:
                    rd = csv.DictReader(f)
                    fields, data = [x for x in rd.fieldnames if x != "timing"], list(rd)
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(data)
            meta2, rows2 = load(d2)
            self.assertEqual(evidence.raw_counts("throughput", rows2, None, meta2), {}, name)
            probs = evidence.run_problems(d2, "throughput")
            self.assertTrue(any(LABEL in x for x in probs), (name, probs))
            s, b = self.summary(d2)
            self.assertEqual((s, b), ([], []), name)

    def test_writer_counts_with_the_same_rule(self):
        script = os.path.join(helpers.build_dir(), "interval_writer.py")
        with open(script, "w") as f:
            f.write(WRITER)
        env = dict(os.environ, PYTHONPATH=FAKE + os.pathsep + RUN_DIR)
        for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB", "MCL_HOST_SIZE", "MCL_CONSTRAINT", "SLURM_CLUSTER_NAME"):
            env.pop(k, None)
        for mode, rc in (("none", 0), ("blank", 5), ("response", 5), ("drop", 5)):
            out = self.out + "-" + mode
            p = subprocess.run([helpers.gpu_python(), script, mode] + THR1[1:] + ["--out-root", out], cwd=RUN_DIR, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            self.assertEqual(p.returncode, rc, (mode, p.stdout[-2000:] + p.stderr[-2000:]))
            (d,) = self.runs(out)
            meta, rows = load(d)
            self.assertEqual(len(rows), 1)
            s, b = self.summary(d)
            if mode == "none":
                self.assertEqual(meta["coverage"]["rows"], {LABEL: 1})
                self.assertEqual((len(s), len(b)), (1, 1))
            else:
                self.assertEqual(meta["coverage"]["rows"].get(LABEL, 0), 0, mode)
                self.assertIn(LABEL, meta["coverage"]["missing"], mode)
                self.assertEqual(meta["status"], "incomplete", mode)
                self.assertEqual((s, b), ([], []), mode)


if __name__ == "__main__":
    unittest.main()
