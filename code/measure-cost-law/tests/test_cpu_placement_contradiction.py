import base64
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from unittest import mock

import helpers
from helpers import CODE_DIR

import test_cpu_placement as placement_tests
import test_cpu_placement_binding as binding_tests
from mcl import numa
from test_gpu_paths import load, py

REFUSED = binding_tests.REFUSED
SNAPSHOT_FILE = binding_tests.SNAPSHOT_FILE
DETECT = placement_tests.DETECT

_REJECT = 'if os.environ.get("FAKE_NUMACTL_REJECT") == "1":'
_HELPER = r'''_helper = os.environ.get("FAKE_NUMACTL_HELPER")
if _helper in ("ack", "none"):
    import subprocess as _sp
    _keep = ()
    if _helper == "ack":
        _keep = (int(args[args.index("--bound-child") + 1].split(",")[0]),)
    _h = _sp.Popen(["sleep", os.environ.get("FAKE_NUMACTL_HELPER_SECONDS", "300")], stdin=_sp.DEVNULL,
                   stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, pass_fds=_keep, start_new_session=True)
    with open(os.environ["FAKE_NUMACTL_HELPER_PID"], "w") as _f:
        _f.write("%d\n" % _h.pid)
'''
assert binding_tests.NUMACTL_STANDIN_BLOCK_TERM.count(_REJECT) == 1
NUMACTL_STANDIN_HELPER = binding_tests.NUMACTL_STANDIN_BLOCK_TERM.replace(_REJECT, _HELPER + _REJECT)


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


class ContradictedPlacement(binding_tests.BlockTermLauncher):
    def child(self, out, **child_env):
        return self.detect(out, FAKE_NUMACTL_CHILD_ENV=";".join("%s=%s" % kv for kv in sorted(child_env.items())))

    def assertContradicted(self, p, out, *parts):
        rec = self.assertRefused(p, "contradicts the requested binding", out)
        for part in parts:
            self.assertIn(part, rec["numa_bound_reason"])
        self.assertIs(rec["binding_verified"], False)
        self.assertEqual(rec["target_node"], 1)
        self.assertNotIn("Traceback", p.stderr)
        return rec

    def test_mask_and_policy_contradicted(self):
        p = self.child(self.out, MCL_TEST_ALLOWED_CPUS="2-5", MCL_PROC_ROOT=self.proc)
        self.assertContradicted(p, self.out, "CPU mask 2-5, not 4-5", "memory policy default, not bind:1")
        self.assertEqual(len(self.calls()), 1)

    def test_mask_alone_or_policy_alone_contradicted(self):
        out = self.out + "-mask"
        p = self.child(out, MCL_TEST_ALLOWED_CPUS="2-5")
        self.assertContradicted(p, out, "CPU mask 2-5, not 4-5")
        out = self.out + "-policy"
        p = self.child(out, MCL_PROC_ROOT=self.proc)
        self.assertContradicted(p, out, "memory policy default, not bind:1")
        self.assertEqual(len(self.calls()), 2)

    def test_unreadable_is_not_a_contradiction(self):
        nopol = os.path.join(self.root, "proc-nopolicy")
        shutil.copytree(self.proc, nopol)
        os.remove(os.path.join(nopol, "self", "numa_maps"))
        p = self.child(self.out, MCL_PROC_ROOT=nopol)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-3000:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertIs(meta["numa"]["numa_bound"], True)
        self.assertIsNone(meta["numa"]["binding_verified"])
        self.assertIn("memory policy cannot be read", meta["numa"]["binding_verified_reason"])
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(rows)
        self.assertNotIn("NOT MEASURED", p.stderr)


class HelperLauncher(binding_tests.BlockTermLauncher):
    def setUp(self):
        binding_tests.BlockTermLauncher.setUp(self)
        with open(os.path.join(self.root, "bin", "numactl.py"), "w") as f:
            f.write(NUMACTL_STANDIN_HELPER)
        self.pidf = os.path.join(self.root, "helper.pid")
        self.helper = None

    def tearDown(self):
        self.kill_helper()
        binding_tests.BlockTermLauncher.tearDown(self)

    def helper_pid(self):
        if self.helper is None and os.path.exists(self.pidf):
            with open(self.pidf) as f:
                self.helper = int(f.read().strip())
        return self.helper

    def kill_helper(self):
        pid = self.helper_pid()
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    def alive(self, pid):
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    def run_with_helper(self, out, helper, limit=60, **env):
        p = py(DETECT, out, extra_env=dict(self.env, FAKE_NUMACTL_HELPER=helper, FAKE_NUMACTL_HELPER_PID=self.pidf,
                                           **env), popen=True)
        t0 = time.monotonic()
        try:
            so, se = p.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            p.kill()
            so, se = p.communicate()
            pid = self.helper_pid()
            self.fail("the parent had not returned %d s after the start, while the helper (pid %s, alive: %s) held "
                      "a copy of the pipe: %s" % (limit, pid, pid is not None and self.alive(pid), se[-2000:]))
        return p, so, se, time.monotonic() - t0


class ExitedLauncher(HelperLauncher):
    def assertRefusedNow(self, p, so, se, elapsed):
        self.assertEqual(p.returncode, REFUSED, so[-2000:] + se[-3000:])
        self.assertEqual(self.runs(), [])
        self.assertIn("NOT MEASURED", se)
        self.assertIn("set_mempolicy", se)
        rec = binding_tests.refusal_record(se)
        self.assertIsNotNone(rec, se[-3000:])
        self.assertIs(rec["numa_bound"], False)
        self.assertIn("status 1", rec["numa_bound_reason"])
        self.assertEqual(len(self.calls()), 1)
        self.assertLess(elapsed, 60)

    def test_helper_holds_the_ack_writer(self):
        p, so, se, elapsed = self.run_with_helper(self.out, "ack", FAKE_NUMACTL_REJECT="1")
        self.assertRefusedNow(p, so, se, elapsed)
        pid = self.helper_pid()
        self.assertIsNotNone(pid)
        self.assertTrue(self.alive(pid), "the helper had already exited: this did not test a held descriptor")

    def test_control_helper_without_the_descriptor(self):
        p, so, se, elapsed = self.run_with_helper(self.out, "none", FAKE_NUMACTL_REJECT="1")
        self.assertRefusedNow(p, so, se, elapsed)
        self.assertTrue(self.alive(self.helper_pid()))

    def test_control_helper_holds_the_ack_writer_and_the_program_starts(self):
        p, so, se, _ = self.run_with_helper(self.out, "ack")
        self.assertEqual(p.returncode, 0, so[-2000:] + se[-3000:])
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertIs(meta["numa"]["numa_bound"], True)
        self.assertIs(meta["numa"]["binding_verified"], True)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(rows)
        self.assertEqual(len(self.calls()), 1)


def plan_bytes(status, mode):
    with tempfile.TemporaryDirectory() as t:
        sysfs, proc = placement_tests.mock_machine(t, nodes=((0, "0-3"), (1, "4-7"), (2, "8-11")), mems="1-2")
        with open(os.path.join(proc, "self", "status"), "wb") as f:
            f.write(status)
        return numa.plan("0000:18:00.0", mode, True, sysfs=sysfs, proc=proc, allowed=(4, 5),
                         numactl="/usr/bin/numactl")


class WholeValue(unittest.TestCase):
    NEAR = ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=1"]
    FAR = ["/usr/bin/numactl", "--physcpubind=4-5", "--membind=2"]

    def assertNoRequest(self, status, what):
        for mode in ("near", "far"):
            r = plan_bytes(status, mode)
            msg = (what, mode, r)
            self.assertFalse(r["numa_bound"], msg)
            self.assertIsNone(r["bind_prefix"], msg)
            self.assertIsNone(r["target_node"], msg)
            self.assertIn("Mems_allowed_list", r["numa_bound_reason"], msg)
            self.assertIn("malformed", r["numa_bound_reason"], msg)

    def test_the_reports_case(self):
        self.assertNoRequest(b"Name:\tpython\nMems_allowed_list:\t1-2\x0b,\n", "1-2 VT ,")

    def test_characters_that_were_split_at_or_stripped(self):
        for value in (b"1-2\x0c,", b"1-2\x1c,", b"1-2\x1d,", b"1-2\x1e,", b"1-2\r,", b"1-2\r", b"1-2\xc2\x85,",
                      b"1-2\xe2\x80\xa8,", b"1-2\xe2\x80\xa9", b"1-2 ", b" 1-2", b"\t1-2", b"1-2\t", b"1-2\x00",
                      b"1-2\xff"):
            self.assertNoRequest(b"Name:\tpython\nMems_allowed_list:\t" + value + b"\n", value)

    def test_separator_and_terminator(self):
        self.assertNoRequest(b"Name:\tpython\nMems_allowed_list: 1-2\n", "blank separator")
        self.assertNoRequest(b"Name:\tpython\nMems_allowed_list:1-2\n", "no separator")
        self.assertNoRequest(b"Name:\tpython\nMems_allowed_list:\t\t1-2\n", "two tabs")
        self.assertNoRequest(b"Name:\tpython\nMems_allowed_list:\t1-2", "no line feed at the end of the record")

    def test_valid_control_still_binds(self):
        status = b"Name:\tpython\nCpus_allowed_list:\t0-11\nMems_allowed_list:\t1-2\nvoluntary_ctxt_switches:\t1\n"
        self.assertEqual(plan_bytes(status, "near")["bind_prefix"], self.NEAR)
        self.assertEqual(plan_bytes(status, "far")["bind_prefix"], self.FAR)
        self.assertEqual(plan_bytes(status, "near")["mems_allowed_list"], "1-2")

    def test_other_records_are_not_decoded(self):
        status = b"Name:\tpy\xffthon\nMems_allowed_list:\t1-2\n"
        self.assertEqual(plan_bytes(status, "near")["bind_prefix"], self.NEAR)
        self.assertEqual(plan_bytes(status, "far")["bind_prefix"], self.FAR)


class MemoryMaskControlCharacter(binding_tests.BlockTermLauncher):
    def test_detect_with_the_reports_value_measures_nothing(self):
        with open(os.path.join(self.proc, "self", "status"), "wb") as f:
            f.write(b"Name:\tpython\nCpus_allowed_list:\t0-7\nMems_allowed_list:\t0-1\x0b,\n")
        for mode in ("near", "far"):
            out = "%s-%s" % (self.out, mode)
            p = self.detect(out, "--numa-node", mode)
            rec = self.assertRefused(p, "malformed", out)
            self.assertIn("Mems_allowed_list", rec["numa_bound_reason"])
            self.assertIsNone(rec["bind_prefix"])
        self.assertEqual(self.calls(), [])


class Snapshots(unittest.TestCase):
    BOUND = binding_tests.PlacementFromTheBinding.BOUND
    STACK_MAPS = b"7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]\n"
    STACK_NMAPS = b"7ffd00000000 default stack anon=3 dirty=3 N0=3 kernelpagesize_kB=4\n"

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.proc = os.path.join(self.t.name, "proc")
        self.run_dir = os.path.join(self.t.name, "run")
        os.makedirs(os.path.join(self.proc, "self"))
        os.makedirs(self.run_dir)

    def tearDown(self):
        self.t.cleanup()

    def files(self, maps, numa_maps):
        for name, data in (("maps", maps), ("numa_maps", numa_maps)):
            with open(os.path.join(self.proc, "self", name), "wb") as f:
                f.write(data)

    def place(self, addr, nbytes, binding=None, run_dir=None):
        return numa.buffer_placement(addr, nbytes, proc=self.proc, binding=self.BOUND if binding is None else binding,
                                     run_dir=self.run_dir if run_dir is None else run_dir)

    def entry(self, r):
        with open(os.path.join(self.run_dir, SNAPSHOT_FILE)) as f:
            return json.load(f)["entries"][r["snapshots"]["entry"]]

    def test_non_intersecting_non_utf8_pathname(self):
        bad = b"00001000-00002000 r--p 00000000 08:01 7 /tmp/\xff.so"
        self.files(bad + b"\n" + b"00010000-00011000 rw-p 00000000 00:00 0\n" + self.STACK_MAPS,
                   b"00010000 bind:1 anon=1 N1=1 kernelpagesize_kB=4\n" + self.STACK_NMAPS)
        r = self.place(0x10000, 0x1000)
        self.assertEqual((r["placement"], r["target_node"]), ("bound", 1))
        e = self.entry(r)
        self.assertIsNone(e["maps"]["error"])
        self.assertEqual(e["maps"]["records_base64"], [b64(b"00010000-00011000 rw-p 00000000 00:00 0")])
        self.assertEqual(e["maps"]["lines"], ["00010000-00011000 rw-p 00000000 00:00 0"])
        self.assertEqual(e["numa_maps"]["records_base64"], [b64(b"00010000 bind:1 anon=1 N1=1 kernelpagesize_kB=4")])

    def test_intersecting_non_utf8_pathname_is_recoverable(self):
        rec_m = b"00010000-00012000 rw-s 00000000 08:01 7 /dev/shm/\xff\xfe buf"
        rec_n = b"00010000 bind:1 file=/dev/shm/\xff\xfe\\012buf dirty=2 N1=2 kernelpagesize_kB=4"
        self.files(rec_m + b"\n" + self.STACK_MAPS, rec_n + b"\n" + self.STACK_NMAPS)
        for binding in (self.BOUND, {}):
            r = self.place(0x10000, 0x2000, binding)
            e = self.entry(r)
            for name, raw in (("maps", rec_m), ("numa_maps", rec_n)):
                self.assertIsNone(e[name]["error"])
                (got,) = e[name]["records_base64"]
                self.assertEqual(base64.b64decode(got), raw)
                (line,) = e[name]["lines"]
                self.assertIn("\\xff\\xfe", line)
            self.assertIn(r["placement"], ("bound", "unknown"))

    def test_complete_lf_records(self):
        rec = b"00010000-00011000 rw-p 00000000 08:01 7 /a\x0bb\x0cc\rd\x1ce\x85f"
        tail = b"00011000-00012000 rw-p 00000000 00:00 0"
        self.files(rec + b"\n" + tail, b"00010000 default\x0bstack N0=1 kernelpagesize_kB=4\n")
        r = self.place(0x10000, 0x2000)
        e = self.entry(r)
        self.assertEqual([base64.b64decode(x) for x in e["maps"]["records_base64"]], [rec])
        self.assertEqual(e["maps"]["unterminated_bytes"], len(tail))
        self.assertEqual(e["numa_maps"]["unterminated_bytes"], 0)
        self.assertEqual([base64.b64decode(x) for x in e["numa_maps"]["records_base64"]],
                         [b"00010000 default\x0bstack N0=1 kernelpagesize_kB=4"])
        with open(os.path.join(self.run_dir, SNAPSHOT_FILE)) as f:
            self.assertIn("LF", json.load(f)["label"])

    def test_failures_are_recorded_and_never_raised(self):
        self.files(b"00010000-00011000 rw-p 00000000 00:00 0\n", b"00010000 bind:1 N1=1 kernelpagesize_kB=4\n")
        with mock.patch.object(numa, "_maps_lines", side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "x")):
            r = self.place(0x10000, 0x1000)
        self.assertEqual((r["placement"], r["target_node"]), ("bound", 1))
        e = self.entry(r)
        self.assertIsNone(e["maps"]["records_base64"])
        self.assertIn("UnicodeDecodeError", e["maps"]["error"])
        self.assertIsNone(e["numa_maps"]["error"])
        with mock.patch.object(numa.json, "dump", side_effect=TypeError("cannot serialise")):
            r = self.place(0x10000, 0x1000)
        self.assertEqual(r["placement"], "bound")
        self.assertIsNone(r["snapshots"]["file"])
        self.assertIn("TypeError", r["snapshots"]["error"])
        os.chmod(os.path.join(self.proc, "self", "maps"), 0)
        try:
            if os.geteuid() != 0:
                r = self.place(0x10000, 0x1000)
                self.assertIn("cannot read", self.entry(r)["maps"]["error"])
        finally:
            os.chmod(os.path.join(self.proc, "self", "maps"), 0o600)

    def test_policy_reader_takes_bytes(self):
        self.files(b"", b"00001000 default file=/tmp/\xff.so mapped=1 N0=1 kernelpagesize_kB=4\n"
                        b"7ffd00000000 bind:1 stack anon=3 dirty=3 N1=3 kernelpagesize_kB=4\n")
        self.assertEqual(numa.mempolicy_now(self.proc), ("bind:1", None))


class SnapshotsEndToEnd(binding_tests.BlockTermLauncher):
    def run_none(self, out, maps, numa_maps):
        with open(os.path.join(self.proc, "self", "maps"), "wb") as f:
            f.write(maps)
        with open(os.path.join(self.proc, "self", "numa_maps"), "wb") as f:
            f.write(numa_maps)
        p = self.detect(out, "--numa-node", "none")
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-3000:])
        (d,) = self.runs(out)
        meta, rows = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(rows)
        h = [r for r in meta["regions"] if r["route"] == "host"][0]["host_numa"]
        self.assertEqual(h["placement"], "unknown")
        with open(os.path.join(d, SNAPSHOT_FILE)) as f:
            return json.load(f)["entries"][h["snapshots"]["entry"]]

    STACK_MAPS = b"7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]\n"
    STACK_NMAPS = b"7ffd00000000 default stack anon=3 dirty=3 N0=3 kernelpagesize_kB=4\n"

    def test_unrelated_mapping_ascii_control_and_non_utf8(self):
        for byte in (b"x", b"\xff"):
            out = "%s-%02x" % (self.out, byte[0])
            e = self.run_none(out, b"00001000-00002000 r--p 00000000 08:01 7 /tmp/lib" + byte + b".so\n" +
                              self.STACK_MAPS, self.STACK_NMAPS)
            self.assertIsNone(e["maps"]["error"], byte)
            self.assertEqual(e["maps"]["records_base64"], [], byte)

    def test_intersecting_mapping_non_utf8(self):
        rec_m = b"00001000-7ffc00000000 rw-s 00000000 08:01 7 /dev/shm/\xff\xfe"
        rec_n = b"00001000 default file=/dev/shm/\xff\xfe anon=4 N0=2 N1=2 kernelpagesize_kB=4"
        e = self.run_none(self.out, rec_m + b"\n" + self.STACK_MAPS, rec_n + b"\n" + self.STACK_NMAPS)
        self.assertEqual([base64.b64decode(x) for x in e["maps"]["records_base64"]], [rec_m])
        self.assertEqual([base64.b64decode(x) for x in e["numa_maps"]["records_base64"]], [rec_n])


if __name__ == "__main__":
    unittest.main()
