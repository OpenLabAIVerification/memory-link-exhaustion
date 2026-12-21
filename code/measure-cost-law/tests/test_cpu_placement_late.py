import argparse
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import helpers
from helpers import CODE_DIR

import test_cpu_placement as placement_tests
import test_cpu_placement_binding as binding_tests
from mcl import evidence, numa, runlog
from test_gpu_paths import FAKE, load, py

REFUSED = binding_tests.REFUSED
DETECT = placement_tests.DETECT
LATENCY_HOST = ["mcl.latency", "--sizes", "64KiB", "--reads", "20", "--warm-reads", "2", "--reps", "1",
                "--routes", "hbm,host"]
THROUGHPUT_HOST = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "4", "--target-reads", "40",
                   "--max-rounds", "20", "--routes", "hbm,host", "--reps", "1", "--warmup", "0"]

LATE_HOOK = r'''
# test_cpu_placement_late (test only). Imported at start-up by the bound child alone: the stand-in numactl puts this
# directory first on the launched program's PYTHONPATH. Wraps the two placement readers of mcl.numa.
import json, os, warnings
warnings.filterwarnings("ignore", message=".*found in sys.modules.*", category=RuntimeWarning)  # -m mcl.numa
import mcl.numa as _numa

_FROM = int(os.environ.get("FAKE_LATE_FROM") or "2")
_CPUS = os.environ.get("FAKE_LATE_CPUS")
_POLICY = os.environ.get("FAKE_LATE_POLICY")
_LOG = os.environ.get("FAKE_LATE_LOG")
_n = {"cpus": 0, "policy": 0}
_real_cpus, _real_policy = _numa.allowed_cpus, _numa.mempolicy_now


def _log(which, value):
    if _LOG:
        with open(_LOG, "a") as f:
            f.write(json.dumps({"reader": which, "read": _n[which], "value": value}) + "\n")


def allowed_cpus():
    _n["cpus"] += 1
    v = _real_cpus()
    if _CPUS and _n["cpus"] >= _FROM:
        v = _numa.parse_cpulist(_CPUS)
    _log("cpus", _numa.format_cpulist(v) if v is not None else None)
    return v


def mempolicy_now(proc=None):
    _n["policy"] += 1
    v = _real_policy(proc)
    if _POLICY and _n["policy"] >= _FROM:
        v = (None, "unreadable (test hook)") if _POLICY == "unreadable" else (_POLICY, None)
    _log("policy", v[0])
    return v


_numa.allowed_cpus, _numa.mempolicy_now = allowed_cpus, mempolicy_now
'''


class Late(binding_tests.BlockTermLauncher):
    def setUp(self):
        binding_tests.BlockTermLauncher.setUp(self)
        self.hook = os.path.join(self.root, "late-hook")
        os.makedirs(self.hook)
        with open(os.path.join(self.hook, "sitecustomize.py"), "w") as f:
            f.write(LATE_HOOK)
        self.late_log = os.path.join(self.root, "late.log")

    def run_late(self, cmd, out, **late):
        child_path = os.pathsep.join([self.hook, FAKE, helpers.run_dir()])
        env = dict(self.env, FAKE_LATE_LOG=self.late_log, FAKE_NUMACTL_CHILD_ENV="PYTHONPATH=" + child_path, **late)
        return py(cmd, out, extra_env=env)

    def reads(self, which):
        if not os.path.exists(self.late_log):
            return []
        with open(self.late_log) as f:
            recs = [json.loads(line) for line in f if line.strip()]
        return [r["value"] for r in recs if r["reader"] == which]

    def assertFirstCheckSawTheBinding(self, cpus_later=None, policy_later=None):
        cpus, pol = self.reads("cpus"), self.reads("policy")
        self.assertGreaterEqual(len(cpus), 2, cpus)
        self.assertGreaterEqual(len(pol), 2, pol)
        self.assertEqual((cpus[0], pol[0]), ("4-5", "bind:1"), (cpus, pol))
        if cpus_later is not None:
            self.assertIn(cpus_later, cpus[1:])
        if policy_later is not None:
            self.assertIn(policy_later, pol[1:])

    def assertLateRefusal(self, p, out, program, *parts):
        self.assertEqual(p.returncode, REFUSED, p.stdout[-2000:] + p.stderr[-3000:])
        self.assertIn("NOT MEASURED", p.stderr)
        self.assertIn("--numa-node none", p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        rec = binding_tests.refusal_record(p.stderr)
        self.assertIsNotNone(rec, p.stderr[-3000:])
        self.assertIs(rec["numa_bound"], False)
        self.assertIs(rec["binding_verified"], False)
        self.assertIs(rec["reexec_under_numactl"], True)
        self.assertEqual(rec["target_node"], 1)
        self.assertIn("contradicts the requested binding", rec["numa_bound_reason"])
        for part in parts:
            self.assertIn(part, rec["numa_bound_reason"])
        self.assertEqual(len(self.calls()), 1)
        for d in self.runs(out):
            for name in ("results.csv", "launches.csv", "summary.csv", "tslow.csv", "best_observed.csv"):
                self.assertFalse(os.path.exists(os.path.join(d, name)), (d, name))
            meta, rows = load(d)
            self.assertEqual(rows, [])
            self.assertEqual(meta["program"], program)
            self.assertEqual(meta["status"], "not_measured")
            self.assertNotEqual(meta["status"], "ok")
            self.assertIs(meta["numa"]["binding_verified"], False)
            self.assertIs(meta["numa"]["numa_bound"], False)
            for part in parts:
                self.assertIn(part, meta["numa"]["numa_bound_reason"])
            probs = evidence.run_problems(d, program)
            self.assertTrue(any("binding_verified" in x for x in probs), probs)
            with open(os.path.join(d, "stderr.log")) as f:
                self.assertIn("NOT MEASURED", f.read())
        return rec

    def assertBoundRun(self, p, out, program, verified):
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-3000:])
        (d,) = self.runs(out)
        meta, rows = load(d)
        n = meta["numa"]
        self.assertIs(n["numa_bound"], True)
        self.assertIs(n["binding_verified"], verified, n.get("binding_verified_reason"))
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(rows)
        self.assertEqual(evidence.run_problems(d, program), [])
        self.assertNotIn("NOT MEASURED", p.stderr)
        self.assertEqual(len(self.calls()), 1)
        return meta


class LateContradiction(Late):
    def test_cpu_mask_narrows_after_the_first_check(self):
        p = self.run_late(DETECT, self.out, FAKE_LATE_CPUS="4")
        self.assertLateRefusal(p, self.out, "detect", "CPU mask 4, not 4-5")
        self.assertFirstCheckSawTheBinding(cpus_later="4")

    def test_policy_changes_after_the_first_check(self):
        p = self.run_late(DETECT, self.out, FAKE_LATE_POLICY="bind:0")
        self.assertLateRefusal(p, self.out, "detect", "memory policy bind:0, not bind:1")
        self.assertFirstCheckSawTheBinding(policy_later="bind:0")

    def test_contradiction_first_seen_at_the_programs_own_record(self):
        p = self.run_late(DETECT, self.out, FAKE_LATE_CPUS="4", FAKE_LATE_FROM="3")
        self.assertLateRefusal(p, self.out, "detect", "CPU mask 4, not 4-5")
        cpus = self.reads("cpus")
        self.assertEqual(cpus[:2], ["4-5"] * 2, cpus)
        self.assertIn("4", cpus[2:])
        (d,) = self.runs()
        self.assertEqual(load(d)[0]["status"], "not_measured")

    def test_latency_and_throughput_host_routes(self):
        out = self.out + "-latency"
        p = self.run_late(LATENCY_HOST, out, FAKE_LATE_CPUS="4")
        self.assertLateRefusal(p, out, "latency", "CPU mask 4, not 4-5")
        self.assertFirstCheckSawTheBinding(cpus_later="4")
        os.remove(self.late_log)
        os.remove(self.log)
        out = self.out + "-throughput"
        p = self.run_late(THROUGHPUT_HOST, out, FAKE_LATE_POLICY="bind:0")
        self.assertLateRefusal(p, out, "throughput", "memory policy bind:0, not bind:1")
        self.assertFirstCheckSawTheBinding(policy_later="bind:0")


class LateControls(Late):
    def test_stable_binding(self):
        p = self.run_late(DETECT, self.out)
        meta = self.assertBoundRun(p, self.out, "detect", True)
        self.assertEqual((meta["numa"]["allowed_cpus_now"], meta["numa"]["mempolicy_now"]), ("4-5", "bind:1"))
        cpus, pol = self.reads("cpus"), self.reads("policy")
        self.assertGreaterEqual(len(cpus), 3, cpus)
        self.assertEqual(set(cpus), {"4-5"})
        self.assertEqual(set(pol), {"bind:1"})

    def test_policy_unreadable_at_every_read(self):
        p = self.run_late(DETECT, self.out, FAKE_LATE_POLICY="unreadable", FAKE_LATE_FROM="1")
        meta = self.assertBoundRun(p, self.out, "detect", None)
        self.assertIn("memory policy cannot be read", meta["numa"]["binding_verified_reason"])
        self.assertEqual(set(self.reads("policy")), {None})

    def test_policy_unreadable_after_the_first_check(self):
        p = self.run_late(DETECT, self.out, FAKE_LATE_POLICY="unreadable")
        meta = self.assertBoundRun(p, self.out, "detect", None)
        self.assertIn("memory policy cannot be read", meta["numa"]["binding_verified_reason"])
        pol = self.reads("policy")
        self.assertEqual(pol[0], "bind:1")
        self.assertIn(None, pol[1:])

    def test_mismatch_at_the_first_read(self):
        for name, late, part in (("cpu", {"FAKE_LATE_CPUS": "4"}, "CPU mask 4, not 4-5"),
                                 ("policy", {"FAKE_LATE_POLICY": "bind:0"}, "memory policy bind:0, not bind:1")):
            out = "%s-%s" % (self.out, name)
            p = self.run_late(DETECT, out, FAKE_LATE_FROM="1", **late)
            rec = self.assertRefused(p, "the bound child's own placement check contradicts the requested binding", out)
            self.assertIn(part, rec["numa_bound_reason"])
            self.assertIs(rec["binding_verified"], False)
            self.assertEqual(self.runs(out), [])
        self.assertEqual(len(self.calls()), 2)


class WriterAndEvidence(placement_tests.PlacementBase):
    def test_writer_never_writes_ok(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(numa, "_CURRENT", {}):
            for how in ("normal end", "SystemExit(0)"):
                with self.assertRaises(SystemExit) as cm:
                    with runlog.RunContext("detect", argparse.Namespace(how=how), t, nonces=False) as run:
                        run.meta["numa"].update(binding_verified=False, binding_verified_reason="CPU mask 4, not 4-5")
                        if how == "SystemExit(0)":
                            raise SystemExit(0)
                self.assertEqual(cm.exception.code, numa.REFUSED_STATUS, how)
                with open(os.path.join(run.dir, "meta.json")) as f:
                    meta = json.load(f)
                self.assertNotEqual(meta["status"], "ok", how)
                self.assertIn("binding_verified", meta["error"], how)
                self.assertIn("CPU mask 4, not 4-5", meta["error"], how)

    def test_writer_control(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(numa, "_CURRENT", {}):
            for verified in (True, None):
                with runlog.RunContext("detect", argparse.Namespace(v=verified), t, nonces=False) as run:
                    run.meta["numa"]["binding_verified"] = verified
                with open(os.path.join(run.dir, "meta.json")) as f:
                    self.assertEqual(json.load(f)["status"], "ok", verified)

    def test_evidence_refuses_false(self):
        p = py(DETECT + ["--numa-node", "none"], self.out)
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        (d,) = self.runs()
        self.assertEqual(evidence.run_problems(d, "detect"), [])
        for value, bad in ((False, True), (True, False), (None, False)):
            e = "%s-%s" % (d, value)
            shutil.copytree(d, e)
            path = os.path.join(e, "meta.json")
            with open(path) as f:
                meta = json.load(f)
            meta["numa"].update(binding_verified=value, binding_verified_reason="CPU mask 4, not 4-5")
            with open(path, "w") as f:
                json.dump(meta, f)
            probs = evidence.run_problems(e, "detect")
            self.assertEqual(any("binding_verified" in x for x in probs), bad, (value, probs))
            self.assertEqual(bool(probs), bad, (value, probs))


if __name__ == "__main__":
    unittest.main()
