import csv
import io
import json
import os
import shutil
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest import mock

import helpers
import test_gpu_paths as gp
from test_gpu_paths import CAMPAIGN_ENV, FakeGpuBase, SMOKE_STEPS, load, py
from test_mcl_peer_detect import DETECT, PEER
from test_mcl_peer_report import (PeerBundle, edit_meta, edit_rows, production, read_csv, smi_record, THROUGHPUT,
                                  with_clocks)

from mcl import evidence, peerobs, report, smoke_report, support

SLURM = os.path.join(helpers.CODE_DIR, "slurm")


def peer_dir(root):
    return [os.path.join(root, x) for x in sorted(os.listdir(root)) if x.startswith("detect-") and "-peer-j" in x][0]


def host_dir(root):
    return [os.path.join(root, x) for x in sorted(os.listdir(root)) if x.startswith("detect-") and x.endswith("-j982")][0]


def tp_dir(root):
    return [os.path.join(root, x) for x in sorted(os.listdir(root)) if x.startswith("throughput-")][0]


def stub_smi(name, body):
    d = os.path.join(helpers.build_dir(), "smi-" + name)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "nvidia-smi")
    with open(p, "w") as f:
        f.write('#!/bin/sh\ncase "$*" in\n*query-compute-apps*) %s ;;\n*) exit 1 ;;\nesac\n' % body)
    os.chmod(p, 0o755)
    return d


APPS_HEAD = 'echo "pid, process_name, used_gpu_memory [MiB]"'


def run_wrapper(out, env, tag, variants=2):
    with open(os.path.join(SLURM, "common.sh")) as f:
        text = f.read()
    fn = text[text.index('MCL_SKIP_REST=""\nmcl() {'):text.index("# mcl_optional")]
    d = os.path.join(helpers.build_dir(), "wrapper-" + tag)
    os.makedirs(d, exist_ok=True)
    py_sh = os.path.join(d, "py.sh")
    envs = " ".join("%s=%s" % kv for kv in sorted(dict(env, PYTHONPATH=gp.FAKE + os.pathsep + gp.RUN_DIR,
                                                        PYTHONDONTWRITEBYTECODE="1").items()))
    with open(py_sh, "w") as f:
        f.write('#!/bin/sh\nexec env %s %s "$@"\n' % (envs, helpers.gpu_python()))
    os.chmod(py_sh, 0o755)
    calls = "\n".join("mcl detect --numa-node none %s --run-tag v%d --out-root %s" % (" ".join(PEER[1:]), k, out)
                      for k in range(variants))
    script = ('PY=%s; MCL_FAILED=0; MCL_JOB_WIDE_STOP=1\n%s\n%s\necho "failed=$MCL_FAILED skip=[${MCL_SKIP_REST:+set}]"\n'
              % (py_sh, fn, calls))
    return subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, cwd=gp.RUN_DIR)


class TestPeerSetup(FakeGpuBase):
    def peer(self, env, extra=()):
        return py(PEER + list(extra), self.out, extra_env=dict(env, FAKE_DEVICE_STRICT="1"))

    def test_a_device_that_cannot_be_opened_is_exit_10_before_any_region(self):
        p = self.peer({"FAKE_STREAM_FAIL_DEV": "1"})
        self.assertEqual(p.returncode, 10, p.stderr[-1500:])
        self.assertIn("cannot be opened", p.stderr)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "not_measured")
        self.assertEqual(meta["stopped_before_measuring"]["exit_status"], 10)
        self.assertEqual(meta["stopped_before_measuring"]["slow_route"], "peer")
        self.assertNotIn("regions", meta)
        self.assertEqual(rows, [])
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))

    def test_one_enable_request_and_none_after_the_local_fill(self):
        log = os.path.join(helpers.build_dir(), "peer-setup-%s.json" % self._testMethodName)
        if os.path.exists(log):
            os.remove(log)
        self.ok(self.peer({"FAKE_DEVICE_LOG": log}))
        with open(log) as f:
            calls = [json.loads(x)["call"] for x in f if x.strip()]
        self.assertEqual(calls.count("deviceEnablePeerAccess"), 1, calls)

    def test_a_refused_second_enable_cannot_happen(self):
        p = self.peer({"FAKE_ENABLE_PEER_FAIL_NTH": "2"})
        self.ok(p)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(len(rows), 12)

    def test_a_refused_first_enable_is_exit_10_with_no_region(self):
        p = self.peer({"FAKE_ENABLE_PEER_FAIL_NTH": "1"})
        self.assertEqual(p.returncode, 10, p.stderr[-1500:])
        (d,) = self.runs()
        meta, _ = load(d)
        self.assertEqual(meta["status"], "not_measured")
        self.assertNotIn("regions", meta)

    def test_the_whole_wrapper_stops_the_job_at_the_first_variant(self):
        p = run_wrapper(self.out, {"FAKE_STREAM_FAIL_DEV": "1"}, self._testMethodName)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        self.assertEqual(p.stdout.count("python -m mcl.detect"), 2, p.stdout)
        self.assertEqual(p.stdout.count("SKIPPED python -m mcl.detect"), 1, p.stdout)
        self.assertIn("exit status 10 (job-wide", p.stdout)
        self.assertIn("failed=1 skip=[set]", p.stdout)
        self.assertEqual(len(self.runs()), 1)
        (d,) = self.runs()
        self.assertEqual(load(d)[0]["status"], "not_measured")


class TestFailedCheck(FakeGpuBase):
    def setUp(self):
        FakeGpuBase.setUp(self)
        self.slow = os.path.join(helpers.build_dir(), "failed-check-slow-%s.json" % self._testMethodName)
        if os.path.exists(self.slow):
            os.remove(self.slow)

    def launches(self):
        if not os.path.exists(self.slow):
            return 0
        with open(self.slow) as f:
            return sum(1 for x in f if x.strip())

    def test_a_failed_peer_check_makes_no_timed_launch(self):
        p = py(PEER, self.out, extra_env={"FAKE_WRONG_CHAINS": "3", "FAKE_SLOW_LOG": self.slow})
        self.assertEqual(p.returncode, 3, p.stderr[-1500:])
        self.assertEqual(self.launches(), 2)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(meta["status"], "check_failed")
        self.assertIs(meta["checks_ok"], False)
        self.assertEqual(meta["checks_status"], "failed")
        self.assertFalse(meta["checks"]["0.3"]["ok"])
        self.assertEqual(meta["peer_checks_failed_before_timing"]["timed_launches_made"], 0)
        self.assertEqual(rows, [])
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))
        self.assertNotIn("summary.csv", os.listdir(d))

    def test_the_host_route_keeps_its_contract(self):
        p = py(DETECT, self.out, extra_env={"FAKE_WRONG_CHAINS": "3", "FAKE_SLOW_LOG": self.slow})
        self.assertEqual(p.returncode, 3)
        self.assertEqual(self.launches(), 2 + 12)
        (d,) = self.runs()
        meta, rows = load(d)
        self.assertEqual(len(rows), 12)

    def test_later_variants_are_other_geometries_and_still_start(self):
        p = run_wrapper(self.out, {"FAKE_WRONG_CHAINS": "3", "FAKE_SLOW_LOG": self.slow}, self._testMethodName)
        self.assertEqual(p.stdout.count("mcl.detect exit status 3"), 2, p.stdout)
        self.assertEqual(p.stdout.count("SKIPPED"), 0)
        self.assertEqual(self.launches(), 4)


class TestIdleRecord(FakeGpuBase):
    def peer(self, body=None):
        extra = {}
        prefix = stub_smi(self._testMethodName, body) if body else None
        p = py(PEER, self.out, path_prefix=prefix, extra_env=extra)
        self.ok(p)
        (d,) = self.runs()
        return load(d)[0]["slow_route"]["peer_gpu_otherwise_idle"]

    def test_the_record_has_time_scope_error_state_and_the_process(self):
        rec = self.peer('%s; echo "$PPID, python, 80 MiB"' % APPS_HEAD)
        self.assertRegex(rec["observed_at"], r"^\d{4}-\d\d-\d\dT")
        self.assertIn("peer GPU only", rec["scope"])
        self.assertEqual(rec["listed_pids"], [rec["this_process_pid"]])
        self.assertEqual((rec["state"], rec["best_case_supported"], rec["error"]), ("only_this_process_listed", True, None))

    def test_foreign_work_is_told_from_this_process(self):
        rec = self.peer('%s; echo "$PPID, python, 80 MiB"; echo "4242, other, 10 MiB"' % APPS_HEAD)
        self.assertEqual((rec["state"], rec["best_case_supported"]), ("foreign_compute_application_listed", False))
        self.assertEqual(rec["foreign_pids"], [4242])

    def test_a_failed_query_is_unknown_not_idle(self):
        rec = self.peer("exit 3")
        self.assertEqual((rec["state"], rec["best_case_supported"]), ("unknown", False))
        self.assertIn("exit status 3", rec["error"])

    def test_no_nvidia_smi_at_all_is_unknown(self):
        rec = self.peer()
        self.assertEqual(rec["state"], "unknown")
        self.assertFalse(rec["best_case_supported"])

    def test_nothing_listed_supports_the_label_at_that_instant_only(self):
        rec = self.peer(APPS_HEAD)
        self.assertEqual((rec["state"], rec["best_case_supported"]), ("no_compute_application_listed", True))
        self.assertIn("one instant", rec["scope"])


class TestIdleObservationReader(unittest.TestCase):
    def test_earlier_record_is_read_as_it_is(self):
        old = {"claim": "the peer GPU runs nothing else during this run: ...", "checked_by": "nvidia-smi ...",
               "compute_apps_before_allocation": {"cmd": "nvidia-smi ...", "rc": 0,
                                                  "out": "pid, process_name, used_gpu_memory [MiB]\n"}}
        o = peerobs.idle_observation(old)
        self.assertEqual((o["state"], o["supported"], o["schema"]), ("no_compute_application_listed", True, 1))
        self.assertIn("time not recorded", o["when"])
        old["compute_apps_before_allocation"]["out"] += "777, python, 5 MiB\n"
        o = peerobs.idle_observation(old)
        self.assertEqual((o["state"], o["supported"]), ("listed_not_attributable", False))
        self.assertIn("cannot be told from another process's", o["text"])
        for bad in ({"rc": 1, "out": "boom"}, {"rc": None, "out": "FileNotFoundError: x"}, {"not_queried": "no id"},
                    {"rc": 0, "out": "garbage"}, {"rc": 0, "out": ""}):
            o = peerobs.idle_observation({"compute_apps_before_allocation": bad})
            self.assertEqual((o["state"], o["supported"]), ("unknown", False), bad)
        self.assertEqual(peerobs.idle_observation(None)["state"], "unknown")


class TestReaderControls(PeerBundle):
    def read(self, out, name):
        return read_csv(os.path.join(out, name))

    def problems(self, d):
        with mock.patch.dict(support.MIN_VALID, {"detect": 1, "throughput": 1}):
            return evidence.run_problems(d, "detect")

    def checks(self, out):
        return {c["id"]: c for c in self.read(out, "checks.csv")[1]}

    def test_dropping_the_route_argument_does_not_move_peer_rows_into_the_host_tables(self):
        root = self.bundle("route-a")
        d = peer_dir(root)
        edit_meta(d, lambda m: m["args"].pop("slow_route"))
        probs = self.problems(d)
        self.assertTrue(any("route identity contradictory" in x for x in probs), probs)
        out = self.tables(root)
        _, det = self.read(out, "detect.csv")
        self.assertEqual({r["run_id"][-5:] for r in det}, {"-j982"})
        self.assertEqual(self.read(out, "detect_peer.csv")[1], [])
        c = self.checks(out)
        self.assertEqual(c["C18"]["result"], "FAIL")
        _, inv = self.read(out, "runs.csv")
        (row,) = [r for r in inv if r["run_id"].endswith("-j984")]
        self.assertIn("route identity contradictory", row["evidence"])
        self.assertTrue(row["tabulated"].startswith("no"))

    def test_a_host_run_with_peer_records_is_in_neither_table(self):
        root = self.bundle("route-b")
        edit_meta(host_dir(root), lambda m: m["args"].update(slow_route="peer"))
        out = self.tables(root)
        self.assertEqual(self.read(out, "detect.csv")[1], [])
        self.assertEqual({r["run_id"][-5:] for r in self.read(out, "detect_peer.csv")[1]}, {"-j984"})

    def test_earlier_schema_without_the_argument_is_a_host_run_when_every_record_agrees(self):
        root = self.bundle("route-c")
        with_arg = self.tables(root)
        edit_meta(host_dir(root), lambda m: m["args"].pop("slow_route"))
        self.assertEqual(self.problems(host_dir(root)), [])
        route, probs = evidence.route_identity(load(host_dir(root))[0], load(host_dir(root))[1])
        self.assertEqual((route, probs), ("host", []))
        without = self.tables(root)
        for name in ("detect.csv", "limits.csv", "costlaw.csv", "costlaw_series.csv", "detect_peer.csv"):
            with open(os.path.join(with_arg, name), "rb") as f1, open(os.path.join(without, name), "rb") as f2:
                self.assertEqual(f1.read(), f2.read(), name)

    def test_the_host_variants_of_a_job_do_not_match_a_peer_run(self):
        meta = {"program": "detect", "args": {"slow_route": "peer", "line_bytes": 64, "fanout": 8, "peer_device": 1},
                "slow_route": {"route": "peer"}, "regions": [{"route": "hbm"}, {"route": "peer", "peer_device": 1}],
                "gpus": [{}, {}]}
        host_want = {"line_bytes": 64, "fanout": 8}
        self.assertFalse(evidence.variant_matches(meta, host_want))
        self.assertTrue(evidence.variant_matches(meta, dict(host_want, slow_route="peer")))
        meta["args"].pop("slow_route")
        self.assertFalse(evidence.variant_matches(meta, host_want))
        self.assertFalse(evidence.variant_matches(meta, dict(host_want, slow_route="peer")))

    def test_job_matching_does_not_take_a_peer_run_for_a_host_variant(self):
        root = self.bundle("route-d")
        d = peer_dir(root)
        edit_meta(d, lambda m: m["campaign"].update(smoke_job="981"))
        with mock.patch.dict(support.MIN_VALID, {"detect": 1, "throughput": 1}):
            lines, ok = evidence.job_problems(root, "detect_64", "984", cluster="fakecluster", smoke_job="981")
        self.assertFalse(ok)
        self.assertFalse(any(x.startswith("OK") and os.path.basename(d) in x for x in lines), lines)

    def test_the_two_uuids_the_devices_and_the_regions_are_bound(self):
        root = self.bundle("route-e")
        d = peer_dir(root)
        edit_meta(d, lambda m: m["slow_route"].update(peer_uuid="GPU-zzzz"))
        self.assertTrue(any("UUIDs are not those of meta.json gpus" in x for x in self.problems(d)))
        root = self.bundle("route-f")
        d = peer_dir(root)
        edit_meta(d, lambda m: m["regions"][1].update(filled_by_device=0))
        self.assertTrue(any("peer region was not filled by the record's peer GPU" in x
                            for x in self.problems(d)))
        root = self.bundle("route-g")
        d = peer_dir(root)
        edit_meta(d, lambda m: m["slow_route"].update(measuring_device=1))
        self.assertTrue(any("devices (1, 1) are not the arguments'" in x or "are not the arguments'" in x
                            for x in self.problems(d)))
        root = self.bundle("route-h")
        d = peer_dir(root)
        edit_meta(d, lambda m: m["regions"][0].update(filled_by_device=1))
        self.assertTrue(any("HBM region is not an hbm region filled by the measuring device" in x
                            for x in self.problems(d)))
        self.assertEqual(self.problems(peer_dir(self.bundle("route-i"))), [])

    def two_bundles(self, name, with_peer_a=True, tp_in_a=False, tp_in_b=True):
        runs = self.make()
        base = os.path.join(helpers.build_dir(), "peer-report-" + name)
        shutil.rmtree(base, ignore_errors=True)
        a, b = os.path.join(base, "A"), os.path.join(base, "B")
        os.makedirs(a)
        os.makedirs(b)
        if with_peer_a:
            with_clocks(production(runs["peer"], a, "984"))
        if tp_in_a:
            with_clocks(production(runs["tp"], a, "983"), peer_cols=False)
        if tp_in_b:
            with_clocks(production(runs["tp"], b, "983"), peer_cols=False)
        return base, a, b

    def tables_of(self, roots, out):
        with mock.patch.dict(support.MIN_VALID, {"detect": 1, "throughput": 1}), redirect_stdout(io.StringIO()):
            report.tables(roots, out)
        return out

    def test_a_peer_run_does_not_borrow_another_bundles_rate(self):
        base, a, b = self.two_bundles("rate-a")
        out = self.tables_of([a, b], os.path.join(base, "t-ab"))
        _, rows = self.read(out, "detect_peer.csv")
        self.assertTrue(rows)
        self.assertEqual({r["bundle"] for r in rows}, {"A"})
        for r in rows:
            for col in ("rho_peer_lines_per_s", "rho_bundle", "rho_job", "rho_run_id", "reference_mu_over_rho_peer_obs_ms",
                        "extra_over_reference", "share_below_reference", "plug_in_floor_rho_peer_over_rho_H",
                        "plug_in_floor_basis", "reference_basis"):
                self.assertEqual(r[col], "", (col, r["p"]))
            self.assertIn("no peer-route throughput run in this bundle (A)", r["rho_note"])
            for col in ("share_above_p0_max", "auc_vs_p0", "median_ms", "ratio_to_p0"):
                self.assertNotEqual(r[col], "", (col, r["p"], r["timing"]))
        out1 = self.tables_of([a], os.path.join(base, "t-a"))
        self.assertEqual(self.read(out1, "detect_peer.csv")[1], rows)

    def test_distinct_rates_in_both_bundles_each_row_takes_its_own(self):
        base, a, b = self.two_bundles("rate-b", tp_in_a=True)
        src = lambda bundle, v: {"bundle": bundle, "job": "9", "run_id": "tp-" + bundle, "size_bytes": 4096,
                                 "median_lines_per_s": v, "offered_parallelism": 16, "rate_interval": "x", "label": "L",
                                 "route": "peer", "line_bytes": 64}
        fake = {("peer", 64): [src("A", 1.0e5), src("B", 3.0e5)]}
        production(self.make()["peer"], b, "985")
        with mock.patch.object(report, "best_rates", lambda tp, cpu: fake):
            out = self.tables_of([a, b], os.path.join(base, "t-both"))
        _, rows = self.read(out, "detect_peer.csv")
        by = {}
        for r in rows:
            by.setdefault(r["bundle"], set()).add((float(r["rho_peer_lines_per_s"]), r["rho_run_id"]))
        self.assertEqual(by, {"A": {(1.0e5, "tp-A")}, "B": {(3.0e5, "tp-B")}})
        keys = [(r["bundle"], r["run_id"], r["p"], r["timing"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_only_the_other_bundle_calibrated_gives_this_one_no_floor(self):
        base, a, b = self.two_bundles("rate-c")
        src = {"bundle": "B", "job": "9", "run_id": "tp-B", "size_bytes": 4096, "median_lines_per_s": 3.0e5,
               "offered_parallelism": 16, "rate_interval": "x", "label": "L", "route": "peer", "line_bytes": 64}
        with mock.patch.object(report, "best_rates", lambda tp, cpu: {("peer", 64): [src]}):
            out = self.tables_of([a, b], os.path.join(base, "t-ab"))
        _, rows = self.read(out, "detect_peer.csv")
        self.assertTrue(rows and all(r["rho_peer_lines_per_s"] == "" and r["plug_in_floor_rho_peer_over_rho_H"] == ""
                                     for r in rows))

    def peer_check(self, name, fn=None, **clock):
        root = self.bundle(name, **clock)
        if fn:
            edit_rows(peer_dir(root), fn)
        out = self.tables(root)
        return out, self.checks(out)

    def test_one_good_endpoint_is_not_full_coverage(self):
        state = {"n": 0}

        def row(r):
            state["n"] += 1
            for k in list(r):
                if k.startswith("peer_") and not (state["n"] == 1 and k.endswith("_before")):
                    r[k] = ""
            return r
        out, c = self.peer_check("coverage-a", row)
        self.assertEqual(c["C09c"]["result"], "FAIL", c["C09c"])
        self.assertIn("24 endpoints expected", c["C09c"]["detail"])
        self.assertIn("missing observations: 23 endpoint(s)", c["C09c"]["detail"])
        _, cov = self.read(out, "endpoint_coverage.csv")
        (p,) = [x for x in cov if x["gpu_role"] == "peer"]
        self.assertEqual((p["endpoints_expected"], p["endpoints_with_all_fields"], p["sm_mhz_before"], p["sm_mhz_after"]),
                         ("24", "1", "1", "0"))
        self.assertEqual(p["coverage_complete"], "no")

    def test_missing_every_after_endpoint_is_not_a_pass(self):
        out, c = self.peer_check("coverage-b", lambda r: dict(r, **{k: "" for k in r if k.startswith("peer_") and
                                                               k.endswith("_after")}))
        self.assertEqual(c["C09c"]["result"], "FAIL")
        self.assertIn("missing observations: 12 endpoint(s)", c["C09c"]["detail"])

    def test_a_partial_nvml_return_is_reported_not_raised(self):
        state = {"n": 0}

        def row(r):
            state["n"] += 1
            if state["n"] == 3:
                r["peer_temp_c_before"] = ""
            return r
        out, c = self.peer_check("coverage-c", row)
        self.assertEqual(c["C09c"]["result"], "FAIL")
        self.assertIn("missing observations: 1 endpoint(s)", c["C09c"]["detail"])
        _, env = self.read(out, "environment.csv")
        self.assertTrue([e for e in env if e["gpu_role"] == "peer" and e["program"] == "detect"])

    def test_the_measuring_check_proves_coverage_too(self):
        root = self.bundle("coverage-d")
        state = {"n": 0}

        def row(r):
            state["n"] += 1
            if state["n"] == 2:
                r["sm_mhz_after"] = ""
            return r
        edit_rows(peer_dir(root), row)
        c = self.checks(self.tables(root))
        self.assertEqual(c["C09b"]["result"], "FAIL", c["C09b"])
        self.assertIn("ENDPOINT COVERAGE INCOMPLETE", c["C09b"]["detail"])
        self.assertEqual(self.checks(self.tables(self.bundle("coverage-e")))["C09b"]["result"], "PASS")

    def test_missing_observations_idle_sm_and_adverse_events_are_told_apart(self):
        out, c = self.peer_check("coverage-f", peer_reasons="0x1", peer_sm=345)
        d = c["C09c"]["detail"]
        self.assertEqual(c["C09c"]["result"], "FAIL")
        self.assertIn("missing observations: 0 endpoint(s)", d)
        self.assertIn("(GpuIdle reason only; a passive peer serving loads need not execute SM work): 24 endpoint(s)", d)
        self.assertIn("adverse clock/power events (any other reason): 0 endpoint(s)", d)
        self.assertIn("SM clock below the GPU's maximum: 24 endpoint(s)", d)
        out, c = self.peer_check("coverage-g", peer_reasons="0x4")
        d = c["C09c"]["detail"]
        self.assertIn("(GpuIdle reason only; a passive peer serving loads need not execute SM work): 0 endpoint(s)", d)
        self.assertIn("adverse clock/power events (any other reason): 24 endpoint(s)", d)
        self.assertIn("SwPowerCap", d)
        self.assertEqual(c["C09b"]["result"], "PASS")

    def test_memory_clocks_are_shown(self):
        out, c = self.peer_check("coverage-h")
        self.assertEqual(c["C09c"]["result"], "PASS", c["C09c"])
        self.assertIn("memory clock 2619-2619 MHz", c["C09c"]["detail"])
        _, cov = self.read(out, "endpoint_coverage.csv")
        self.assertEqual({(x["gpu_role"], x["mem_mhz_min"], x["mem_mhz_max"]) for x in cov
                          if x["run_id"].endswith("-j984")}, {("measuring", "2619", "2619"), ("peer", "2619", "2619")})

    def test_a_complete_coverage_leaves_the_measuring_check_as_it_was(self):
        out, c = self.peer_check("coverage-i")
        self.assertNotIn("ENDPOINT COVERAGE", c["C09b"]["detail"])
        self.assertEqual(c["C09b"]["result"], "PASS")

    def set_idle(self, d, rec):
        edit_meta(d, lambda m: m["slow_route"].update(peer_gpu_otherwise_idle=rec))

    def test_the_best_case_label_only_where_the_observation_holds(self):
        root = self.bundle("idle-a")
        self.set_idle(peer_dir(root), {"observed_at": "2026-12-01T09:00:00+09:00", "this_process_pid": 11,
                                       "scope": "the peer GPU only", "compute_apps_before_allocation": {
                                           "rc": 0, "out": "pid, process_name, used_gpu_memory [MiB]\n11, python, 5 MiB\n"}})
        rows = self.read(self.tables(root), "detect_peer.csv")[1]
        self.assertTrue(rows)
        for r in rows:
            self.assertIn("the cheater's best case: no other compute application was listed", r["p_basis"])
            self.assertEqual(r["peer_gpu_best_case_supported"], "1")
            self.assertIn("2026-12-01T09:00:00+09:00", r["peer_gpu_observation"])
        root = self.bundle("idle-b")
        self.set_idle(peer_dir(root), {"observed_at": "2026-12-01T09:00:00+09:00", "this_process_pid": 11,
                                       "compute_apps_before_allocation": {
                                           "rc": 0, "out": "pid, process_name, used_gpu_memory [MiB]\n11, python, 5 MiB\n"
                                                           "4242, trainer, 70000 MiB\n"}})
        rows = self.read(self.tables(root), "detect_peer.csv")[1]
        self.assertTrue(rows)
        for r in rows:
            self.assertIn("NOT labelled the cheater's best case", r["p_basis"])
            self.assertNotIn("the cheater's best case: no other", r["p_basis"])
            self.assertEqual(r["peer_gpu_best_case_supported"], "0")
            self.assertIn("FOREIGN compute application(s) listed", r["peer_gpu_observation"])
            self.assertIn("pid 4242 trainer", r["peer_gpu_observation"])
        root = self.bundle("idle-c")
        self.set_idle(peer_dir(root), {"compute_apps_before_allocation": {"rc": 9, "out": "no driver"}})
        rows = self.read(self.tables(root), "detect_peer.csv")[1]
        self.assertTrue(all("NOT labelled" in r["p_basis"] and "UNKNOWN" in r["peer_gpu_observation"] for r in rows))

    def test_earlier_record_without_a_time_a_scope_or_a_pid_is_accepted(self):
        root = self.bundle("idle-d")
        self.set_idle(peer_dir(root), {"claim": "old", "checked_by": "nvidia-smi",
                                       "compute_apps_before_allocation": {"rc": 0, "out": "pid, process_name, "
                                                                                           "used_gpu_memory [MiB]\n"}})
        rows = self.read(self.tables(root), "detect_peer.csv")[1]
        self.assertTrue(rows)
        self.assertTrue(all("time not recorded" in r["peer_gpu_observation"] for r in rows))

    def impossible(self, name, fn, expect):
        root = self.bundle(name)
        d = peer_dir(root)
        fn(d)
        probs = self.problems(d)
        self.assertTrue(any(expect in x for x in probs), probs)
        out = self.tables(root)
        self.assertEqual(self.read(out, "detect_peer.csv")[1], [])

    def set_row(self, d, fn):
        state = {"done": False}

        def row(r):
            if not state["done"] and r["warmup"] == "0" and r["p"] == "0.3":
                state["done"] = True
                fn(r)
            return r
        edit_rows(d, row)

    def test_a_total_above_the_geometry_is_not_tabulated(self):
        self.impossible("consistency-a", lambda d: self.set_row(d, lambda r: r.update(slow_reads_total="49", slow_reads_max_chain="16",
                                                                             slow_frac_reads="1.020833e+00")),
                        "exceed the k = 48 visits")

    def test_the_total_the_maximum_and_the_fraction_must_agree(self):
        self.impossible("consistency-b", lambda d: self.set_row(d, lambda r: r.update(slow_reads_max_chain="17")),
                        "a chain with 17 slow visits")
        self.impossible("consistency-c", lambda d: self.set_row(d, lambda r: r.update(slow_reads_max_chain="1", slow_reads_total="40",
                                                                             slow_frac_reads="8.333333e-01")),
                        "contradict each other")
        self.impossible("consistency-d", lambda d: self.set_row(d, lambda r: r.update(slow_frac_reads="9.000000e-01")),
                        "is not total / k")

    def test_slow_reads_where_no_line_is_slow(self):
        def fn(d):
            edit_rows(d, lambda r: dict(r, slow_reads_total="3", slow_reads_max_chain="3", slow_frac_reads="6.250000e-02")
                      if r["p"] == "0" and r["warmup"] == "0" and r["timing"] == "service" else r)
        self.impossible("consistency-e", fn, "where no line is slow")

    def test_the_realised_placement_must_agree_with_its_lines_and_be_nested(self):
        self.impossible("consistency-f", lambda d: edit_meta(d, lambda m: m["realised_slow_lines"]["0.3"].update(fraction=0.9)),
                        "is not slow_lines / M")
        self.impossible("consistency-g", lambda d: edit_meta(d, lambda m: m["realised_slow_lines"]["0.3"].update(slow_lines=-1)),
                        "not an integer in [0,")
        self.impossible("consistency-h", lambda d: edit_meta(d, lambda m: m["realised_slow_lines"]["0"].update(slow_lines=900,
                                                                                                      fraction=900 / 1024.0)),
                        "p = 0 realised")

    def test_a_nonnumeric_count_does_not_stop_the_report(self):
        root = self.bundle("consistency-i")
        d = peer_dir(root)
        self.set_row(d, lambda r: r.update(slow_reads_total="many"))
        self.assertTrue(any("not plain non-negative integers" in x for x in self.problems(d)))
        out = self.tables(root)
        self.assertEqual(self.read(out, "detect_peer.csv")[1], [])
        self.assertTrue(self.read(out, "detect.csv")[1])

    def test_a_statistical_deviation_is_not_impossible(self):
        root = self.bundle("consistency-j")
        d = peer_dir(root)
        self.set_row(d, lambda r: r.update(slow_reads_total="2", slow_reads_max_chain="1", slow_frac_reads="4.166667e-02"))
        self.assertEqual(self.problems(d), [])

    def with_refused(self, name, env=None):
        root = self.bundle(name)
        refused = os.path.join(helpers.build_dir(), "peer-refused-" + name)
        shutil.rmtree(refused, ignore_errors=True)
        p = py(PEER + ["--run-tag", "refused"], refused, extra_env=env or {"FAKE_N_DEVICES": "1"})
        (src,) = [os.path.join(refused, x) for x in os.listdir(refused) if x.startswith("detect-")]
        production(src, root, "985")
        return root, p

    def test_an_exit_10_directory_beside_good_runs(self):
        good = self.tables(self.bundle("failed-base"))
        root, p = self.with_refused("failed-a")
        self.assertEqual(p.returncode, 10)
        out = self.tables(root)
        _, inv = self.read(out, "runs.csv")
        (row,) = [r for r in inv if r["run_id"].endswith("-j985")]
        self.assertIn("not a measurement: stopped before measuring (exit status 10)", row["tabulated"])
        c = self.checks(out)
        self.assertEqual(c["C19"]["result"], "FAIL")
        self.assertIn("exit status 10", c["C19"]["detail"])
        self.assertIn("peer device 1 not visible", c["C19"]["detail"])
        for name in ("detect.csv", "detect_peer.csv", "chase.csv", "throughput.csv", "limits.csv", "costlaw.csv"):
            with open(os.path.join(good, name), "rb") as f1, open(os.path.join(out, name), "rb") as f2:
                self.assertEqual(f1.read(), f2.read(), name)
        self.assertEqual(c["C16"]["detail"], self.checks(good)["C16"]["detail"])
        self.assertEqual(c["C11a"]["result"], "PASS")

    def test_a_check_that_failed_before_timing_beside_good_runs(self):
        root, _ = self.with_refused("failed-b", env={"FAKE_WRONG_CHAINS": "3"})
        out = self.tables(root)
        _, inv = self.read(out, "runs.csv")
        (row,) = [r for r in inv if r["run_id"].endswith("-j985")]
        self.assertIn("no results.csv", row["tabulated"])
        c = self.checks(out)
        self.assertEqual(c["C19"]["result"], "FAIL")
        self.assertEqual(c["C11a"]["result"], "FAIL")
        self.assertTrue(self.read(out, "detect_peer.csv")[1])

    def test_a_refused_run_in_one_bundle_good_runs_in_another(self):
        root, _ = self.with_refused("failed-c")
        other = os.path.join(os.path.dirname(root), "second")
        shutil.copytree(self.bundle("failed-d"), other)
        for x in os.listdir(root):
            if x.startswith("detect-") and not x.endswith("-j985"):
                shutil.rmtree(os.path.join(root, x))
        out = os.path.join(os.path.dirname(root), "tables-two")
        with mock.patch.dict(support.MIN_VALID, {"detect": 1, "throughput": 1}), redirect_stdout(io.StringIO()):
            report.tables([root, other], out)
        rows = self.read(out, "detect_peer.csv")[1]
        self.assertTrue(rows and {r["bundle"] for r in rows} == {"second"})
        self.assertEqual(self.checks(out)["C19"]["result"], "FAIL")

    def test_an_earlier_set_of_tables_is_not_left_beside_a_failed_report(self):
        root = self.bundle("failed-e")
        out = self.tables(root)
        self.assertTrue(os.path.isfile(os.path.join(out, "detect.csv")))
        with mock.patch.object(report, "check_rows", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError), redirect_stdout(io.StringIO()):
                report.tables([root], out)
        left = [n for n in report.TABLES + report.PEER_TABLES + report.BATCHED_TABLES if os.path.exists(os.path.join(out, n))]
        self.assertEqual(left, [])


class TestSmokeScript(unittest.TestCase):
    def run_script(self, value):
        d = os.path.join(helpers.build_dir(), "smoke-script-%s" % ("unset" if value is None else "v" + value.replace("/", "_")))
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "slurm"))
        log = os.path.join(d, "calls.log")
        with open(os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh"), "w") as f:
            f.write('MCL_NUMA_NODE=none; MCL_HOST_SIZE=1GiB\n'
                    'echo "SOURCED switch=${MCL_SMOKE_BATCHED-unset}" >> "%s"\n'
                    'mcl() { echo "mcl $1 switch=${MCL_SMOKE_BATCHED-unset}" >> "%s"; }\n'
                    'mcl_optional() { echo "optional $1 switch=${MCL_SMOKE_BATCHED-unset}" >> "%s"; }\n'
                    'mcl_finish() { echo "finish" >> "%s"; exit 0; }\n' % ((log,) * 4))
        env = {k: v for k, v in os.environ.items() if k != "MCL_SMOKE_BATCHED"}
        env["MCL_ROOT"] = d
        if value is not None:
            env["MCL_SMOKE_BATCHED"] = value
        p = subprocess.run(["bash", os.path.join(SLURM, "smoke.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        calls = []
        if os.path.exists(log):
            with open(log) as f:
                calls = f.read().splitlines()
        return p, calls

    ALL = ["mcl selfcheck", "mcl pinprobe", "mcl chase", "mcl latency", "mcl throughput", "mcl cpu_route", "mcl detect"]

    def test_unset_defaults_to_1_for_every_step_from_the_first(self):
        p, calls = self.run_script(None)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([c.split(" switch=")[1] for c in calls if " switch=" in c], ["1"] * (len(calls) - 1), calls)
        names = [c.split(" switch=")[0] for c in calls if " switch=" in c]
        self.assertEqual(names, ["SOURCED"] + self.ALL + ["optional link", "optional detect_batched", "optional detect",
                                                          "optional detect", "mcl smoke_report"])

    def test_one_runs_both_batched_steps_with_every_step_seeing_1(self):
        p, calls = self.run_script("1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual({c.split(" switch=")[1] for c in calls if " switch=" in c}, {"1"})
        self.assertIn("optional link switch=1", calls)
        self.assertIn("optional detect_batched switch=1", calls)

    def test_zero_skips_both_batched_steps_runs_the_peer_step_and_every_step_sees_0(self):
        p, calls = self.run_script("0")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual({c.split(" switch=")[1] for c in calls if " switch=" in c}, {"0"})
        names = [c.split(" switch=")[0] for c in calls if " switch=" in c]
        self.assertNotIn("optional link", names)
        self.assertNotIn("optional detect_batched", names)
        self.assertIn("optional detect", names)
        self.assertIn("SKIPPED the two optional batched steps", p.stdout)

    def test_empty_invalid_and_odd_values_are_refused_before_anything(self):
        for value in ("", "2", "x", "01", " 1", "1 ", "true", "-1"):
            with self.subTest(value=value):
                p, calls = self.run_script(value)
                self.assertEqual(p.returncode, 2, (value, p.stdout, p.stderr))
                self.assertEqual(calls, [], (value, calls))
                self.assertIn("MCL_SMOKE_BATCHED is set to", p.stderr)
                self.assertIn("nothing measured", p.stderr)


class SmokeFixture(FakeGpuBase):
    STOCK_PEER = ["mcl.detect", "--size", "1GiB", "--chains", "256", "--rounds", "8", "--fanout", "64", "--p", "0,0.01,0.1",
                  "--reps", "5", "--warmup", "1", "--slow-route", "peer", "--peer-device", "1"]
    base = None

    @classmethod
    def make_base(cls, switch="0"):
        if SmokeFixture.base is None:
            out = os.path.join(helpers.build_dir(), "smoke-fixture-base")
            env = dict(CAMPAIGN_ENV, MCL_SMOKE_BATCHED=switch)
            for s in SMOKE_STEPS + [cls.STOCK_PEER]:
                p = py(s + ["--run-tag", "smoke"], out, job="901", extra_env=env)
                if p.returncode != 0:
                    raise AssertionError((s, p.stdout[-1500:], p.stderr[-1500:]))
            peer = [os.path.join(out, x) for x in os.listdir(out) if x.startswith("detect-") and
                    load(os.path.join(out, x))[0]["args"].get("slow_route") == "peer"][0]
            with_clocks(peer)
            SmokeFixture.base = out
        return SmokeFixture.base

    def fresh(self, job="901"):
        shutil.rmtree(self.out, ignore_errors=True)
        shutil.copytree(self.make_base(), self.out)
        return self.out

    def report(self, job="901", env=None):
        e = dict(CAMPAIGN_ENV, MCL_SMOKE_BATCHED="0")
        e.update(env or {})
        p = py(["mcl.smoke_report", "--job", job], self.out, extra_env=e)
        names = sorted(f for f in os.listdir(self.out) if f.startswith("smoke-report-j%s" % job))
        with open(os.path.join(self.out, names[-1])) as f:
            return p, json.load(f)

    def peer_run(self):
        (d,) = [os.path.join(self.out, x) for x in os.listdir(self.out) if x.startswith("detect-") and
                load(os.path.join(self.out, x))[0]["args"].get("slow_route") == "peer"]
        return d

    def items(self, rep, kind):
        return [i for i in rep["items"] if i["kind"] == kind]


class TestPeerGate(SmokeFixture):
    def test_the_stock_peer_step_opens_the_gate_and_surfaces_the_coverage(self):
        self.fresh()
        p, rep = self.report()
        self.assertEqual(p.returncode, 0, p.stdout[-2500:])
        for kind in ("run/detect_peer", "peer/detect_peer", "attempt/detect_peer"):
            (it,) = self.items(rep, kind)
            self.assertEqual(it["result"], "PASS", it)
        self.assertEqual(evidence.gate_problems(rep, "detect_peer"), [])
        detail = self.items(rep, "peer/detect_peer")[0]["detail"]
        self.assertIn("the stock smoke profile", detail)
        self.assertIn("36 raw launches", detail)
        self.assertIn("measuring GPU: 36 launch rows, 72 endpoints expected", detail)
        self.assertIn("peer GPU: 36 launch rows, 72 endpoints expected", detail)
        self.assertIn("memory clock 2619-2619 MHz", detail)
        self.assertIn("peer GPU compute applications, sampled once", detail)

    def judge(self, fn):
        self.fresh()
        d = self.peer_run()
        fn(d)
        meta, rows = load(d)
        return smoke_report.peer_judgement(meta, rows)

    def test_removing_the_check_of_the_only_positive_p_closes_the_gate(self):
        for p in ("0.01", "0.1"):
            ok, detail = self.judge(lambda d: edit_meta(d, lambda m: m["checks"].pop(p)))
            self.assertFalse(ok)
            self.assertIn("no reference check recorded for p = %s" % p, detail)

    def test_a_failed_per_p_result_or_unequal_answers_close_it(self):
        ok, detail = self.judge(lambda d: edit_meta(d, lambda m: m["checks"]["0.1"].update(ok=False)))
        self.assertFalse(ok)
        self.assertIn("the reference check of p = 0.1 did not pass", detail)
        ok, detail = self.judge(lambda d: edit_meta(d, lambda m: m["checks"].update(answer_independent_of_p=False)))
        self.assertFalse(ok)
        self.assertIn("the answer is not shown the same at every p", detail)
        ok, detail = self.judge(lambda d: edit_meta(d, lambda m: m["checks"]["0.1"].update(answer_gpu="00" * 8)))
        self.assertFalse(ok)
        self.assertIn("distinct recorded answer", detail)
        ok, detail = self.judge(lambda d: edit_meta(d, lambda m: m["checks"]["0.01"].update(chains_checked=[])))
        self.assertFalse(ok)

    def test_a_reduced_diagnostic_run_is_not_a_stock_smoke_pass(self):
        out = os.path.join(helpers.build_dir(), "peer-gate-reduced")
        shutil.rmtree(out, ignore_errors=True)
        p = py(PEER, out)
        self.ok(p)
        (d,) = [os.path.join(out, x) for x in os.listdir(out) if x.startswith("detect-")]
        with_clocks(d)
        meta, rows = load(d)
        ok, detail = smoke_report.peer_judgement(meta, rows)
        self.assertFalse(ok)
        self.assertIn("NOT the stock smoke profile", detail)
        self.assertIn("a reduced run is a diagnostic", detail)

    def test_missing_raw_cells_and_repetitions_close_it(self):
        def drop(d):
            state = {"n": 0}

            def row(r):
                if r["p"] == "0.1" and r["timing"] == "response" and r["warmup"] == "0":
                    state["n"] += 1
                    if state["n"] == 5:
                        return None
                return r
            gp.edit_csv(os.path.join(d, "results.csv"), row)
        ok, detail = self.judge(drop)
        self.assertFalse(ok)
        self.assertIn("p=0.1/response: 1 warm-up, 4 measured, 4 usable launches (the profile has 1, 5, 5)", detail)
        self.assertIn("35 raw launches, the profile has 36", detail)

    def test_other_jobs_gates_are_judged_as_before(self):
        self.fresh()
        p, rep = self.report()
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(evidence.report_problems(rep, "901"), [])


class TestSmokeReportSwitch(SmokeFixture):
    def with_batched_dirs(self, values):
        self.fresh()
        dirs = sorted(d for d in self.runs())
        for i, d in enumerate(dirs):
            v = values[i % len(values)] if values else None
            if v is None:
                edit_meta(d, lambda m: m["host"]["env"].pop("MCL_SMOKE_BATCHED", None))
            else:
                edit_meta(d, lambda m, v=v: m["host"]["env"].update(MCL_SMOKE_BATCHED=v))
        host = [d for d in dirs if os.path.basename(d).startswith("detect-") and
                load(d)[0]["args"].get("slow_route") != "peer"][0]
        link = host.replace("/detect-", "/link-")
        shutil.copytree(host, link)
        edit_meta(link, lambda m: m.update(program="link"))
        return link

    def evaluate(self):
        with mock.patch.object(smoke_report, "batched_judgement", lambda prog, meta, rows: (True, "ok")), \
                mock.patch.object(evidence, "pool_problems", lambda meta, production=False: []), \
                mock.patch.object(evidence, "run_problems", lambda d, prog=None, production=None: []):
            return smoke_report.evaluate(self.out, "901", quiet=True)

    def gate_items(self, rep):
        return [i for i in rep["items"] if i["kind"] in ("run/link", "batched/link", "scope/link")]

    def test_default_and_one_leave_the_batched_items_to_their_own_judgement(self):
        for values in ([None], ["1"], ["", "1"]):
            with self.subTest(values=values):
                self.with_batched_dirs(values)
                rep = self.evaluate()
                self.assertEqual([i["result"] for i in self.gate_items(rep)], ["PASS"] * 3, rep["items"][-6:])
                self.assertEqual(rep["optional_steps"]["switch_contradictory_or_invalid"], [])

    def test_zero_has_precedence_over_positive_batched_items(self):
        self.with_batched_dirs(["0"])
        rep = self.evaluate()
        self.assertTrue(rep["optional_steps"]["batched_switched_off"])
        self.assertEqual([i["result"] for i in self.gate_items(rep)], ["FLAG"] * 3)
        self.assertTrue(evidence.gate_problems(rep, "link"))
        (note,) = self.items(rep, "optional/batched")[:1]
        self.assertEqual(note["result"], "FLAG")

    def test_a_contradictory_or_invalid_record_closes_the_batched_gate(self):
        for values, why in ((["0", "1"], "contradictory"), (["0", ""], "contradictory"), (["2"], "neither 0 nor 1"),
                            (["x", "1"], "neither 0 nor 1")):
            with self.subTest(values=values):
                self.with_batched_dirs(values)
                rep = self.evaluate()
                self.assertEqual([i["result"] for i in self.gate_items(rep)], ["FLAG"] * 3)
                self.assertTrue(any(why in x for x in rep["optional_steps"]["switch_contradictory_or_invalid"]), rep[
                    "optional_steps"])
                self.assertTrue(evidence.gate_problems(rep, "link"))


class TestMalformedOptionalRecord(SmokeFixture):
    def test_a_nonnumeric_count_closes_the_peer_gate_and_not_the_report(self):
        self.fresh()
        d = self.peer_run()
        state = {"n": 0}

        def row(r):
            state["n"] += 1
            if r["warmup"] == "0" and r["p"] == "0.1" and state["n"] > 30:
                r["slow_reads_total"] = "many"
            return r
        edit_rows(d, row)
        p, rep = self.report()
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(evidence.report_problems(rep, "901"), [])
        self.assertTrue(evidence.gate_problems(rep, "detect_peer"))
        flagged = [i for i in rep["items"] if i["kind"].endswith("/detect_peer") and i["result"] != "PASS"]
        self.assertTrue(flagged)

    def test_impossible_counts_close_the_peer_gate(self):
        self.fresh()
        d = self.peer_run()
        edit_rows(d, lambda r: dict(r, slow_reads_total="99999999", slow_frac_reads="1.0e+00")
                  if r["warmup"] == "0" and r["p"] == "0.1" else r)
        p, rep = self.report()
        self.assertEqual(rep["verdict"], "PASS")
        self.assertTrue(evidence.gate_problems(rep, "detect_peer"))

    def test_missing_nvml_endpoints_close_the_gate_before_the_booking(self):
        self.fresh()
        d = self.peer_run()
        edit_rows(d, lambda r: dict(r, **{k: "" for k in r if k.startswith("peer_") and k.endswith("_after")}))
        p, rep = self.report()
        detail = self.items(rep, "peer/detect_peer")[0]["detail"]
        self.assertEqual(self.items(rep, "peer/detect_peer")[0]["result"], "FLAG")
        self.assertIn("peer GPU: NVML endpoints incomplete (36 of 72 endpoints expected lack a field", detail)

    def test_foreign_work_on_the_peer_gpu_closes_the_gate(self):
        self.fresh()
        d = self.peer_run()
        edit_meta(d, lambda m: m["slow_route"].update(peer_gpu_otherwise_idle={
            "observed_at": "2026-12-01T09:00:00+09:00", "this_process_pid": 5, "compute_apps_before_allocation": {
                "rc": 0, "out": "pid, process_name, used_gpu_memory [MiB]\n5, python, 1 MiB\n77, trainer, 9 MiB\n"}}))
        p, rep = self.report()
        it = self.items(rep, "peer/detect_peer")[0]
        self.assertEqual(it["result"], "FLAG")
        self.assertIn("foreign compute application(s) on the peer GPU", it["detail"])


if __name__ == "__main__":
    unittest.main()
