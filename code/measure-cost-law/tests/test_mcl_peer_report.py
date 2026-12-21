import csv
import io
import json
import os
import shutil
import unittest
from contextlib import redirect_stdout
from unittest import mock

import helpers
from test_gpu_paths import CAMPAIGN_ENV, SMOKE_STEPS, FakeGpuBase, load, py

from mcl import evidence, report, smoke_report, support

DETECT = ["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8",
          "--p", "0,0.3", "--reps", "2", "--warmup", "1"]
PEER = DETECT + ["--slow-route", "peer"]
THROUGHPUT = ["mcl.throughput", "--sizes", "64KiB", "--concurrency", "1,40", "--target-reads", "100",
              "--max-rounds", "20", "--routes", "hbm,host,peer", "--reps", "1", "--warmup", "0"]
UUIDS = ("GPU-aaaa", "GPU-bbbb")


def read_csv(path):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def edit_meta(d, fn):
    p = os.path.join(d, "meta.json")
    with open(p) as f:
        m = json.load(f)
    fn(m)
    with open(p, "w") as f:
        json.dump(m, f)


def edit_rows(d, fn):
    p = os.path.join(d, "results.csv")
    fields, rows = read_csv(p)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(fn(r) for r in rows)


def smi_record(sm=1980, mx=1980):
    return {"query": {"out": "index, pstate, clocks.current.sm [MHz], clocks.max.sm [MHz], temperature.gpu\n"
                             "0, P0, %d MHz, %d MHz, 35\n" % (sm, mx)}}


def production(src, root, job, smoke="981"):
    dst = os.path.join(root, os.path.basename(src) + "-j" + job)
    shutil.copytree(src, dst)

    def bind(m):
        m["campaign"] = dict(m.get("campaign") or {}, smoke_job=smoke)
        m.setdefault("host", {}).setdefault("env", {}).update(SLURM_JOB_ID=job, SLURM_CLUSTER_NAME="fakecluster",
                                                             MCL_HOST_SIZE="64KiB")
    edit_meta(dst, bind)
    return dst


def add_clocks_to_peer_runs(out):
    for x in sorted(os.listdir(out)):
        d = os.path.join(out, x)
        if x.startswith("detect-") and os.path.isfile(os.path.join(d, "meta.json")):
            if load(d)[0].get("args", {}).get("slow_route") == "peer":
                with_clocks(d)


def with_clocks(d, peer_reasons="0x0", peer_sm=1980, peer_cols=True):
    def row(r):
        for w in ("before", "after"):
            for pre, sm, reasons in (("", 1980, "0x0"), ("peer_", peer_sm, peer_reasons)):
                if pre and not peer_cols:
                    continue
                r[pre + "sm_mhz_" + w], r[pre + "mem_mhz_" + w] = str(sm), "2619"
                r[pre + "temp_c_" + w], r[pre + "power_w_" + w] = "35", "100"
                r[pre + "clock_reasons_" + w] = reasons
        return r
    edit_rows(d, row)

    def smi(m):
        for key in ("smi_start", "smi_end"):
            for g in m["gpus"]:
                m[key][g["uuid"]] = smi_record()
    edit_meta(d, smi)


class PeerBundle(FakeGpuBase):
    runs_made = {}

    @classmethod
    def make(cls):
        if not cls.runs_made:
            out = os.path.join(helpers.build_dir(), "peer-report-src")
            for tag, argv in (("host", DETECT), ("peer", PEER), ("tp", THROUGHPUT)):
                p = py(argv + ["--run-tag", tag], out)
                if p.returncode != 0:
                    raise AssertionError((tag, p.returncode, p.stdout[-1500:], p.stderr[-1500:]))
            dirs = {t: os.path.join(out, d) for d in os.listdir(out) for t in ("host", "peer", "tp")
                    if d.endswith("-" + t) or ("-" + t + "-") in d}
            cls.runs_made.update({t: [os.path.join(out, d) for d in sorted(os.listdir(out))
                                      if os.path.isdir(os.path.join(out, d)) and d != "nonce-ranges"
                                      and d.rsplit("-", 1)[-1] == t][0] for t in ("host", "peer", "tp")})
            assert dirs
        return cls.runs_made

    def bundle(self, name, peer=True, **clock):
        runs = self.make()
        root = os.path.join(helpers.build_dir(), "peer-report-" + name, "bundle")
        shutil.rmtree(os.path.dirname(root), ignore_errors=True)
        os.makedirs(root)
        with_clocks(production(runs["host"], root, "982"), peer_cols=False)
        with_clocks(production(runs["tp"], root, "983"), peer_cols=False)
        if peer:
            d = production(runs["peer"], root, "984")
            with_clocks(d, **clock)
        return root

    def tables(self, root):
        out = os.path.join(os.path.dirname(root), "tables")
        mocks = [mock.patch.dict(support.MIN_VALID, {"detect": 1, "throughput": 1})]
        for m in mocks:
            m.start()
        try:
            with redirect_stdout(io.StringIO()):
                report.tables([root], out)
        finally:
            for m in mocks:
                m.stop()
        return out


class TestDetectPeerTable(PeerBundle):
    def test_peer_run_is_tabulated_in_its_own_table_with_the_peer_rate(self):
        root = self.bundle("with")
        out = self.tables(root)
        _, inv = read_csv(os.path.join(out, "runs.csv"))
        tab = {r["run_id"][-8:]: r["tabulated"] for r in inv}
        self.assertEqual(set(tab.values()), {"yes"}, inv)
        fields, rows = read_csv(os.path.join(out, "detect_peer.csv"))
        self.assertEqual(tuple(fields), report.PEER_FIELDS)
        self.assertTrue(rows)
        det_fields, _ = read_csv(os.path.join(out, "detect.csv"))
        self.assertEqual(set(det_fields) - set(fields), {"rho_host_lines_per_s", "reference_mu_over_rho_obs_ms"})
        self.assertIn("slow_route", fields)
        self.assertNotIn("rho_host_lines_per_s", fields)
        self.assertIn("rho_peer_lines_per_s", fields)
        _, tp = read_csv(os.path.join(out, "throughput.csv"))
        peer_best = [t for t in tp if t["route"] == "peer" and t["best_observed"] == "1" and t["line_bytes"] == "64"]
        host_best = [t for t in tp if t["route"] == "host" and t["best_observed"] == "1" and t["line_bytes"] == "64"]
        self.assertEqual(len(peer_best), 1)
        self.assertEqual(len(host_best), 1)
        for r in rows:
            self.assertEqual(r["slow_route"], "peer")
            self.assertAlmostEqual(float(r["rho_peer_lines_per_s"]) / float(peer_best[0]["median_lines_per_s"]), 1.0)
            self.assertEqual(r["rho_run_id"], peer_best[0]["run_id"])
            self.assertIn("peer GPU", r["rho_note"])
            self.assertNotIn("host route", r["rho_note"])
            self.assertIn("second GPU", r["p_basis"])
            self.assertIn("rho_peer_obs", r["reference_basis"])
            self.assertTrue(r["plug_in_floor_basis"].startswith("plug_in_floor_rho_peer_over_rho_H = rho_peer_obs / rho_H"))
            self.assertIn("NOT a detection threshold", r["plug_in_floor_basis"])
            for col in ("median_ms", "p1_ms", "p99_ms", "ratio_to_p0", "share_above_p0_max", "auc_vs_p0",
                        "realised_slow_read_share", "plug_in_floor_rho_peer_over_rho_H"):
                self.assertNotEqual(r[col], "", (col, r["p"], r["timing"]))
            rho_h = float(r["k_lines"]) / (float(r["median_p0_ms"]) / 1e3)
            self.assertAlmostEqual(float(r["rho_H_stand_in_lines_per_s"]) / rho_h, 1.0, places=6)
            self.assertAlmostEqual(float(r["plug_in_floor_rho_peer_over_rho_H"]) /
                                   (float(r["rho_peer_lines_per_s"]) / rho_h), 1.0, places=6)
        p0 = [r for r in rows if r["p"] == "0"]
        self.assertTrue(p0 and all(float(r["realised_slow_read_share"]) == 0.0 for r in p0))
        p3 = [r for r in rows if r["p"] == "0.3"]
        self.assertTrue(p3 and all(0.1 < float(r["realised_slow_read_share"]) < 0.5 for r in p3))

    def test_each_table_takes_its_own_routes_rate(self):
        def src(route, v):
            return {"bundle": "bundle", "job": "7", "run_id": "tp-" + route, "size_bytes": 4096, "median_lines_per_s": v,
                    "offered_parallelism": 16, "rate_interval": "x", "label": "L", "route": route, "line_bytes": 64}
        fake = {("host", 64): [src("host", 1.0e7)], ("peer", 64): [src("peer", 2.0e5)]}
        with mock.patch.object(report, "best_rates", lambda tp, cpu: fake):
            out = self.tables(self.bundle("rates"))
        _, det = read_csv(os.path.join(out, "detect.csv"))
        _, dp = read_csv(os.path.join(out, "detect_peer.csv"))
        self.assertTrue(det and dp)
        self.assertEqual({float(r["rho_host_lines_per_s"]) for r in det}, {1.0e7})
        self.assertEqual({r["rho_run_id"] for r in det}, {"tp-host"})
        self.assertEqual({float(r["rho_peer_lines_per_s"]) for r in dp}, {2.0e5})
        self.assertEqual({r["rho_run_id"] for r in dp}, {"tp-peer"})
        for r in dp:
            self.assertAlmostEqual(float(r["plug_in_floor_rho_peer_over_rho_H"]) /
                                   (2.0e5 / float(r["rho_H_stand_in_lines_per_s"])), 1.0, places=6)

    def test_detect_csv_and_the_other_tables_hold_host_runs_only(self):
        with_peer = self.tables(self.bundle("a"))
        without = self.tables(self.bundle("b", peer=False))
        for name in ("detect.csv", "chase.csv", "latency.csv", "throughput.csv", "limits.csv", "costlaw.csv",
                     "costlaw_series.csv", "link.csv", "detect_batched.csv"):
            with open(os.path.join(with_peer, name), "rb") as f1, open(os.path.join(without, name), "rb") as f2:
                self.assertEqual(f1.read(), f2.read(), name)
        _, det = read_csv(os.path.join(with_peer, "detect.csv"))
        self.assertTrue(det)
        self.assertTrue(all("-j982" in r["run_id"] or r["run_id"].endswith("-j982") for r in det), det[0]["run_id"])
        fields, rows = read_csv(os.path.join(without, "detect_peer.csv"))
        self.assertEqual((tuple(fields), rows), (report.PEER_FIELDS, []))
        self.assertEqual(report.TABLES[:6], ("runs.csv", "environment.csv", "latency.csv", "throughput.csv",
                                             "chase.csv", "detect.csv"))
        self.assertNotIn("detect_peer.csv", report.TABLES)
        _, chk = read_csv(os.path.join(without, "checks.csv"))
        self.assertNotIn("C09c", {c["id"] for c in chk})

    def test_clock_check_covers_the_peer_gpu(self):
        out = self.tables(self.bundle("clk-ok"))
        _, chk = read_csv(os.path.join(out, "checks.csv"))
        c = {x["id"]: x for x in chk}
        self.assertEqual(c["C09c"]["result"], "PASS", c["C09c"])
        self.assertIn("PEER GPU", c["C09c"]["check"])
        _, env = read_csv(os.path.join(out, "environment.csv"))
        peer_env = [e for e in env if e["gpu_role"] == "peer" and e["program"] == "detect"]
        self.assertTrue(peer_env and all(int(e["launches_sampled"]) == 2 * 3 * 2 for e in peer_env))
        self.assertEqual({e["sample_sm_mhz_min"] for e in peer_env}, {"1980"})
        self.assertEqual(c["C09b"]["result"], "PASS")

    def test_an_adverse_peer_sample_fails(self):
        for what, kw in (("a clock-event reason on the peer GPU", {"peer_reasons": "0x4"}),
                         ("the peer GPU's SM clock below its maximum", {"peer_sm": 345})):
            with self.subTest(what):
                out = self.tables(self.bundle("clk-bad", **kw))
                _, chk = read_csv(os.path.join(out, "checks.csv"))
                c = {x["id"]: x for x in chk}
                self.assertEqual(c["C09c"]["result"], "FAIL", c["C09c"])
                self.assertEqual(c["C09b"]["result"], "PASS")

    def test_a_peer_run_without_peer_samples_fails_the_check(self):
        root = self.bundle("nosamples")
        (d,) = [os.path.join(root, x) for x in os.listdir(root) if x.startswith("detect-") and "-peer-j" in x]
        edit_rows(d, lambda r: dict(r, **{k: "" for k in r if k.startswith("peer_")}))
        out = self.tables(root)
        _, chk = read_csv(os.path.join(out, "checks.csv"))
        c = {x["id"]: x for x in chk}
        self.assertEqual(c["C09c"]["result"], "FAIL")
        self.assertIn("no peer sample", c["C09c"]["detail"])

    def test_a_peer_run_whose_rows_are_not_peer_rows_is_not_evidence(self):
        root = self.bundle("notpeer")
        (d,) = [os.path.join(root, x) for x in os.listdir(root) if x.startswith("detect-") and "-peer-j" in x]
        edit_rows(d, lambda r: dict(r, slow_route="host"))
        self.assertTrue(any("not on the peer route" in x for x in evidence.run_problems(d, "detect")))
        out = self.tables(root)
        _, rows = read_csv(os.path.join(out, "detect_peer.csv"))
        self.assertEqual(rows, [])


class TestJobsAndGate(unittest.TestCase):
    def test_variants_of_the_new_job_are_told_from_the_earlier_runs(self):
        v = evidence.JOB_VARIANTS["detect_peer"]
        self.assertEqual(sorted((b["line_bytes"], b["fanout"]) for _, b in v), [(64, 8), (64, 64), (128, 8), (128, 64)])
        self.assertTrue(all(prog == "detect" and b["slow_route"] == "peer" for prog, b in v))
        self.assertEqual(evidence.JOB_VARIANTS["detect_64"], [("detect", {"line_bytes": 64, "fanout": nu})
                                                              for nu in (64, 8)])
        self.assertNotIn("detect_peer", evidence.JOB_GROUPS["detect"])
        self.assertEqual(evidence.program_of({"program": "detect", "args": {"slow_route": "peer"}}), "detect_peer")
        self.assertEqual(evidence.program_of({"program": "detect", "args": {"slow_route": "host"}}), "detect")
        self.assertEqual(evidence.program_of({"program": "detect", "args": {}}), "detect")
        self.assertEqual(evidence.GATE_KINDS["detect_peer"],
                         ("run/detect_peer", "peer/detect_peer", "attempt/detect_peer"))

    def test_gate_needs_the_peer_items(self):
        rep = {"items": [{"kind": k + "/detect_peer", "result": "PASS", "gates": ["detect_peer"]}
                         for k in ("run", "peer", "attempt")]}
        self.assertEqual(evidence.gate_problems(rep, "detect_peer"), [])
        rep["items"][1]["result"] = "FLAG"
        self.assertTrue(evidence.gate_problems(rep, "detect_peer"))
        rep["items"].pop(1)
        self.assertTrue(evidence.gate_problems(rep, "detect_peer"))
        self.assertEqual(evidence.gate_problems(rep, "detect"), [])


class TestSmokeSteps(FakeGpuBase):
    PEER_STEP = ["mcl.detect", "--size", "1GiB", "--chains", "256", "--rounds", "8", "--fanout", "64",
                 "--p", "0,0.01,0.1", "--reps", "5", "--warmup", "1", "--slow-route", "peer"]

    def smoke(self, job, switch=None, peer=True, extra_steps=()):
        env = dict(CAMPAIGN_ENV)
        if switch is not None:
            env["MCL_SMOKE_BATCHED"] = switch
        for s in SMOKE_STEPS + [list(x) for x in extra_steps]:
            p = py(s + ["--run-tag", "smoke"], self.out, job=job, extra_env=env)
            self.assertEqual(p.returncode, 0, (s, p.stdout[-1500:], p.stderr[-1500:]))
        if peer:
            p = py(self.PEER_STEP + ["--run-tag", "smoke"], self.out, job=job, extra_env=env)
            self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
            add_clocks_to_peer_runs(self.out)
        p = py(["mcl.smoke_report", "--job", job], self.out, extra_env=env)
        reports = sorted(f for f in os.listdir(self.out) if f.startswith("smoke-report-j%s" % job))
        with open(os.path.join(self.out, reports[-1])) as f:
            return p, json.load(f)

    def items(self, rep, kind):
        return [i for i in rep["items"] if i["kind"] == kind]

    def test_without_the_batched_steps(self):
        p, rep = self.smoke("901", switch="0")
        self.assertEqual(p.returncode, 0, p.stdout[-2000:])
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["optional_steps"]["batched_switched_off"], True)
        self.assertEqual(rep["optional_steps"]["recorded_values"], ["0"])
        self.assertFalse(rep["optional_steps"]["link_run"] or rep["optional_steps"]["detect_batched_run"])
        self.assertTrue(rep["optional_steps"]["detect_peer_run"])
        note = self.items(rep, "optional/batched")
        self.assertEqual(note[0]["result"], "NOTE")
        self.assertIn("MCL_SMOKE_BATCHED=0", note[0]["detail"])
        for prog in ("link", "detect_batched"):
            self.assertEqual([i["result"] for i in self.items(rep, "run/" + prog)], ["MISSING"])
            self.assertTrue(evidence.gate_problems(rep, prog))
        self.assertFalse(any(i["required"] for i in rep["items"] if i["kind"].startswith("optional/")))
        self.assertEqual(evidence.report_problems(rep, "901"), [])
        self.assertEqual(evidence.gate_problems(rep, "detect_peer"), [])
        for d in self.runs():
            meta, _ = load(d)
            self.assertEqual(meta["host"]["env"].get("MCL_SMOKE_BATCHED"), "0", d)

    def test_default_smoke_is_unchanged(self):
        p, rep = self.smoke("902")
        self.assertEqual(rep["optional_steps"]["batched_switched_off"], False)
        self.assertEqual(rep["optional_steps"]["recorded_values"], [""])
        self.assertEqual(self.items(rep, "optional/batched"), [])
        self.assertEqual(self.items(rep, "run/link"), [])
        self.assertEqual(rep["verdict"], "PASS")

    def test_the_peer_step_is_judged_apart_and_gates_only_its_job(self):
        p, rep = self.smoke("903", switch="0")
        for kind in ("run/detect_peer", "peer/detect_peer", "attempt/detect_peer"):
            (it,) = self.items(rep, kind)
            self.assertEqual((it["result"], it["required"], it["gates"]), ("PASS", False, ["detect_peer"]), it)
        (req,) = [i for i in rep["items"] if i["kind"] == "run/detect" and i["required"]]
        self.assertNotIn("peer", req["what"])
        self.assertEqual(len([i for i in rep["items"] if i["kind"] == "hold/detect"]), 1)
        self.assertIn("slow reads zero at p = 0", self.items(rep, "peer/detect_peer")[0]["detail"])

    def test_a_failing_peer_step_closes_only_the_peer_gate(self):
        env = dict(CAMPAIGN_ENV, MCL_SMOKE_BATCHED="0")
        for s in SMOKE_STEPS:
            self.assertEqual(py(s + ["--run-tag", "smoke"], self.out, job="904", extra_env=env).returncode, 0)
        p = py(self.PEER_STEP + ["--run-tag", "smoke"], self.out, job="904", extra_env=dict(env, FAKE_N_DEVICES="1"))
        self.assertEqual(p.returncode, 10)
        p = py(["mcl.smoke_report", "--job", "904"], self.out, extra_env=env)
        self.assertEqual(p.returncode, 0)
        (rep_name,) = [f for f in os.listdir(self.out) if f.startswith("smoke-report-j904")]
        with open(os.path.join(self.out, rep_name)) as f:
            rep = json.load(f)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(evidence.report_problems(rep, "904"), [])
        self.assertTrue(evidence.gate_problems(rep, "detect_peer"))

    def test_a_wrong_peer_run_is_flagged(self):
        p, rep = self.smoke("905", switch="0")
        (d,) = [d for d in self.runs() if os.path.basename(d).startswith("detect-") and
                load(d)[0]["args"].get("slow_route") == "peer"]
        edit_rows(d, lambda r: dict(r, slow_reads_total="0"))
        meta, rows = load(d)
        ok, detail = smoke_report.peer_judgement(meta, rows)
        self.assertFalse(ok)
        self.assertIn("no slow read at p", detail)


if __name__ == "__main__":
    unittest.main()
