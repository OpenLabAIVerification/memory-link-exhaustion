import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from shlex import quote

import helpers

from mcl import evidence, remote_report
from test_mcl_remote_evidence import LOOP
import test_mcl_remote_peer as tmrp
from test_mcl_remote_peer import PEER
from test_remote_pair import RemoteRunBase, load, save, rows, write_csv

Prod = tmrp.TestProductionLikePeerRuns.variant


def labels_of(res):
    r = res["route"]
    return (r["slow_route"], r["spin_job"], r["spin_auditor"])


class TestMissingModeFieldIsNotOff(RemoteRunBase):
    def current_peer_on(self, job="950"):
        return self.loop(job, "ps", PEER + ["--spin"])

    def decide(self, d):
        col = evidence.run_problems(d, "remote")
        res = remote_report.analyse_pair(d, os.path.join(d, "auditor"), "24", 1, None)
        return col, res

    def test_counterexample_the_auditors_missing_args_spin(self):
        d = self.current_peer_on()
        col, res = self.decide(d)
        self.assertEqual(col, [])
        self.assertTrue(res["evidence"])
        self.assertEqual(labels_of(res), ("peer", True, True))
        c = self.copy(d, "no-aud-args-spin")
        af = os.path.join(c, "auditor", "meta.json")
        a = load(af)
        self.assertIs(a["args"].pop("spin"), True)
        save(af, a)
        self.assertIs(a["spin"], True)
        self.assertIs(a["job_hello"]["spin"], True)
        col, res = self.decide(c)
        self.assertTrue(any("args.spin is missing" in x and "NOT read as off" in x for x in col), col)
        self.assertFalse(res["evidence"])
        self.assertTrue(any("args.spin is missing" in x for x in res["problems"]), res["problems"])
        self.assertIsNone(res["route"]["spin_auditor"])
        self.assertEqual((res["route"]["slow_route"], res["route"]["spin_job"]), ("peer", True))
        md = remote_report.markdown(res)
        self.assertIn("NOT EVIDENCE", md)
        self.assertIn("auditor NOT RECORDED", md)
        self.assertNotIn("auditor off", md)

    def test_every_other_missing_mode_field_is_refused_in_both_paths(self):
        d = self.current_peer_on("951")
        jf, af = "meta.json", os.path.join("auditor", "meta.json")
        cuts = [
            (jf, lambda m: m.pop("spin"), "meta.json spin is missing", "spin_job"),
            (jf, lambda m: m["args"].pop("spin"), "args.spin is missing", "spin_job"),
            (jf, lambda m: m["plan"].pop("spin"), "plan.spin is missing", "spin_job"),
            (jf, lambda m: m["session"].pop("spin"), "session.spin is missing", "spin_job"),
            (jf, lambda m: m["args"].pop("peer_device"), "args.peer_device", "peer_device"),
            (af, lambda m: m.pop("spin"), "meta.json spin is missing", "spin_auditor"),
            (af, lambda m: m["job_hello"].pop("spin"), "job_hello.spin is missing", "spin_auditor"),
        ]
        for i, (f, cut, word, label) in enumerate(cuts):
            c = self.copy(d, "cut-%d" % i)
            m = load(os.path.join(c, f))
            cut(m)
            save(os.path.join(c, f), m)
            col, res = self.decide(c)
            self.assertTrue(any(word in x for x in col), (i, word, col))
            self.assertFalse(res["evidence"], (i, word))
            self.assertTrue(any(word in x for x in res["problems"]), (i, word, res["problems"]))
            self.assertIsNone(res["route"][label], (i, word, res["route"]))
        out = os.path.join(self.base, "cli-missing")
        r = subprocess.run([sys.executable, "-m", "mcl.remote_report", "--job-run", os.path.join(self.exp, "cut-0"), "--out", out],
                           cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("NOT EVIDENCE", r.stdout)
        self.assertIn("meta.json spin is missing", r.stdout)

    def test_a_missing_slow_route_in_a_current_schema_record_is_refused_not_host(self):
        d = self.loop("952", "hs", ["--spin"])
        c = self.copy(d, "no-slow-route")
        jf = os.path.join(c, "meta.json")
        j = load(jf)
        j["args"].pop("slow_route")
        save(jf, j)
        col, res = self.decide(c)
        self.assertTrue(any("args.slow_route is missing" in x for x in col), col)
        self.assertFalse(res["evidence"])
        self.assertIsNone(res["route"]["slow_route"])

    def test_disagreeing_spin_records_of_one_side_are_refused(self):
        d = self.current_peer_on("953")
        c = self.copy(d, "plan-off")
        jf = os.path.join(c, "meta.json")
        j = load(jf)
        j["plan"]["spin"] = False
        save(jf, j)
        col, res = self.decide(c)
        self.assertTrue(any("spin records differ" in x for x in col), col)
        self.assertFalse(res["evidence"])
        self.assertIsNone(res["route"]["spin_job"])

    def test_matched_peer_on_and_host_off_are_accepted_by_both_paths(self):
        for job, tag, extra, want in (("954", "pn", PEER, ("peer", False, False)),
                                      ("955", "ps", PEER + ["--spin"], ("peer", True, True)),
                                      ("956", "hn", [], ("host", False, False)),
                                      ("957", "hs", ["--spin"], ("host", True, True))):
            d = self.loop(job, tag, extra)
            col, res = self.decide(d)
            self.assertEqual(col, [], tag)
            self.assertTrue(res["evidence"], (tag, res["problems"]))
            self.assertEqual(labels_of(res), want, tag)

    def test_the_earlier_schema_host_off_loopback_run_is_accepted(self):
        d = self.loop("958", "hn")
        c = self.copy(d, "legacy")
        jf = os.path.join(c, "meta.json")
        j = load(jf)
        j.pop("spin", None)
        for k in ("args", "plan", "session"):
            j[k].pop("spin", None)
        j["args"].pop("slow_route", None)
        j["args"].pop("peer_device", None)
        save(jf, j)
        af = os.path.join(c, "auditor", "meta.json")
        a = load(af)
        a.pop("spin", None)
        a["args"].pop("spin", None)
        for k in ("spin", "slow_route", "peer_device", "data_seed", "placement_seed"):
            a["job_hello"].pop(k, None)
        save(af, a)
        rs = rows(os.path.join(c, "results.csv"))
        if "slow_route" in rs[0]:
            write_csv(os.path.join(c, "results.csv"), [{k: v for k, v in r.items() if k != "slow_route"} for r in rs])
        col, res = self.decide(c)
        self.assertEqual(col, [])
        self.assertTrue(res["evidence"], res["problems"])
        self.assertEqual(labels_of(res), ("host", False, False))
        self.assertIn("spin: GPU job off, auditor off", remote_report.markdown(res))

    def test_an_earlier_schema_side_is_off_so_a_spinning_partner_differs(self):
        d = self.loop("959", "hs", ["--spin"])
        c = self.copy(d, "half-legacy")
        af = os.path.join(c, "auditor", "meta.json")
        a = load(af)
        a.pop("spin")
        a["args"].pop("spin")
        a["job_hello"].pop("spin")
        save(af, a)
        col, res = self.decide(c)
        self.assertTrue(any("differ" in x for x in col), col)
        self.assertFalse(res["evidence"])
        d2 = self.loop("961", "hn")
        c2 = self.copy(d2, "half-legacy-off")
        af2 = os.path.join(c2, "auditor", "meta.json")
        a2 = load(af2)
        a2.pop("spin")
        a2["args"].pop("spin")
        a2["job_hello"].pop("spin")
        save(af2, a2)
        col, res = self.decide(c2)
        self.assertEqual(col, [])
        self.assertTrue(res["evidence"], res["problems"])

    def test_one_function_decides_and_labels(self):
        d = self.current_peer_on("960")
        called = []
        orig = evidence.pair_modes

        def fake(*a, **k):
            called.append(1)
            return ({"slow_route": "host", "peer_device": None, "spin_job": None, "spin_auditor": False,
                     "schema_job": "current", "schema_auditor": "current"}, ["the shared decision says no"])
        evidence.pair_modes = fake
        try:
            res = remote_report.analyse_pair(d, os.path.join(d, "auditor"), "24", 1, None)
        finally:
            evidence.pair_modes = orig
        self.assertTrue(called)
        self.assertEqual(labels_of(res), ("host", None, False))
        self.assertIn("the shared decision says no", res["problems"])
        self.assertFalse(res["evidence"])


class TestExpectedModes(RemoteRunBase):
    def test_without_a_booking_the_offline_report_certifies_pair_consistency_only(self):
        d = self.loop("970", "hn")
        res = remote_report.analyse_pair(d, os.path.join(d, "auditor"), "24", 1, None)
        self.assertTrue(res["evidence"])
        self.assertIn("PAIR CONSISTENCY only", res["mode_check"])
        self.assertIn("does NOT say the modes are the booked ones", res["mode_check"])
        self.assertIn("PAIR CONSISTENCY only", remote_report.markdown(res))
        out = os.path.join(self.base, "cli-plain")
        r = self.cli(["--job-run", d, "--out", out])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PAIR CONSISTENCY only", r.stdout)

    def cli(self, args):
        return subprocess.run([sys.executable, "-m", "mcl.remote_report"] + args, cwd=self.code, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True,
                              env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))

    def test_with_a_booking_the_offline_report_compares_both_sides(self):
        d = self.loop("971", "hn")
        for args, ok in ((["--expect-route", "host", "--expect-spin", "0"], True),
                         (["--expect-route", "host", "--expect-spin", "1"], False),
                         (["--expect-route", "peer", "--expect-spin", "0"], False)):
            out = os.path.join(self.base, "cli-" + "-".join(args))
            r = self.cli(["--job-run", d, "--out", out] + args)
            self.assertEqual(r.returncode, 0 if ok else 1, (args, r.stdout + r.stderr))
            if ok:
                self.assertIn("conformity to the booking CHECKED", r.stdout)
            else:
                self.assertIn("EXPECTED MODE", r.stdout)
                self.assertIn("NOT EVIDENCE", r.stdout)
        r = self.cli(["--job-run", d, "--out", os.path.join(self.base, "cli-half"), "--expect-route", "host"])
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_expected_mode_problems_each_side_and_the_peer_device(self):
        d = self.loop("972", "ps", PEER + ["--spin"])
        j, a = load(os.path.join(d, "meta.json")), load(os.path.join(d, "auditor", "meta.json"))
        ok = {"route": "peer", "spin": True, "peer_device": 1}
        self.assertEqual(evidence.expected_mode_problems(j, a, ok), [])
        self.assertEqual(evidence.expected_mode_problems(j, a, None), [])
        for bad, word in (({"route": "host", "spin": True, "peer_device": None}, "asked for the host route"),
                          ({"route": "peer", "spin": False, "peer_device": 1}, "asked for spin off, the GPU side"),
                          ({"route": "peer", "spin": True, "peer_device": 3}, "asked for peer device 3")):
            pr = evidence.expected_mode_problems(j, a, bad)
            self.assertTrue(any(word in x and x.startswith("EXPECTED MODE") for x in pr), (bad, pr))
        a2 = json.loads(json.dumps(a))
        a2["spin"] = a2["args"]["spin"] = a2["job_hello"]["spin"] = False
        pr = evidence.expected_mode_problems(j, a2, ok)
        self.assertEqual(len(pr), 1, pr)
        self.assertIn("auditor side recorded off", pr[0])
        a3 = json.loads(json.dumps(a))
        del a3["args"]["spin"]
        pr = evidence.expected_mode_problems(j, a3, {"route": "peer", "spin": False, "peer_device": 1})
        self.assertTrue(any("none (not recorded)" in x for x in pr), pr)
        legacy_j = {"args": {}, "plan": {}, "session": {}}
        self.assertEqual(evidence.expected_mode_problems(legacy_j, {"args": {}, "job_hello": {}},
                                                         {"route": "host", "spin": False, "peer_device": None}), [])
        self.assertTrue(evidence.expected_mode_problems(legacy_j, {"args": {}, "job_hello": {}},
                                                        {"route": "host", "spin": True, "peer_device": None}))

    def test_the_default_peer_device_collect_sh_expects_is_the_jobs(self):
        from mcl import remote
        self.assertEqual(remote.build_parser().parse_args([]).peer_device, 1)
        text = (Path(self.code) / "slurm" / "collect.sh").read_text()
        self.assertIn("--expect-peer-device 1", text)
        self.assertIn("--peer-device 1", (Path(self.code) / "slurm" / "remote.sbatch").read_text())


class TestCollectComparesEveryShapeWithTheManifest(RemoteRunBase):
    variant = Prod

    def book(self, on_shapes):
        self.smoke4("800")
        self.env["MCL_SBATCH_ARGS"] = "--reservation=RES_X"
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --exclusive --host-size 64KiB --only remote --smoke-passed 800 "
                    "--auditor-constraint cpu-a --remote-route peer --remote-spin")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        mf, = map(Path, self.manifests())
        text = mf.read_text()
        self.assertIn("route peer, spin 1", text)
        self.assertIn("job remote_peer 1001", text)
        for b in (64, 128):
            for nu in (64, 8):
                self.variant(b, nu, "1001", "1002", "800", peer=True, spin=(b, nu) in on_shapes)
        for x in os.listdir(self.exp):
            if x.startswith("auditor-") and "loopback" not in x:
                am = Path(self.exp) / x / "meta.json"
                m = load(str(am))
                m["same_node_as_job"] = False
                save(str(am), m)
        acct = Path(self.bin) / "sacct"
        acct.write_text(acct.read_text().replace('c="${FAKE_SACCT_CLUSTER',
                                                 'if [ "$id" = 1001 ]; then name=mcl-remote-peer; fi\nc="${FAKE_SACCT_CLUSTER'))
        return mf

    def collect(self, mf):
        c = self.sh("bash code/measure-cost-law/slurm/collect.sh " + quote(str(mf)))
        status = next(x for x in c.stdout.splitlines() if x.startswith("status:"))
        return status, c.stdout

    def test_three_shapes_on_one_shape_off_under_a_manifest_that_says_on_is_incomplete(self):
        mf = self.book(on_shapes=[(64, 64), (64, 8), (128, 64)])
        status, out = self.collect(mf)
        self.assertEqual(status, "status: INCOMPLETE", out)
        lines = [x for x in out.splitlines() if "EXPECTED MODE" in x]
        self.assertTrue(lines, out)
        self.assertTrue(any("asked for spin on" in x and "GPU side recorded off" in x for x in lines), lines)
        self.assertTrue(any("auditor side recorded off" in x for x in lines), lines)
        self.assertIn("requested modes compared with every shape, both sides: --expect-route peer --expect-spin 1 "
                      "--expect-peer-device 1", out)
        self.assertTrue(any("b128-nu8" in x for x in out.splitlines() if x.lstrip().startswith("PROBLEM remote")), out)
        text = mf.read_text()
        mf.write_text(text.replace("route peer, spin 1", "route peer, spin 0"))
        status0, out0 = self.collect(mf)
        self.assertEqual(status0, "status: INCOMPLETE", out0)
        self.assertTrue(any("asked for spin off" in x and "GPU side recorded on" in x for x in out0.splitlines()), out0)
        mf.write_text(text.replace("route peer, spin 1", "route host, spin 1"))
        _, out1 = self.collect(mf)
        self.assertTrue(any("asked for the host route" in x for x in out1.splitlines()), out1)
        mf.write_text(text.replace("route peer, spin 1", "route sideways, spin 1"))
        status2, out2 = self.collect(mf)
        self.assertEqual(status2, "status: INCOMPLETE", out2)
        self.assertIn("does not name a route", out2)
        prod = [x for x in remote_report.find_pairs(self.exp) if not load(os.path.join(x[0], "meta.json"))["args"]["loopback"]]
        self.assertEqual(len(prod), 4)
        for jd, ad in prod:
            res = remote_report.analyse_pair(jd, ad, "24", 1, None)
            self.assertTrue(res["evidence"], res["problems"])
            self.assertIn("PAIR CONSISTENCY only", res["mode_check"])
            self.assertEqual(res["route"]["spin_job"], res["route"]["spin_auditor"])
            booked = remote_report.analyse_pair(jd, ad, "24", 1, None, {"route": "peer", "spin": True, "peer_device": 1})
            self.assertEqual(booked["evidence"], res["route"]["spin_job"] is True, jd)

    def test_four_shapes_on_on_under_the_same_manifest_are_complete(self):
        mf = self.book(on_shapes=[(64, 64), (64, 8), (128, 64), (128, 8)])
        status, out = self.collect(mf)
        self.assertEqual(status, "status: COMPLETE", out)
        self.assertNotIn("EXPECTED MODE", out)
        self.assertIn("requested modes compared with every shape, both sides", out)


class TestGlobalPassDoesNotOpenAFlaggedRoute(RemoteRunBase):
    def test_the_peer_gate_refuses_although_the_verdict_is_pass_and_the_report_says_so(self):
        self.smoke4("990", host=True, peer=True, report=False)
        ds = sorted(os.path.join(self.exp, x) for x in os.listdir(self.exp)
                    if x.startswith("remote-") and load(os.path.join(self.exp, x, "meta.json"))["args"].get("slow_route") == "peer")
        self.assertEqual(len(ds), 2)
        d = ds[0]
        rs = rows(os.path.join(d, "results.csv"))
        write_csv(os.path.join(d, "results.csv"), [dict(r, slow_reads_total="0") for r in rs])
        j = load(os.path.join(d, "meta.json"))
        j["session"]["slow_reads_total_all_challenges"] = 0
        save(os.path.join(d, "meta.json"), j)
        p = self.run_py(["mcl.smoke_report", "--job", "990"], "990")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        rep = self.report("990")
        self.assertEqual((rep["verdict"], rep["required_not_pass"]), ("PASS", 0))
        self.assertTrue(any(i["result"] != "PASS" for i in self.items(rep, "remote/remote_peer")))
        self.assertEqual(self.gate("990", "remote_peer").returncode, 3)
        self.assertEqual(self.gate("990", "remote").returncode, 0)
        self.assertIn("smoke gate NOTE", p.stdout)
        self.assertIn("THE AFFECTED ROUTE'S GATE", p.stdout)
        self.assertIn("EVEN THOUGH THE GLOBAL VERDICT IS PASS", p.stdout)
        self.assertIn("remote/remote_peer", p.stdout)

    def test_a_clean_smoke_prints_no_note(self):
        self.smoke_evidence("991", report=False)
        for i, s in enumerate((LOOP, LOOP + ["--spin"], LOOP + PEER, LOOP + PEER + ["--spin"])):
            q = self.run_py(s + ["--run-tag", "smoke-%d" % i], "991")
            self.assertEqual(q.returncode, 0, q.stderr[-1000:])
        p = self.run_py(["mcl.smoke_report", "--job", "991"], "991")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.report("991")["verdict"], "PASS")
        self.assertNotIn("smoke gate NOTE", p.stdout)


if __name__ == "__main__":
    unittest.main()
