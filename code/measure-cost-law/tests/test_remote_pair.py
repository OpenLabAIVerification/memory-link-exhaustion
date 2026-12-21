import csv
import json
import os
import shutil
import subprocess
import sys
import unittest

import helpers

from mcl import evidence, remote_report, smoke_report
from test_mcl_remote_evidence import LOOP
from test_mcl_remote_peer import PEER, PeerBase, rows


def load(path):
    with open(path) as f:
        return json.load(f)


def save(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def write_csv(path, rs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def mk_rows(counts, k=48):
    return [{"seq": str(i), "p": p, "slow_reads_total": str(c)} for i, (p, c) in enumerate(counts)]


def mk_meta(total, chains=3, rounds=2, fanout=8, planned=None):
    return {"args": {"chains": chains, "rounds": rounds, "fanout": fanout},
            "session": {"slow_reads_total_all_challenges": total, "planned_per_p": planned or {}}}


class TestRouteCountRules(unittest.TestCase):
    def check(self, counts, total=None, planned=None):
        total = sum(c for _, c in counts) if total is None else total
        return evidence.route_count_problems(mk_meta(total, planned=planned), mk_rows(counts))

    def test_a_good_run_passes_and_not_every_challenge_must_hit_a_marked_line(self):
        self.assertEqual(self.check([("0", 0), ("0", 0), ("0.3", 14), ("0.3", 0), ("0.3", 12), ("0.5", 0), ("0.5", 30)]), [])

    def test_p_zero_must_read_no_marked_line(self):
        pr = self.check([("0", 0), ("0", 1), ("0.3", 14)])
        self.assertTrue(any("p = 0 with a slow read" in x and x.startswith("ROUTE CHECK FAILED") for x in pr), pr)

    def test_a_positive_share_with_no_routed_read_at_all_fails(self):
        pr = self.check([("0", 0), ("0.3", 14), ("0.5", 0), ("0.5", 0)])
        self.assertTrue(any("p = 0.5" in x and "no routed read" in x for x in pr), pr)
        pr = self.check([("0", 0), ("0.3", 14)], planned={"0": 1, "0.3": 1, "0.5": 3})
        self.assertTrue(any("p = 0.5" in x for x in pr), pr)

    def test_counts_must_be_integers_in_range(self):
        pr = self.check([("0", 0), ("0.3", 49)])
        self.assertTrue(any("more slow reads than the 48" in x for x in pr), pr)
        for bad in ("-1", "1.5", "", "nan", "1e2"):
            rs = mk_rows([("0", 0), ("0.3", 5)])
            rs[1]["slow_reads_total"] = bad
            pr = evidence.route_count_problems(mk_meta(5), rs)
            self.assertTrue(any("not a plain non-negative integer" in x for x in pr), (bad, pr))

    def test_the_sum_must_be_the_sessions(self):
        pr = self.check([("0", 0), ("0.3", 14)], total=0)
        self.assertTrue(any("sum to 14, the session recorded 0" in x for x in pr), pr)
        m = mk_meta(14)
        del m["session"]["slow_reads_total_all_challenges"]
        pr = evidence.route_count_problems(m, mk_rows([("0", 0), ("0.3", 14)]))
        self.assertTrue(any("slow_reads_total_all_challenges" in x for x in pr), pr)

    def test_an_unreadable_record_fails_closed(self):
        pr = evidence.route_count_problems({"args": {}}, mk_rows([("0.3", 3)]))
        self.assertTrue(pr and all(x.startswith("ROUTE CHECK FAILED") for x in pr), pr)
        pr = evidence.route_count_problems({}, mk_rows([("0.3", 3)]))
        self.assertTrue(pr)


class RemoteRunBase(PeerBase):
    def loop(self, job, tag, extra=()):
        before = set(os.listdir(self.exp)) if os.path.isdir(self.exp) else set()
        p = self.run_py(LOOP + list(extra) + ["--run-tag", tag], job)
        self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
        new = sorted(x for x in set(os.listdir(self.exp)) - before if x.startswith("remote-"))
        self.assertEqual(len(new), 1, new)
        return os.path.join(self.exp, new[0])

    def three_paths(self, d):
        name = os.path.basename(d)
        meta = load(os.path.join(d, "meta.json"))
        col = evidence.run_problems(d, "remote")
        res = remote_report.analyse_pair(d, os.path.join(d, "auditor"), "all", 1, None)
        ok, detail = smoke_report.remote_judgement(self.exp, name, meta)
        self.assertNotIn("could not be analysed", detail)
        return col, res, ok, detail

    def copy(self, d, name):
        c = os.path.join(self.exp, name)
        shutil.copytree(d, c)
        return c


class TestPairDecision(RemoteRunBase):
    def test_matched_records_are_accepted_by_every_path(self):
        for i, (tag, extra) in enumerate((("hn", []), ("hs", ["--spin"]), ("pn", PEER), ("ps", PEER + ["--spin"]))):
            d = self.loop("900", tag, extra)
            col, res, ok, detail = self.three_paths(d)
            self.assertEqual(col, [], tag)
            self.assertEqual(res["problems"], [], tag)
            self.assertTrue(res["evidence"], tag)
            self.assertTrue(ok, (tag, detail))

    def test_the_two_controls_are_refused_everywhere(self):
        d = self.loop("901", "ps", PEER + ["--spin"])
        c1 = self.copy(d, "opposite-spin")
        af = os.path.join(c1, "auditor", "meta.json")
        a = load(af)
        a["spin"] = a["args"]["spin"] = False
        save(af, a)
        sf = os.path.join(c1, "auditor", "summary.json")
        s = load(sf)
        s["spin"] = False
        save(sf, s)
        col, res, ok, detail = self.three_paths(c1)
        self.assertTrue(any("spin" in x and "differ" in x for x in col), col)
        self.assertFalse(res["evidence"])
        self.assertTrue(any("spin" in x and "differ" in x for x in res["problems"]), res["problems"])
        self.assertFalse(ok, detail)
        c2 = self.copy(d, "different-mirror")
        jf = os.path.join(c2, "meta.json")
        j = load(jf)
        j["regions"][1]["route"] = "host"
        save(jf, j)
        col, res, ok, detail = self.three_paths(c2)
        self.assertTrue(any("route identity contradictory" in x for x in col), col)
        self.assertFalse(res["evidence"])
        self.assertTrue(any("route identity contradictory" in x for x in res["problems"]), res["problems"])
        self.assertTrue(any("slow region is not a peer region" in x for x in res["problems"]), res["problems"])
        self.assertFalse(ok, detail)
        out = os.path.join(self.base, "cli")
        r = subprocess.run([sys.executable, "-m", "mcl.remote_report", "--job-run", c1, "--out", out, "--verify", "all"],
                           cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("NOT EVIDENCE", r.stdout)
        self.assertTrue(os.path.exists(os.path.join(out, "remote_NOT_EVIDENCE.txt")))

    def test_what_the_job_told_the_auditor_is_what_the_job_recorded(self):
        d = self.loop("902", "pn", PEER)
        for key, val, word in (("slow_route", "host", "slow route"), ("peer_device", 0, "peer device"), ("spin", True, "spin")):
            c = self.copy(d, "hello-" + key)
            af = os.path.join(c, "auditor", "meta.json")
            a = load(af)
            a["job_hello"][key] = val
            save(af, a)
            col, res, ok, detail = self.three_paths(c)
            self.assertTrue(any("HELLO_ACK" in x and word in x for x in col), (key, col))
            self.assertFalse(res["evidence"], key)
            self.assertFalse(ok, (key, detail))

    def test_the_earlier_schema_is_accepted(self):
        d = self.loop("903", "hn")
        c = self.copy(d, "legacy")
        jf = os.path.join(c, "meta.json")
        j = load(jf)
        for k in ("spin",):
            j.pop(k, None)
            j["args"].pop(k, None)
            j["plan"].pop(k, None)
            j["session"].pop(k, None)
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
        col = evidence.run_problems(c, "remote")
        res = remote_report.analyse_pair(c, os.path.join(c, "auditor"), "24", 1, None)
        self.assertEqual(col, [])
        self.assertEqual(res["problems"], [])
        self.assertEqual(res["route"]["slow_route"], "host")
        self.assertFalse(res["route"]["spin_job"])

    def test_the_offline_report_calls_the_collections_decision(self):
        d = self.loop("904", "pn", PEER)
        called = []
        orig = evidence.pair_mode_problems
        evidence.pair_mode_problems = lambda *a, **k: called.append(1) or ["the shared decision says no"]
        try:
            res = remote_report.analyse_pair(d, os.path.join(d, "auditor"), "24", 1, None)
        finally:
            evidence.pair_mode_problems = orig
        self.assertEqual(called, [1])
        self.assertFalse(res["evidence"])
        self.assertIn("the shared decision says no", res["problems"])


class TestRouteCheckOnTinyPeerRuns(RemoteRunBase):
    def zero_counts(self, d, consistent_total=True):
        rs = rows(os.path.join(d, "results.csv"))
        write_csv(os.path.join(d, "results.csv"), [dict(r, slow_reads_total="0") for r in rs])
        if consistent_total:
            jf = os.path.join(d, "meta.json")
            j = load(jf)
            j["session"]["slow_reads_total_all_challenges"] = 0
            save(jf, j)

    def test_a_peer_run_with_zero_routed_reads_is_not_evidence_in_any_path(self):
        d = self.loop("910", "ps", PEER + ["--spin"])
        rs = rows(os.path.join(d, "results.csv"))
        self.assertGreater(sum(int(r["slow_reads_total"]) for r in rs), 0)
        for consistent in (False, True):
            c = self.copy(d, "zero-%s" % consistent)
            self.zero_counts(c, consistent)
            col, res, ok, detail = self.three_paths(c)
            self.assertTrue(any(x.startswith("ROUTE CHECK FAILED") for x in col), col)
            self.assertFalse(res["evidence"])
            self.assertTrue(any(x.startswith("ROUTE CHECK FAILED") for x in res["problems"]), res["problems"])
            self.assertFalse(ok)
            self.assertIn("ROUTE CHECK FAILED", detail)
        out = os.path.join(self.base, "cli")
        r = subprocess.run([sys.executable, "-m", "mcl.remote_report", "--job-run", c, "--out", out, "--verify", "all"],
                           cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("ROUTE CHECK FAILED", r.stdout)

    def test_one_count_that_differs_from_the_reference_fails_the_smoke_but_not_a_production_check(self):
        d = self.loop("911", "pn", PEER)
        c = self.copy(d, "one-off")
        rs = rows(os.path.join(c, "results.csv"))
        i = next(i for i, r in enumerate(rs) if int(r["slow_reads_total"]) > 0)
        rs[i]["slow_reads_total"] = str(int(rs[i]["slow_reads_total"]) - 1)
        write_csv(os.path.join(c, "results.csv"), rs)
        jf = os.path.join(c, "meta.json")
        j = load(jf)
        j["session"]["slow_reads_total_all_challenges"] -= 1
        save(jf, j)
        col, res, ok, detail = self.three_paths(c)
        self.assertEqual([x for x in col if x.startswith("ROUTE CHECK FAILED")], [])
        self.assertTrue(any("differ from the reference" in x for x in res["problems"]), res["problems"])
        self.assertFalse(ok)
        self.assertIn("ROUTE CHECK FAILED", detail)
        res = remote_report.analyse_pair(c, os.path.join(c, "auditor"), "24", 1, None)
        self.assertEqual([x for x in res["problems"] if x.startswith("ROUTE CHECK FAILED")], [])

    def test_the_smoke_item_is_not_pass_and_the_gate_stays_shut(self):
        self.smoke4("920", host=False, peer=True, report=False)
        ds = sorted(os.path.join(self.exp, x) for x in os.listdir(self.exp) if x.startswith("remote-"))
        self.assertEqual(len(ds), 2)
        self.zero_counts(ds[0], True)
        p = self.run_py(["mcl.smoke_report", "--job", "920"], "920")
        self.assertIn("ROUTE CHECK FAILED", p.stdout + p.stderr)
        rep = self.report("920")
        for kind in ("run/remote_peer", "remote/remote_peer"):
            its = self.items(rep, kind)
            self.assertEqual(sorted(i["result"] == "PASS" for i in its), [False, True], (kind, [i["result"] for i in its]))
            bad = [i for i in its if i["result"] != "PASS"]
            self.assertTrue(any("ROUTE CHECK FAILED" in i["detail"] for i in bad), [i["detail"][:300] for i in bad])
        g = self.gate("920", "remote_peer")
        self.assertEqual(g.returncode, 3, g.stdout)
        self.assertIn("not PASS", g.stdout)
        self.assertEqual(rows(os.path.join(ds[1], "results.csv"))[0]["slow_route"], "peer")


if __name__ == "__main__":
    unittest.main()
