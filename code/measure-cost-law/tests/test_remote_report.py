import json
import os
import re
import shutil
import subprocess
import sys
import unittest

import helpers
from test_gpu_paths import py
from test_paired_listeners import RemotePair, joined_rows

from mcl import evidence, remote_report

README = os.path.join(helpers.CODE_DIR, "README.md")


def run_dirs(root):
    return sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "meta.json")))


class Root(RemotePair):
    def root_cli(self, out, root=None, *extra):
        return subprocess.run([sys.executable, "-m", "mcl.remote_report", "--out-root", root or self.out, "--out", out,
                               "--verify", "all"] + list(extra), cwd=helpers.CODE_DIR, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

    def copy_run(self, name):
        dst = os.path.join(self.out, name)
        shutil.copytree(self.d, dst)
        return dst


class TestCoverageOfTheChosenInputSet(Root):
    def test_control_one_complete_pair_alone_passes_with_no_coverage_report(self):
        self.make()
        pairs, problems = remote_report.scan(self.out)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(problems, [])
        out = os.path.join(self.base_dir(), "rep-control")
        r = self.root_cli(out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("problems: none", r.stdout)
        self.assertNotIn("INCOMPLETE COVERAGE", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(out, "remote_INCOMPLETE_COVERAGE.txt")))

    def base_dir(self):
        d = os.path.join(helpers.build_dir(), "report-%s" % self._testMethodName)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        return d

    def test_a_real_second_variant_that_no_auditor_connected_to_is_reported_and_exit_is_nonzero(self):
        self.make()
        p = py(["mcl.remote", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8", "--p", "0,0.3,0.5",
                "--warmup", "2", "--numa-node", "none", "--listen", "127.0.0.1:0", "--accept-timeout-s", "1"], self.out)
        self.assertNotEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        self.assertEqual(len(run_dirs(self.out)), 2, run_dirs(self.out))
        pairs, problems = remote_report.scan(self.out)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][0], self.d)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no auditor session id", problems[0])
        out = os.path.join(self.base_dir(), "rep-missing")
        r = self.root_cli(out)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("INCOMPLETE COVERAGE", r.stdout)
        self.assertIn("no auditor session id", r.stdout)
        self.assertIn("problems: none", r.stdout)
        with open(os.path.join(out, "remote_INCOMPLETE_COVERAGE.txt")) as f:
            txt = f.read()
        self.assertIn("NOT complete", txt)
        self.assertIn("no auditor session id", txt)
        self.assertTrue(os.path.isfile(os.path.join(out, "remote_arrivals.csv")))
        self.assertFalse(os.path.exists(os.path.join(out, "remote_NOT_EVIDENCE.txt")))

    def test_synthetic_variant_with_no_session_id_and_incomplete_statuses(self):
        self.make()
        bad = self.copy_run("variant-b-j999")
        shutil.rmtree(os.path.join(bad, "auditor"))

        def damage(m):
            m["status"] = "incomplete"
            m["session"]["status"] = "incomplete"
            m["session"].pop("auditor_session_id", None)
        self.edit_json(os.path.join(bad, "meta.json"), damage)
        pairs, problems = remote_report.scan(self.out)
        self.assertEqual(pairs, [(self.d, self.aud)])
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("variant-b-j999", problems[0])
        self.assertIn("'incomplete'", problems[0])
        r = self.root_cli(os.path.join(self.base_dir(), "rep"))
        self.assertEqual(r.returncode, 1)

    def test_a_job_whose_auditor_directory_is_missing_and_an_auditor_with_no_job(self):
        self.make()
        lost = self.copy_run("variant-c-j998")
        shutil.rmtree(os.path.join(lost, "auditor"))
        self.edit_json(os.path.join(lost, "meta.json"), lambda m: m["session"].update(auditor_session_id="sid-lost"))
        orph = os.path.join(self.out, "auditor-orphan")
        shutil.copytree(self.aud, orph)
        self.edit_json(os.path.join(orph, "meta.json"), lambda m: m.update(session="sid-orphan"))
        pairs, problems = remote_report.scan(self.out)
        self.assertEqual(pairs, [(self.d, self.aud)])
        txt = " | ".join(problems)
        self.assertIn("variant-c-j998", txt)
        self.assertIn("sid-lost", txt)
        self.assertIn("no auditor directory", txt)
        self.assertIn("auditor-orphan", txt)
        self.assertIn("no GPU-job run", txt)
        self.assertEqual(len(problems), 2, problems)

    def test_a_session_id_recorded_twice_is_ambiguous_and_nobody_is_paired(self):
        self.make()
        twin = self.copy_run("variant-d-twin")
        pairs, problems = remote_report.scan(self.out)
        self.assertEqual(pairs, [])
        self.assertTrue(any("two directories" in x for x in problems), problems)
        r = self.root_cli(os.path.join(self.base_dir(), "rep"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("no job/auditor pair could be formed", r.stdout)
        self.assertTrue(os.path.isdir(twin))

    def test_an_unreadable_record_is_listed_not_skipped(self):
        self.make()
        junk = os.path.join(self.out, "variant-e-broken")
        os.makedirs(junk)
        with open(os.path.join(junk, "meta.json"), "w") as f:
            f.write("{ not json")
        pairs, problems = remote_report.scan(self.out)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("variant-e-broken", problems[0])
        self.assertIn("cannot be read", problems[0])
        r = self.root_cli(os.path.join(self.base_dir(), "rep"))
        self.assertEqual(r.returncode, 1)

    def test_directories_that_are_not_remote_or_auditor_runs_are_not_coverage_problems(self):
        self.make()
        os.makedirs(os.path.join(self.out, "nonce-ranges"), exist_ok=True)
        other = os.path.join(self.out, "detect-j1")
        os.makedirs(other)
        with open(os.path.join(other, "meta.json"), "w") as f:
            json.dump({"program": "detect", "status": "ok"}, f)
        pairs, problems = remote_report.scan(self.out)
        self.assertEqual((len(pairs), problems), (1, []))
        self.assertEqual(remote_report.find_pairs(self.out), pairs)

    def test_only_unmatched_runs_and_no_pair_still_exits_nonzero_with_the_report(self):
        self.make()
        shutil.rmtree(self.aud)
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m["args"].update(loopback=False))
        out = os.path.join(self.base_dir(), "rep")
        r = self.root_cli(out)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("INCOMPLETE COVERAGE", r.stdout)
        self.assertTrue(os.path.isfile(os.path.join(out, "remote_INCOMPLETE_COVERAGE.txt")))


class TestPerShareCheckRuleOnAnExplicitPair(Root):
    def drop_share_check(self, share="0.5"):
        def f(m):
            self.assertIn(share, m["checks"])
            del m["checks"][share]
            self.assertEqual(m["checks_status"], "passed")
        self.edit_json(os.path.join(self.d, "meta.json"), f)

    def test_the_untouched_pair_still_passes_and_the_rule_agrees_with_mcl_evidence(self):
        self.make()
        with open(os.path.join(self.d, "meta.json")) as f:
            meta = json.load(f)
        self.assertTrue(set(meta["args"]["p"]) <= set(meta["checks"]))
        self.assertEqual(evidence.remote_problems(self.d, meta), [])
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertEqual(res["problems"], [])
        r = self.report_cli(os.path.join(helpers.build_dir(), "report-share-ok-%s" % os.getpid()))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_missing_per_share_entry_with_the_summary_passed_is_not_evidence(self):
        self.make()
        self.drop_share_check("0.5")
        with open(os.path.join(self.d, "meta.json")) as f:
            meta = json.load(f)
        theirs = evidence.remote_problems(self.d, meta)
        self.assertEqual(theirs, ["no reference check for share(s) 0.5"])
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertEqual(res["verification"]["mismatches"], 0)
        self.assertFalse(res["evidence"])
        self.assertIn("no reference check for share(s) 0.5", res["problems"])
        out = os.path.join(helpers.build_dir(), "report-share-missing-%s" % os.getpid())
        if os.path.isdir(out):
            shutil.rmtree(out)
        r = self.report_cli(out)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("NOT EVIDENCE", r.stdout)
        self.assertIn("no reference check for share(s) 0.5", r.stdout)
        with open(os.path.join(out, "remote_report.md")) as f:
            self.assertTrue(f.read().startswith("# NOT EVIDENCE"))

    def test_a_share_whose_check_is_not_ok_and_a_missing_or_empty_checks_record(self):
        self.make()
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m["checks"]["0.3"].update(ok=False))
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertTrue(any("not ok: 0.3" in x for x in res["problems"]), res["problems"])
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m.update(checks={}))
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertTrue(any("missing or empty" in x for x in res["problems"]), res["problems"])
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m.pop("checks"))
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertTrue(any("missing or empty" in x for x in res["problems"]), res["problems"])
        self.edit_json(os.path.join(self.d, "meta.json"), lambda m: m.update(checks=["x"]))
        res = remote_report.analyse_pair(self.d, self.aud, "all", 1)
        self.assertTrue(any("not a table" in x for x in res["problems"]), res["problems"])
        self.assertFalse(res["evidence"])


if __name__ == "__main__":
    unittest.main()
