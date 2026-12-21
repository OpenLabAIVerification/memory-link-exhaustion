import os
import subprocess
import sys
import unittest
from pathlib import Path
from shlex import quote

import helpers

from mcl import evidence, remote_report
from test_mcl_remote_evidence import LOOP, PROD
import test_mcl_remote_peer as tmrp
from test_mcl_remote_peer import PEER, RUN
from test_remote_pair import RemoteRunBase, load, save, rows, write_csv, mk_rows, mk_meta


class Sessions(RemoteRunBase):
    def smoke_steps(self, job, steps):
        self.smoke_evidence(job, report=False)
        for i, s in enumerate(steps):
            p = self.run_py(s + ["--run-tag", "smoke-%d" % i], job)
            self.assertEqual(p.returncode, 0, (s, p.stdout[-1500:], p.stderr[-1500:]))
        p = self.run_py(["mcl.smoke_report", "--job", job], job)
        self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))

    def session(self, gpu_job, smoke, job_p, aud_grid, peer=True, spin=False, tag="b64", b=64, nu=8):
        rv = os.path.join(self.exp, "remote-rendezvous", "j%s-%s.json" % (gpu_job, tag))
        os.makedirs(os.path.dirname(rv), exist_ok=True)
        cmd = [x for x in PROD]
        cmd[cmd.index("--p") + 1] = job_p
        cmd += ["--line-bytes", str(b), "--fanout", str(nu), "--listen", "127.0.0.1:0", "--rendezvous-file", rv,
                "--run-tag", tag, "--out-root", self.exp]
        if peer:
            cmd += PEER
        if spin:
            cmd += ["--spin"]
        before = set(os.listdir(self.exp))
        job = subprocess.Popen([helpers.gpu_python(), "-m"] + cmd, cwd=self.code, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True, env=self.env_for(gpu_job, smoke))
        aud_env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "MCL_"))}
        aud_env.update(SLURM_JOB_ID=str(int(gpu_job) + 1), SLURM_CLUSTER_NAME="fakecluster")
        aud = subprocess.run([sys.executable, os.path.join(self.code, "pi", "auditor.py"), "--rendezvous", rv,
                              "--out-dir", self.exp, "--nonce-seed", str(int(gpu_job) * 16 + nu), "--schedule-seed", "7",
                              "--tag", tag, "--pings", "40", "--pings-after", "10", "--ping-gap-ms", "0.2",
                              "--p-grid", aud_grid, "--blocks-per-p", "2", "--challenges-per-block", "3",
                              "--gap-ms", "0.2", "--connect-timeout-s", "120"] + (["--spin"] if spin else []),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=aud_env,
                             timeout=300)
        out, err = job.communicate(timeout=300)
        self.assertEqual(aud.returncode, 0, aud.stderr + aud.stdout)
        self.assertEqual(job.returncode, 0, err[-2000:] + out[-1000:])
        new = set(os.listdir(self.exp)) - before
        (jd,) = [x for x in new if x.startswith("remote-")]
        (ad,) = [x for x in new if x.startswith("auditor-")]
        am = os.path.join(self.exp, ad, "meta.json")
        m = load(am)
        m["same_node_as_job"] = False
        save(am, m)
        self.aud_dir = os.path.join(self.exp, ad)
        return os.path.join(self.exp, jd)

    def decide(self, d):
        col = evidence.run_problems(d, "remote")
        ameta = load(os.path.join(self.aud_dir, "meta.json"))
        aud = evidence.partner_problems(self.exp, os.path.basename(self.aud_dir), ameta) + \
            evidence.auditor_problems(self.aud_dir, ameta)
        res = remote_report.analyse_pair(d, self.aud_dir, "24", 1, None)
        return col, aud, res


class TestBookedShares(Sessions):
    def test_matched_grids_are_accepted_peer_and_host_spin_on_and_off(self):
        self.smoke4("600")
        for i, (peer, spin) in enumerate(((True, False), (True, True), (False, False), (False, True))):
            d = self.session("61%d" % i, "600", "0,0.3,0.5", "0,0.3,0.5", peer=peer, spin=spin, tag="m%d" % i)
            col, aud, res = self.decide(d)
            self.assertEqual(col, [], (peer, spin))
            self.assertEqual(aud, [], (peer, spin))
            self.assertTrue(res["evidence"], (peer, spin, res["problems"]))
            self.assertEqual(load(os.path.join(d, "meta.json"))["args"]["p"], ["0", "0.3", "0.5"])

    def test_a_smaller_auditor_grid_against_a_bigger_booking_is_refused(self):
        self.smoke4("620")
        d = self.session("621", "620", "0,0.3,0.5,0.9", "0,0.3", peer=True)
        j = load(os.path.join(d, "meta.json"))
        self.assertEqual(j["session"]["status"], "ok")
        self.assertEqual(sorted(j["session"]["planned_per_p"]), ["0", "0.3"])
        self.assertEqual(j["args"]["p"], ["0", "0.3", "0.5", "0.9"])
        col, aud, res = self.decide(d)
        self.assertTrue(any("BOOKED SHARES" in x and "0.5, 0.9 booked for the GPU job" in x for x in col), col)
        self.assertTrue(any("BOOKED SHARES" in x for x in aud), aud)
        self.assertFalse(res["evidence"])
        self.assertTrue(any("BOOKED SHARES" in x for x in res["problems"]), res["problems"])
        p = self.evid("--job-name", "remote_peer", "--job", "621", "--cluster", "fakecluster", "--smoke-job", "620")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("BOOKED SHARES", p.stdout)
        p = self.evid("--job-name", "remote_auditor", "--job", "622", "--cluster", "fakecluster", "--smoke-job", "620")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("BOOKED SHARES", p.stdout)
        out = os.path.join(self.base, "cli-booked")
        r = subprocess.run([sys.executable, "-m", "mcl.remote_report", "--out-root", self.exp, "--out", out, "--verify", "0"], cwd=self.code,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("BOOKED SHARES", r.stdout)
        d2 = self.session("623", "620", "0,0.3,0.5,0.9", "0,0.3,0.5,0.9", peer=True, tag="full")
        col, aud, res = self.decide(d2)
        self.assertEqual((col, aud), ([], []))
        self.assertTrue(res["evidence"], res["problems"])

    def evid(self, *args):
        return subprocess.run([sys.executable, "-m", "mcl.evidence", "--out-root", self.exp] + list(args), cwd=self.code,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))

    def test_p_zero_alone_is_not_a_route_check_pass(self):
        self.smoke4("630")
        d = self.session("631", "630", "0", "0", peer=True)
        j = load(os.path.join(d, "meta.json"))
        self.assertEqual(j["args"]["p"], ["0"])
        self.assertEqual(j["session"]["slow_reads_total_all_challenges"], 0)
        col, aud, res = self.decide(d)
        self.assertFalse([x for x in col if "BOOKED SHARES" in x], col)
        self.assertTrue(any(x.startswith("ROUTE CHECK FAILED") and "no share p > 0" in x for x in col), col)
        self.assertFalse(res["evidence"])
        self.assertTrue(any(x.startswith("ROUTE CHECK FAILED") and "no share p > 0" in x for x in res["problems"]),
                        res["problems"])
        p = self.evid("--job-name", "remote_peer", "--job", "631", "--cluster", "fakecluster", "--smoke-job", "630")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("ROUTE CHECK FAILED", p.stdout)


class TestCollectCampaigns(Sessions):
    def campaign(self, job_p, aud_grid):
        self.smoke4("800")
        self.env["MCL_SBATCH_ARGS"] = "--reservation=RES_X"
        p = self.sh(RUN + " --exclusive --host-size 64KiB --only remote --smoke-passed 800 "
                    "--auditor-constraint cpu-a --remote-route peer")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        (mf,) = map(Path, self.manifests())
        self.assertIn("job remote_peer 1001", mf.read_text())
        for b in (64, 128):
            for nu in (64, 8):
                self.session("1001", "800", job_p, aud_grid, peer=True, spin=False, tag="b%d-nu%d" % (b, nu), b=b, nu=nu)
        acct = Path(self.bin) / "sacct"
        acct.write_text(acct.read_text().replace('c="${FAKE_SACCT_CLUSTER',
                                                 'if [ "$id" = 1001 ]; then name=mcl-remote-peer; fi\nc="${FAKE_SACCT_CLUSTER'))
        c = self.sh("bash code/measure-cost-law/slurm/collect.sh " + quote(str(mf)))
        status = next(x for x in c.stdout.splitlines() if x.startswith("status:"))
        return status, c.stdout

    def test_the_control_is_complete(self):
        status, out = self.campaign("0,0.3,0.5", "0,0.3,0.5")
        self.assertEqual(status, "status: COMPLETE", out)
        self.assertNotIn("BOOKED SHARES", out)

    def test_a_shorter_auditor_grid_is_incomplete_in_every_shape(self):
        status, out = self.campaign("0,0.3,0.5", "0,0.3")
        self.assertEqual(status, "status: INCOMPLETE", out)
        lines = [x for x in out.splitlines() if "BOOKED SHARES" in x]
        self.assertGreaterEqual(len(lines), 4, out)
        for shape in ("b64-nu64", "b64-nu8", "b128-nu64", "b128-nu8"):
            self.assertTrue(any(shape in x for x in out.splitlines() if x.lstrip().startswith("PROBLEM")), (shape, out))

    def test_p_zero_only_is_incomplete_with_the_route_check_failed(self):
        status, out = self.campaign("0,0.3,0.5", "0")
        self.assertEqual(status, "status: INCOMPLETE", out)
        self.assertGreaterEqual(sum("ROUTE CHECK FAILED" in x and "no share p > 0" in x for x in out.splitlines()), 4, out)


class TestBookedSharesOnRecords(Sessions):
    def test_compared_as_strings_and_every_difference_named(self):
        f = evidence.booked_share_problems
        meta = lambda booked, planned: {"args": {"p": booked}, "session": {"planned_per_p": planned}}
        self.assertEqual(f(meta(["0", "0.3"], {"0": 1, "0.3": 2})), [])
        self.assertEqual(f(meta(["0.3", "0"], {"0": 1, "0.3": 2})), [])
        for booked, planned, words in ((["0", "0.3", "0.5"], {"0": 1, "0.3": 1}, ["0.5 booked"]),
                                       (["0", "0.3"], {"0": 1, "0.3": 1, "0.5": 1}, ["0.5 planned"]),
                                       (["0", "0.1"], {"0": 1, "0.10": 1}, ["0.1 booked", "0.10 planned"]),
                                       (["0", "0.3"], {"0": 1, "0.3": 1, "0.9": 1, "0.5": 1}, ["0.5, 0.9 planned"])):
            pr = f(meta(booked, planned))
            self.assertEqual(len(pr), 1, (booked, planned, pr))
            self.assertTrue(pr[0].startswith("BOOKED SHARES differ"), pr)
            for w in words:
                self.assertIn(w, pr[0])
        for bad in (None, [], "0,0.3", {"0": 1}):
            pr = f({"args": {"p": bad}, "session": {"planned_per_p": {"0": 1}}})
            self.assertEqual(len(pr), 1, (bad, pr))
        self.assertTrue(f({"args": {}, "session": {"planned_per_p": {"0": 1}}}))
        self.assertEqual(f({"args": {"p": ["0"]}, "session": {}}), [])
        self.assertEqual(f({}), [])
        self.assertEqual(f(None), [])

    def test_the_tiny_loopback_pair_edited_is_refused_in_both_paths_and_matched_is_accepted(self):
        for job, tag, extra in (("640", "hn", []), ("641", "pn", PEER), ("642", "ps", PEER + ["--spin"])):
            d = self.loop(job, tag, extra)
            self.assertEqual(evidence.run_problems(d, "remote"), [], tag)
            res = remote_report.analyse_pair(d, os.path.join(d, "auditor"), "all", 1, None)
            self.assertTrue(res["evidence"], (tag, res["problems"]))
            c = self.copy(d, "short-" + tag)
            jf = os.path.join(c, "meta.json")
            j = load(jf)
            self.assertEqual(sorted(j["args"]["p"]), ["0", "0.3", "0.5"])
            j["session"]["planned_per_p"].pop("0.5")
            save(jf, j)
            col = evidence.run_problems(c, "remote")
            self.assertTrue(any("BOOKED SHARES" in x for x in col), (tag, col))
            res = remote_report.analyse_pair(c, os.path.join(c, "auditor"), "all", 1, None)
            self.assertFalse(res["evidence"])
            self.assertTrue(any("BOOKED SHARES" in x for x in res["problems"]), (tag, res["problems"]))

    def test_route_count_rule_a_positive_share_must_exist(self):
        def check(counts, planned=None):
            total = sum(c for _, c in counts)
            return evidence.route_count_problems(mk_meta(total, planned=planned), mk_rows(counts))
        pr = check([("0", 0), ("0", 0), ("0", 0)])
        self.assertTrue(any(x.startswith("ROUTE CHECK FAILED") and "no share p > 0" in x for x in pr), pr)
        pr = check([("0", 0)], planned={"0": 3})
        self.assertTrue(any("no share p > 0" in x for x in pr), pr)
        pr = check([], planned={"0": 3})
        self.assertTrue(any("no share p > 0" in x for x in pr), pr)
        pr = check([("0", 0)], planned={"0": 1, "0.3": 1})
        self.assertFalse(any("no share p > 0" in x for x in pr), pr)
        self.assertTrue(any("no routed read" in x for x in pr), pr)
        self.assertEqual(check([("0", 0), ("0.3", 14), ("0.3", 0)]), [])


class TestSpinInTheSmokeGate(Sessions):
    def spin_items(self, job):
        rep = self.report(job)
        return {(i["kind"], i["what"]): i for i in rep["items"] if i["kind"].startswith("spin/")}

    def test_a_full_smoke_has_both_modes_and_opens_either_production_mode(self):
        self.smoke4("650")
        its = self.spin_items("650")
        self.assertEqual(sorted(its), [("spin/remote", "spin off"), ("spin/remote", "spin on"),
                                       ("spin/remote_peer", "spin off"), ("spin/remote_peer", "spin on")])
        for (kind, what), it in its.items():
            prog = kind.split("/")[1]
            self.assertEqual(it["result"], "PASS", it)
            self.assertFalse(it["required"])
            self.assertEqual(it["gates"], ["%s:spin-%s" % (prog, what.split()[1])])
        self.assertEqual(self.report("650")["verdict"], "PASS")
        for prog in ("remote", "remote_peer"):
            for spin in ("0", "1"):
                g = self.gate("650", prog, spin=spin)
                self.assertEqual(g.returncode, 0, (prog, spin, g.stdout, g.stderr))

    def test_one_spin_mode_only_keeps_the_other_mode_shut(self):
        self.smoke_steps("660", [LOOP, LOOP + ["--spin"], LOOP + PEER])
        its = self.spin_items("660")
        self.assertEqual(its[("spin/remote_peer", "spin off")]["result"], "PASS")
        self.assertEqual(its[("spin/remote_peer", "spin on")]["result"], "MISSING")
        self.assertIn("no smoke run of remote_peer with spin on", its[("spin/remote_peer", "spin on")]["detail"])
        self.assertEqual(self.report("660")["verdict"], "PASS")
        for spin in ("0", "1"):
            self.assertEqual(self.gate("660", "remote", spin=spin).returncode, 0)
        g = self.gate("660", "remote_peer", spin="1")
        self.assertEqual(g.returncode, 3, g.stdout)
        self.assertIn("spin/remote_peer item for spin on", g.stdout)
        g = self.gate("660", "remote_peer", spin="0")
        self.assertEqual(g.returncode, 0, g.stdout + g.stderr)

    def test_the_non_spin_step_missing_shuts_the_non_spin_run_only(self):
        self.smoke_steps("670", [LOOP, LOOP + ["--spin"], LOOP + PEER + ["--spin"]])
        its = self.spin_items("670")
        self.assertEqual(its[("spin/remote_peer", "spin off")]["result"], "MISSING")
        self.assertEqual(its[("spin/remote_peer", "spin on")]["result"], "PASS")
        g = self.gate("670", "remote_peer", spin="0")
        self.assertEqual(g.returncode, 3, g.stdout)
        self.assertIn("spin/remote_peer item for spin off", g.stdout)
        self.assertEqual(self.gate("670", "remote_peer", spin="1").returncode, 0)

    def test_the_gate_needs_to_be_told_the_mode_and_never_reads_none_as_either(self):
        self.smoke4("680")
        args = ["mcl.gate", "--smoke-passed", "680", "--constraint", "gpu", "--host-size", "64KiB", "--cluster", "fakecluster",
                "--programs", "remote_peer"]
        p = self.run_py(args, "680")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("--remote-spin", p.stderr)
        p = self.run_py(args + ["--remote-spin", "yes"], "680")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        p = self.run_py(["mcl.gate", "--smoke-passed", "680", "--constraint", "gpu", "--host-size", "64KiB",
                         "--cluster", "fakecluster", "--programs", "detect_peer"], "680")
        self.assertNotEqual(p.returncode, 2, p.stdout + p.stderr)
        rep = self.report("680")
        self.assertEqual(evidence.gate_problems(rep, "remote_peer", None), [])
        self.assertEqual(evidence.gate_problems(rep, "remote_peer"), [])
        old = dict(rep, items=[i for i in rep["items"] if not i["kind"].startswith("spin/")])
        self.assertEqual(evidence.gate_problems(old, "remote_peer"), [])
        for spin in (None, True, False):
            pr = evidence.gate_problems(old, "remote_peer", spin)
            self.assertEqual(len(pr), 2 if spin is None else 1, (spin, pr))
            self.assertTrue(all("has no spin/remote_peer item" in x for x in pr), pr)

    def test_run_all_passes_the_production_mode_to_the_gate(self):
        self.smoke_steps("690", [LOOP, LOOP + ["--spin"], LOOP + PEER])
        line = RUN + " --only remote --smoke-passed 690 --host-size 64KiB"
        p = self.sh(line + " --remote-route peer")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        n = len(self.sbatch_calls())
        p = self.sh(line + " --remote-route peer --remote-spin")
        self.assertEqual(p.returncode, 3, p.stderr + p.stdout)
        self.assertIn("GATE CLOSED", p.stdout + p.stderr)
        self.assertIn("spin/remote_peer item for spin on", p.stdout + p.stderr)
        self.assertEqual(len(self.sbatch_calls()), n)
        p = self.sh(line + " --remote-spin")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        text = (Path(self.code) / "slurm" / "run_all.sh").read_text()
        self.assertIn('--remote-spin "$REMOTE_SPIN"', text)

    def test_smoke_with_off_records_only_stops_both_on_submissions_before_sbatch(self):
        self.smoke_steps("710", [LOOP, LOOP + PEER])
        self.assertEqual(self.report("710")["verdict"], "PASS")
        line = RUN + " --only remote --smoke-passed 710 --host-size 64KiB"
        n = len(self.sbatch_calls())
        for extra in (" --remote-spin", " --remote-route peer --remote-spin"):
            p = self.sh(line + extra)
            self.assertEqual(p.returncode, 3, (extra, p.stderr + p.stdout))
            self.assertIn("spin on", p.stdout + p.stderr)
        self.assertEqual(len(self.sbatch_calls()), n)
        for extra in ("", " --remote-route peer"):
            p = self.sh(line + extra)
            self.assertEqual(p.returncode, 0, (extra, p.stderr + p.stdout))
        self.assertEqual(len(self.sbatch_calls()), n + 4)

    def test_an_on_record_cannot_certify_off_and_the_routes_are_independent(self):
        self.smoke_steps("720", [LOOP + ["--spin"], LOOP + PEER + ["--spin"]])
        for prog in ("remote", "remote_peer"):
            self.assertEqual(self.gate("720", prog, spin="0").returncode, 3, prog)
            self.assertEqual(self.gate("720", prog, spin="1").returncode, 0, prog)
        self.smoke_steps("730", [LOOP, LOOP + ["--spin"]])
        for spin in ("0", "1"):
            self.assertEqual(self.gate("730", "remote", spin=spin).returncode, 0)
            self.assertEqual(self.gate("730", "remote_peer", spin=spin).returncode, 3)
        self.smoke_steps("740", [LOOP + PEER, LOOP + PEER + ["--spin"]])
        for spin in ("0", "1"):
            self.assertEqual(self.gate("740", "remote_peer", spin=spin).returncode, 0)
            self.assertEqual(self.gate("740", "remote", spin=spin).returncode, 3)

    def test_the_production_job_refuses_by_itself_when_its_mode_was_not_smoked(self):
        self.smoke_steps("700", [LOOP, LOOP + ["--spin"], LOOP + PEER])
        before = set(os.listdir(self.exp))
        rv = os.path.join(self.exp, "rv-refused.json")
        cmd = PROD + ["--line-bytes", "64", "--fanout", "8", "--listen", "127.0.0.1:0", "--rendezvous-file", rv,
                      "--run-tag", "refused"] + PEER + ["--spin"]
        p = self.run_py(cmd, "701", smoke="700", timeout=120)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("REFUSED (remote_peer", p.stderr)
        self.assertIn("spin/remote_peer item for spin on", p.stderr)
        self.assertEqual(set(os.listdir(self.exp)) - before, set())
        cmd2 = [x for x in cmd if x != "--spin"] + ["--accept-timeout-s", "1"]
        p = self.run_py(cmd2, "702", smoke="700", timeout=120)
        self.assertNotIn("spin/remote_peer item", p.stderr)
        self.assertNotIn("REFUSED", p.stderr)


if __name__ == "__main__":
    unittest.main()
