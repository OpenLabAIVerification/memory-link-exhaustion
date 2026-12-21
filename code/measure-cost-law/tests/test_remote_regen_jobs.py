import os
import re
import unittest

import helpers
import test_gpu_paths as gp
from test_mcl_regen_jobs import REGEN_STEP, add_clocks_to_regen_runs
from test_mcl_remote_evidence import LOOP, RUN, RemoteBase

from mcl import evidence

SLURM = os.path.join(helpers.CODE_DIR, "slurm")


def read(path):
    with open(path) as f:
        return f.read()


class TestMergedFiles(unittest.TestCase):
    def test_smoke_sbatch_has_both_steps_in_the_documented_order(self):
        text = read(os.path.join(SLURM, "smoke.sbatch"))
        peer = text.index("mcl_optional detect --slow-route peer")
        regen = text.index("mcl_optional detect --slow-route regen-pad")
        gate = text.index('if [ "${MCL_SMOKE_REMOTE:-0}" = 1 ]; then')
        loop = text.index("mcl_optional remote --loopback")
        self.assertLess(peer, regen)
        self.assertLess(regen, gate)
        self.assertLess(gate, loop)
        self.assertLess(loop, text.index("fi", loop))
        self.assertEqual(text.count("mcl_optional remote --loopback"), 4)
        self.assertEqual(text.count("mcl_optional detect --slow-route regen-pad"), 1)
        self.assertNotIn("regen-pad", text[gate:text.index("fi", loop)])

    def test_run_all_has_both_units_variables_and_options(self):
        text = read(os.path.join(SLURM, "run_all.sh"))
        for name in ('REMOTE_JOBS="remote"', 'REGEN_JOBS="detect_regen"', 'AUD_CONSTRAINT="${AUD_FEATURES%% *}"',
                     'AUD_PARTITION="${AUD_PARTITIONS%% *}"', 'REMOTE_PORT="auto"', "SMOKE_REMOTE=0"):
            self.assertIn(name, text)
        for opt in ("--smoke-remote)", "--auditor-constraint)", "--auditor-partition)", "--remote-port)"):
            self.assertIn(opt, text)
        for line in ('(remote) OPT_PROGS="$OPT_PROGS,remote"', '(detect_regen) OPT_PROGS="$OPT_PROGS,detect_regen"'):
            self.assertIn(line, text)
        self.assertEqual(len(re.findall(r"\$PEER_JOBS \$REGEN_JOBS \$REMOTE_JOBS", text)), 3)
        usage = text.split("set -euo pipefail")[0]
        self.assertIn("OPTIONAL job remote", usage)
        self.assertIn("OPTIONAL job detect_regen", usage)

    def test_evidence_has_both_programs(self):
        for prog in (evidence.REMOTE_PROGRAM, evidence.AUDITOR_PROGRAM, evidence.REGEN_PROGRAM, evidence.PEER_PROGRAM):
            self.assertIsInstance(prog, str)
        for prog in (evidence.PEER_PROGRAM, evidence.REGEN_PROGRAM, evidence.REMOTE_PROGRAM):
            self.assertIn(prog, evidence.OPTIONAL_PROGRAMS)
            self.assertEqual(len(evidence.GATE_KINDS[prog]), 3, prog)
        self.assertEqual(evidence.GATE_KINDS[evidence.REMOTE_PROGRAM],
                         ("run/remote", "remote/remote", "attempt/remote"))
        self.assertEqual(evidence.GATE_KINDS[evidence.REGEN_PROGRAM],
                         ("run/detect_regen", "regen/detect_regen", "attempt/detect_regen"))
        for job in ("remote", "remote_auditor", "detect_regen", "detect_peer"):
            self.assertIn(job, evidence.JOB_VARIANTS)
            self.assertEqual(len(evidence.JOB_VARIANTS[job]), 4, job)
        self.assertIn(evidence.REGEN_ROUTE, evidence.SLOW_ROUTES)
        self.assertEqual(evidence.OPTIONAL_PROGRAMS[:len(evidence.BATCHED_PROGRAMS)], evidence.BATCHED_PROGRAMS)


class TestMergedSmokeAndGates(RemoteBase):
    def smoke_both(self, job, regen=True, remote=True):
        self.smoke_evidence(job, report=False)
        if regen:
            p = self.run_py(REGEN_STEP + ["--run-tag", "smoke", "--numa-node", "none"], job)
            self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
            add_clocks_to_regen_runs(self.exp)
        if remote:
            p = self.run_py(LOOP + ["--run-tag", "smoke"], job)
            self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
        p = self.run_py(["mcl.smoke_report", "--job", job], job)
        self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
        return self.report(job)

    def setUp(self):
        super().setUp()
        self.env["FAKE_SINFO"] = "gpu,gpu-b,cpu-a,cpu-b"

    def calls(self):
        return [c.rsplit("/", 1)[1] for c in self.sbatch_calls()]

    def reset_sbatch(self):
        for path in (self.sbatch_log, self.sbatch_log + ".env"):
            if os.path.exists(path):
                os.remove(path)

    def test_both_steps_judged_apart_each_gating_only_its_job(self):
        rep = self.smoke_both("800")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertTrue(rep["optional_steps"]["remote_loopback_run"])
        self.assertTrue(rep["optional_steps"]["detect_regen_run"])
        for kind, job in (("run/remote", "remote"), ("remote/remote", "remote"), ("attempt/remote", "remote"),
                          ("run/detect_regen", "detect_regen"), ("regen/detect_regen", "detect_regen"),
                          ("attempt/detect_regen", "detect_regen")):
            (it,) = self.items(rep, kind)
            self.assertEqual((it["result"], it["required"], it["gates"]), ("PASS", False, [job]), it)
        (req,) = [i for i in rep["items"] if i["kind"] == "run/detect" and i["required"]]
        self.assertNotIn("regen", req["what"])
        self.assertEqual(evidence.report_problems(rep, "800"), [])
        self.assertEqual(evidence.gate_problems(rep, "remote"), [])
        self.assertEqual(evidence.gate_problems(rep, "detect_regen"), [])
        self.assertTrue(evidence.gate_problems(rep, "detect_peer"))
        self.assertEqual(self.gate("800").returncode, 0)
        for programs in (("remote",), ("detect_regen",), ("remote", "detect_regen")):
            g = self.gate("800", *programs)
            self.assertEqual(g.returncode, 0, (programs, g.stdout))
        self.assertEqual(self.gate("800", "detect_peer").returncode, 3)

    def test_the_remote_gate_needs_only_the_remote_items(self):
        rep = self.smoke_both("801", regen=False)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertNotIn("detect_regen_run", rep["optional_steps"])
        self.assertEqual(self.gate("801", "remote").returncode, 0)
        g = self.gate("801", "detect_regen")
        self.assertEqual(g.returncode, 3)
        self.assertIn("no run/detect_regen item", g.stdout)

    def test_the_regen_gate_needs_only_the_regen_items(self):
        rep = self.smoke_both("802", remote=False)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertFalse(rep["optional_steps"].get("remote_loopback_run"))
        self.assertEqual(self.gate("802", "detect_regen").returncode, 0)
        g = self.gate("802", "remote")
        self.assertEqual(g.returncode, 3)
        self.assertIn("no run/remote item", g.stdout)

    def test_a_wrong_remote_answer_closes_only_the_remote_gate(self):
        self.smoke_evidence("803", report=False)
        p = self.run_py(REGEN_STEP + ["--run-tag", "smoke", "--numa-node", "none"], "803")
        self.assertEqual(p.returncode, 0, (p.stdout[-800:], p.stderr[-800:]))
        add_clocks_to_regen_runs(self.exp)
        p = self.run_py(LOOP + ["--run-tag", "smoke"], "803")
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        d = self.loopback_dir("803")
        import test_mcl_remote_evidence as tre
        ans = os.path.join(d, "results.csv")
        rs = tre.rows(ans)
        rs[0]["answer"] = "%016x" % (int(rs[0]["answer"], 16) ^ 1)
        tre.write_rows(ans, rs)
        p = self.run_py(["mcl.smoke_report", "--job", "803"], "803")
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        rep = self.report("803")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertTrue(evidence.gate_problems(rep, "remote"))
        self.assertEqual(evidence.gate_problems(rep, "detect_regen"), [])

    def test_run_all_command_lines_of_both_units_after_the_merge(self):
        self.smoke_both("804")
        p = self.sh(RUN + " --only remote --smoke-passed 804 --host-size 64KiB --auditor-constraint cpu-a")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual(self.calls(), ["remote.sbatch", "remote_auditor.sbatch"])
        envs = self.sbatch_envs()
        self.assertEqual(envs[0]["MCL_SMOKE_JOB"], "804")
        self.assertEqual(envs[0]["MCL_REMOTE_PORT"], "auto")
        gpu_line, aud_line = self.sbatch_calls()
        self.assertIn("--constraint=cpu-a", aud_line)
        self.assertIn("--exclude=auditor-node-9", aud_line)
        self.assertIn("--dependency=after:", aud_line)
        self.assertNotIn("--constraint=cpu-a", gpu_line)
        self.reset_sbatch()
        p = self.sh(RUN + " --only detect_regen --smoke-passed 804 --host-size 64KiB")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("optional programs' own items passed: detect_regen", p.stdout)
        self.assertEqual(self.calls(), ["detect_regen.sbatch"])
        self.assertNotIn("MCL_REMOTE_PORT", self.sbatch_envs()[-1])
        for line, why in ((RUN + ' --only "remote detect_regen" --smoke-passed 804 --host-size 64KiB', "booked alone"),
                          (RUN + " --only detect_regen --smoke-passed 804 --host-size 64KiB --auditor-constraint cpu-a",
                           "only go with --only remote"),
                          (RUN + " --only detect_regen --smoke-passed 804 --host-size 64KiB --remote-port 25000",
                           "only go with --only remote")):
            q = self.sh(line)
            self.assertEqual(q.returncode, 2, (line, q.stderr))
            self.assertIn(why, q.stderr, line)
        self.reset_sbatch()
        p = self.sh(RUN + " --only smoke --smoke-remote --smoke-no-batched")
        self.assertEqual(p.returncode, 0, p.stderr)
        env = self.sbatch_envs()[-1]
        self.assertEqual((env.get("MCL_SMOKE_REMOTE"), env.get("MCL_SMOKE_BATCHED")), ("1", "0"))
        q = self.sh(RUN + " --only nosuch --smoke-passed 804 --host-size 64KiB")
        self.assertEqual(q.returncode, 2)
        for name in ("detect_regen", "remote", "detect_peer", "link"):
            self.assertIn(name, q.stderr)

    def test_the_default_campaign_has_neither_optional_job(self):
        p = self.sh(RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.calls()
        self.assertFalse([c for c in calls if "remote" in c or "regen" in c], calls)


if __name__ == "__main__":
    unittest.main()
