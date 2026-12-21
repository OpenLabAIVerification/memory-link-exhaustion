import os
import subprocess
import unittest

import helpers
import test_gpu_paths as gp
import test_slurm as ts
from test_gpu_paths import CAMPAIGN_ENV, SMOKE_STEPS, FakeGpuBase, load, py
from test_mcl_peer_report import PeerBundle, edit_rows, production, read_csv, with_clocks

from mcl import evidence, report, smoke_report, spec

SLURM = os.path.join(helpers.CODE_DIR, "slurm")
RUN = "bash code/measure-cost-law/slurm/run_all.sh"
REGEN_STEP = ["mcl.detect", "--size", "1GiB", "--chains", "64", "--rounds", "8", "--fanout", "64",
              "--p", "0,0.01,0.1", "--reps", "5", "--warmup", "1", "--slow-route", "regen-pad"]
REGEN_SMALL = ["mcl.detect", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8",
               "--p", "0,0.3", "--reps", "2", "--warmup", "1", "--slow-route", "regen-pad"]


def read(name):
    with open(os.path.join(SLURM, name)) as f:
        return f.read()


def add_clocks_to_regen_runs(out):
    for x in sorted(os.listdir(out)):
        d = os.path.join(out, x)
        if x.startswith("detect-") and os.path.isfile(os.path.join(d, "results.csv")):
            if load(d)[0].get("args", {}).get("slow_route") == "regen-pad":
                with_clocks(d, peer_cols=False)


class TestDetectRegenScript(unittest.TestCase):
    def test_header(self):
        text = read("detect_regen.sbatch")
        for line in ("#SBATCH --job-name=mcl-detect-regen\n", "#SBATCH --gpus=1\n",
                     "#SBATCH --cpus-per-task=8\n", "#SBATCH --mem=64G\n", "#SBATCH --time=01:00:00\n",
                     "#SBATCH --open-mode=append\n", "#SBATCH --nodes=1\n"):
            self.assertIn(line, text, line)
        self.assertNotIn("--partition", text)
        self.assertIn("MCL_JOB_WIDE_STOP=1", text)
        self.assertNotIn("--peer-device", text)

    def test_runs_the_four_variants_with_the_grid(self):
        d = os.path.join(helpers.build_dir(), "regen-script")
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "slurm"), exist_ok=True)
        stub = os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh")
        log = os.path.join(d, "calls.log")
        if os.path.exists(log):
            os.remove(log)
        with open(stub, "w") as f:
            f.write('MCL_NUMA_NODE=near; MCL_HOST_SIZE=60GiB\n'
                    'mcl() { echo "$*" >> "%s"; }\nmcl_finish() { exit 0; }\n' % log)
        p = subprocess.run(["bash", os.path.join(SLURM, "detect_regen.sbatch")], env=dict(os.environ, MCL_ROOT=d),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(log) as f:
            calls = f.read().splitlines()
        self.assertEqual(len(calls), 4)
        got = []
        for c in calls:
            w = c.split()
            self.assertEqual(w[0], "detect")
            self.assertEqual(w[w.index("--slow-route") + 1], "regen-pad")
            self.assertNotIn("--peer-device", w)
            self.assertEqual(w[w.index("--p") + 1], "0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9")
            self.assertEqual(w[w.index("--numa-node") + 1], "near")
            self.assertEqual(w[w.index("--size") + 1], "60GiB")
            for opt in ("--chains", "--rounds", "--reps", "--warmup", "--timings", "--mode"):
                self.assertNotIn(opt, w, c)
            got.append(("detect", {"line_bytes": int(w[w.index("--line-bytes") + 1]),
                                   "fanout": int(w[w.index("--fanout") + 1]) if "--fanout" in w else 64,
                                   "slow_route": "regen-pad"}))
        self.assertEqual(sorted(map(repr, got)), sorted(map(repr, evidence.JOB_VARIANTS["detect_regen"])))
        self.assertEqual(len({c.split("--run-tag")[1].split()[0] for c in calls}), 4)
        pv = sorted((b["line_bytes"], b["fanout"]) for _, b in evidence.JOB_VARIANTS["detect_peer"])
        self.assertEqual(sorted((b["line_bytes"], b["fanout"]) for _, b in evidence.JOB_VARIANTS["detect_regen"]), pv)

    def test_not_in_the_default_lists(self):
        text = read("run_all.sh")
        self.assertIn('ALL_JOBS="smoke latency throughput detect_64 detect_128 chase cpu_route_64 cpu_route_128 '
                      'cpu_route_256"', text)
        self.assertIn('OPT_JOBS="link detect_batched_64 detect_batched_128"', text)
        self.assertIn('REGEN_JOBS="detect_regen"', text)
        self.assertNotIn("detect_regen", evidence.JOB_GROUPS.get("detect", ()))


class TestRunAllRegen(ts.SlurmTestBase):
    def regen_smoke(self, job, regen_step=True):
        env = dict(os.environ, PYTHONPATH=gp.FAKE + os.pathsep + self.code, SLURM_JOB_ID=job,
                   SLURM_CLUSTER_NAME="fakecluster", MCL_CONSTRAINT="gpu", MCL_HOST_SIZE="64KiB",
                   MCL_SMOKE_BATCHED="0", PYTHONDONTWRITEBYTECODE="1")
        env.pop("MCL_SMOKE_JOB", None)
        steps = list(gp.SMOKE_STEPS)
        if regen_step:
            steps.append(REGEN_STEP)
        steps.append(["mcl.smoke_report", "--job", job])
        for s in steps:
            args = s + (["--run-tag", "smoke"] if s[0] != "mcl.smoke_report" else [])
            if s[0] in gp.BINDERS:
                args += ["--numa-node", "none"]
            p = subprocess.run([helpers.gpu_python(), "-m"] + args + ["--out-root", self.exp], cwd=self.code,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env,
                               timeout=300)
            self.assertEqual(p.returncode, 0, (s, p.stdout[-1500:], p.stderr[-1500:]))
            if s[0] == "mcl.detect" and "--slow-route" in s:
                add_clocks_to_regen_runs(self.exp)

    def calls(self):
        return [c.rsplit("/", 1)[1] for c in self.sbatch_calls()]

    def test_regen_never_behind_a_smoke_of_the_same_submission(self):
        p = self.sh('%s --only "smoke detect_regen"' % RUN)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("not queued behind a smoke job submitted now", p.stderr)
        self.assertIn("(detect_regen)", p.stderr)
        p = self.sh("%s --only detect_regen" % RUN)
        self.assertEqual(p.returncode, 2)
        self.assertIn("without the smoke gate", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])

    def test_detect_regen_alone_gated_by_the_smoke_report(self):
        self.regen_smoke("655", regen_step=False)
        p = self.sh("%s --only detect_regen --smoke-passed 655 --host-size 64KiB" % RUN)
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("detect_regen: the smoke report has no run/detect_regen item", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.regen_smoke("656")
        p = self.sh("%s --only detect_regen --smoke-passed 656 --host-size 64KiB" % RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("optional programs' own items passed: detect_regen", p.stdout)
        self.assertEqual(self.calls(), ["detect_regen.sbatch"])
        env = self.sbatch_envs()[-1]
        self.assertEqual(env["MCL_SMOKE_JOB"], "656")
        q = self.sh("%s --only detect_peer --smoke-passed 656 --host-size 64KiB" % RUN)
        self.assertEqual(q.returncode, 3, q.stderr)

    def test_regen_not_in_the_default_campaign(self):
        p = self.sh(RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("detect_regen.sbatch", self.calls())


class TestSmokeRegenStep(FakeGpuBase):
    def smoke(self, job, regen=True, env_regen=None):
        env = dict(CAMPAIGN_ENV, MCL_SMOKE_BATCHED="0")
        for s in SMOKE_STEPS:
            p = py(s + ["--run-tag", "smoke"], self.out, job=job, extra_env=env)
            self.assertEqual(p.returncode, 0, (s, p.stdout[-1500:], p.stderr[-1500:]))
        if regen:
            p = py(REGEN_STEP + ["--run-tag", "smoke"], self.out, job=job, extra_env=dict(env, **(env_regen or {})))
            if not env_regen:
                self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
            add_clocks_to_regen_runs(self.out)
        p = py(["mcl.smoke_report", "--job", job], self.out, extra_env=env)
        reports = sorted(f for f in os.listdir(self.out) if f.startswith("smoke-report-j%s" % job))
        import json
        with open(os.path.join(self.out, reports[-1])) as f:
            return p, json.load(f)

    def items(self, rep, kind):
        return [i for i in rep["items"] if i["kind"] == kind]

    def test_the_regen_step_is_judged_apart_and_gates_only_its_job(self):
        p, rep = self.smoke("911")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertTrue(rep["optional_steps"]["detect_regen_run"])
        for kind in ("run/detect_regen", "regen/detect_regen", "attempt/detect_regen"):
            (it,) = self.items(rep, kind)
            self.assertEqual((it["result"], it["required"], it["gates"]), ("PASS", False, ["detect_regen"]), it)
        self.assertEqual(evidence.gate_problems(rep, "detect_regen"), [])
        self.assertTrue(evidence.gate_problems(rep, "detect_peer"))
        detail = self.items(rep, "regen/detect_regen")[0]["detail"]
        self.assertIn("Philox-4x32-10, 10 rounds", detail)
        self.assertIn("regenerations zero at p = 0", detail)
        (req,) = [i for i in rep["items"] if i["kind"] == "run/detect" and i["required"]]
        self.assertNotIn("regen", req["what"])
        self.assertEqual(len([i for i in rep["items"] if i["kind"] == "hold/detect"]), 1)

    def test_the_default_smoke_report_has_no_regen_key(self):
        p, rep = self.smoke("912", regen=False)
        self.assertNotIn("detect_regen_run", rep["optional_steps"])
        self.assertEqual(self.items(rep, "regen/detect_regen"), [])
        self.assertTrue(evidence.gate_problems(rep, "detect_regen"))

    def test_a_failed_regen_check_closes_only_the_regen_gate(self):
        p, rep = self.smoke("913", env_regen={"FAKE_WRONG_CHAINS": "64"})
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(evidence.report_problems(rep, "913"), [])
        probs = evidence.gate_problems(rep, "detect_regen")
        self.assertTrue(probs)
        (it,) = self.items(rep, "attempt/detect_regen")
        self.assertEqual(it["result"], "FLAG", it)

    def test_wrong_regen_runs_are_flagged(self):
        self.smoke("914")
        (d,) = [d for d in self.runs() if os.path.basename(d).startswith("detect-") and
                load(d)[0]["args"].get("slow_route") == "regen-pad"]
        meta, rows = load(d)
        self.assertEqual(smoke_report.regen_judgement(meta, rows)[0], True)
        bad = [dict(r, slow_reads_total="0") for r in rows]
        ok, detail = smoke_report.regen_judgement(meta, bad)
        self.assertFalse(ok)
        self.assertIn("no line regenerated at p", detail)
        m2 = dict(meta, slow_route=dict(meta["slow_route"], generator=dict(spec.GENERATOR_RECORD, rounds=7)))
        ok, detail = smoke_report.regen_judgement(m2, rows)
        self.assertFalse(ok)
        self.assertIn("generator", detail)
        m3 = dict(meta, gpus=meta["gpus"] + [dict(meta["gpus"][0], device_index=1)])
        self.assertFalse(smoke_report.regen_judgement(m3, rows)[0])
        m4 = dict(meta, args=dict(meta["args"], chains=3))
        ok, detail = smoke_report.regen_judgement(m4, rows)
        self.assertFalse(ok)
        self.assertIn("NOT the stock smoke profile", detail)
        self.assertFalse(smoke_report.regen_judgement({"args": None}, None)[0])


class TestDetectRegenTable(PeerBundle):
    regen_made = {}

    @classmethod
    def regen_run(cls):
        if not cls.regen_made:
            out = os.path.join(helpers.build_dir(), "regen-report-src")
            p = py(REGEN_SMALL + ["--run-tag", "regen"], out)
            if p.returncode != 0:
                raise AssertionError((p.stdout[-1500:], p.stderr[-1500:]))
            (d,) = [os.path.join(out, x) for x in sorted(os.listdir(out)) if x.endswith("-regen")]
            cls.regen_made["d"] = d
        return cls.regen_made["d"]

    def regen_bundle(self, name, regen=True):
        root = self.bundle(name, peer=False)
        if regen:
            with_clocks(production(self.regen_run(), root, "985"), peer_cols=False)
        return root

    def test_regen_run_in_its_own_table_with_detect_peers_columns(self):
        out = self.tables(self.regen_bundle("with"))
        _, inv = read_csv(os.path.join(out, "runs.csv"))
        self.assertEqual({r["tabulated"] for r in inv}, {"yes"}, inv)
        fields, rows = read_csv(os.path.join(out, "detect_regen.csv"))
        self.assertEqual(tuple(fields), report.PEER_FIELDS)
        self.assertEqual(len(rows), 2 * 2)
        for r in rows:
            self.assertEqual(r["slow_route"], "regen-pad")
            self.assertIn("REBUILT", r["p_basis"])
            self.assertIn("Philox-4x32-10", r["p_basis"])
            self.assertIn("regen-pad route: no fetch route", r["rho_note"])
            for col in ("rho_peer_lines_per_s", "reference_mu_over_rho_peer_obs_ms", "plug_in_floor_rho_peer_over_rho_H",
                        "plug_in_floor_basis", "reference_basis", "peer_gpu_best_case_supported"):
                self.assertEqual(r[col], "", col)
            self.assertIn("not applicable", r["peer_gpu_observation"])
            for col in ("median_ms", "median_p0_ms", "ratio_to_p0", "extra_ms", "share_above_p0_max", "auc_vs_p0",
                        "realised_slow_read_share", "rho_H_stand_in_lines_per_s"):
                self.assertNotEqual(r[col], "", col)
        self.assertTrue(all(float(r["realised_slow_read_share"]) == 0.0 for r in rows if r["p"] == "0"))
        self.assertTrue(all(0.1 < float(r["realised_slow_read_share"]) < 0.5 for r in rows if r["p"] == "0.3"))
        _, dp = read_csv(os.path.join(out, "detect_peer.csv"))
        self.assertEqual(dp, [])

    def test_the_other_tables_are_unchanged_by_a_regen_run(self):
        a = self.tables(self.regen_bundle("a"))
        b = self.tables(self.regen_bundle("b", regen=False))
        for name in ("detect.csv", "chase.csv", "latency.csv", "throughput.csv", "limits.csv", "costlaw.csv",
                     "costlaw_series.csv", "link.csv", "detect_batched.csv", "detect_peer.csv"):
            with open(os.path.join(a, name), "rb") as f1, open(os.path.join(b, name), "rb") as f2:
                self.assertEqual(f1.read(), f2.read(), name)
        self.assertFalse(os.path.exists(os.path.join(b, "detect_regen.csv")))
        self.assertEqual(sorted(os.listdir(a)), sorted(os.listdir(b) + ["detect_regen.csv"]))
        self.assertNotIn("detect_regen.csv", report.TABLES)

    def test_a_regen_run_whose_rows_are_not_regen_rows_is_withheld(self):
        root = self.regen_bundle("notregen")
        (d,) = [os.path.join(root, x) for x in os.listdir(root) if "-regen-j" in x]
        edit_rows(d, lambda r: dict(r, slow_route="host"))
        self.assertTrue(evidence.run_problems(d, "detect"))
        out = self.tables(root)
        self.assertFalse(os.path.exists(os.path.join(out, "detect_regen.csv")))
        _, det = read_csv(os.path.join(out, "detect.csv"))
        self.assertFalse(any("-regen-j" in r["run_id"] for r in det))

    def test_answers_of_a_regen_run_are_rechecked_against_the_pad_reference(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock
        from mcl import support
        root = self.regen_bundle("answers")
        out = os.path.join(os.path.dirname(root), "answers")
        with redirect_stdout(io.StringIO()), mock.patch.dict(support.MIN_VALID, {"detect": 1, "throughput": 1}):
            rc = report.verify_answers([root], out, per_cell=2, workers=2)
        self.assertEqual(rc, 0)
        _, rows = read_csv(os.path.join(out, "answers.csv"))
        mine = [r for r in rows if "-regen-j" in r["run_id"]]
        self.assertEqual(len(mine), 2 * 2 * 2)
        self.assertEqual({(r["answer_equal"], r["slow_counts_equal"]) for r in rows}, {("1", "1")})
        x = mine[0]
        job = (1, 1024, 8, int(x["nonce"], 16), 3, 2, 8, spec.place_key(7),
               spec.threshold(x["p"]))
        self.assertNotEqual("%016x" % report.detect_reference(job)[0], x["answer_recorded"])
        self.assertEqual("%016x" % report.detect_reference(job + ("pad",))[0], x["answer_recorded"])


if __name__ == "__main__":
    unittest.main()
