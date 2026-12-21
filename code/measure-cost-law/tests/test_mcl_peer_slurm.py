import os
import re
import subprocess
import sys
import unittest

import helpers
import test_gpu_paths as gp
import test_slurm as ts
from test_mcl_peer_report import add_clocks_to_peer_runs

from mcl import evidence

SLURM = os.path.join(helpers.CODE_DIR, "slurm")
RUN = "bash code/measure-cost-law/slurm/run_all.sh"
DEFAULT_NINE_JOBS = ["smoke.sbatch", "latency.sbatch", "throughput.sbatch", "detect_64.sbatch", "detect_128.sbatch",
                "chase.sbatch", "cpu_route_64.sbatch", "cpu_route_128.sbatch", "cpu_route_256.sbatch"]


def read(name):
    with open(os.path.join(SLURM, name)) as f:
        return f.read()


class TestDetectPeerScript(unittest.TestCase):
    def test_header(self):
        text = read("detect_peer.sbatch")
        for line in ("#SBATCH --job-name=mcl-detect-peer\n", "#SBATCH --gpus=2\n",
                     "#SBATCH --cpus-per-task=8\n", "#SBATCH --mem=64G\n", "#SBATCH --time=01:00:00\n",
                     "#SBATCH --open-mode=append\n", "#SBATCH --nodes=1\n"):
            self.assertIn(line, text, line)
        self.assertNotIn("--partition", text)
        self.assertNotIn("MCL_ARGS", text)
        self.assertIn("MCL_JOB_WIDE_STOP=1", text)
        self.assertIn('--size "$MCL_HOST_SIZE"', text)
        self.assertIn('--numa-node "$MCL_NUMA_NODE"', text)

    def test_runs_the_four_variants_with_the_grid(self):
        d = os.path.join(helpers.build_dir(), "peer-script")
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "slurm"), exist_ok=True)
        stub = os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh")
        log = os.path.join(d, "calls.log")
        if os.path.exists(log):
            os.remove(log)
        with open(stub, "w") as f:
            f.write('MCL_NUMA_NODE=near; MCL_HOST_SIZE=60GiB\n'
                    'mcl() { echo "$*" >> "%s"; }\nmcl_finish() { exit 0; }\n' % log)
        p = subprocess.run(["bash", os.path.join(SLURM, "detect_peer.sbatch")], env=dict(os.environ, MCL_ROOT=d),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(log) as f:
            calls = f.read().splitlines()
        self.assertEqual(len(calls), 4)
        got = []
        for c in calls:
            w = c.split()
            self.assertEqual(w[0], "detect")
            self.assertEqual(w[w.index("--slow-route") + 1], "peer")
            self.assertEqual(w[w.index("--peer-device") + 1], "1")
            self.assertEqual(w[w.index("--p") + 1], "0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9")
            self.assertEqual(w[w.index("--numa-node") + 1], "near")
            self.assertEqual(w[w.index("--size") + 1], "60GiB")
            for opt in ("--chains", "--rounds", "--reps", "--warmup", "--timings", "--mode"):
                self.assertNotIn(opt, w, c)
            got.append(("detect", {"line_bytes": int(w[w.index("--line-bytes") + 1]),
                                   "fanout": int(w[w.index("--fanout") + 1]) if "--fanout" in w else 64,
                                   "slow_route": "peer"}))
        self.assertEqual(sorted(map(repr, got)), sorted(map(repr, evidence.JOB_VARIANTS["detect_peer"])))
        self.assertEqual(len({c.split("--run-tag")[1].split()[0] for c in calls}), 4)

    def test_program_defaults_are_the_questions_grid(self):
        from mcl import detect
        a = detect.build_parser().parse_args(["--p", "0,0.001,0.003,0.01,0.03,0.1,0.2,0.3,0.5,0.9"])
        self.assertEqual((a.chains, a.rounds, a.reps, a.warmup, a.timings), (1024, 64, 100, 3, ["service", "response"]))
        self.assertEqual((a.slow_route, a.peer_device), ("host", 1))

    def test_exit_status_10_stops_the_whole_job(self):
        fn = re.search(r"(?ms)^mcl\(\) \{.*?^\}", read("common.sh")).group(0)
        script = (fn + '\nPY=%s; MCL_FAILED=0; MCL_JOB_WIDE_STOP=1; MCL_SKIP_REST=""\n'
                  'mcl detect --first; mcl detect --second; echo "failed=$MCL_FAILED skip=[$MCL_SKIP_REST]"\n'
                  % os.path.join(helpers.build_dir(), "peer-exit10.sh"))
        stub = os.path.join(helpers.build_dir(), "peer-exit10.sh")
        with open(stub, "w") as f:
            f.write("#!/bin/sh\necho \"ran $*\"\nexit 10\n")
        os.chmod(stub, 0o755)
        p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.count("ran -m mcl.detect"), 1, p.stdout)
        self.assertIn("SKIPPED python -m mcl.detect --second", p.stdout)
        self.assertIn("exit status 10 (job-wide: the peer GPU is not visible", p.stdout)
        self.assertIn("nothing falls back to the host route", p.stdout)
        self.assertIn("failed=1", p.stdout)
        q = subprocess.run(["bash", "-c", script.replace("MCL_JOB_WIDE_STOP=1", "MCL_JOB_WIDE_STOP=0")],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(q.stdout.count("ran -m mcl.detect"), 2, q.stdout)


class TestRunAllPeer(ts.SlurmTestBase):
    def peer_smoke(self, job, switch="0", peer_step=True):
        env = dict(os.environ, PYTHONPATH=gp.FAKE + os.pathsep + self.code, SLURM_JOB_ID=job,
                   SLURM_CLUSTER_NAME="fakecluster", MCL_CONSTRAINT="gpu", MCL_HOST_SIZE="64KiB",
                   MCL_SMOKE_BATCHED=switch, PYTHONDONTWRITEBYTECODE="1")
        env.pop("MCL_SMOKE_JOB", None)
        steps = list(gp.SMOKE_STEPS)
        if peer_step:
            steps.append(["mcl.detect", "--size", "1GiB", "--chains", "256", "--rounds", "8", "--fanout", "64",
                          "--p", "0,0.01,0.1", "--reps", "5", "--warmup", "1", "--slow-route", "peer"])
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
                add_clocks_to_peer_runs(self.exp)

    def calls(self):
        return [c.rsplit("/", 1)[1] for c in self.sbatch_calls()]

    def test_default_campaign_is_unchanged(self):
        p = self.sh(RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([c for c in self.calls()], DEFAULT_NINE_JOBS)
        self.assertIn('ALL_JOBS="smoke latency throughput detect_64 detect_128 chase cpu_route_64 cpu_route_128 '
                      'cpu_route_256"', ts.SlurmTestBase.read(os.path.join(SLURM, "run_all.sh")))
        for env in self.sbatch_envs():
            self.assertNotIn("MCL_SMOKE_BATCHED", env)
        for m in self.manifests():
            self.assertNotIn("smoke optional steps", self.read(m))

    def test_never_behind_a_smoke_of_the_same_submission(self):
        for only in ("smoke detect_peer", "detect_peer smoke chase"):
            p = self.sh('%s --only "%s"' % (RUN, only))
            self.assertEqual(p.returncode, 2, (only, p.stderr))
            self.assertIn("not queued behind a smoke job submitted now", p.stderr)
            self.assertIn("(detect_peer)", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh("%s --only detect_peer" % RUN)
        self.assertEqual(p.returncode, 2)
        self.assertIn("without the smoke gate", p.stderr)

    def test_smoke_without_the_batched_steps(self):
        p = self.sh("%s --only smoke --smoke-no-batched" % RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.calls(), ["smoke.sbatch"])
        (env,) = self.sbatch_envs()
        self.assertEqual(env["MCL_SMOKE_BATCHED"], "0")
        (m,) = self.manifests()
        self.assertIn("# smoke optional steps: batched (link, detect_batched) OFF", self.read(m))
        p = self.sh("%s --only chase --smoke-passed 555 --smoke-no-batched --host-size 64KiB" % RUN)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--smoke-no-batched only goes with the smoke job", p.stderr)
        p = self.sh("%s --only smoke --smoke-no-batched --dry-run" % RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("MCL_SMOKE_BATCHED=0", p.stdout)
        p = self.sh("%s --only smoke --dry-run" % RUN, MCL_SMOKE_BATCHED="0")
        self.assertNotIn("MCL_SMOKE_BATCHED", p.stdout)

    def test_detect_peer_alone_gated_by_the_smoke_report(self):
        self.peer_smoke("555", peer_step=False)
        line = "%s --only detect_peer --smoke-passed 555 --host-size 64KiB" % RUN
        p = self.sh(line)
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("detect_peer: the smoke report has no run/detect_peer item", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh("%s --only chase --smoke-passed 555 --host-size 64KiB" % RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.peer_smoke("556")
        p = self.sh("%s --only detect_peer --smoke-passed 556 --host-size 64KiB" % RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("optional programs' own items passed: detect_peer", p.stdout)
        self.assertEqual(self.calls()[-1], "detect_peer.sbatch")
        for job in ("link", "detect_batched_64"):
            q = self.sh("%s --only %s --smoke-passed 556 --host-size 64KiB" % (RUN, job))
            self.assertEqual(q.returncode, 3, q.stderr)
            self.assertIn("is not PASS", q.stderr)
        env = self.sbatch_envs()[-1]
        self.assertEqual(env["MCL_SMOKE_JOB"], "556")
        self.assertNotIn("MCL_SMOKE_BATCHED", env)

    def test_detect_peer_with_the_nine_jobs_is_allowed_and_ordered_last(self):
        self.peer_smoke("557")
        p = self.sh('%s --only "detect_peer chase" --smoke-passed 557 --host-size 64KiB' % RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.calls(), ["chase.sbatch", "detect_peer.sbatch"])
        p = self.sh('%s --only "detect_peer link" --smoke-passed 557 --host-size 64KiB' % RUN)
        self.assertEqual(p.returncode, 2)
        self.assertIn("one at a time", p.stderr)


class TestSmokeScript(unittest.TestCase):
    def test_switch_and_steps(self):
        text = read("smoke.sbatch")
        self.assertIn('if [ "${MCL_SMOKE_BATCHED+set}" = set ]; then', text)
        self.assertLess(text.index("export MCL_SMOKE_BATCHED"), text.index("source \"$MCL_ROOT"))
        self.assertIn("export MCL_SMOKE_BATCHED", text)
        self.assertIn("SKIPPED the two optional batched steps", text)
        i_if, i_link, i_db, i_else = (text.index(x) for x in (
            'if [ "$MCL_SMOKE_BATCHED" = 1 ]; then', "mcl_optional link ", "mcl_optional detect_batched ", "\nelse\n"))
        i_else = text.index("\nelse\n", i_db)
        self.assertTrue(i_if < i_link < i_db < i_else)
        m = re.search(r"(?ms)^mcl_optional detect --slow-route peer (.*?)^mcl smoke_report", text.replace("\\\n", " "))
        self.assertTrue(m)
        w = m.group(1).split()
        val = lambda k: w[w.index(k) + 1]
        self.assertEqual((val("--size"), val("--chains"), val("--rounds"), val("--fanout"), val("--p"), val("--reps")),
                         ("1GiB", "256", "8", "64", "0,0.01,0.1", "5"))
        self.assertGreater(text.index("mcl_optional detect --slow-route peer"), i_else)
        self.assertNotRegex(text, r"(?m)^mcl detect --slow-route")
        self.assertLess(text.index("exit 2"), text.index("mcl_optional link "))

    def test_switch_in_bash(self):
        text = read("smoke.sbatch")
        entry = text[text.index('if [ "${MCL_SMOKE_BATCHED+set}" = set ]'):text.index("# shellcheck source=common.sh")]
        steps = text[text.index('if [ "$MCL_SMOKE_BATCHED" = 1 ]'):text.index("mcl smoke_report")]
        block = (entry + steps).replace("$TAG", "t").replace("$MCL_NUMA_NODE", "none")
        pre = 'mcl_optional() { echo "OPT $1"; }\nMCL_NUMA_NODE=none; TAG=t\n'
        for val, want in ((None, ["OPT link", "OPT detect_batched", "OPT detect", "OPT detect"]),
                          ("1", ["OPT link", "OPT detect_batched", "OPT detect", "OPT detect"]),
                          ("0", ["OPT detect", "OPT detect"])):
            env = {k: v for k, v in os.environ.items() if k != "MCL_SMOKE_BATCHED"}
            if val is not None:
                env["MCL_SMOKE_BATCHED"] = val
            p = subprocess.run(["bash", "-c", pre + block], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual([x for x in p.stdout.splitlines() if x.startswith("OPT ")], want, val)
            self.assertEqual("SKIPPED" in p.stdout, val == "0")
        p = subprocess.run(["bash", "-c", pre + block], env=dict(os.environ, MCL_SMOKE_BATCHED="2"),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("must be 1", p.stderr)
        self.assertNotIn("OPT", p.stdout)


if __name__ == "__main__":
    unittest.main()
