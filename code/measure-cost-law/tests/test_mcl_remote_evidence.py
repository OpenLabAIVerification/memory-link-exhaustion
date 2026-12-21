import csv
import json
import os
import subprocess
import sys
import time
import unittest

import helpers
import test_gpu_paths as gp
import test_slurm as ts

from mcl import evidence, remote_report, spec

SLURM = os.path.join(helpers.CODE_DIR, "slurm")
RUN = "bash code/measure-cost-law/slurm/run_all.sh"
LOOP = ["mcl.remote", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--fanout", "8", "--p", "0,0.3,0.5",
        "--warmup", "2", "--loopback", "--loopback-pings", "30", "--loopback-blocks-per-p", "2",
        "--loopback-challenges", "3", "--numa-node", "none"]
PROD = ["mcl.remote", "--size", "64KiB", "--chains", "3", "--rounds", "2", "--p", "0,0.3,0.5", "--warmup", "1",
        "--numa-node", "none", "--accept-timeout-s", "120"]


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


class RemoteBase(ts.SlurmTestBase):
    def env_for(self, job, smoke=None):
        env = dict(os.environ, PYTHONPATH=gp.FAKE + os.pathsep + self.code, SLURM_JOB_ID=job,
                   SLURM_CLUSTER_NAME="fakecluster", MCL_CONSTRAINT="gpu", MCL_HOST_SIZE="64KiB",
                   PYTHONDONTWRITEBYTECODE="1")
        env.pop("MCL_SMOKE_JOB", None)
        if smoke:
            env["MCL_SMOKE_JOB"] = smoke
        return env

    def run_py(self, args, job, smoke=None, timeout=300):
        return subprocess.run([helpers.gpu_python(), "-m"] + args + ["--out-root", self.exp], cwd=self.code,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              env=self.env_for(job, smoke), timeout=timeout)

    def smoke(self, job, remote_step=True, report=True):
        self.smoke_evidence(job, report=False)
        if remote_step:
            p = self.run_py(LOOP + ["--run-tag", "smoke"], job)
            self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))
        if report:
            p = self.run_py(["mcl.smoke_report", "--job", job], job)
            self.assertEqual(p.returncode, 0, (p.stdout[-1500:], p.stderr[-1500:]))

    def report(self, job):
        rep, _, err = evidence.load_report(self.exp, job)
        self.assertIsNotNone(rep, err)
        return rep

    def items(self, rep, kind):
        return [i for i in rep["items"] if i["kind"] == kind]

    def gate(self, job, *programs, **kw):
        args = ["mcl.gate", "--smoke-passed", job, "--constraint", "gpu", "--host-size", "64KiB", "--cluster", "fakecluster"]
        if programs:
            args += ["--programs", ",".join(programs)]
            if any(x.startswith("remote") for x in programs):
                args += ["--remote-spin", kw.get("spin", "0")]
        return self.run_py(args, job)

    def loopback_dir(self, job):
        (d,) = [x for x in os.listdir(self.exp) if x.startswith("remote-") and "-j%s" % job in x]
        return os.path.join(self.exp, d)


class TestSmokeJudgement(RemoteBase):
    def test_the_loopback_step_is_judged_and_gates_only_the_remote_job(self):
        self.smoke("700")
        rep = self.report("700")
        self.assertEqual(rep["verdict"], "PASS")
        for kind in ("run/remote", "remote/remote", "attempt/remote"):
            (it,) = self.items(rep, kind)
            self.assertEqual(it["result"], "PASS", it)
            self.assertEqual(it["gates"], ["remote"])
            self.assertFalse(it["required"])
        (it,) = self.items(rep, "remote/remote")
        self.assertIn("all 18 verified against", it["detail"])
        self.assertIn("localhost's, not a network delay", it["detail"])
        self.assertTrue(rep["optional_steps"]["remote_loopback_run"])
        self.assertTrue(any("/auditor/challenges.csv" in f for f in rep["files"]))
        self.assertEqual(self.gate("700").returncode, 0)
        g = self.gate("700", "remote")
        self.assertEqual(g.returncode, 0, g.stdout)
        self.assertIn("remote", g.stdout)

    def test_without_the_step_the_remote_gate_is_closed_and_the_nine_are_not(self):
        self.smoke("701", remote_step=False)
        rep = self.report("701")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(self.gate("701").returncode, 0)
        g = self.gate("701", "remote")
        self.assertEqual(g.returncode, 3)
        self.assertIn("no run/remote item", g.stdout)

    def test_the_loopback_run_is_a_real_pair_by_nonce(self):
        self.smoke("702")
        d = self.loopback_dir("702")
        res = remote_report.analyse_pair(d, os.path.join(d, "auditor"), "all", 1)
        self.assertEqual(res["problems"], [])
        self.assertEqual(res["verification"]["verified"], 18)
        self.assertEqual(res["verification"]["mismatches"], 0)
        self.assertTrue(res["loopback"])
        self.assertEqual(len(res["arrivals"]), 3)
        self.assertEqual([r["n"] for r in res["arrivals"]], [6, 6, 6])
        for r in res["arrivals"]:
            self.assertGreater(r["arrival_median_ms"], r["job_residence_median_ms"])
        pings = {r["size"]: r for r in res["pings"]}
        self.assertEqual(pings["size_16"]["n"], 30)
        self.assertEqual(pings["all"]["n"], 60)

    def test_a_wrong_answer_on_both_sides_is_caught_by_the_reference(self):
        self.smoke("703", report=False)
        d = self.loopback_dir("703")
        for path in (os.path.join(d, "results.csv"), os.path.join(d, "auditor", "challenges.csv")):
            rs = rows(path)
            rs[0]["answer"] = "%016x" % (int(rs[0]["answer"], 16) ^ 1)
            write_rows(path, rs)
        p = self.run_py(["mcl.smoke_report", "--job", "703"], "703")
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        rep = self.report("703")
        (it,) = self.items(rep, "remote/remote")
        self.assertEqual(it["result"], "FLAG", it)
        self.assertIn("mismatch", it["detail"])
        self.assertEqual(self.gate("703", "remote").returncode, 3)
        self.assertEqual(self.gate("703").returncode, 0)

    def test_an_answer_on_one_side_only_closes_the_join(self):
        self.smoke("704", report=False)
        d = self.loopback_dir("704")
        path = os.path.join(d, "auditor", "challenges.csv")
        rs = rows(path)
        rs[1]["answer"] = "%016x" % (int(rs[1]["answer"], 16) ^ 2)
        write_rows(path, rs)
        p = self.run_py(["mcl.smoke_report", "--job", "704"], "704")
        rep = self.report("704")
        (it,) = self.items(rep, "run/remote")
        self.assertEqual(it["result"], "FLAG")
        self.assertIn("differ between the two sides", it["detail"])

    def test_a_missing_auditor_file_closes_the_items(self):
        self.smoke("705", report=False)
        d = self.loopback_dir("705")
        os.remove(os.path.join(d, "auditor", "pings.csv"))
        p = self.run_py(["mcl.smoke_report", "--job", "705"], "705")
        rep = self.report("705")
        self.assertEqual(self.items(rep, "run/remote")[0]["result"], "FLAG")
        self.assertEqual(self.gate("705", "remote").returncode, 3)


class TestRunAllRemote(RemoteBase):
    LINE = RUN + " --only remote --smoke-passed 700 --host-size 64KiB"

    def setUp(self):
        RemoteBase.setUp(self)
        self.env["FAKE_SINFO"] = "gpu,gpu-b,cpu-a,cpu-b"

    def calls(self):
        return self.sbatch_calls()

    def test_two_jobs_gpu_then_the_cpu_only_auditor(self):
        self.smoke("700")
        p = self.sh(self.LINE, MCL_SBATCH_ARGS="--reservation=RES_X --account=ACC1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        gpu, aud = self.calls()
        self.assertTrue(gpu.endswith("remote.sbatch"), gpu)
        self.assertIn("--constraint=gpu ", gpu)
        self.assertIn("--reservation=RES_X", gpu)
        self.assertNotIn("--dependency", gpu)
        self.assertTrue(aud.endswith("remote_auditor.sbatch"), aud)
        self.assertIn("--constraint=cpu-a", aud)
        self.assertIn("--partition part-a ", aud)
        self.assertIn("--exclude=auditor-node-9", aud)
        self.assertIn("--dependency=after:1001", aud)
        self.assertNotIn("--reservation", aud)
        self.assertIn("--account=ACC1", aud)
        self.assertNotIn("--gres", aud)
        self.assertNotIn("--gpus", aud)
        envs = self.sbatch_envs()
        self.assertEqual(envs[0]["MCL_SMOKE_JOB"], "700")
        self.assertEqual(envs[1]["MCL_REMOTE_GPU_JOB"], "1001")
        self.assertEqual(envs[1]["MCL_REMOTE_PORT"], "auto")
        (m,) = self.manifests()
        text = self.read(m)
        self.assertIn("# planned: remote remote_auditor", text)
        self.assertIn("job remote 1001", text)
        self.assertIn("job remote_auditor 1002 after:1001", text)
        self.assertIn("# submission: finished", text)
        self.assertIn("MCL_REMOTE_PORT=auto", text)

    def test_options(self):
        self.smoke("700")
        p = self.sh(self.LINE + " --auditor-constraint cpu-b --auditor-partition part-b --remote-port 25000")
        self.assertEqual(p.returncode, 0, p.stderr)
        gpu, aud = self.calls()
        self.assertIn("--constraint=cpu-b", aud)
        self.assertIn("--partition part-b ", aud)
        self.assertNotIn("--partition", gpu)
        self.assertEqual(self.sbatch_envs()[1]["MCL_REMOTE_PORT"], "25000")

    def test_refusals(self):
        for line, why in ((RUN + " --only \"smoke remote\"", "not queued behind a smoke job submitted now"),
                          (RUN + " --only remote", "without the smoke gate"),
                          (self.LINE + " --remote-port 80", "--remote-port must be auto or a number from 20000"),
                          (self.LINE + " --remote-port 29999", "--remote-port must be auto or a number from 20000"),
                          (self.LINE + " --auditor-constraint nosuch", "must be cpu-a or cpu-b"),
                          (self.LINE + " --auditor-constraint gpu", "must be cpu-a or cpu-b"),
                          (self.LINE + " --auditor-partition gpu", "must be part-a or part-b"),
                          (RUN + " --only chase --smoke-passed 700 --host-size 64KiB --auditor-partition part-a",
                           "only go with --only remote"),
                          (RUN + " --only chase --smoke-passed 700 --host-size 64KiB --remote-port 25000",
                           "only go with --only remote"),
                          (RUN + " --only chase --smoke-passed 700 --host-size 64KiB --auditor-constraint cpu-a",
                           "only go with --only remote")):
            p = self.sh(line)
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn(why, p.stderr, line)
        self.assertEqual(self.calls(), [])

    def test_the_smoke_loopback_step_is_opt_in(self):
        p = self.sh(RUN + " --only smoke --smoke-remote")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.sbatch_envs()[-1].get("MCL_SMOKE_REMOTE"), "1")
        (m1,) = self.manifests()
        self.assertIn("remote loopback ON", self.read(m1))
        p = self.sh(RUN + " --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("MCL_SMOKE_REMOTE", self.sbatch_envs()[-1])
        (m2,) = set(self.manifests()) - {m1}
        self.assertNotIn("remote loopback", self.read(m2))
        p = self.sh(RUN + " --only chase --smoke-passed 700 --host-size 64KiB --smoke-remote")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--smoke-remote only goes with the smoke job", p.stderr)

    def test_booked_alone(self):
        self.smoke("700")
        p = self.sh(RUN + " --only \"remote chase\" --smoke-passed 700 --host-size 64KiB")
        self.assertEqual(p.returncode, 2)
        self.assertIn("booked alone", p.stderr)
        self.assertEqual(self.calls(), [])

    def test_gate_closed_without_the_smoke_step(self):
        self.smoke("701", remote_step=False)
        p = self.sh(self.LINE.replace("700", "701"))
        self.assertEqual(p.returncode, 3, p.stderr + p.stdout)
        self.assertEqual(self.calls(), [])

    def test_dry_run_and_default_campaign_unchanged(self):
        self.smoke("700")
        p = self.sh(self.LINE + " --dry-run")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("remote_auditor.sbatch", p.stdout)
        self.assertIn("--dependency=after:DRYRUN1", p.stdout)
        self.assertEqual(self.calls(), [])
        p = self.sh(RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse([c for c in self.calls() if "remote" in c])
        for m in self.manifests():
            self.assertNotIn("remote", self.read(m))

    def test_collect_names_the_two_jobs(self):
        names = {"mcl-remote", "mcl-remote-auditor"}
        self.assertEqual({"mcl-" + n.replace("_", "-") for n in ("remote", "remote_auditor")}, names)
        for n in ("remote", "remote_auditor"):
            self.assertIn(n, evidence.JOB_VARIANTS)
        for f in ("remote.sbatch", "remote_auditor.sbatch"):
            text = self.read(os.path.join(SLURM, f))
            job = "mcl-" + f[:-len(".sbatch")].replace("_", "-")
            self.assertIn("#SBATCH --job-name=%s\n" % job, text)


class TestJobScripts(unittest.TestCase):
    def stub_repo(self, name):
        d = os.path.join(helpers.build_dir(), name)
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "slurm"), exist_ok=True)
        os.makedirs(os.path.join(d, "code", "measure-cost-law", "pi"), exist_ok=True)
        with open(os.path.join(d, "code", "measure-cost-law", "pi", "auditor.py"), "w") as f:
            f.write("# stand-in\n")
        log = os.path.join(d, "calls.log")
        if os.path.exists(log):
            os.remove(log)
        with open(os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh"), "w") as f:
            f.write('MCL_NUMA_NODE=near; MCL_HOST_SIZE=60GiB\nmcl() { echo "$*" >> "%s"; }\nmcl_finish() { exit 0; }\n' % log)
        bindir = os.path.join(d, "bin")
        os.makedirs(bindir, exist_ok=True)
        return d, log, bindir

    def script(self, path, content):
        with open(path, "w") as f:
            f.write(content)
        os.chmod(path, 0o755)

    def test_the_gpu_job_binds_one_address_and_names_four_ports(self):
        d, log, bindir = self.stub_repo("remote-script")
        self.script(os.path.join(bindir, "getent"), '#!/bin/sh\necho "192.0.2.123  STREAM gpu-server"\n')
        env = dict(os.environ, MCL_ROOT=d, SLURM_JOB_ID="4242", PATH=bindir + os.pathsep + os.environ["PATH"])
        env.pop("MCL_REMOTE_BIND", None)
        env.pop("MCL_REMOTE_PORT", None)
        p = subprocess.run(["bash", os.path.join(SLURM, "remote.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(log) as f:
            calls = [c.split() for c in f.read().splitlines()]
        self.assertEqual(len(calls), 4)
        got = []
        for i, w in enumerate(calls):
            self.assertEqual(w[0], "remote")
            self.assertEqual(w[w.index("--listen") + 1], "192.0.2.123:auto")
            self.assertIn("/experiments/measure-cost-law/remote-rendezvous/j4242-", w[w.index("--rendezvous-file") + 1])
            self.assertEqual(w[w.index("--size") + 1], "60GiB")
            self.assertEqual(w[w.index("--numa-node") + 1], "near")
            for bad in ("--loopback", "--any-interface", "--connect"):
                self.assertNotIn(bad, w)
            got.append(("remote", {"line_bytes": int(w[w.index("--line-bytes") + 1]), "fanout": int(w[w.index("--fanout") + 1]),
                                   "loopback": False}))
        self.assertEqual(sorted(map(repr, got)), sorted(map(repr, evidence.JOB_VARIANTS["remote"])))
        self.assertEqual(len({w[w.index("--run-tag") + 1] for w in calls}), 4)
        self.assertEqual(calls[0][calls[0].index("--accept-timeout-s") + 1], "600")
        self.assertEqual(calls[1][calls[1].index("--accept-timeout-s") + 1], "300")
        for w in calls:
            with open(w[w.index("--rendezvous-file") + 1]) as f:
                rec = json.load(f)
            self.assertEqual((rec["state"], rec["connected"]), ("closed", False))
            self.assertIn("before it listened", rec["why"])
        os.remove(log)
        p = subprocess.run(["bash", os.path.join(SLURM, "remote.sbatch")], env=dict(env, MCL_REMOTE_PORT="24600"),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(log) as f:
            calls = [c.split() for c in f.read().splitlines()]
        self.assertEqual([w[w.index("--listen") + 1] for w in calls], ["192.0.2.123:%d" % (24600 + i) for i in range(4)])

    def test_a_variant_nobody_connected_to_ends_the_gpu_job(self):
        d, log, bindir = self.stub_repo("remote-script-noaud")
        self.script(os.path.join(bindir, "getent"), '#!/bin/sh\necho "192.0.2.123  STREAM gpu-server"\n')
        with open(os.path.join(d, "code", "measure-cost-law", "slurm", "common.sh"), "w") as f:
            f.write('MCL_NUMA_NODE=near; MCL_HOST_SIZE=60GiB\n'
                    'mcl() { echo "$*" >> "%s"; local a rv=""; for a in "$@"; do [ "$rv" = 1 ] && rv="$a"; '
                    '[ "$a" = --rendezvous-file ] && rv=1; done; '
                    'echo \'{"connected": false, "state": "closed", "why": "nobody connected"}\' > "$rv"; return 5; }\n'
                    'mcl_finish() { exit 0; }\n' % log)
        env = dict(os.environ, MCL_ROOT=d, SLURM_JOB_ID="4243", PATH=bindir + os.pathsep + os.environ["PATH"])
        env.pop("MCL_REMOTE_BIND", None)
        env.pop("MCL_REMOTE_PORT", None)
        p = subprocess.run(["bash", os.path.join(SLURM, "remote.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        with open(log) as f:
            calls = f.read().splitlines()
        self.assertEqual(len(calls), 1, calls)
        self.assertIn("the other variants are not started", p.stdout)
        rv = os.path.join(d, "experiments", "measure-cost-law", "remote-rendezvous")
        for b, nu in ((64, 8), (128, 64), (128, 8)):
            with open(os.path.join(rv, "j4243-b%d-nu%d.json" % (b, nu))) as f:
                rec = json.load(f)
            self.assertEqual(rec["state"], "closed")
            self.assertIn("no auditor connected to variant b64-nu64", rec["why"])

    def test_the_gpu_job_refuses_a_loopback_or_unknown_address_and_a_bad_port(self):
        d, log, bindir = self.stub_repo("remote-script-bad")
        self.script(os.path.join(bindir, "getent"), '#!/bin/sh\necho "127.0.1.1  STREAM gpu-server"\n')
        base = dict(os.environ, MCL_ROOT=d, SLURM_JOB_ID="4242", PATH=bindir + os.pathsep + os.environ["PATH"])
        base.pop("MCL_REMOTE_BIND", None)
        for env, why in ((dict(base), "could not be established"),
                         (dict(base, MCL_REMOTE_BIND="0.0.0.0"), "could not be established"),
                         (dict(base, MCL_REMOTE_BIND="192.0.2.9", MCL_REMOTE_PORT="80"), "outside 20000-29996"),
                         (dict(base, MCL_REMOTE_BIND="192.0.2.9", MCL_REMOTE_PORT="x1"), "must be auto or a number")):
            p = subprocess.run(["bash", os.path.join(SLURM, "remote.sbatch")], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn(why, p.stderr)
        self.assertFalse(os.path.exists(log))
        p = subprocess.run(["bash", os.path.join(SLURM, "remote.sbatch")], env=dict(base, MCL_REMOTE_BIND="192.0.2.9"),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(log) as f:
            self.assertIn("--listen 192.0.2.9:auto", f.read())

    def test_the_auditor_job_calls_the_one_file_with_explicit_arguments(self):
        d, log, bindir = self.stub_repo("remote-aud-script")
        self.script(os.path.join(bindir, "python3"), '#!/bin/sh\necho "$*" >> "%s"\nexit 0\n' % log)
        env = dict(os.environ, MCL_ROOT=d, SLURM_JOB_ID="5000", MCL_REMOTE_GPU_JOB="4242", MCL_REMOTE_PORT="24600",
                   PATH=bindir + os.pathsep + os.environ["PATH"])
        p = subprocess.run(["bash", os.path.join(SLURM, "remote_auditor.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        with open(log) as f:
            lines = f.read().splitlines()
        calls = [x.split() for x in lines if "auditor.py" in x]
        self.assertEqual(len(calls), 4)
        seeds = set()
        for i, w in enumerate(calls):
            self.assertTrue(w[0].endswith("pi/auditor.py"))
            self.assertIn("/remote-rendezvous/j4242-", w[w.index("--rendezvous") + 1])
            for need in ("--nonce-seed", "--schedule-seed", "--out-dir", "--pings", "--tag"):
                self.assertIn(need, w)
            seeds.add(w[w.index("--nonce-seed") + 1])
            self.assertNotIn("--listen", w)
            self.assertEqual(w[w.index("--pings") + 1], "2000" if i == 0 else "500")
            self.assertEqual(w[w.index("--connect-timeout-s") + 1], "600" if i == 0 else "300")
        self.assertEqual(len(seeds), 4)
        with open(os.path.join(SLURM, "remote_auditor.sbatch")) as f:
            text = f.read()
        code = "\n".join(x for x in text.splitlines() if x.startswith("#SBATCH") or not x.startswith("#"))
        for bad in ("--gpus", "--gres", "common.sh", "MCL_VENV", "--reservation"):
            self.assertNotIn(bad, code, bad)
        self.assertNotIn("#SBATCH --partition", text)
        self.assertNotIn("#SBATCH --exclude", text)
        self.script(os.path.join(bindir, "python3"), '#!/bin/sh\necho "$*" >> "%s"\nexit 3\n' % log)
        os.remove(log)
        p = subprocess.run(["bash", os.path.join(SLURM, "remote_auditor.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 1)
        with open(log) as f:
            self.assertEqual(len([x for x in f.read().splitlines() if "auditor.py" in x]), 1)
        self.assertIn("the GPU job is gone or stuck", p.stdout)
        env.pop("MCL_REMOTE_GPU_JOB")
        p = subprocess.run(["bash", os.path.join(SLURM, "remote_auditor.sbatch")], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 2)

    def test_time_limits_fit_the_cards_30_minutes(self):
        with open(os.path.join(SLURM, "remote.sbatch")) as f:
            text = f.read()
        self.assertIn("#SBATCH --time=00:30:00\n", text)
        self.assertIn("#SBATCH --gpus=1\n", text)
        self.assertNotIn("#SBATCH --constraint", text)


class TestProductionLikeRuns(RemoteBase):
    def variant(self, b, nu, gpu_job, aud_job, smoke):
        rv = os.path.join(self.exp, "remote-rendezvous", "j%s-b%d-nu%d.json" % (gpu_job, b, nu))
        os.makedirs(os.path.dirname(rv), exist_ok=True)
        job = subprocess.Popen([helpers.gpu_python(), "-m"] + PROD + ["--line-bytes", str(b), "--fanout", str(nu),
                                                                        "--listen", "127.0.0.1:0", "--rendezvous-file", rv,
                                                                        "--run-tag", "b%d-nu%d" % (b, nu), "--out-root", self.exp],
                               cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                               env=self.env_for(gpu_job, smoke))
        aud_env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "MCL_"))}
        aud_env.update(SLURM_JOB_ID=aud_job, SLURM_CLUSTER_NAME="fakecluster")
        aud = subprocess.run([sys.executable, os.path.join(self.code, "pi", "auditor.py"), "--rendezvous", rv,
                              "--out-dir", self.exp, "--nonce-seed", str(int(gpu_job) * 16 + nu), "--schedule-seed", "7",
                              "--tag", "b%d-nu%d" % (b, nu), "--pings", "40", "--pings-after", "10", "--ping-gap-ms", "0.2",
                              "--p-grid", "0,0.3,0.5", "--blocks-per-p", "2", "--challenges-per-block", "3",
                              "--gap-ms", "0.2", "--connect-timeout-s", "120"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=aud_env,
                             timeout=300)
        out, err = job.communicate(timeout=300)
        self.assertEqual(aud.returncode, 0, aud.stderr + aud.stdout)
        self.assertEqual(job.returncode, 0, err[-2000:] + out[-1000:])

    def all_variants(self, other_node=True):
        self.smoke("800")
        for b in (64, 128):
            for nu in (64, 8):
                self.variant(b, nu, "801", "802", "800")
        if other_node:
            for x in os.listdir(self.exp):
                if x.startswith("auditor-"):
                    mp = os.path.join(self.exp, x, "meta.json")
                    with open(mp) as f:
                        m = json.load(f)
                    self.assertTrue(m["same_node_as_job"])
                    m["same_node_as_job"] = False
                    with open(mp, "w") as f:
                        json.dump(m, f)

    def test_an_auditor_on_the_gpu_jobs_node_is_not_external(self):
        self.all_variants(other_node=False)
        p = self.evid("--job-name", "remote_auditor", "--job", "802", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertEqual(p.stdout.count("not an external auditor"), 4, p.stdout)

    def evid(self, *args):
        return subprocess.run([sys.executable, "-m", "mcl.evidence", "--out-root", self.exp] + list(args), cwd=self.code,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))

    def test_evidence_collect_files_and_tables(self):
        self.all_variants()
        p = self.evid("--job-name", "remote", "--job", "801", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.count("OK remote"), 4, p.stdout)
        p = self.evid("--job-name", "remote_auditor", "--job", "802", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.count("OK auditor"), 4, p.stdout)
        p = self.evid("--job-files", "--job", "801", "--cluster", "fakecluster")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(sum(1 for x in p.stdout.splitlines() if x.startswith("remote-")), 4)
        p = self.evid("--job-files", "--job", "802", "--cluster", "fakecluster")
        self.assertEqual(sum(1 for x in p.stdout.splitlines() if x.startswith("auditor-")), 4)
        pairs = remote_report.find_pairs(self.exp)
        self.assertEqual(len(pairs), 5)
        out = os.path.join(self.base, "report")
        r = subprocess.run([sys.executable, "-m", "mcl.remote_report", "--out-root", self.exp, "--out", out, "--verify", "all"],
                           cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(os.environ, PYTHONPATH=self.code, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for i in range(1, 6):
            sub = os.path.join(out, "pair-%d" % i)
            for fn in ("remote_pings.csv", "remote_arrivals.csv", "remote_deadline.csv", "remote_network_share.csv",
                       "remote_verification.csv", "remote_ping_comparison.csv", "remote_report.md"):
                self.assertTrue(os.path.isfile(os.path.join(sub, fn)), (sub, fn))
            ver = rows(os.path.join(sub, "remote_verification.csv"))
            self.assertEqual(len(ver), 18)
            self.assertTrue(all(v["verified"] == "yes" and v["equal_to_reference"] == "True" for v in ver))
        mds = []
        for i in range(1, 6):
            with open(os.path.join(out, "pair-%d" % i, "remote_report.md")) as f:
                mds.append(f.read())
        self.assertEqual(sum(1 for m in mds if "LOOPBACK" in m), 1)

    def test_a_missing_auditor_session_or_a_wrong_nonce_is_a_problem(self):
        self.all_variants()
        auds = sorted(x for x in os.listdir(self.exp) if x.startswith("auditor-"))
        self.assertEqual(len(auds), 4)
        import shutil
        shutil.move(os.path.join(self.exp, auds[0]), os.path.join(self.base, "moved-away"))
        p = self.evid("--job-name", "remote_auditor", "--job", "802", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("PROBLEM auditor", p.stdout)
        (d,) = [x for x in os.listdir(self.exp) if x.startswith("remote-") and x.endswith("b64-nu64") and "j801" in x]
        path = os.path.join(self.exp, d, "results.csv")
        rs = rows(path)
        rs[0]["nonce"] = "%016x" % (int(rs[0]["nonce"], 16) ^ 5)
        write_rows(path, rs)
        pairs = remote_report.find_pairs(self.exp)
        self.assertEqual(len(pairs), 4)
        mine = [x for x in pairs if os.path.basename(x[0]) == d]
        if mine:
            res = remote_report.analyse_pair(mine[0][0], mine[0][1], "all", 1)
            self.assertTrue(res["problems"], res)
            self.assertIn("nonce", " ".join(res["problems"]))
            self.assertEqual(res["arrivals"], [])
        p = self.evid("--job-name", "remote", "--job", "801", "--cluster", "fakecluster", "--smoke-job", "800")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("auditor session directories for session", p.stdout)



class TestRemoteReportMath(unittest.TestCase):
    def joined(self, honest, cheat):
        out, seq = [], 0
        for blk, (p, vals) in enumerate([("0", honest[0]), ("0", honest[1]), ("0.1", cheat)]):
            for v in vals:
                seq += 1
                out.append({"seq": seq, "block": blk, "p": p, "nonce": "%016x" % seq, "answer": "0", "arrival_ms": v,
                            "job_residence_ms": v * 0.5, "job_compute_ms": v * 0.4, "gpu_span_ms": v * 0.3,
                            "network_stack_ms": v * 0.5, "t_send_ns": seq * 1000})
        return out

    def test_deadline_test_separates_a_big_shift_and_not_a_small_one(self):
        base = [0.200 + 0.001 * (i % 10) for i in range(100)]
        j = self.joined((base, base), [v + 5.0 for v in base])
        rows_, info = remote_report.deadline_table(j, None)
        self.assertEqual(info["calibration_n"], 100)
        self.assertEqual(info["held_out_n"], 100)
        by_q = {r["deadline_rule"]: r for r in rows_}
        r99 = by_q["q=0.99 of the calibration p=0 arrival times"]
        self.assertEqual(r99["false_alarm_held_out_p0"], 0.0)
        self.assertEqual(r99["catch_p=0.1"], 1.0)
        j2 = self.joined((base, base), [v + 0.0005 for v in base])
        rows2, _ = remote_report.deadline_table(j2, None)
        r99b = {r["deadline_rule"]: r for r in rows2}["q=0.99 of the calibration p=0 arrival times"]
        self.assertLess(r99b["catch_p=0.1"], 0.5)

    def test_ping_comparison_is_a_comparison_not_a_deadline_verdict(self):
        arr = [{"p": "0", "arrival_median_ms": 0.30}, {"p": "0.001", "arrival_median_ms": 0.327},
               {"p": "0.1", "arrival_median_ms": 16.0}]
        pings = [{"size": "size_32", "rtt_median_us": 100.0, "rtt_p99_9_us": 400.0}]
        sep = {r["p"]: r for r in remote_report.ping_comparison(arr, pings)}
        self.assertEqual(sep["0.001"]["median_shift_vs_ping_spread"], "not larger")
        self.assertEqual(sep["0.1"]["median_shift_vs_ping_spread"], "larger")
        self.assertNotIn("separable_by_deadline", sep["0.001"])

    def test_sample_covers_every_block_before_repeating_one(self):
        j = self.joined(([1.0] * 10, [1.0] * 10), [1.0] * 10)
        s = remote_report.choose_sample(j, 3)
        self.assertEqual(sorted({r["block"] for r in s}), [0, 1, 2])
        self.assertEqual(len(remote_report.choose_sample(j, 1000)), 30)


if __name__ == "__main__":
    unittest.main()
