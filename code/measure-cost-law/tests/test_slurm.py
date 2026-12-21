import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import unittest

import helpers
import test_gpu_paths as gp

SLURM_SRC = os.path.join(helpers.CODE_DIR, "slurm")
README = os.path.join(helpers.CODE_DIR, "README.md")
JOBS = ("smoke", "latency", "throughput", "detect_64", "detect_128", "chase", "cpu_route_64", "cpu_route_128",
        "cpu_route_256")
CPU_JOBS = ("cpu_route_64", "cpu_route_128", "cpu_route_256")

STUBS = {
    "sbatch": r"""#!/bin/sh
n=$(cat "$FAKE_SBATCH_COUNTER" 2>/dev/null || echo 1000)
n=$((n + 1))
if [ -n "$FAKE_SBATCH_FAIL_AT" ] && [ "$n" = "$FAKE_SBATCH_FAIL_AT" ]; then
    echo "sbatch: error: Batch job submission failed" >&2; exit 1
fi
echo "$*" >> "$FAKE_SBATCH_LOG"
env | grep -E '^(MCL_|SBATCH_|SLURM_)' | sort | tr '\n' ' ' >> "$FAKE_SBATCH_LOG.env"
echo >> "$FAKE_SBATCH_LOG.env"
echo $n > "$FAKE_SBATCH_COUNTER"
# FAKE_SBATCH_EMPTY_AT: the job is accepted (counted), the reply is empty, the exit status zero
if [ -n "$FAKE_SBATCH_EMPTY_AT" ] && [ "$n" = "$FAKE_SBATCH_EMPTY_AT" ]; then exit 0; fi
echo "$n;fakecluster"
""",
    "sinfo": r"""#!/bin/sh
printf '%s\n' "${FAKE_SINFO:-gpu,gpu-b}" "(null)"
""",
    "squeue": r"""#!/bin/sh
[ -n "$FAKE_SQUEUE_LOG" ] && { echo "$* | $(env | grep -E '^(SQUEUE_|SLURM_CLUSTERS)' | sort | tr '\n' ' ')" >> "$FAKE_SQUEUE_LOG"; }
[ -n "$FAKE_SQUEUE_FAIL" ] && { echo "squeue: error: Unable to contact slurm controller" >&2; exit 1; }
[ -n "$FAKE_SQUEUE" ] || exit 0
states=""
case " $* " in *" --states="*) ;; *) states="$SQUEUE_STATES" ;; esac
printf '%s\n' "$FAKE_SQUEUE" | while read -r id st name; do
    if [ -z "$states" ] || echo ",$states," | grep -qi ",$st,"; then echo "$id $st $name"; fi
done
exit 0
""",
    "sacct": r"""#!/bin/sh
[ -n "$FAKE_SACCT_LOG" ] && { echo "$* | $(env | grep -E '^(SACCT_|SLURM_CLUSTERS)' | sort | tr '\n' ' ')" >> "$FAKE_SACCT_LOG"; }
id=""; cl=""
while [ $# -gt 0 ]; do
    [ "$1" = "-j" ] && id="$2"
    [ "$1" = "-M" ] && cl="$2"
    shift
done
name="$FAKE_SACCT_NAME"
if [ -z "$name" ] && [ -n "$FAKE_SBATCH_LOG" ] && [ -f "$FAKE_SBATCH_LOG" ]; then
    job=$(sed -n "$((id - 1000))p" "$FAKE_SBATCH_LOG" | tr ' ' '\n' | grep '\.sbatch$' | tail -1 | sed 's|.*/||; s|\.sbatch$||; s|_|-|g')
    [ -n "$job" ] && name="mcl-$job"
fi
c="${FAKE_SACCT_CLUSTER:-${cl:-fakecluster}}"
n="${FAKE_SACCT_ROWS:-1}"
while [ "$n" -gt 0 ]; do
    echo "$id|${name:-mcl-unknown}|${FAKE_SACCT_STATE:-COMPLETED}|0:0|00:01:00|node1|$c"
    n=$((n - 1))
done
""",
    "scontrol": r"""#!/bin/sh
[ -n "$FAKE_SCONTROL_LOG" ] && echo "$*" >> "$FAKE_SCONTROL_LOG"
[ -n "$FAKE_SCONTROL_FAIL" ] && { echo "scontrol: error: no controller" >&2; exit 1; }
case " $* " in
    *" show node "*)
        [ -n "$FAKE_SCONTROL_NODE_FAIL" ] && { echo "scontrol: error: node information unavailable" >&2; exit 1; }
        printf '%b\n' "${FAKE_NODES:-NodeName=gpu-server Arch=x86_64 CoresPerSocket=56 CPUAlloc=0 CPUEfctv=224 CPUTot=224 CPULoad=0.50 AvailableFeatures=gpu,gpu-b ActiveFeatures=gpu,gpu-b Gres=gpu:8 OS=Linux 5.15.0 #1 SMP RealMemory=2000000 Sockets=2 Boards=1 State=IDLE ThreadsPerCore=2 Partitions=part-a\nNodeName=a100-0 Arch=x86_64 CoresPerSocket=32 CPUAlloc=0 CPUEfctv=128 CPUTot=128 AvailableFeatures=a100,cc ActiveFeatures=a100,cc Sockets=2 ThreadsPerCore=2 Partitions=part-a}"
        exit 0 ;;
esac
if [ "$1 $2" = "show federation" ]; then
    [ -n "$FAKE_SCONTROL_FED_FAIL" ] && { echo "scontrol: error: federation unavailable" >&2; exit 1; }
    # the real client's failed query: a diagnostic only, no record, exit 0
    [ -n "$FAKE_SCONTROL_FED_SILENT" ] && { echo "slurm_load_federation error: Unable to contact slurm controller" >&2; exit 0; }
    if [ -n "$FAKE_FEDERATION" ]; then
        echo "Federation: $FAKE_FEDERATION"
        echo "Self:       fakecluster:192.0.2.1:6817 ID:1 FedState:ACTIVE Features:"
        echo "Sibling:    othercluster:192.0.2.2:6817 ID:2 FedState:ACTIVE Features: PersistConnSend/Recv:Yes/Yes Synced:Yes"
    else
        echo "Not part of a federation."
    fi
    exit 0
fi
c="${FAKE_CLUSTER:-fakecluster}"
[ -n "$SLURM_CONF" ] && [ -n "$FAKE_CLUSTER_IF_CONF" ] && c="$FAKE_CLUSTER_IF_CONF"
echo "Configuration data as of today"
echo "ClusterName             = $c"
echo "FederationParameters    = ${FAKE_FED_PARAMS:-(null)}"
""",
    "sacctmgr": r"""#!/bin/sh
c="${FAKE_CLUSTER:-fakecluster}"
[ -n "$SLURM_CONF" ] && [ -n "$FAKE_CLUSTER_IF_CONF" ] && c="$FAKE_CLUSTER_IF_CONF"
if [ -n "${FAKE_SACCTMGR_OUT+x}" ]; then
    [ "$FAKE_SACCTMGR_OUT" = none ] || printf '%b\n' "$FAKE_SACCTMGR_OUT"
else
    echo "$c|${FAKE_SACCTMGR_FED:-}"
fi
exit "${FAKE_SACCTMGR_RC:-0}"
""",
}


def tree_digest(path):
    out = []
    for dirpath, dirnames, files in os.walk(path):
        for d in dirnames:
            out.append((os.path.relpath(os.path.join(dirpath, d), path), "dir"))
        for fn in files:
            p = os.path.join(dirpath, fn)
            if os.path.islink(p):
                out.append((os.path.relpath(p, path), "link:" + os.readlink(p)))
            else:
                with open(p, "rb") as f:
                    out.append((os.path.relpath(p, path), hashlib.sha256(f.read()).hexdigest()))
    return sorted(out)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class SlurmTestBase(unittest.TestCase):
    def setUp(self):
        base = os.path.join(helpers.build_dir(), "slurm-%s-%s" % (type(self).__name__, self._testMethodName))
        self.base = base
        self.root = os.path.join(base, "repo")
        code = os.path.join(self.root, "code", "measure-cost-law")
        os.makedirs(code)
        for sub in ("slurm", "mcl", "cpu", "pi"):
            shutil.copytree(os.path.join(helpers.CODE_DIR, sub), os.path.join(code, sub),
                            ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(os.path.join(helpers.CODE_DIR, "requirements.txt"), code)
        self.code = code
        self.exp = os.path.join(self.root, "experiments", "measure-cost-law")
        self.bin = os.path.join(base, "bin")
        os.makedirs(self.bin)
        for name, text in STUBS.items():
            p = os.path.join(self.bin, name)
            with open(p, "w") as f:
                f.write(text)
            os.chmod(p, 0o755)
        self.venv = os.path.join(base, "venv")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", self.venv], check=True)
        with open(os.path.join(self.venv, ".mcl-venv"), "w") as f:
            f.write("test stand-in\n")
        self.write_stamp()
        self.sbatch_log = os.path.join(base, "sbatch.log")
        self.env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ["PATH"], MCL_VENV=self.venv,
                        FAKE_SBATCH_LOG=self.sbatch_log,
                        FAKE_SBATCH_COUNTER=os.path.join(base, "counter"),
                        USER=os.environ.get("USER", "tester"))
        for k in list(self.env):
            if k.startswith(("MCL_", "SBATCH_", "SLURM_")) or k == "PYTHONPATH":
                self.env.pop(k)
        self.env["MCL_VENV"] = self.venv
        self.env.update(MCL_GPU_FEATURE="gpu", MCL_AUDITOR_FEATURES="cpu-a cpu-b", MCL_AUDITOR_PARTITIONS="part-a part-b",
                 MCL_EXCLUDE_NODES="auditor-node-9", MCL_REFUSED_NODES="auditor-node-9")

    def write_stamp(self, venv=None, req_sha=None, venv_line=None):
        venv = venv or self.venv
        req_sha = req_sha or sha256(os.path.join(self.code, "requirements.txt"))
        with open(os.path.join(venv, ".mcl-verified"), "w") as f:
            f.write("verified=test\nvenv=%s\nrequirements_sha256=%s\npyvenv_cfg_sha256=%s\n"
                    % (venv_line or os.path.realpath(venv), req_sha, sha256(os.path.join(venv, "pyvenv.cfg"))))

    @staticmethod
    def read(path):
        with open(path) as f:
            return f.read()

    def sbatch_envs(self):
        path = self.sbatch_log + ".env"
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [dict(w.split("=", 1) for w in line.split()) for line in f.read().splitlines()]

    def sh(self, line, **env):
        e = dict(self.env)
        e.update(env)
        return subprocess.run(["bash", "-c", line], cwd=self.root, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, env=e, timeout=300)

    def sbatch_calls(self):
        if not os.path.exists(self.sbatch_log):
            return []
        with open(self.sbatch_log) as f:
            return f.read().splitlines()

    def manifests(self):
        d = os.path.join(self.exp, "slurm-logs")
        return sorted(os.path.join(d, x) for x in os.listdir(d) if x.startswith("submitted-")) \
            if os.path.isdir(d) else []

    def smoke_evidence(self, job, host_size="64KiB", report=True, cluster="fakecluster"):
        env = dict(os.environ, PYTHONPATH=gp.FAKE + os.pathsep + self.code, SLURM_JOB_ID=job,
                   SLURM_CLUSTER_NAME=cluster, MCL_CONSTRAINT="gpu", MCL_HOST_SIZE=host_size)
        env.pop("MCL_SMOKE_JOB", None)
        steps = list(gp.SMOKE_STEPS) + ([["mcl.smoke_report", "--job", job]] if report else [])
        for s in steps:
            args = s + (["--run-tag", "smoke"] if s[0] != "mcl.smoke_report" else [])
            if s[0] in gp.BINDERS:
                args += ["--numa-node", "none"]
            p = subprocess.run([helpers.gpu_python(), "-m"] + args + ["--out-root", self.exp], cwd=self.code,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                               env=env, timeout=300)
            self.assertEqual(p.returncode, 0, (s, p.stdout[-1500:], p.stderr[-1500:]))


class TestBatchHeaders(unittest.TestCase):
    def test_every_job_constrained_append_mode_no_partition_no_free_args(self):
        for job in JOBS:
            with open(os.path.join(SLURM_SRC, job + ".sbatch")) as f:
                text = f.read()
            self.assertNotIn("#SBATCH --constraint", text, job)
            self.assertIn("#SBATCH --open-mode=append\n", text, job)
            self.assertNotIn("--partition", text, job)
            self.assertNotIn("MCL_ARGS", text, job)
            if job in CPU_JOBS:
                self.assertNotIn("--gpus", text, job)
                self.assertNotIn("--gres", text, job)
                self.assertIn("\nMCL_DEPS_NO_GPU=1\n# shellcheck source=common.sh\nsource ", text, job)
            else:
                self.assertRegex(text, r"#SBATCH --gpus=\d", job)
                self.assertNotIn("MCL_DEPS_NO_GPU", text, job)
            self.assertRegex(text, r"#SBATCH --mem=\d+G", job)
            self.assertRegex(text, r"#SBATCH --time=", job)
        for name in os.listdir(SLURM_SRC):
            with open(os.path.join(SLURM_SRC, name)) as f:
                self.assertNotIn("--partition=", f.read(), name)

    def test_host_size_drives_probe_and_production_regions(self):
        texts = {}
        for job in ("smoke", "latency", "throughput", "detect_64", "detect_128"):
            with open(os.path.join(SLURM_SRC, job + ".sbatch")) as f:
                texts[job] = f.read()
        self.assertIn('mcl pinprobe --size "$MCL_HOST_SIZE"', texts["smoke"])
        self.assertIn('--clip-to "$MCL_HOST_SIZE"', texts["latency"])
        self.assertIn('--sizes "$MCL_HOST_SIZE"', texts["throughput"])
        self.assertIn('--size "$MCL_HOST_SIZE"', texts["detect_64"])
        self.assertIn('--size "$MCL_HOST_SIZE"', texts["detect_128"])
        self.assertIn("unset MCL_SMOKE_JOB", texts["smoke"])

    def test_scripts_parse(self):
        for name in sorted(os.listdir(SLURM_SRC)):
            p = subprocess.run(["bash", "-n", os.path.join(SLURM_SRC, name)], stderr=subprocess.PIPE,
                               universal_newlines=True)
            self.assertEqual(p.returncode, 0, (name, p.stderr))


class TestRunAll(SlurmTestBase):
    def readme_commands(self):
        with open(README) as f:
            text = f.read()
        block = re.search(r"<!-- three-commands -->\s*```bash\n(.*?)```", text, re.S)
        self.assertIsNotNone(block, "README has no marked three-command block")
        return [l for l in block.group(1).splitlines() if l.strip()]

    def test_readme_three_commands_are_literal_and_run(self):
        cmds = self.readme_commands()
        self.assertEqual(len(cmds), 3, cmds)
        for c in cmds:
            self.assertNotRegex(c, r"[\[\]<>{}#]", c)
        self.assertEqual(cmds[0], "bash code/measure-cost-law/slurm/setup.sh")
        self.assertEqual(cmds[1], "bash code/measure-cost-law/slurm/run_all.sh")
        self.assertEqual(cmds[2], "bash code/measure-cost-law/slurm/collect.sh")
        p = self.sh(cmds[1])
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.sbatch_calls()
        envs = self.sbatch_envs()
        self.assertEqual(len(calls), len(JOBS))
        for job, call, env in zip(JOBS, calls, envs):
            self.assertTrue(call.endswith("/%s.sbatch" % job), call)
            self.assertIn("--constraint=gpu", call)
            self.assertIn("--open-mode=append", call)
            self.assertIn("--export=ALL ", call)
            self.assertEqual((env["MCL_CONSTRAINT"], env["MCL_HOST_SIZE"], env["MCL_ROOT"]),
                             ("gpu", "60GiB", os.path.realpath(self.root)))
            self.assertNotIn("--partition", call)
            self.assertNotIn("--exclusive", call)
        self.assertNotIn("--dependency", calls[0])
        self.assertNotIn("MCL_SMOKE_JOB", envs[0])
        smoke = "1001"
        self.assertIn("--dependency=afterok:%s --kill-on-invalid-dep=yes" % smoke, calls[1])
        for i in range(1, len(JOBS)):
            self.assertEqual(envs[i]["MCL_SMOKE_JOB"], smoke)
        for i in range(2, len(JOBS)):
            self.assertIn("--dependency=afterok:%s,afterany:%d" % (smoke, 1001 + i - 1), calls[i])
        (m,) = self.manifests()
        with open(m) as f:
            text = f.read()
        self.assertIn("job smoke 1001", text)
        self.assertIn("job cpu_route_256 1009", text)
        self.assertIn("constraint=gpu host_size=60GiB", text)
        self.assertIn("cluster=fakecluster", text)
        self.assertIn(os.path.basename(m), p.stdout)
        p = self.sh(cmds[2], FAKE_SQUEUE="1003 PENDING\n1004 PENDING")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("not finished yet", p.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.exp, "bundles")))

    def test_bracketed_option_refused(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh [--exclusive]")
        self.assertEqual(p.returncode, 2)
        self.assertIn("is not an option of run_all.sh", p.stderr)
        self.assertNotIn("[--exclusive]", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])

    def test_exclusive_and_host_size(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --exclusive --host-size 32GiB")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(all("--exclusive" in c for c in self.sbatch_calls()))
        self.assertTrue(all(e["MCL_HOST_SIZE"] == "32GiB" for e in self.sbatch_envs()))
        for bad in ("abc", "0GiB", "32 GiB", "32GiB,64GiB", "-5"):
            q = self.sh('bash code/measure-cost-law/slurm/run_all.sh --host-size "%s"' % bad)
            self.assertEqual(q.returncode, 2, bad)
        self.assertEqual(len(self.sbatch_calls()), len(JOBS))

    def test_only_without_smoke_is_refused(self):
        for only in ("chase", "chase latency", "detect cpu_route"):
            p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "%s"' % only)
            self.assertEqual(p.returncode, 2, (only, p.stderr))
            self.assertIn("without the smoke gate", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])

    def test_only_unknown_or_empty_refused(self):
        for args in ('--only "smoke chasee"', "--only", '--only ""', "--constraint", "--smoke-passed x1",
                     "--host-size"):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh " + args)
            self.assertEqual(p.returncode, 2, (args, p.stderr))
        self.assertEqual(self.sbatch_calls(), [])

    def test_only_is_put_in_canonical_order_with_smoke_first(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "detect smoke chase detect"')
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.sbatch_calls()
        self.assertEqual([c.rsplit("/", 1)[1] for c in calls],
                         ["smoke.sbatch", "detect_64.sbatch", "detect_128.sbatch", "chase.sbatch"])
        self.assertIn("afterok:1001", calls[1])
        self.assertIn("afterok:1001,afterany:1002", calls[2])
        self.assertIn("afterok:1001,afterany:1003", calls[3])

    def test_constraint_checked_against_sinfo(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SINFO="a100,cc")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("no node of this cluster lists the feature given with --constraint", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --constraint h200", FAKE_SINFO="h200,gpu-b")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(all("--constraint=h200" in c for c in self.sbatch_calls()))

    def test_refuses_an_environment_that_was_not_verified(self):
        stamp = os.path.join(self.venv, ".mcl-verified")
        cases = {
            "no stamp": lambda: os.remove(stamp),
            "stamp for another requirements.txt": lambda: self.write_stamp(req_sha="0" * 64),
            "stamp naming another environment": lambda: self.write_stamp(venv_line="/elsewhere/venv"),
            "no marker": lambda: os.remove(os.path.join(self.venv, ".mcl-venv")),
        }
        for what, breakit in cases.items():
            breakit()
            for line in ("bash code/measure-cost-law/slurm/run_all.sh",
                         "bash code/measure-cost-law/slurm/run_all.sh --dry-run"):
                p = self.sh(line)
                self.assertEqual(p.returncode, 2, (what, p.stderr))
                self.assertIn("setup.sh", p.stderr, what)
                self.assertNotIn("would run", p.stdout, what)
            self.assertEqual(self.sbatch_calls(), [], what)
            self.assertEqual(self.manifests(), [], what)
            with open(os.path.join(self.venv, ".mcl-venv"), "w") as f:
                f.write("test stand-in\n")
            self.write_stamp()

    def test_venv_identity_checked_on_submit_and_job_side(self):
        cfg = os.path.join(self.venv, "pyvenv.cfg")
        py = os.path.join(self.venv, "bin", "python")
        with open(cfg) as f:
            cfg_text = f.read()
        real_py = os.readlink(py) if os.path.islink(py) else None

        def lost_cfg():
            os.rename(cfg, cfg + ".away")

        def changed_cfg():
            os.rename(cfg + ".away", cfg)
            with open(cfg, "a") as f:
                f.write("# edited\n")

        def wrap(target):
            with open(cfg, "w") as f:
                f.write(cfg_text)
            if not os.path.lexists(py + ".orig"):
                os.rename(py, py + ".orig")
            elif os.path.lexists(py):
                os.remove(py)
            with open(py, "w") as f:
                f.write('#!/bin/sh\nexec "%s" "$@"\n' % target)
            os.chmod(py, 0o755)

        other = os.path.join(self.base, "other-venv")
        subprocess.run([base_python(), "-m", "venv", "--without-pip", other], check=True)
        cases = [("no pyvenv.cfg", lost_cfg, "no pyvenv.cfg"),
                 ("pyvenv.cfg changed", changed_cfg, "pyvenv.cfg is not the one setup.sh verified"),
                 ("a base interpreter", lambda: wrap(base_python()), "not the interpreter of a virtual environment"),
                 ("another venv's interpreter", lambda: wrap(os.path.join(other, "bin", "python")),
                  "the prefix of the interpreter is ")]
        for what, breakit, expect in cases:
            breakit()
            for line in ("bash code/measure-cost-law/slurm/run_all.sh",
                         "bash code/measure-cost-law/slurm/run_all.sh --dry-run"):
                p = self.sh(line)
                self.assertEqual(p.returncode, 2, (what, p.stdout, p.stderr))
                self.assertIn(expect, p.stderr, what)
                self.assertNotIn("would run", p.stdout, what)
            p = self.sh("MCL_ROOT=%s bash code/measure-cost-law/slurm/chase.sbatch" % self.root)
            self.assertEqual(p.returncode, 2, (what, p.stdout, p.stderr))
            self.assertIn(expect, p.stderr, what)
            self.assertNotIn("python -m mcl.chase", p.stdout)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])
        os.rename(py + ".orig", py)
        self.assertTrue(real_py is None or os.readlink(py) == real_py)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_failed_setup_then_submission_is_refused(self):
        venv = os.path.join(self.base, "fresh-venv")
        p = self.sh("bash code/measure-cost-law/slurm/setup.sh --no-install", MCL_VENV=venv, PYTHON=sys.executable)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertIn("NOT usable", p.stderr)
        self.assertFalse(os.path.exists(os.path.join(venv, ".mcl-verified")))
        self.assertTrue(os.path.isfile(os.path.join(venv, ".mcl-venv")))
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run", MCL_VENV=venv)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("has not been verified", p.stderr)
        self.assertNotIn("would run", p.stdout)
        p = self.sh("MCL_ROOT=%s bash code/measure-cost-law/slurm/chase.sbatch" % self.root, MCL_VENV=venv)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("has not been verified", p.stderr)
        self.assertNotIn("python -m mcl.chase", p.stdout)

    def test_sbatch_options_allowlist(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke",
                    MCL_SBATCH_ARGS="--account=proj_1 --qos=normal --reservation=res.a")
        self.assertEqual(p.returncode, 0, p.stderr)
        (call,) = self.sbatch_calls()
        self.assertTrue(call.startswith("--parsable --account=proj_1 --qos=normal --reservation=res.a --constraint=gpu"),
                        call)
        (m,) = self.manifests()
        with open(m) as f:
            self.assertIn("sbatch_options=--account=proj_1 --qos=normal --reservation=res.a", f.read())
        refused = ["--partition=part-a", "--constraint=a100", "--output=/tmp/x", "--export=ALL,X=1",
                   "--dependency=afterany:1", "--open-mode=truncate", "--gres=gpu:8", "--comment=abc",
                   "--account=a;b", "--account=$(id)", "--account", "-A proj", "--qos=a,b"]
        for opt in refused:
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", MCL_SBATCH_ARGS=opt)
            self.assertEqual(p.returncode, 2, (opt, p.stderr))
            self.assertIn("is not accepted", p.stderr, opt)
        self.assertEqual(len(self.sbatch_calls()), 1)
        self.assertEqual(len(self.manifests()), 1)

    def test_rejected_option_value_never_printed(self):
        for opt, name in (("--comment=SECRETVALUE42", "--comment"), ("--account=a;SECRETVALUE42", "--account"),
                          ("-A SECRETVALUE42", "-A"), ("--qos SECRETVALUE42", "--qos"), ("*", "not shown")):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", MCL_SBATCH_ARGS=opt)
            self.assertEqual(p.returncode, 2, (opt, p.stderr))
            self.assertIn(name, p.stderr, opt)
            self.assertNotIn("SECRETVALUE42", p.stdout + p.stderr, opt)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", MCL_PIN_SIZE="SECRETVALUE42")
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("SECRETVALUE42", p.stdout + p.stderr)
        self.assertEqual(self.sbatch_calls(), [])

    def test_unseparable_words_and_invalid_values_not_echoed(self):
        for opt in ("-ASECRET42", "SECRET42", "-xSECRET42", "--SECRET42=x;"):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", MCL_SBATCH_ARGS=opt)
            self.assertEqual(p.returncode, 2, (opt, p.stderr))
            self.assertIn("is not accepted", p.stderr, opt)
            self.assertNotIn("SECRET42", p.stdout + p.stderr, opt)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", MCL_SBATCH_ARGS="--comment=SECRET42")
        self.assertIn("option --comment is not accepted", p.stderr)
        self.assertNotIn("SECRET42", p.stdout + p.stderr)
        for args in ("-ASECRET42", "--fooSECRET42", "--bogus=SECRET42", "SECRET42",
                     "--host-size SECRET42", "--constraint SECRET42;", "--smoke-passed SECRET42",
                     "--only 'smoke SECRET42'"):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh " + args)
            self.assertEqual(p.returncode, 2, (args, p.stderr))
            self.assertNotIn("SECRET42", p.stdout + p.stderr, args)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --partition=SECRET42")
        self.assertIn("option --partition is not an option", p.stderr)
        self.assertNotIn("SECRET42", p.stdout + p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])
        with open(README) as f:
            text = f.read()
        self.assertNotIn("**name only**", text)

    def test_inherited_campaign_variables_do_not_reach_the_jobs(self):
        inherited = dict(MCL_HOST_SIZE="60GiB", MCL_ROOT="/elsewhere", MCL_CONSTRAINT="h200",
                         MCL_SMOKE_JOB="9", MCL_SOMETHING="x", MCL_MODULES="cuda/12.4", SLURM_CONF="/etc/slurm.conf")
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --host-size 32GiB", **inherited)
        self.assertEqual(p.returncode, 0, p.stderr)
        envs = self.sbatch_envs()
        self.assertEqual(len(envs), len(JOBS))
        for i, e in enumerate(envs):
            want = {"MCL_HOST_SIZE": "32GiB", "MCL_ROOT": os.path.realpath(self.root), "MCL_CONSTRAINT": "gpu",
                    "MCL_VENV": self.venv, "MCL_MODULES": "cuda/12.4", "SLURM_CONF": "/etc/slurm.conf",
                    "MCL_NUMA_NODE": "near"}
            if i > 0:
                want["MCL_SMOKE_JOB"] = "1001"
            self.assertEqual(e, want, i)
        (m,) = self.manifests()
        with open(m) as f:
            self.assertIn("# job environment: MCL_ROOT=%s MCL_VENV=%s MCL_CONSTRAINT=gpu MCL_HOST_SIZE=32GiB"
                          % (os.path.realpath(self.root), self.venv), f.read())

    def test_scheduler_input_variables_refused_by_name(self):
        for var in ("SBATCH_GPUS", "SBATCH_ERROR", "SBATCH_EXPORT", "SLURM_MEM_PER_NODE", "SBATCH_ACCOUNT"):
            for line in ("bash code/measure-cost-law/slurm/run_all.sh",
                         "bash code/measure-cost-law/slurm/run_all.sh --dry-run"):
                p = self.sh(line, **{var: "SECRETVALUE42"})
                self.assertEqual(p.returncode, 2, (var, p.stderr))
                self.assertIn(var, p.stderr)
                self.assertNotIn("SECRETVALUE42", p.stdout + p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])

    def test_lock_squeue_and_partial_submission(self):
        lock = os.path.join(self.exp, "slurm-logs", ".run_all.lock")
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(os.path.exists(lock))
        (m,) = self.manifests()
        with open(m) as f:
            text = f.read()
        self.assertIn("# planned: smoke\n", text)
        self.assertTrue(text.endswith("# submission: finished\n"), text)
        os.makedirs(lock)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("another run_all.sh is submitting", p.stderr)
        self.assertTrue(os.path.isdir(lock))
        os.rmdir(lock)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SQUEUE_FAIL="1")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("squeue failed", p.stderr)
        nosq = os.path.join(self.base, "bin-no-squeue")
        os.makedirs(nosq)
        for name in STUBS:
            if name != "squeue":
                shutil.copy(os.path.join(self.bin, name), nosq)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", PATH=nosq + os.pathsep + os.environ["PATH"])
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("squeue not found", p.stderr)
        self.assertFalse(os.path.exists(lock))
        self.assertEqual(len(self.sbatch_calls()), 1)
        self.assertEqual(len(self.manifests()), 1)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SBATCH_FAIL_AT="1004")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("PARTIAL submission", p.stderr)
        self.assertFalse(os.path.exists(lock))
        new = [x for x in self.manifests() if x != m][0]
        with open(new) as f:
            text = f.read()
        self.assertIn("# planned: smoke latency throughput detect_64 detect_128 chase cpu_route_64 cpu_route_128 "
                      "cpu_route_256", text)
        self.assertIn("job latency 1003", text)
        self.assertIn("# submission: FAILED at throughput", text)
        self.assertNotIn("# submission: finished", text)


    def test_free_form_program_options_refused(self):
        for var, val in (("MCL_ARGS", "--sizes 1GiB"), ("MCL_PIN_SIZE", "32GiB")):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", **{var: val})
            self.assertEqual(p.returncode, 2, (var, p.stderr))
            self.assertIn(var, p.stderr)
        self.assertEqual(self.sbatch_calls(), [])

    def test_no_second_campaign_while_one_is_queued(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SQUEUE="1004")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("and not in an end state: 1004", p.stderr)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run", FAKE_SQUEUE="1004")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("WARNING (dry run)", p.stderr)
        self.assertEqual(len(self.sbatch_calls()), len(JOBS))
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SQUEUE="77")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_queue_filter_variables_ignored(self):
        log = os.path.join(self.base, "squeue.log")
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE="1001 RUNNING",
                    SQUEUE_STATES="PENDING", SQUEUE_USERS="nobody", SQUEUE_PARTITION="other",
                    FAKE_SQUEUE_LOG=log)
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("and not in an end state: 1001", p.stderr)
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh", FAKE_SQUEUE="1001 RUNNING",
                    SQUEUE_STATES="PENDING", FAKE_SQUEUE_LOG=log)
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("not finished yet: 1001:RUNNING", p.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.exp, "bundles")))
        with open(log) as f:
            calls = f.read().splitlines()
        self.assertEqual(len(calls), 2)
        for c in calls:
            args, env = c.split(" | ")
            self.assertIn("-a", args.split())
            self.assertIn("--states=all", args.split())
            self.assertIn("-u %s" % subprocess.check_output(["id", "-un"], universal_newlines=True).strip(), args)
            self.assertEqual(env.strip(), "")
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE="1001 COMPLETED")
        self.assertEqual(p.returncode, 0, p.stderr)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE="1002 SOMETHING_NEW")
        self.assertEqual(p.returncode, 3, p.stderr)

    def test_no_job_accepted_is_collected_as_partial(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SBATCH_FAIL_AT="1001")
        self.assertEqual(p.returncode, 2, p.stderr)
        (m,) = self.manifests()
        self.assertIn("# submission: FAILED at smoke", self.read(m))
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("jobs: NONE (the manifest records that sbatch reported an error", p.stdout)
        self.assertIn("a job may still have been accepted", p.stdout)
        self.assertNotIn("rejected", p.stdout)
        self.assertIn("status: PARTIAL", p.stdout)
        (b,) = [os.path.join(self.exp, "bundles", x) for x in os.listdir(os.path.join(self.exp, "bundles"))]
        with tarfile.open(os.path.join(b, os.path.basename(b) + ".tar.gz")) as t:
            names = t.getnames()
        self.assertEqual(len(names), 2, names)
        self.assertTrue(any(os.path.basename(n) == os.path.basename(m) for n in names), names)
        self.assertTrue(any(n.endswith("/collect-report.txt") for n in names), names)

    def test_empty_successful_reply_is_not_an_sbatch_error(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SBATCH_EMPTY_AT="1001")
        self.assertEqual(p.returncode, 2, p.stderr)
        (m,) = self.manifests()
        self.assertIn("(sbatch returned no job id)", self.read(m))
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("jobs: NONE (no usable job ID was recorded", p.stdout)
        self.assertIn("a job may still have been accepted", p.stdout)
        self.assertNotIn("sbatch reported an error", p.stdout)
        self.assertIn("status: PARTIAL", p.stdout)

    def test_lost_reply_job_completing_blocks_the_retry(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh", FAKE_SBATCH_EMPTY_AT="1001")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(len(self.sbatch_calls()), 1)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE="1001 COMPLETING mcl-smoke")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("named mcl- (the campaign's job names), is COMPLETING: 1001", p.stderr)
        self.assertIn("do not cancel it on this evidence", p.stderr)
        self.assertIn("nothing submitted", p.stderr)
        self.assertEqual(len(self.sbatch_calls()), 1)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE="1001 COMPLETED")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_unrelated_completing_job_does_not_block_a_first_submission(self):
        for row in ("8888 COMPLETING other-job", "8888 COMPLETING", "8888 COMPLETING my mcl-x job"):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE=row)
            self.assertEqual(p.returncode, 0, (row, p.stderr))
            self.assertNotIn("cancel", p.stderr)
            self.assertNotIn("earlier submission", p.stderr)
            for m in self.manifests():
                os.remove(m)
        self.assertEqual(len(self.sbatch_calls()), 3)

    def test_first_submission_unrecorded_mcl_completing_job_refused_without_cancel_advice(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke",
                    FAKE_SQUEUE="8888 COMPLETING mcl-latency")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("named mcl- (the campaign's job names), is COMPLETING: 8888", p.stderr)
        self.assertNotIn("(or cancel them)", p.stderr)
        self.assertNotIn("earlier submission", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run", FAKE_SQUEUE="8888 COMPLETING mcl-chase\n77 RUNNING x")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("WARNING (dry run)", p.stderr)

    QH = "bash code/measure-cost-law/slurm/queue.sh"

    def squeue_log(self):
        p = os.path.join(self.base, "squeue-q.log")
        return p, (lambda: self.read(p) if os.path.exists(p) else "")

    def test_queue_helper_reaches_squeue_without_selectors(self):
        log, rd = self.squeue_log()
        shells = ["bash", "zsh"] if os.path.exists("/bin/zsh") else ["bash"]
        for shell in shells:
            for pre in ("", "readonly SLURM_CLUSTERS; "):
                with open(log, "w"):
                    pass
                line = "export SLURM_CLUSTERS=other; %s%s" % (pre, self.QH)
                e = dict(self.env, SQUEUE_STATES="PENDING", SQUEUE_FEDERATION="1",
                         FAKE_SQUEUE="1001 RUNNING mcl-smoke", FAKE_SQUEUE_LOG=log)
                p = subprocess.run([shell, "-c", line], cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   universal_newlines=True, env=e, timeout=60)
                self.assertEqual(p.returncode, 3, (shell, pre, p.stderr))
                self.assertIn("1001 RUNNING mcl-smoke", p.stdout)
                self.assertIn("jobs named mcl- that have not ended: 1001(RUNNING)", p.stdout)
                args, env = rd().rstrip("\n").split(" |", 1)
                self.assertIn("%i %T %j", args)
                self.assertEqual(env.strip(), "", (shell, pre))

    def test_queue_helper_verdict_line(self):
        for rows, rc in (("", 0), ("1001 COMPLETED mcl-smoke\n1002 CANCELLED mcl-chase", 0),
                         ("77 RUNNING other-job\n78 COMPLETING x", 0),
                         ("1001 COMPLETING mcl-smoke", 3), ("1001_4 PENDING mcl-x", 3),
                         ("1001 SOMETHING_NEW mcl-smoke", 3)):
            p = self.sh(self.QH, FAKE_SQUEUE=rows)
            self.assertEqual(p.returncode, rc, (rows, p.stdout, p.stderr))
            if rc == 0:
                self.assertIn("no job of yours named mcl- that has not ended", p.stdout)

    def test_queue_helper_fails_when_nothing_is_known(self):
        for kw, want in ((dict(FAKE_SCONTROL_FAIL="1"), "cannot establish"),
                         (dict(FAKE_SQUEUE_FAIL="1"), "squeue failed"),
                         (dict(FAKE_FEDERATION="fed1"), "reports a Slurm federation"),
                         (dict(FAKE_SCONTROL_FED_FAIL="1"), "not known whether this cluster is part of a Slurm federation"),
                         (dict(FAKE_FED_PARAMS="fed_display"), "fed_display")):
            p = self.sh(self.QH, FAKE_SQUEUE="1001 RUNNING mcl-smoke", **kw)
            self.assertEqual(p.returncode, 4, (kw, p.stdout, p.stderr))
            self.assertIn(want, p.stderr, kw)
            self.assertNotIn("1001", p.stdout, kw)
        for line in (self.QH + " --cluster x", self.QH + " --cancel 1001", self.QH + " --bogus"):
            p = self.sh(line)
            self.assertEqual(p.returncode, 2, (line, p.stderr))
        p = self.sh("PATH=/usr/bin:/bin " + self.QH)
        self.assertEqual(p.returncode, 4)

    def test_queue_helper_is_bound_to_the_manifests_cluster(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        (m,) = self.manifests()
        self.assertIn(" cluster=fakecluster ", self.read(m))
        for kw in (dict(FAKE_CLUSTER="other"), dict(FAKE_CLUSTER_IF_CONF="other", SLURM_CONF="/nonexistent/x.conf")):
            p = self.sh(self.QH, FAKE_SQUEUE="", **kw)
            self.assertEqual(p.returncode, 4, (kw, p.stdout, p.stderr))
            self.assertIn("was submitted to 'fakecluster'", p.stderr)
        p = self.sh(self.QH, FAKE_SQUEUE="")
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(m) as f:
            text = f.read()
        with open(m, "w") as f:
            f.write(text.replace(" cluster=fakecluster ", " cluster=unknown "))
        p = self.sh(self.QH, FAKE_SQUEUE="", FAKE_CLUSTER="other")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_no_scripted_cancellation(self):
        for name in sorted(os.listdir(SLURM_SRC)):
            with open(os.path.join(SLURM_SRC, name)) as f:
                code = "\n".join(l for l in f.read().splitlines() if not l.lstrip().startswith("#"))
            self.assertNotIn("scancel", code, name)
            self.assertNotIn("--cancel", code, name)
        text = self.read(README)
        self.assertNotIn("--cancel ID", text)
        self.assertNotIn("queue.sh --cluster", text)
        self.assertNotIn("(unset $(compgen", text)
        self.assertIn("The scripts never cancel a job.", text)

    def test_submission_needs_a_named_single_cluster(self):
        for kw, want in ((dict(FAKE_SCONTROL_FAIL="1"), "cannot establish the cluster's name"),
                         (dict(FAKE_FEDERATION="fed1"), "reports a Slurm federation"),
                         (dict(FAKE_SCONTROL_FED_FAIL="1"), "not known whether"),
                         (dict(FAKE_FED_PARAMS="fed_display,other"), "fed_display")):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", **kw)
            self.assertEqual(p.returncode, 2, (kw, p.stderr))
            self.assertIn(want, p.stderr, kw)
            self.assertIn("nothing submitted", p.stderr)
            self.assertEqual(self.sbatch_calls(), [], kw)
            self.assertEqual(self.manifests(), [], kw)
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke --dry-run", **kw)
            self.assertEqual(p.returncode, 0, (kw, p.stderr))
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        p = self.sh(self.QH, FAKE_SQUEUE="1001 RUNNING mcl-smoke")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("# cluster fakecluster", p.stdout)

    def test_silent_federation_failure_refuses_submission(self):
        for kw in (dict(FAKE_SCONTROL_FED_SILENT="1", FAKE_SACCTMGR_RC="1", FAKE_SACCTMGR_OUT="none"),
                   dict(FAKE_SCONTROL_FED_SILENT="1", FAKE_SACCTMGR_FED="fed1"),
                   dict(FAKE_SACCTMGR_OUT="none"),
                   dict(FAKE_SACCTMGR_OUT="fakecluster|\\nfakecluster|")):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", **kw)
            self.assertEqual(p.returncode, 2, (kw, p.stderr))
            self.assertIn("is not established", p.stderr, kw)
            self.assertIn("nothing submitted", p.stderr)
            self.assertEqual(self.sbatch_calls(), [], kw)
            self.assertEqual(self.manifests(), [], kw)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SCONTROL_FED_SILENT="1")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_silent_federation_failure_declines_the_recovery_listing(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        p = self.sh(self.QH, FAKE_SQUEUE="1001 RUNNING mcl-smoke", FAKE_SCONTROL_FED_SILENT="1",
                    FAKE_SACCTMGR_RC="1", FAKE_SACCTMGR_OUT="none")
        self.assertEqual(p.returncode, 4, (p.stdout, p.stderr))
        self.assertIn("is not established", p.stderr)
        self.assertNotIn("1001", p.stdout)
        self.assertIn("ask the cluster's administrators", p.stderr)

    def test_literal_unknown_name_is_refused_before_submitting(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_CLUSTER="unknown")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("the literal 'unknown'", p.stderr)
        self.assertIn("nothing submitted", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])
        p = self.sh(self.QH, FAKE_SQUEUE="", FAKE_CLUSTER="other")
        self.assertNotIn("cluster=unknown", p.stdout + p.stderr)

    def test_reused_id_of_a_recorded_job_is_refused_without_naming_or_cancelling_it(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        (m,) = self.manifests()
        self.assertIn("job smoke 1001", self.read(m))
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE="1001 COMPLETING other-job")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertNotIn("cancel them if you mean to", p.stderr)
        self.assertNotIn("or cancel", p.stderr)
        self.assertNotIn("recorded in an earlier manifest are still", p.stderr)
        self.assertIn("may be another job", p.stderr)
        self.assertIn("do not cancel it on this evidence", p.stderr)

    def test_refusals_state_the_same_stopping_condition_as_the_readme(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke")
        self.assertEqual(p.returncode, 0, p.stderr)
        for row in ("1001 RUNNING mcl-smoke", "8888 COMPLETING mcl-foreign"):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", FAKE_SQUEUE=row)
            self.assertEqual(p.returncode, 3, (row, p.stderr))
            self.assertIn("`bash code/measure-cost-law/slurm/queue.sh`", p.stderr)
            self.assertIn("a successful `bash", p.stderr)
            self.assertIn("absent or in an end state", p.stderr)
            self.assertIn("COMPLETING is not an end state", p.stderr)
            self.assertNotIn("until squeue shows them in an end state", p.stderr)
        text = self.read(README)
        self.assertIn("absent or in an end state", text)

    def test_refusal_rule_is_stated_precisely_in_source_and_readme(self):
        for path in (os.path.join(helpers.CODE_DIR, "slurm", "run_all.sh"), README):
            text = self.read(path)
            self.assertIn("(a) a job whose ID is listed in a manifest, whatever its name, is in squeue in a state that is not an end state", text, path)
            self.assertIn("(b) a job whose ID no manifest lists, whose name starts with mcl-, is COMPLETING", text, path)
            self.assertIn("no other state of such a job is checked", text, path)
            self.assertIn("the overlap check refuses (exit 3) when", text, path)
            self.assertIn("exits 3 when the smoke gate of", text, path)
        self.assertNotIn("When `run_all.sh` refuses (exit 3), exactly", self.read(README))
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only chase --smoke-passed 9999')
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("GATE CLOSED", p.stderr)

    def test_no_job_id_recorded_is_not_no_job_accepted(self):
        bindir = os.path.join(self.base, "tee-bin")
        os.makedirs(bindir)
        tee = os.path.join(bindir, "tee")
        with open(tee, "w") as f:
            f.write("#!/bin/bash\nexit 1\n")
        os.chmod(tee, 0o755)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke",
                    PATH=bindir + ":" + self.env["PATH"])
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(len(self.sbatch_calls()), 1)
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh", FAKE_SQUEUE="1001 RUNNING")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("jobs: NONE (no usable job ID was recorded", p.stdout)
        self.assertNotIn("no job was accepted", p.stdout)
        self.assertNotIn("nothing ran", p.stdout)
        self.assertIn("status: PARTIAL", p.stdout)

    def test_multiline_sbatch_options_refused(self):
        for val in ("--account=SECRETVALUE42\n--reservation=r2", "--account=a\n--partition=SECRETVALUE42",
                    "--account=a\n"):
            p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke", MCL_SBATCH_ARGS=val)
            self.assertEqual(p.returncode, 2, (val, p.stderr))
            self.assertIn("MCL_SBATCH_ARGS contains a newline", p.stderr)
            self.assertNotIn("SECRETVALUE42", p.stdout + p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])

    def test_dry_run_submits_nothing(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("would run: sbatch", p.stdout)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])

    def test_manifests_never_overwritten(self):
        for _ in range(3):
            p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only smoke')
            self.assertEqual(p.returncode, 0, p.stderr)
        ms = self.manifests()
        self.assertEqual(len(ms), 3)
        ids = set()
        for m in ms:
            with open(m) as f:
                ids.update(l.split()[2] for l in f if l.startswith("job "))
        self.assertEqual(ids, {"1001", "1002", "1003"})

    def test_smoke_passed_needs_a_passing_bound_report(self):
        line = 'bash code/measure-cost-law/slurm/run_all.sh --only "chase detect" --smoke-passed 555'
        p = self.sh(line + " --host-size 64KiB")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("GATE CLOSED", p.stderr)
        os.makedirs(os.path.join(self.exp, "selfcheck-x-j555-smoke"))
        with open(os.path.join(self.exp, "smoke-report-j555.json"), "w") as f:
            json.dump({"fatal": False, "verdict": "PASS", "runs": ["selfcheck-x-j555-smoke"]}, f)
        p = self.sh(line + " --host-size 64KiB")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        os.rename(os.path.join(self.exp, "selfcheck-x-j555-smoke"), os.path.join(self.base, "moved"))
        os.rename(os.path.join(self.exp, "smoke-report-j555.json"), os.path.join(self.base, "moved.json"))
        self.smoke_evidence("555")
        p = self.sh(line)
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("host size", p.stderr)
        p = self.sh(line + " --host-size 64KiB", FAKE_CLUSTER="other")
        self.assertEqual(p.returncode, 3, p.stderr)
        p = self.sh(line + " --host-size 64KiB --constraint h200", FAKE_SINFO="gpu,h200")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        p = self.sh(line + " --host-size 64KiB")
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.sbatch_calls()
        self.assertEqual([c.rsplit("/", 1)[1] for c in calls], ["detect_64.sbatch", "detect_128.sbatch",
                                                                 "chase.sbatch"])
        self.assertNotIn("--dependency", calls[0])
        self.assertIn("--dependency=afterany:1001", calls[1])
        self.assertIn("--dependency=afterany:1002", calls[2])
        self.assertTrue(all(e["MCL_SMOKE_JOB"] == "555" and e["MCL_HOST_SIZE"] == "64KiB"
                            for e in self.sbatch_envs()))
        (m,) = self.manifests()
        with open(m) as f:
            self.assertIn("gate: GATE OPEN: smoke job 555 passed and binds this submission", f.read())


class TestReadmeClaims(unittest.TestCase):
    def text(self):
        with open(README) as f:
            return f.read()

    def test_rates_per_second_formula(self):
        t = self.text()
        self.assertIn("1000·k/median(device_service_ms)", t)
        self.assertIn("1000·k/median(host_response_ms)", t)
        self.assertNotIn("rate k/device_service_ms", t)
        self.assertNotIn("rate k/host_response_ms", t)
        with open(os.path.join(helpers.CODE_DIR, "mcl", "chase.py")) as f:
            self.assertIn('k / (d["median"] / 1e3)', f.read())


class TestJobImports(SlurmTestBase):
    PROBE = """#!/bin/bash
source "$MCL_ROOT/code/measure-cost-law/slurm/common.sh"
echo "PROBE-REACHED"
mcl_finish
"""

    def site(self, venv=None):
        venv = venv or self.venv
        (lib,) = [x for x in os.listdir(os.path.join(venv, "lib")) if x.startswith("python")]
        return os.path.join(venv, "lib", lib, "site-packages")

    def package(self, where, module, version, dist=None, dist_version=None):
        os.makedirs(os.path.join(where, module), exist_ok=True)
        with open(os.path.join(where, module, "__init__.py"), "w") as f:
            f.write("__version__ = %r\n" % version)
        if dist:
            d = os.path.join(where, "%s-%s.dist-info" % (dist.replace("-", "_"), dist_version or version))
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "METADATA"), "w") as f:
                f.write("Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (dist, dist_version or version))

    def pinned_venv(self, numpy_dist="1.26.4"):
        site = self.site()
        self.package(site, "numpy", "1.26.4", "numpy", numpy_dist)
        self.package(site, "cupy", "13.3.0", "cupy-cuda12x")
        with open(os.path.join(site, "cupy", "__init__.py"), "a") as f:
            f.write("class cuda(object):\n    class nvrtc(object):\n"
                    "        getVersion = staticmethod(lambda: (12, 6))\n")
        self.package(site, "pynvml", "12.560.30", "nvidia-ml-py")
        import test_nvrtc
        test_nvrtc.install_nvrtc_standin(site)

    def probe(self, **env):
        path = os.path.join(self.base, "probe.sbatch")
        with open(path, "w") as f:
            f.write(self.PROBE)
        return self.sh("MCL_ROOT=%s bash %s" % (self.root, path), **env)

    def test_inherited_python_path_cannot_select_other_packages(self):
        self.pinned_venv()
        shadow = os.path.join(self.base, "shadow")
        self.package(shadow, "numpy", "9.9.9", "numpy")
        self.package(shadow, "cupy", "9.9.9", "cupy-cuda12x")
        hostile = dict(PYTHONPATH=shadow, PYTHONUSERBASE=shadow, PYTHONSTARTUP="/nonexistent",
                       PYTHONHOME="/nonexistent-home")
        p = self.probe(**hostile)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertIn("dependencies: OK", p.stdout)
        self.assertIn("PROBE-REACHED", p.stdout)
        self.assertNotIn("9.9.9", p.stdout)
        rec = json.loads(p.stdout.split("(pinned packages, as imported here)\n", 1)[1].split("\ndependencies:")[0])
        self.assertTrue(rec["ok"])
        self.assertTrue(rec["no_user_site"])
        self.assertTrue(rec["packages"]["numpy"]["module_file"].startswith(os.path.realpath(self.venv))
                        or rec["packages"]["numpy"]["module_file"].startswith(self.venv))
        q = subprocess.run([os.path.join(self.venv, "bin", "python"), "-m", "mcl.deps"], cwd=self.code,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(self.env, PYTHONPATH=shadow + os.pathsep + self.code))
        self.assertEqual(q.returncode, 6, q.stdout + q.stderr)
        self.assertIn("numpy: distribution version 9.9.9, pinned 1.26.4", q.stderr)
        self.assertIn("outside the environment", q.stderr)

    def test_version_mismatch_or_missing_package_stops_the_job(self):
        self.pinned_venv(numpy_dist="1.26.3")
        p = self.probe()
        self.assertEqual(p.returncode, 6, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("numpy: distribution version 1.26.3, pinned 1.26.4", p.stderr)
        self.assertIn("nothing measured", p.stderr)
        self.assertNotIn("PROBE-REACHED", p.stdout)
        shutil.rmtree(os.path.join(self.site(), "cupy"))
        p = self.probe()
        self.assertEqual(p.returncode, 6)
        self.assertIn("cupy-cuda12x: import cupy failed", p.stderr)
        self.assertNotIn("PROBE-REACHED", p.stdout)

    def test_cpu_job_checks_gpu_packages_without_importing_them(self):
        self.pinned_venv()
        with open(os.path.join(self.site(), "cupy", "__init__.py"), "w") as f:
            f.write("raise ImportError('libcuda.so.1: cannot open shared object file (no device)')\n")
        p = self.probe()
        self.assertEqual(p.returncode, 6, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("import cupy failed", p.stderr)
        path = os.path.join(self.base, "probe-nogpu.sbatch")
        with open(path, "w") as f:
            f.write(self.PROBE.replace("#!/bin/bash\n", "#!/bin/bash\nMCL_DEPS_NO_GPU=1\n"))
        p = self.sh("MCL_ROOT=%s bash %s" % (self.root, path))
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertIn("python -m mcl.deps --no-gpu (pinned packages", p.stdout)
        self.assertIn("GPU packages located, not imported", p.stdout)
        self.assertIn("PROBE-REACHED", p.stdout)
        rec = json.loads(p.stdout.split("(pinned packages, as imported here)\n", 1)[1].split("\ndependencies:")[0])
        self.assertIs(rec["packages"]["cupy-cuda12x"]["imported"], False)
        self.assertTrue(rec["no_gpu"])
        self.package(self.site(), "pynvml", "12.560.30", "nvidia-ml-py", "12.0.0")
        shutil.rmtree(os.path.join(self.site(), "nvidia_ml_py-12.560.30.dist-info"))
        p = self.sh("MCL_ROOT=%s bash %s" % (self.root, path))
        self.assertEqual(p.returncode, 6, p.stdout[-2000:])
        self.assertIn("nvidia-ml-py: distribution version 12.0.0, pinned 12.560.30", p.stderr)
        shutil.rmtree(os.path.join(self.site(), "cupy"))
        p = self.sh("MCL_ROOT=%s bash %s" % (self.root, path))
        self.assertEqual(p.returncode, 6)
        self.assertIn("cupy-cuda12x: module cupy cannot be located", p.stderr)
        shadow = os.path.join(self.base, "shadow")
        self.package(shadow, "cupy", "13.3.0", "cupy-cuda12x")
        self.package(self.site(), "pynvml", "12.560.30", "nvidia-ml-py")
        shutil.rmtree(os.path.join(self.site(), "nvidia_ml_py-12.0.0.dist-info"))
        q = subprocess.run([os.path.join(self.venv, "bin", "python"), "-m", "mcl.deps", "--no-gpu"], cwd=self.code,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=dict(self.env, PYTHONPATH=shadow + os.pathsep + self.code))
        self.assertEqual(q.returncode, 6, q.stdout + q.stderr)
        self.assertIn("cupy-cuda12x: module cupy located at %s" % os.path.join(shadow, "cupy", "__init__.py"),
                      q.stderr)


class TestCollect(SlurmTestBase):
    def _submit_and_fake_runs(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        made = {"1001": ["selfcheck-T-h-j1001-smoke", "chase-T-h-j1001-smoke"],
                "1002": ["chase-T-h-j1002", "chase-T-h-j1002-2", "chase-T-h-j1002-3"]}
        for job, runs in made.items():
            for r in runs:
                os.makedirs(os.path.join(self.exp, r))
                with open(os.path.join(self.exp, r, "meta.json"), "w") as f:
                    json.dump({"host": {"env": {"SLURM_JOB_ID": job, "SLURM_CLUSTER_NAME": "fakecluster"}}}, f)
        os.makedirs(os.path.join(self.exp, "chase-T-h-j999"))
        os.makedirs(os.path.join(self.exp, "chase-T-h-j10021"))
        os.makedirs(os.path.join(self.exp, "slurm-logs"), exist_ok=True)
        with open(os.path.join(self.exp, "slurm-logs", "mcl-smoke-1001.out"), "w") as f:
            f.write("log\n")
        with open(os.path.join(self.exp, "smoke-report-j1001.json"), "w") as f:
            json.dump({"job": "1001", "binding": {"cluster": "fakecluster"}}, f)

    def bundles(self):
        d = os.path.join(self.exp, "bundles")
        return sorted(os.path.join(d, x) for x in os.listdir(d)) if os.path.isdir(d) else []

    def report_of(self, bundle):
        with open(os.path.join(bundle, "collect-report.txt")) as f:
            return f.read()

    def test_refuses_while_jobs_queued(self):
        self._submit_and_fake_runs()
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh", FAKE_SQUEUE="1006 PENDING")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertEqual(self.bundles(), [])

    def test_packs_only_this_submission_and_never_overwrites(self):
        self._submit_and_fake_runs()
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh", FAKE_SQUEUE="77 RUNNING")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("status: INCOMPLETE", p.stdout)
        (b1,) = self.bundles()
        name = os.path.basename(b1)
        archive = os.path.join(b1, name + ".tar.gz")
        with open(archive, "rb") as f:
            digest1 = hashlib.sha256(f.read()).hexdigest()
        with open(archive + ".sha256") as f:
            self.assertIn(digest1, f.read())
        with tarfile.open(archive) as t:
            names = t.getnames()
        prefix = "experiments/measure-cost-law/"
        self.assertIn(prefix + "chase-T-h-j1002-3", names)
        self.assertIn(prefix + "selfcheck-T-h-j1001-smoke/meta.json", names)
        self.assertIn(prefix + "slurm-logs/mcl-smoke-1001.out", names)
        self.assertIn(prefix + "smoke-report-j1001.json", names)
        self.assertIn(prefix + "bundles/%s/collect-report.txt" % name, names)
        self.assertTrue(any(n.startswith(prefix + "slurm-logs/submitted-") for n in names))
        self.assertFalse(any("j999" in n or "j10021" in n for n in names), names)
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(self.bundles()), 2)
        with open(archive, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), digest1)

    def test_completed_jobs_with_empty_directories_are_not_complete_results(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only smoke')
        self.assertEqual(p.returncode, 0, p.stderr)
        for prog in ("selfcheck", "pinprobe", "chase", "latency", "throughput", "cpu_route", "detect"):
            os.makedirs(os.path.join(self.exp, "%s-T-h-j1001-smoke" % prog))
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("jobs: ALL COMPLETED (1 jobs)", p.stdout)
        self.assertIn("results: INCOMPLETE", p.stdout)
        self.assertIn("status: INCOMPLETE", p.stdout)
        self.assertIn("no readable meta.json", p.stdout)
        self.assertIn("PROBLEM smoke report of job 1001: no smoke report", p.stdout)

    def test_complete_only_with_complete_evidence(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only smoke --host-size 64KiB')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.smoke_evidence("1001")
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("results: COMPLETE", p.stdout)
        self.assertIn("status: COMPLETE", p.stdout)
        self.assertIn("OK smoke report of job 1001", p.stdout)
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh", FAKE_SACCT_STATE="FAILED")
        self.assertIn("jobs: NOT ALL COMPLETED: smoke/1001:FAILED", p.stdout)
        self.assertIn("status: INCOMPLETE", p.stdout)
        d = [x for x in os.listdir(self.exp) if x.startswith("cpu_route-")][0]
        mp = os.path.join(self.exp, d, "meta.json")
        with open(mp) as f:
            meta = json.load(f)
        del meta["checks_ok"]
        with open(mp, "w") as f:
            json.dump(meta, f)
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertIn("results: INCOMPLETE: smoke/1001", p.stdout)
        self.assertIn("PROBLEM cpu_route: no complete run directory (1 found)", p.stdout)
        b = self.bundles()[-1]
        with tarfile.open(os.path.join(b, os.path.basename(b) + ".tar.gz")) as t:
            self.assertIn("experiments/measure-cost-law/%s/meta.json" % d, t.getnames())

    def test_withheld_raw_file_or_rows_are_incomplete(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only smoke --host-size 64KiB')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.smoke_evidence("1001")
        lat = [x for x in os.listdir(self.exp) if x.startswith("latency-")][0]
        os.rename(os.path.join(self.exp, lat, "launches.csv"), os.path.join(self.base, "launches.csv"))
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("launches.csv missing", p.stdout)
        self.assertIn("PROBLEM latency: no complete run directory", p.stdout)
        self.assertIn("results: INCOMPLETE", p.stdout)
        self.assertIn("status: INCOMPLETE", p.stdout)
        os.rename(os.path.join(self.base, "launches.csv"), os.path.join(self.exp, lat, "launches.csv"))
        cpu = [x for x in os.listdir(self.exp) if x.startswith("cpu_route-")][0]
        path = os.path.join(self.exp, cpu, "results.csv")
        with open(path, "rb") as f:
            lines = f.read().splitlines(True)
        with open(path, "wb") as f:
            f.writelines(lines[:-1])
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertIn("results.csv differs from what the run recorded", p.stdout)
        self.assertIn("status: INCOMPLETE", p.stdout)
        with open(path, "wb") as f:
            f.writelines(lines)
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertIn("status: COMPLETE", p.stdout)

    def chase_run(self, job, line_bytes, smoke=None):
        env = dict(os.environ, PYTHONPATH=gp.FAKE + os.pathsep + self.code, SLURM_JOB_ID=job)
        env.pop("MCL_SMOKE_JOB", None)
        if smoke:
            env.update(MCL_SMOKE_JOB=smoke, SLURM_CLUSTER_NAME="fakecluster", MCL_CONSTRAINT="gpu",
                       MCL_HOST_SIZE="64KiB")
        p = subprocess.run([helpers.gpu_python(), "-m"] + gp.SMALL_CHASE + ["--line-bytes", str(line_bytes), "--reps", "40",
                                                                       "--out-root", self.exp],
                           cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, env=env, timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])

    def test_each_variant_needs_its_own_complete_run(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --host-size 64KiB")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.smoke_evidence("1001")
        for _ in range(3):
            self.chase_run("1006", 64, smoke="1001")
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertIn("OK chase line_bytes=64", p.stdout)
        self.assertIn("PROBLEM chase line_bytes=128: no complete run directory (0 found)", p.stdout)
        self.assertIn("PROBLEM chase line_bytes=256", p.stdout)
        self.chase_run("1006", 128, smoke="1001")
        self.chase_run("1006", 256, smoke="1001")
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertIn("OK chase line_bytes=128", p.stdout)
        self.assertIn("OK chase line_bytes=256", p.stdout)
        self.assertNotIn("chase/1006", p.stdout.split("results:")[1].splitlines()[0])

    def test_partial_submission_is_never_complete(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only "smoke chase" --host-size 64KiB',
                    FAKE_SBATCH_FAIL_AT="1002")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.smoke_evidence("1001")
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("submission: PARTIAL", p.stdout)
        self.assertIn("results: COMPLETE", p.stdout)
        self.assertIn("status: PARTIAL", p.stdout)
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only smoke --host-size 64KiB')
        self.assertEqual(p.returncode, 0, p.stderr)
        (m,) = [x for x in self.manifests() if "job smoke 1002" in self.read(x)]
        self.smoke_evidence("1002")
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh %s" % m)
        self.assertIn("status: COMPLETE", p.stdout)
        with open(m) as f:
            text = f.read()
        with open(m, "w") as f:
            f.write(text.replace("# submission: finished\n", ""))
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh %s" % m)
        self.assertIn("status: PARTIAL", p.stdout)
        self.assertNotIn("status: COMPLETE", p.stdout)

    def test_lists_manifests_not_collected_yet(self):
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only smoke')
        self.assertEqual(p.returncode, 0, p.stderr)
        p = self.sh('bash code/measure-cost-law/slurm/run_all.sh --only smoke')
        self.assertEqual(p.returncode, 0, p.stderr)
        first, second = self.manifests()
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh %s" % second)
        self.assertEqual(p.returncode, 0, p.stderr)
        rel_first = os.path.relpath(first, self.root)
        self.assertIn("collect.sh %s" % rel_first, p.stdout)
        p = self.sh("bash code/measure-cost-law/slurm/collect.sh %s" % first)
        self.assertNotIn("not been collected", p.stdout)


def base_python():
    if sys.prefix == sys.base_prefix:
        return sys.executable
    for cand in (getattr(sys, "_base_executable", None),
                 os.path.join(sys.base_prefix, "bin", "python%d.%d" % sys.version_info[:2]),
                 os.path.join(sys.base_prefix, "bin", "python3")):
        if cand and os.path.isfile(cand):
            p = subprocess.run([cand, "-I", "-"], input="import sys; print(sys.prefix == sys.base_prefix)",
                               stdout=subprocess.PIPE, universal_newlines=True)
            if p.stdout.strip() == "True":
                return cand
    raise unittest.SkipTest("no base interpreter found for %s" % sys.executable)


class TestSetup(SlurmTestBase):
    def setup_sh(self, venv, *args, python=None):
        env = {"MCL_VENV": venv}
        if python:
            env["PYTHON"] = python
        return self.sh("bash code/measure-cost-law/slurm/setup.sh " + " ".join(args), **env)

    def test_refuses_paths_that_are_not_its_venv_and_leaves_them_untouched(self):
        base = os.path.dirname(self.root)
        cases = {}
        d = os.path.join(base, "not-a-venv")
        os.makedirs(os.path.join(d, "bin"))
        with open(os.path.join(d, "bin", "python"), "w") as f:
            f.write('#!/bin/sh\nexec "%s" "$@"\n' % sys.executable)
        os.chmod(os.path.join(d, "bin", "python"), 0o755)
        with open(os.path.join(d, "precious.txt"), "w") as f:
            f.write("keep me\n")
        cases["dir-with-python"] = d
        d = os.path.join(base, "other-venv")
        os.makedirs(os.path.join(d, "bin"))
        with open(os.path.join(d, "pyvenv.cfg"), "w") as f:
            f.write("home = /usr/bin\n")
        cases["foreign-venv"] = d
        d = os.path.join(base, "a-file")
        with open(d, "w") as f:
            f.write("x\n")
        cases["file"] = d
        d = os.path.join(base, "a-link")
        os.symlink(cases["dir-with-python"], d)
        cases["symlink"] = d
        d = os.path.join(base, "fake-marked")
        os.makedirs(os.path.join(d, "bin"))
        with open(os.path.join(d, "pyvenv.cfg"), "w") as f:
            f.write("home = /nowhere\n")
        with open(os.path.join(d, ".mcl-venv"), "w") as f:
            f.write("forged\n")
        with open(os.path.join(d, "bin", "python"), "w") as f:
            f.write('#!/bin/sh\nexec "%s" "$@"\n' % sys.executable)
        os.chmod(os.path.join(d, "bin", "python"), 0o755)
        cases["marked-but-not-a-venv"] = d

        def snap(path):
            if os.path.islink(path):
                return ("link", os.readlink(path), tree_digest(os.path.realpath(path)))
            if os.path.isdir(path):
                return tree_digest(path)
            with open(path, "rb") as f:
                return f.read()

        for what, path in cases.items():
            before = snap(path)
            p = self.setup_sh(path)
            self.assertEqual(p.returncode, 2, (what, p.stdout, p.stderr))
            self.assertIn("REFUSED", p.stderr, what)
            self.assertNotIn("pip", p.stdout.lower(), what)
            self.assertEqual(before, snap(path), what)
        p = self.setup_sh("relative/venv")
        self.assertEqual(p.returncode, 2)
        self.assertFalse(os.path.exists(os.path.join(self.root, "relative")))

    def test_stamp_only_after_successful_verification(self):
        venv = os.path.join(self.base, "fresh-venv")
        stamp = os.path.join(venv, ".mcl-verified")
        p = self.setup_sh(venv, "--no-install", python=sys.executable)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertIn("created the environment", p.stdout)
        self.assertIn("VERIFICATION FAILED", p.stdout)
        self.assertFalse(os.path.exists(stamp))
        before = tree_digest(venv)
        p = self.setup_sh(venv, "--no-install", python=sys.executable)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertIn("reusing the environment", p.stdout)
        self.assertEqual(before, tree_digest(venv))
        site = subprocess.run([os.path.join(venv, "bin", "python"), "-I", "-"],
                              input="import sysconfig; print(sysconfig.get_paths()['purelib'])",
                              stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
        import test_nvrtc
        test_nvrtc.install_package_standins(site)
        test_nvrtc.install_nvrtc_standin(site)
        p = self.setup_sh(venv, "--no-install", python=sys.executable)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("setup done", p.stdout)
        with open(stamp) as f:
            text = f.read()
        self.assertIn("requirements_sha256=%s" % sha256(os.path.join(self.code, "requirements.txt")), text)
        self.assertIn("venv=%s" % os.path.realpath(venv), text)
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run", MCL_VENV=venv)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("would run: sbatch", p.stdout)
        os.remove(os.path.join(site, "cupy", "__init__.py"))
        shutil.rmtree(os.path.join(site, "cupy"))
        p = self.setup_sh(venv, "--no-install", python=sys.executable)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertFalse(os.path.exists(stamp))
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --dry-run", MCL_VENV=venv)
        self.assertEqual(p.returncode, 2, p.stderr)

    def test_freeze_record_gets_a_new_name(self):
        with open(os.path.join(SLURM_SRC, "setup.sh")) as f:
            text = f.read()
        self.assertIn('FREEZE="$(mktemp "$VENV/mcl-pip-freeze-', text)
        self.assertNotRegex(text, r'FREEZE="\$VENV/mcl-pip-freeze-\$\(date[^)]*\)\.txt"')


if __name__ == "__main__":
    unittest.main()
