import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import helpers

NET = os.path.join(helpers.CODE_DIR, "net")
sys.path.insert(0, NET)
import netlib as nl

FAKE_SBATCH = r"""#!/bin/bash
# stub sbatch: logs "sbatch <args>" one per line (blank separated), prints a job id; FAKE_FAIL_ON=k fails call k;
# FAKE_RUN=1 also runs the job script in the background with its --export variables (pid in $FAKE_DIR/pids)
n=$(( $(cat "$FAKE_DIR/counter" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$FAKE_DIR/counter"
echo "sbatch $*" >> "$FAKE_DIR/calls"
if [ "${FAKE_FAIL_ON:-0}" = "$n" ]; then echo "sbatch: error: Invalid feature specification" >&2; exit 1; fi
if [ "${FAKE_RUN:-0}" = 1 ]; then
    script=""; for a in "$@"; do
        case "$a" in --export=*) IFS=, read -r -a kv <<< "${a#--export=}"; for p in "${kv[@]}"; do
            case "$p" in *=*) export "$p" ;; esac; done ;;
        esac; script="$a"; done
    export NET_BIND=127.0.0.1 NET_ADVERTISE=127.0.0.1
    bash "$script" > "$FAKE_DIR/job$n.out" 2>&1 &
    echo $! >> "$FAKE_DIR/pids"
fi
echo "$((1000 + n))"
"""

FAKE_SCANCEL = r"""#!/bin/bash
echo "scancel $*" >> "$FAKE_DIR/calls"
# FAKE_SCANCEL_FAIL=1: the cancellation fails
if [ "${FAKE_SCANCEL_FAIL:-0}" = 1 ]; then echo "scancel: error: Zero Bytes were transmitted or received" >&2; exit 1; fi
"""

FAKE_SQUEUE = r"""#!/bin/bash
echo "squeue $*" >> "$FAKE_DIR/squeue.log"
if [ "${FAKE_SQUEUE_FAIL:-0}" = 1 ]; then echo "squeue: error: Unable to contact slurm controller" >&2; exit 1; fi
[ -z "${FAKE_SQUEUE_STATE:-}" ] || echo "$FAKE_SQUEUE_STATE"
exit 0
"""


class RunBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="net-run-", dir=os.environ.get("MCL_TEST_TMP") or None)
        self.fake = os.path.join(self.tmp, "fake")
        os.makedirs(os.path.join(self.fake, "bin"))
        for name, text in (("sbatch", FAKE_SBATCH), ("scancel", FAKE_SCANCEL), ("squeue", FAKE_SQUEUE)):
            p = os.path.join(self.fake, "bin", name)
            with open(p, "w") as f:
                f.write(text)
            os.chmod(p, 0o755)
        self.run_dir = os.path.join(self.tmp, "run")
        env = dict(os.environ)
        for k in list(env):
            if k.startswith(("SBATCH_", "SLURM_", "NET_", "MCL_", "PYTHON")):
                del env[k]
        env.update(PATH=os.path.join(self.fake, "bin") + os.pathsep + env["PATH"], FAKE_DIR=self.fake,
                   PYTHONDONTWRITEBYTECODE="1", NET_PYTHON=sys.executable)
        env.update(MCL_GPU_FEATURE="accel", MCL_AUDITOR_FEATURES="cpu-a cpu-b", MCL_AUDITOR_PARTITIONS="part-a part-b",
                 MCL_EXCLUDE_NODES="auditor-node-9", MCL_REFUSED_NODES="auditor-node-9")
        self.env = env
        self.children = []

    def tearDown(self):
        pids = os.path.join(self.fake, "pids")
        if os.path.exists(pids):
            with open(pids) as f:
                for line in f:
                    try:
                        os.kill(int(line), signal.SIGTERM)
                    except OSError:
                        pass
        for c in self.children:
            if c.poll() is None:
                c.kill()
                c.wait()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_sh(self, args, env=None, timeout=60):
        e = dict(self.env)
        e.update(env or {})
        r = subprocess.run(["bash", os.path.join(NET, "run.sh")] + args, env=e, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)
        return r

    def calls(self):
        p = os.path.join(self.fake, "calls")
        if not os.path.exists(p):
            return []
        with open(p) as f:
            return [l.split() for l in f.read().splitlines()]


class TestWrapperCommandLines(RunBase):
    def test_cluster_two_jobs_no_dependency(self):
        r = self.run_sh(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir, "--n", "50",
                         "--seed", "9", "--mean-gap-ms", "5"], env={"MCL_SBATCH_ARGS": "--reservation=RES_X"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        echo, aud = calls
        self.assertEqual(echo[0], "sbatch")
        self.assertIn("--parsable", echo)
        self.assertIn("--constraint=accel", echo)
        self.assertIn("--reservation=RES_X", echo)
        self.assertIn("--exclude=auditor-node-9", echo)
        self.assertIn("--job-name=net-echo", echo)
        self.assertTrue(echo[-1].endswith("net/echo.sbatch"))
        self.assertIn("--partition=part-a", aud)
        self.assertIn("--constraint=cpu-a", aud)
        self.assertIn("--exclude=auditor-node-9", aud)
        self.assertIn("--job-name=net-auditor", aud)
        self.assertTrue(aud[-1].endswith("net/auditor.sbatch"))
        for c in calls:
            self.assertFalse([w for w in c if "dependency" in w or "gpu" in w.lower() or "gres" in w.lower()
                              or w.startswith("-d") or "auditor-node-9" in w and not w.startswith("--exclude")], c)
            exp = [w for w in c if w.startswith("--export=")][0]
            self.assertIn("NET_RUN_DIR=" + self.run_dir, exp)
            self.assertIn("NET_N=50", exp)
            self.assertIn("NET_SEED=9", exp)
            self.assertIn("NET_MEAN_GAP_MS=5", exp)
            self.assertIn("NET_MODE=cluster", exp)
            out = [w for w in c if w.startswith("--output=")][0]
            self.assertTrue(out.startswith("--output=" + self.run_dir + "/slurm-%x-%j"))
        self.assertIn("echo job 1001", r.stdout)
        self.assertIn("auditor job 1002", r.stdout)
        self.assertIn("report.py " + self.run_dir, r.stdout)
        self.assertIn("scancel 1001 1002", r.stdout)
        self.assertTrue(os.path.isdir(self.run_dir))
        self.assertEqual(os.stat(self.run_dir).st_mode & 0o777, 0o700)

    def test_auditor_node_and_echo_node(self):
        r = self.run_sh(["cluster", "--auditor-node", "rtx1", "--echo-node", "gpu7", "--echo-constraint", "accel",
                         "--run-dir", self.run_dir, "--proto", "udp"])
        self.assertEqual(r.returncode, 0, r.stderr)
        echo, aud = self.calls()
        self.assertEqual(echo[echo.index("-w") + 1], "gpu7")
        self.assertEqual(aud[aud.index("-w") + 1], "rtx1")
        self.assertFalse([w for w in aud if w.startswith("--constraint")])
        self.assertIn("NET_PROTO=udp", [w for w in echo if w.startswith("--export=")][0])

    def test_auditor_job_reservation_can_differ(self):
        r = self.run_sh(["cluster", "--auditor-constraint", "cpu-b", "--run-dir", self.run_dir],
                        env={"MCL_SBATCH_ARGS": "--reservation=RES_X --account=ACC1", "MCL_AUDITOR_SBATCH_ARGS": ""})
        self.assertEqual(r.returncode, 0, r.stderr)
        echo, aud = self.calls()
        self.assertIn("--reservation=RES_X", echo)
        self.assertIn("--account=ACC1", echo)
        self.assertFalse([w for w in aud if "reservation" in w or "account" in w], aud)
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.setUp()
        r = self.run_sh(["cluster", "--auditor-constraint", "cpu-b", "--run-dir", self.run_dir],
                        env={"MCL_SBATCH_ARGS": "--reservation=RES_X"})
        echo, aud = self.calls()
        self.assertIn("--reservation=RES_X", aud)

    def test_loopback_is_one_job_on_the_echo_constraint(self):
        r = self.run_sh(["loopback", "--run-dir", self.run_dir], env={"MCL_SBATCH_ARGS": "--reservation=RES_X"})
        self.assertEqual(r.returncode, 0, r.stderr)
        (c,) = self.calls()
        self.assertTrue(c[-1].endswith("net/loopback.sbatch"))
        self.assertIn("--constraint=accel", c)
        self.assertIn("--reservation=RES_X", c)
        self.assertIn("--exclude=auditor-node-9", c)
        self.assertIn("loopback job 1001", r.stdout)

    def test_default_run_directory_is_under_experiments(self):
        had_experiments = os.path.isdir(helpers.REPO_EXPERIMENTS)
        r = self.run_sh(["cluster", "--auditor-constraint", "cpu-a"])
        self.assertEqual(r.returncode, 0, r.stderr)
        m = re.search(r"Run directory: (\S+)", r.stdout)
        self.assertRegex(m.group(1), r"/experiments/net-delay/runs/\d{8}T\d{6}Z-cluster-cpu-a$")
        shutil.rmtree(m.group(1))
        parent = os.path.dirname(m.group(1))
        levels = (parent, os.path.dirname(parent)) + (() if had_experiments else (helpers.REPO_EXPERIMENTS,))
        for d in levels:
            if os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)


class TestWrapperRefusals(RunBase):
    def refused(self, args, env=None, text=None):
        r = self.run_sh(args, env=env)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [], "something was submitted")
        if text:
            self.assertIn(text, r.stderr)
        return r

    def test_cluster_needs_an_auditor_selector(self):
        self.refused(["cluster", "--run-dir", self.run_dir], text="--auditor-constraint")

    def test_refused_node_is_never_used(self):
        self.refused(["cluster", "--auditor-node", "auditor-node-9", "--run-dir", self.run_dir], text="auditor-node-9")
        self.refused(["cluster", "--auditor-constraint", "cpu-a", "--echo-node", "auditor-node-9", "--run-dir", self.run_dir],
                     text="auditor-node-9")

    def test_only_reservation_account_qos_in_sbatch_args(self):
        for bad in ("--partition=part-a", "--gres=gpu:1", "--wrap=id", "x", "--reservation=a;id", "--account=$(id)"):
            r = self.refused(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir],
                             env={"MCL_SBATCH_ARGS": bad}, text="MCL_SBATCH_ARGS")
            self.assertNotIn(bad, r.stderr)

    def test_bad_values(self):
        base = ["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir]
        self.refused(base + ["--n", "0"])
        self.refused(base + ["--n", "x"])
        self.refused(base + ["--proto", "icmp"])
        self.refused(base + ["--direction", "e2a", "--proto", "udp"], text="TCP only")
        self.refused(["cluster", "--auditor-constraint", "cpu-a;id", "--run-dir", self.run_dir])
        self.refused(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.tmp + "/a,b"])
        self.refused(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir, "--bogus", "1"])
        self.refused(["loopback", "--auditor-node", "x", "--run-dir", self.run_dir])
        self.refused(["login", "--here", "--run-dir", self.run_dir])
        self.refused(["tcp"])

    def test_inherited_scheduler_variables_refused(self):
        r = self.refused(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir],
                         env={"SBATCH_PARTITION": "x"}, text="SBATCH_PARTITION")
        self.refused(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir],
                     env={"SLURM_JOB_ID": "5"}, text="SLURM_JOB_ID")

    def test_used_run_directory_refused(self):
        os.makedirs(self.run_dir)
        with open(os.path.join(self.run_dir, "endpoint.txt"), "w") as f:
            f.write("a 1\n")
        self.refused(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir], text="already holds")

    def test_second_submission_failing_cancels_the_first(self):
        r = self.run_sh(["cluster", "--auditor-constraint", "nosuchfeature", "--run-dir", self.run_dir],
                        env={"FAKE_FAIL_ON": "2"})
        self.assertEqual(r.returncode, 1)
        calls = self.calls()
        self.assertEqual([c[0] for c in calls], ["sbatch", "sbatch", "scancel"])
        self.assertEqual(calls[2], ["scancel", "1001"])
        self.assertIn("was cancelled and squeue confirms it is gone", r.stderr)

    def test_first_submission_failing_submits_nothing_else(self):
        r = self.run_sh(["cluster", "--auditor-constraint", "cpu-a", "--run-dir", self.run_dir],
                        env={"FAKE_FAIL_ON": "1"})
        self.assertEqual(r.returncode, 1)
        self.assertEqual([c[0] for c in self.calls()], ["sbatch"])


class TestLoginMode(RunBase):
    def test_login_mode_submits_echo_then_runs_the_auditor_here(self):
        r = self.run_sh(["login", "--run-dir", self.run_dir, "--n", "20", "--wait", "20"], env={"FAKE_RUN": "1"})
        self.assertEqual(r.returncode, nl.EXIT_REFUSED, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual([c[0] for c in calls], ["sbatch", "scancel"])
        self.assertIn("--constraint=accel", calls[0])
        self.assertTrue(calls[0][-1].endswith("net/echo.sbatch"))
        self.assertEqual(calls[1], ["scancel", "1001"])
        self.assertIn("loopback", r.stderr)
        self.assertIn("cancelled", r.stderr)
        meta = json.load(open(os.path.join(self.run_dir, "meta.json")))
        self.assertEqual(meta["mode"], "login")

    def test_login_mode_when_the_echo_never_starts(self):
        r = self.run_sh(["login", "--run-dir", self.run_dir, "--wait", "1"])
        self.assertEqual(r.returncode, nl.EXIT_INCOMPLETE, r.stdout + r.stderr)
        self.assertIn("did not appear", r.stderr)
        self.assertEqual([c[0] for c in self.calls()], ["sbatch", "scancel"])


class TestJobScripts(RunBase):
    def directives(self, name):
        d = {}
        with open(os.path.join(NET, name)) as f:
            for line in f:
                m = re.match(r"#SBATCH --([a-z-]+)=(.*)$", line.strip())
                if m:
                    d[m.group(1)] = m.group(2)
        return d

    def test_directives(self):
        e = self.directives("echo.sbatch")
        self.assertEqual((e.get("constraint"), e["cpus-per-task"], e["mem"], e["time"], e.get("exclude")),
                         (None, "1", "1G", "00:20:00", None))
        a = self.directives("auditor.sbatch")
        self.assertEqual((a.get("partition"), a["mem"], a["time"], a.get("exclude")), (None, "1G", "00:20:00", None))
        self.assertIn(int(a["cpus-per-task"]), (1, 2))
        self.assertNotIn("constraint", a)
        for name in ("echo.sbatch", "auditor.sbatch", "loopback.sbatch"):
            d = self.directives(name)
            self.assertFalse([k for k in d if k in ("gpus", "gres", "gpus-per-node", "gpus-per-task")], name)
            self.assertNotIn("dependency", d)
            self.assertEqual(d.get("exclude"), None)

    def job_env(self, **extra):
        e = dict(self.env)
        e.update(MCL_ROOT=os.path.dirname(os.path.dirname(helpers.CODE_DIR)),
                 NET_RUN_DIR=self.run_dir, NET_BIND="127.0.0.1", NET_ADVERTISE="127.0.0.1", NET_N="80",
                 NET_MEAN_GAP_MS="0", NET_WAIT="30")
        e.update(extra)
        return e

    def spawn(self, script, env):
        p = subprocess.Popen(["bash", os.path.join(NET, script)], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True)
        self.children.append(p)
        return p

    def test_echo_and_auditor_scripts_run_together(self):
        env = self.job_env(NET_ALLOW_SAME_NODE="1", NET_MODE="scripts")
        e = self.spawn("echo.sbatch", env)
        a = self.spawn("auditor.sbatch", env)
        aout = a.communicate(timeout=60)[0]
        eout = e.communicate(timeout=60)[0]
        self.assertEqual((a.returncode, e.returncode), (0, 0), aout + eout)
        self.assertIn("git commit:", eout)
        rows = nl.read_rtt_csv(os.path.join(self.run_dir, "rtt.csv"))
        self.assertEqual(len(rows), 80)
        meta = json.load(open(os.path.join(self.run_dir, "meta.json")))
        self.assertEqual(meta["mode"], "scripts")
        self.assertEqual(meta["mean_gap_ms"], 0.0)

    def test_auditor_script_refuses_an_echo_on_its_own_node(self):
        env = self.job_env(NET_WAIT="20")
        e = self.spawn("echo.sbatch", env)
        a = self.spawn("auditor.sbatch", env)
        aout = a.communicate(timeout=60)[0]
        self.assertEqual(a.returncode, nl.EXIT_REFUSED, aout)
        self.assertIn("loopback", aout)
        e.send_signal(signal.SIGTERM)
        eout = e.communicate(timeout=30)[0]
        self.assertEqual(e.returncode, 128 + signal.SIGTERM, eout)

    def test_scripts_refuse_bad_settings_and_refused_nodes(self):
        for extra in ({"NET_RUN_DIR": ""}, {"NET_RUN_DIR": "relative"}, {"NET_PROTO": "x"}, {"NET_N": "1;id"},
                      {"NET_MODE": "a b"}, {"NET_ADVERTISE": "a;b"}):
            p = self.spawn("echo.sbatch", self.job_env(**extra))
            out = p.communicate(timeout=30)[0]
            self.assertEqual(p.returncode, nl.EXIT_REFUSED, (extra, out))
            self.assertIn("ERROR", out)
        os.makedirs(os.path.join(self.fake, "hbin"))
        h = os.path.join(self.fake, "hbin", "hostname")
        with open(h, "w") as f:
            f.write("#!/bin/bash\necho auditor-node-9\n")
        os.chmod(h, 0o755)
        env = self.job_env()
        env["PATH"] = os.path.join(self.fake, "hbin") + os.pathsep + env["PATH"]
        p = self.spawn("echo.sbatch", env)
        out = p.communicate(timeout=30)[0]
        self.assertEqual(p.returncode, nl.EXIT_REFUSED, out)
        self.assertIn("auditor-node-9", out)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "endpoint.txt")))

    def test_loopback_here_full_run_and_report(self):
        r = self.run_sh(["loopback", "--here", "--run-dir", self.run_dir, "--n", "100", "--mean-gap-ms", "0"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])
        rows = nl.read_rtt_csv(os.path.join(self.run_dir, "rtt.csv"))
        self.assertEqual(len(rows), 100)
        self.assertTrue(all(x["ok"] == 1 for x in rows))
        meta = json.load(open(os.path.join(self.run_dir, "meta.json")))
        self.assertEqual(meta["mode"], "loopback")
        rep = subprocess.run([sys.executable, os.path.join(NET, "report.py"), self.run_dir], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, universal_newlines=True, env=self.env)
        self.assertEqual(rep.returncode, 0, rep.stderr)
        self.assertIn("## loopback:", rep.stdout)
        with open(os.path.join(self.run_dir, "endpoint.txt")) as f:
            port = int(f.read().split()[1])
        s = socket.socket()
        try:
            self.assertEqual(s.connect_ex(("127.0.0.1", port)) != 0, True)
        finally:
            s.close()

    def test_loopback_script_sigterm_leaves_no_child_and_keeps_data(self):
        env = self.job_env(NET_N="5000000", NET_WAIT="30")
        p = self.spawn("loopback.sbatch", env)
        ep = os.path.join(self.run_dir, "endpoint.txt")
        t_end = time.time() + 20
        while not os.path.exists(ep) and time.time() < t_end:
            time.sleep(0.05)
        time.sleep(1.0)
        self.assertIsNone(p.poll())
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=30)[0]
        self.assertEqual(p.returncode, 143, out)
        with open(ep) as f:
            port = int(f.read().split()[1])
        s = socket.socket()
        try:
            self.assertNotEqual(s.connect_ex(("127.0.0.1", port)), 0)
        finally:
            s.close()
        em = json.load(open(os.path.join(self.run_dir, "echo-meta.json")))
        am = json.load(open(os.path.join(self.run_dir, "meta.json")))
        self.assertGreater(em["messages_echoed"], 10)
        self.assertTrue(em["stop_reason"].startswith("signal") or em["stop_reason"].startswith("peer"), em["stop_reason"])
        self.assertTrue(am["status"].startswith("incomplete"), am["status"])
        ps = subprocess.run(["ps", "-axo", "pid,command"], stdout=subprocess.PIPE, universal_newlines=True).stdout
        self.assertEqual([l for l in ps.splitlines() if self.run_dir in l and "ps -axo" not in l], [])

    def test_run_sh_here_signal_is_forwarded(self):
        p = subprocess.Popen(["bash", os.path.join(NET, "run.sh"), "loopback", "--here", "--run-dir", self.run_dir,
                              "--n", "5000000", "--mean-gap-ms", "0"], env=self.env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True)
        self.children.append(p)
        ep = os.path.join(self.run_dir, "endpoint.txt")
        t_end = time.time() + 20
        while not os.path.exists(ep) and time.time() < t_end:
            time.sleep(0.05)
        time.sleep(1.0)
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=30)[0]
        self.assertEqual(p.returncode, 143, out)
        ps = subprocess.run(["ps", "-axo", "pid,command"], stdout=subprocess.PIPE, universal_newlines=True).stdout
        self.assertEqual([l for l in ps.splitlines() if self.run_dir in l and "ps -axo" not in l], [])


if __name__ == "__main__":
    unittest.main()
