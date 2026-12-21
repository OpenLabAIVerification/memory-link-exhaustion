import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import unittest

import helpers

import test_net_delay as TND
import test_mcl_remote_evidence as TRE

from mcl import report as mcl_report
from pi import auditor as PA

nl = TND.nl
NET = TND.NET
net_auditor = TND.load_module("auditor")
net_report = TND.net_report
GOOD = "0123456789abcdef0123456789abcdef"
RUN = TRE.RUN


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        ip = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return None if ip.startswith("127.") or ip == "0.0.0.0" else ip


LAN = lan_ip()


class FakeArgs(object):
    require_different_node = True


class FakeState(object):
    def __init__(self, require=True):
        self.args = FakeArgs()
        self.args.require_different_node = require
        self.same_node = None


class TestSameNodeByAddress(unittest.TestCase):
    def setUp(self):
        self.saved = (net_auditor.own_resolved_ips, net_auditor._can_bind)

    def tearDown(self):
        net_auditor.own_resolved_ips, net_auditor._can_bind = self.saved

    def test_the_peer_ip_equal_to_the_sockets_own_local_ip_is_the_same_node(self):
        net_auditor.own_resolved_ips = lambda: set()
        net_auditor._can_bind = lambda ip: False
        st = FakeState()
        with self.assertRaises(nl.NetError) as cm:
            net_auditor.same_node_check(st, "198.51.100.5", peer_is_ip=True, local_ip="198.51.100.5")
        self.assertEqual(cm.exception.code, nl.EXIT_REFUSED)
        self.assertTrue(st.same_node)

    def test_a_peer_ip_that_is_one_of_this_hosts_resolved_addresses_is_the_same_node(self):
        net_auditor.own_resolved_ips = lambda: {"198.51.100.5", "203.0.113.5"}
        net_auditor._can_bind = lambda ip: False
        st = FakeState()
        with self.assertRaises(nl.NetError):
            net_auditor.same_node_check(st, "203.0.113.5", peer_is_ip=True, local_ip="198.51.100.5")
        self.assertTrue(st.same_node)

    def test_a_peer_ip_a_socket_can_be_bound_to_is_the_same_node(self):
        net_auditor.own_resolved_ips = lambda: set()
        net_auditor._can_bind = lambda ip: ip == "203.0.113.7"
        st = FakeState()
        with self.assertRaises(nl.NetError):
            net_auditor.same_node_check(st, "203.0.113.7")
        self.assertTrue(st.same_node)

    def test_another_node_is_not_refused_and_not_flagged(self):
        net_auditor.own_resolved_ips = lambda: {"198.51.100.5"}
        net_auditor._can_bind = lambda ip: ip == "198.51.100.5"
        st = FakeState()
        net_auditor.same_node_check(st, "198.51.100.9", peer_is_ip=True, local_ip="198.51.100.5")
        self.assertIs(st.same_node, False)

    def test_without_the_option_it_only_records(self):
        net_auditor.own_resolved_ips = lambda: set()
        net_auditor._can_bind = lambda ip: False
        st = FakeState(require=False)
        net_auditor.same_node_check(st, "198.51.100.5", peer_is_ip=True, local_ip="198.51.100.5")
        self.assertIs(st.same_node, True)

    def test_a_later_check_never_clears_an_earlier_finding(self):
        net_auditor.own_resolved_ips = lambda: {"198.51.100.5"}
        net_auditor._can_bind = lambda ip: False
        st = FakeState(require=False)
        net_auditor.same_node_check(st, "198.51.100.5", peer_is_ip=True)
        net_auditor.same_node_check(st, "198.51.100.9", peer_is_ip=True, local_ip="198.51.100.4")
        self.assertIs(st.same_node, True)

    def test_a_host_that_binds_any_address_does_not_call_every_peer_its_own(self):
        net_auditor.own_resolved_ips = lambda: set()
        net_auditor._can_bind = lambda ip: True
        self.assertFalse(net_auditor.is_own_ip("203.0.113.99"))

    def test_a_name_that_is_not_an_address_is_never_taken_for_one(self):
        net_auditor.own_resolved_ips = lambda: set()
        net_auditor._can_bind = lambda ip: True
        self.assertFalse(net_auditor.is_own_ip("auditor-node-1"))

    @unittest.skipIf(LAN is None, "no non-loopback IPv4 address on this host")
    def test_this_hosts_real_lan_address_is_own_and_a_documentation_address_is_not(self):
        self.assertTrue(net_auditor.is_own_ip(LAN), LAN)
        self.assertFalse(net_auditor.is_own_ip("192.0.2.1"))
        self.assertFalse(net_auditor.is_own_ip("198.51.100.77"))


@unittest.skipIf(LAN is None, "no non-loopback IPv4 address on this host")
class TestSameNodeOverTheLanAddress(TND.Base):
    def token(self):
        os.makedirs(self.run_dir, exist_ok=True)
        path = os.path.join(self.run_dir, "token.txt")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, (GOOD + "\n").encode())
        os.close(fd)
        return path

    def lan_echo(self, extra=()):
        return self.start("echo", ["--rendezvous", self.run_dir, "--bind", LAN, "--advertise", LAN, "--mode", "test"]
                          + list(extra), "echo.py")

    def meta(self):
        return TND.read_json(os.path.join(self.run_dir, "meta.json"))

    def no_ping_sent(self):
        self.assertEqual(self.rows(), [], "a ping was sent")
        m = self.meta()
        self.assertEqual((m["n_sent"], m["n_rows"]), (0, 0))
        self.assertIs(m["same_node_as_echo"], True)
        self.assertIn("is on this node", m["status"])

    def test_a2e_by_ip_is_refused_before_any_ping(self):
        self.token()
        e = self.lan_echo(["--wait", "20", "--idle", "20"])
        a = self.auditor(["--n", "10", "--require-different-node", "--wait", "20"])
        self.assertEqual(a.wait(), nl.EXIT_REFUSED, a.err + a.out)
        self.assertIn("loopback", a.err)
        self.no_ping_sent()
        e.signal(__import__("signal").SIGTERM)
        e.wait(15)

    def test_a2e_by_ip_without_the_option_runs_and_says_so(self):
        self.token()
        e = self.lan_echo()
        a = self.auditor(["--n", "20", "--mean-gap-ms", "0", "--wait", "20"])
        self.assertEqual(a.wait(), 0, a.err + a.out)
        e.wait(20)
        self.assertIs(self.meta()["same_node_as_echo"], True)
        self.assertEqual(net_report.load_run(self.run_dir)["notes"].count("auditor and echo on the SAME node"), 1)

    def test_e2a_over_the_lan_address_is_refused_before_any_ping(self):
        self.token()
        a = self.auditor(["--direction", "e2a", "--n", "10", "--require-different-node", "--wait", "20",
                          "--advertise", LAN])
        e = self.start("echo", ["--rendezvous", self.run_dir, "--direction", "e2a", "--mode", "test", "--wait", "20"],
                       "echo.py")
        self.assertEqual(a.wait(), nl.EXIT_REFUSED, a.err + a.out)
        self.assertIn("loopback", a.err)
        self.no_ping_sent()
        e.wait(20)

    def test_e2a_over_the_lan_address_without_the_option_is_recorded_as_one_node(self):
        self.token()
        a = self.auditor(["--direction", "e2a", "--n", "20", "--mean-gap-ms", "0", "--wait", "20", "--advertise", LAN])
        e = self.start("echo", ["--rendezvous", self.run_dir, "--direction", "e2a", "--mode", "test", "--wait", "20"],
                       "echo.py")
        self.assertEqual(a.wait(), 0, a.err + a.out)
        e.wait(20)
        meta = self.meta()
        self.assertIs(meta["same_node_as_echo"], True)
        self.assertEqual(meta["peer_addr"].rsplit(":", 1)[0], LAN)


class TestReportSameNodeAndEchoNode(TND.Base):
    def make_run(self, name, meta_extra, echo_host=None, auditor="nodeA", direction="e2a", endpoint_host=None, lost=0):
        d = os.path.join(self.tmp, name)
        os.makedirs(d)
        rows = []
        for i in range(40):
            if i < lost:
                rows.append((i, 1000 + i, 16, 100 * i, "", "", 0))
            else:
                rows.append((i, 1000 + i, 16, 100 * i, 100 * i + 500 + i, 500 + i, 1))
        nl.write_csv(os.path.join(d, "rtt.csv"), nl.CSV_FIELDS, rows)
        dicts = nl.read_rtt_csv(os.path.join(d, "rtt.csv"))
        meta = {"mode": "cluster", "auditor_node": auditor, "endpoint_host": endpoint_host or auditor,
                "proto": "tcp", "direction": direction, "n_rows": 40, "n_sent": 40, "window": 1000,
                "status": "complete", "seed": 1}
        meta.update(meta_extra)
        nl.write_json_atomic(os.path.join(d, "meta.json"), meta)
        if echo_host is not None:
            nl.write_json_atomic(os.path.join(d, "echo-meta.json"), {"host": {"hostname": echo_host},
                                                                      "messages_echoed": 40})
        nl.write_json_atomic(os.path.join(d, "summary.json"), nl.summarize(dicts, 1000))
        return d

    SAME = "auditor and echo on the SAME node"

    def test_equal_node_names_are_noted_even_when_the_auditor_said_no(self):
        d = self.make_run("e2a-same", {"same_node_as_echo": False, "peer_addr": "198.51.100.5:54321"},
                          echo_host="auditor-node-1", auditor="auditor-node-1")
        run = net_report.load_run(d)
        self.assertEqual(run["pair"]["auditor_node"], run["pair"]["echo_node"])
        self.assertEqual(run["notes"].count(self.SAME), 1)

    def test_the_auditors_own_flag_still_counts_and_is_noted_once(self):
        d = self.make_run("flag", {"same_node_as_echo": True}, echo_host="other", auditor="nodeA", direction="a2e")
        self.assertEqual(net_report.load_run(d)["notes"].count(self.SAME), 1)
        d = self.make_run("flag2", {"same_node_as_echo": True}, echo_host="nodeA", auditor="nodeA", direction="a2e")
        self.assertEqual(net_report.load_run(d)["notes"].count(self.SAME), 1)

    def test_different_nodes_and_unknown_nodes_are_not_noted(self):
        d = self.make_run("diff", {"same_node_as_echo": False}, echo_host="nodeB", auditor="nodeA", direction="a2e")
        self.assertNotIn(self.SAME, net_report.load_run(d)["notes"])
        d = self.make_run("unk", {"same_node_as_echo": False, "auditor_node": None}, echo_host="unknown",
                          auditor="x", direction="a2e")
        self.assertNotIn(self.SAME, net_report.load_run(d)["notes"])

    def test_e2a_without_echo_meta_takes_the_echo_node_from_peer_addr_not_endpoint_host(self):
        d = self.make_run("e2a-nometa", {"peer_addr": "198.51.100.9:51234", "same_node_as_echo": False},
                          echo_host=None, auditor="auditor-node-1", endpoint_host="auditor-node-1.cluster")
        run = net_report.load_run(d)
        self.assertEqual(run["pair"]["auditor_node"], "auditor-node-1")
        self.assertEqual(run["pair"]["echo_node"], "198.51.100.9")
        self.assertNotIn(self.SAME, run["notes"])
        self.assertIn("no echo-meta.json", run["notes"])

    def test_e2a_without_echo_meta_and_without_peer_addr_is_unknown(self):
        d = self.make_run("e2a-nopeer", {"same_node_as_echo": False}, echo_host=None, auditor="auditor-node-1")
        run = net_report.load_run(d)
        self.assertEqual(run["pair"]["echo_node"], "unknown")
        d = self.make_run("e2a-nonepeer", {"peer_addr": None}, echo_host=None, auditor="auditor-node-1")
        self.assertEqual(net_report.load_run(d)["pair"]["echo_node"], "unknown")

    def test_a2e_without_echo_meta_still_takes_the_endpoint_host(self):
        d = self.make_run("a2e-nometa", {"peer_addr": "198.51.100.9:51234"}, echo_host=None, auditor="nodeA",
                          direction="a2e", endpoint_host="nodeB.cluster")
        self.assertEqual(net_report.load_run(d)["pair"]["echo_node"], "nodeB")

    def test_e2a_with_echo_meta_takes_the_echo_hosts_name(self):
        d = self.make_run("e2a-meta", {"peer_addr": "198.51.100.9:51234"}, echo_host="nodeB", auditor="nodeA")
        self.assertEqual(net_report.load_run(d)["pair"]["echo_node"], "nodeB")

    def test_n_lost_is_printed_per_run_and_stored(self):
        d1 = self.make_run("lost3", {}, echo_host="nodeB", auditor="nodeA", direction="a2e", lost=3)
        d2 = self.make_run("lost0", {}, echo_host="nodeB", auditor="nodeA", direction="a2e", lost=0)
        runs = [net_report.load_run(d1), net_report.load_run(d2)]
        md, js = net_report.render(runs)
        self.assertIn("- lost3: stored summary identical; n_lost 3 (echoes never received), n_bad 0", md)
        self.assertIn("- lost0: stored summary identical; n_lost 0 (echoes never received), n_bad 0", md)
        by_run = dict((r["run"], r) for r in js["pairs"][0]["runs"])
        self.assertEqual((by_run["lost3"]["n_lost"], by_run["lost3"]["n_ok"]), (3, 37))
        self.assertEqual(by_run["lost0"]["n_lost"], 0)


class TestRemoteBindOption(TRE.RemoteBase):
    LINE = RUN + " --only remote --smoke-passed 700 --host-size 64KiB"

    def setUp(self):
        TRE.RemoteBase.setUp(self)
        self.env["FAKE_SINFO"] = "gpu,gpu-b,cpu-a,cpu-b"

    def test_the_address_reaches_the_gpu_job_only_and_the_manifest(self):
        self.smoke("700")
        p = self.sh(self.LINE + " --remote-bind 198.51.100.5")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        gpu_env, aud_env = self.sbatch_envs()[0], self.sbatch_envs()[1]
        gpu, aud = self.sbatch_calls()
        self.assertTrue(gpu.endswith("remote.sbatch") and aud.endswith("remote_auditor.sbatch"))
        self.assertEqual(gpu_env["MCL_REMOTE_BIND"], "198.51.100.5")
        self.assertNotIn("MCL_REMOTE_BIND", aud_env)
        (m,) = self.manifests()
        self.assertIn("MCL_REMOTE_BIND=198.51.100.5", self.read(m))

    def test_an_exported_variable_alone_is_not_passed_on_and_no_option_means_no_variable(self):
        self.smoke("700")
        p = self.sh(self.LINE, MCL_REMOTE_BIND="198.51.100.5")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        for env in self.sbatch_envs()[:2]:
            self.assertNotIn("MCL_REMOTE_BIND", env)
        (m,) = self.manifests()
        self.assertNotIn("MCL_REMOTE_BIND", self.read(m))

    def test_an_exported_variable_does_not_override_the_option(self):
        self.smoke("700")
        p = self.sh(self.LINE + " --remote-bind 198.51.100.5", MCL_REMOTE_BIND="203.0.113.91")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual(self.sbatch_envs()[0]["MCL_REMOTE_BIND"], "198.51.100.5")
        self.assertNotIn("MCL_REMOTE_BIND", self.sbatch_envs()[1])

    def test_a_dry_run_shows_it_on_the_gpu_line_only(self):
        self.smoke("700")
        before = len(self.sbatch_calls())
        p = self.sh(self.LINE + " --remote-bind 198.51.100.5 --dry-run")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        lines = [x for x in p.stdout.splitlines() if x.startswith("would run:")]
        self.assertEqual(len(lines), 2)
        self.assertIn("MCL_REMOTE_BIND=198.51.100.5", lines[0])
        self.assertNotIn("MCL_REMOTE_BIND", lines[1])
        self.assertEqual(len(self.sbatch_calls()), before)

    def test_what_is_refused(self):
        self.smoke("700")
        n = len(self.sbatch_calls())
        bad = ("127.0.0.1", "127.1.2.3", "0.0.0.0", "0.1.2.3", "224.0.0.1", "255.255.255.255", "192.0.2.256", "10.0.0",
               "10.0.0.1.5", "010.0.0.1", "10.0.0.-1", "::1", "fe80::1", "localhost", "192.0.2.1;touch_x",
               "192.0.2.1 --x", "$(id)", "192.0.2.1,192.0.2.2", "-1", "1e3.0.0.1")
        for b in bad:
            p = self.sh(self.LINE + " --remote-bind '%s'" % b)
            self.assertEqual(p.returncode, 2, (b, p.stdout, p.stderr))
            self.assertIn("--remote-bind", p.stderr, b)
            if b != "0.0.0.0":
                self.assertNotIn(b, p.stderr, "the value given is shown: %r" % b)
        self.assertEqual(len(self.sbatch_calls()), n)
        p = self.sh(self.LINE + " --remote-bind")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--remote-bind needs a value", p.stderr)

    def test_what_is_accepted(self):
        self.smoke("700")
        for good in ("198.51.100.5", "192.168.1.20", "172.16.254.1", "100.64.0.1", "223.255.255.254", "1.2.3.4"):
            p = self.sh(self.LINE + " --remote-bind %s --dry-run" % good)
            self.assertEqual(p.returncode, 0, (good, p.stderr))

    def test_only_with_only_remote(self):
        self.smoke("700")
        for line in (RUN + " --only chase --smoke-passed 700 --host-size 64KiB --remote-bind 198.51.100.5",
                     RUN + " --only detect_regen --smoke-passed 700 --host-size 64KiB --remote-bind 198.51.100.5",
                     RUN + " --only smoke --remote-bind 198.51.100.5"):
            p = self.sh(line)
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn("only go with --only remote", p.stderr, line)

    def test_the_option_is_in_the_help_and_the_name_list(self):
        text = open(os.path.join(helpers.CODE_DIR, "slurm", "run_all.sh")).read()
        self.assertIn("--remote-bind IP", text.split("set -euo pipefail")[0])
        p = self.sh(RUN + " --only chase --smoke-passed 700 --nosuch")
        self.assertEqual(p.returncode, 2)


class TestTokenIsPublishedAtomically(unittest.TestCase):
    def setUp(self):
        self.d = os.path.join(helpers.build_dir(), "token-%s" % self._testMethodName)
        shutil.rmtree(self.d, ignore_errors=True)
        os.makedirs(os.path.join(self.d, "code", "measure-cost-law", "slurm"))
        self.bindir = os.path.join(self.d, "bin")
        os.makedirs(self.bindir)
        self.log = os.path.join(self.d, "calls.log")
        with open(os.path.join(self.d, "code", "measure-cost-law", "slurm", "common.sh"), "w") as f:
            f.write('MCL_NUMA_NODE=near; MCL_HOST_SIZE=60GiB\nmcl() { echo "$*" >> "%s"; }\nmcl_finish() { exit 0; }\n'
                    % self.log)
        with open(os.path.join(self.bindir, "getent"), "w") as f:
            f.write('#!/bin/sh\necho "192.0.2.123  STREAM gpu-server"\n')
        os.chmod(os.path.join(self.bindir, "getent"), 0o755)
        self.tokf = os.path.join(self.d, "experiments", "measure-cost-law", "remote-rendezvous", "j4244.token")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def slow_od(self, body):
        with open(os.path.join(self.bindir, "od"), "w") as f:
            f.write("#!/bin/sh\nsleep 1.5\n" + body)
        os.chmod(os.path.join(self.bindir, "od"), 0o755)

    def run_script(self):
        env = dict(os.environ, MCL_ROOT=self.d, SLURM_JOB_ID="4244", PATH=self.bindir + os.pathsep + os.environ["PATH"])
        env.pop("MCL_REMOTE_BIND", None)
        env.pop("MCL_REMOTE_PORT", None)
        return subprocess.Popen(["bash", os.path.join(helpers.CODE_DIR, "slurm", "remote.sbatch")], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)

    def watch(self, proc):
        seen_final, tmp_modes = [], []
        rv = os.path.dirname(self.tokf)
        while proc.poll() is None:
            if os.path.exists(self.tokf):
                with open(self.tokf) as f:
                    seen_final.append(f.read())
            if os.path.isdir(rv):
                for n in os.listdir(rv):
                    if ".tmp-" in n and n.startswith("j4244.token"):
                        try:
                            tmp_modes.append(stat.S_IMODE(os.stat(os.path.join(rv, n)).st_mode))
                        except OSError:
                            pass
            time.sleep(0.01)
        return seen_final, tmp_modes

    def test_no_empty_or_partial_token_is_ever_visible_and_the_temporary_file_is_private(self):
        self.slow_od('exec /usr/bin/od "$@"\n')
        proc = self.run_script()
        seen_final, tmp_modes = self.watch(proc)
        out, err = proc.communicate()
        self.assertEqual(proc.returncode, 0, err)
        self.assertTrue(tmp_modes, "the temporary file was never seen (the test is blind)")
        self.assertEqual(set(tmp_modes), {0o600})
        for t in seen_final:
            self.assertRegex(t, r"^[0-9a-f]{32}$", "the final path was visible with %r" % t)
        self.assertEqual(stat.S_IMODE(os.stat(self.tokf).st_mode), 0o600)
        with open(self.tokf) as f:
            self.assertRegex(f.read(), r"^[0-9a-f]{32}$")
        left = os.listdir(os.path.dirname(self.tokf))
        self.assertEqual([n for n in left if ".tmp-" in n and n.startswith("j4244.token")], [])

    def test_the_old_way_would_have_been_seen(self):
        rv = os.path.dirname(self.tokf)
        os.makedirs(rv)
        self.slow_od('exec /usr/bin/od "$@"\n')
        env = dict(os.environ, PATH=self.bindir + os.pathsep + os.environ["PATH"])
        p = subprocess.Popen(["bash", "-c", "od -An -N16 -tx1 /dev/urandom | tr -d ' \\n' > \"$0\"", self.tokf], env=env)
        seen = []
        while p.poll() is None:
            if os.path.exists(self.tokf):
                with open(self.tokf) as f:
                    seen.append(f.read())
            time.sleep(0.01)
        self.assertIn("", seen)

    def test_a_token_that_is_not_32_hex_characters_is_refused_and_never_published(self):
        self.slow_od('echo " 01 02 zz"\n')
        proc = self.run_script()
        seen_final, _ = self.watch(proc)
        out, err = proc.communicate()
        self.assertEqual(proc.returncode, 2, err)
        self.assertIn("nothing measured", err)
        self.assertEqual(seen_final, [])
        self.assertFalse(os.path.exists(self.tokf))
        self.assertEqual([n for n in os.listdir(os.path.dirname(self.tokf)) if n.startswith("j4244.token")], [])

    def test_a_short_token_is_refused_and_never_published(self):
        self.slow_od('echo " 01 02 03"\n')
        proc = self.run_script()
        seen_final, _ = self.watch(proc)
        out, err = proc.communicate()
        self.assertEqual(proc.returncode, 2, err)
        self.assertIn("not 32 characters", err)
        self.assertEqual(seen_final, [])
        self.assertFalse(os.path.exists(self.tokf))

    def test_the_script_text(self):
        s = open(os.path.join(helpers.CODE_DIR, "slurm", "remote.sbatch")).read()
        self.assertIn('TOKT="$TOKF.tmp-$$"', s)
        self.assertLess(s.index("umask 077"), s.index('> "$TOKT"'))
        self.assertLess(s.index("chmod 600"), s.index('mv -f "$TOKT" "$TOKF"'))
        self.assertLess(s.index("not 32 characters"), s.index('mv -f "$TOKT" "$TOKF"'))
        self.assertLess(s.index('mv -f "$TOKT" "$TOKF"'), s.index("mcl remote"))
        self.assertNotIn('> "$TOKF"', s)


class TestWaitTokenRetries(unittest.TestCase):
    def setUp(self):
        self.d = os.path.join(helpers.build_dir(), "wait-%s" % self._testMethodName)
        shutil.rmtree(self.d, ignore_errors=True)
        os.makedirs(self.d)
        self.path = os.path.join(self.d, "j1.token")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_an_empty_file_that_is_filled_later_is_read_when_it_is_whole(self):
        open(self.path, "w").close()

        def fill():
            time.sleep(1.5)
            with open(self.path, "w") as f:
                f.write(GOOD + "\n")
        t = threading.Thread(target=fill)
        t.start()
        t0 = time.monotonic()
        tok = PA.wait_token(self.path, 20)
        t.join()
        self.assertEqual(tok, GOOD)
        self.assertGreaterEqual(time.monotonic() - t0, 1.0)

    def test_a_short_file_is_read_again(self):
        with open(self.path, "w") as f:
            f.write(GOOD[:10])

        def fill():
            time.sleep(1.2)
            with open(self.path, "w") as f:
                f.write(GOOD)
        t = threading.Thread(target=fill)
        t.start()
        self.assertEqual(PA.wait_token(self.path, 20), GOOD)
        t.join()

    def test_a_file_that_appears_later_is_read(self):
        def make():
            time.sleep(1.2)
            with open(self.path, "w") as f:
                f.write(GOOD)
        t = threading.Thread(target=make)
        t.start()
        self.assertEqual(PA.wait_token(self.path, 20), GOOD)
        t.join()

    def test_a_file_that_never_holds_a_token_raises_at_the_deadline_not_before(self):
        open(self.path, "w").close()
        t0 = time.monotonic()
        with self.assertRaises(OSError) as cm:
            PA.wait_token(self.path, 2.0)
        dt = time.monotonic() - t0
        self.assertGreaterEqual(dt, 1.9)
        self.assertLess(dt, 6.0)
        self.assertIn("does not hold a token", str(cm.exception))

    def test_a_missing_file_raises_at_the_deadline(self):
        t0 = time.monotonic()
        with self.assertRaises(OSError) as cm:
            PA.wait_token(self.path, 1.5)
        self.assertGreaterEqual(time.monotonic() - t0, 1.4)
        self.assertIn("cannot read the token file", str(cm.exception))

    def test_no_wait_is_one_read(self):
        t0 = time.monotonic()
        with self.assertRaises(OSError):
            PA.wait_token(self.path, 0)
        self.assertLess(time.monotonic() - t0, 0.5)
        with open(self.path, "w") as f:
            f.write(GOOD)
        self.assertEqual(PA.wait_token(self.path, 0), GOOD)

    def test_a_whole_token_is_returned_at_once(self):
        with open(self.path, "w") as f:
            f.write(GOOD + "\n")
        t0 = time.monotonic()
        self.assertEqual(PA.wait_token(self.path, 600), GOOD)
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_the_auditor_program_does_not_stop_on_the_empty_read(self):
        open(self.path, "w").close()
        rdv = os.path.join(self.d, "rdv.json")

        def fill():
            time.sleep(1.5)
            with open(self.path, "w") as f:
                f.write(GOOD)
        t = threading.Thread(target=fill)
        t.start()
        t0 = time.monotonic()
        p = subprocess.run([sys.executable, os.path.join(helpers.CODE_DIR, "pi", "auditor.py"), "--rendezvous", rdv,
                            "--token-file", self.path, "--connect-timeout-s", "4", "--out-dir",
                            os.path.join(self.d, "out"), "--nonce-seed", "1", "--schedule-seed", "2"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60,
                           cwd=helpers.CODE_DIR)
        t.join()
        dt = time.monotonic() - t0
        self.assertNotIn("does not hold a token", p.stderr + p.stdout)
        self.assertGreaterEqual(dt, 1.4)


class TestRegenLabels(unittest.TestCase):
    def test_the_note_says_what_a_positive_extra_ms_is(self):
        n = mcl_report.REGEN_RHO_NOTE
        self.assertIn("negative extra_ms is a rebuild FASTER than the honest read", n)
        self.assertIn("POSITIVE extra_ms is an upper bound", n)
        self.assertIn("THIS implementation", n)
        self.assertIn("not a rebuild cost", n)
        self.assertIn("not evidence that a deadline detects the pad cheater", n)
        self.assertIn("one-sided", n)
        self.assertIn("extra_ms <= 0", n)


if __name__ == "__main__":
    unittest.main()
