import os
import unittest

from test_slurm import SlurmTestBase


class TestCollectCluster(SlurmTestBase):
    def setUp(self):
        super().setUp()
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only smoke --host-size 64KiB")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.smoke_evidence("1001")
        self.sacct_log = os.path.join(self.base, "sacct.log")

    def collect(self, **env):
        if os.path.exists(self.sacct_log):
            os.remove(self.sacct_log)
        return self.sh("bash code/measure-cost-law/slurm/collect.sh", FAKE_SACCT_LOG=self.sacct_log, **env)

    def sacct_calls(self):
        if not os.path.exists(self.sacct_log):
            return []
        with open(self.sacct_log) as f:
            return f.read().splitlines()

    def test_matching_cluster_is_complete_and_accounting_is_scoped(self):
        p = self.collect()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("jobs: ALL COMPLETED (1 jobs) on cluster fakecluster", p.stdout)
        self.assertIn("status: COMPLETE", p.stdout)
        (call,) = self.sacct_calls()
        self.assertIn("-M fakecluster", call)
        self.assertIn("-j 1001", call)

    def test_another_controller_with_the_same_job_id_is_not_certified(self):
        for env in (dict(FAKE_CLUSTER="other"),
                    dict(FAKE_CLUSTER_IF_CONF="other", SLURM_CONF="/nonexistent/other.conf")):
            with self.subTest(env=env):
                p = self.collect(**env)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn("jobs: NOT ESTABLISHED: this node reaches cluster 'other', but the manifest's jobs "
                              "were submitted to 'fakecluster'", p.stdout)
                self.assertNotIn("status: COMPLETE", p.stdout)
                self.assertEqual(self.sacct_calls(), [])

    def test_cluster_not_established_is_not_certified(self):
        for env, why in ((dict(FAKE_SCONTROL_FAIL="1"), "cannot be established"),
                         (dict(FAKE_FEDERATION="fed"), "federation"),
                         (dict(FAKE_SACCTMGR_OUT="none"), "not established")):
            with self.subTest(env=env):
                p = self.collect(**env)
                self.assertIn("jobs: NOT ESTABLISHED", p.stdout)
                self.assertIn(why, p.stdout)
                self.assertNotIn("status: COMPLETE", p.stdout)

    def test_accounting_record_must_be_one_matching_record(self):
        cases = ((dict(FAKE_SACCT_ROWS="0"), "NO SINGLE RECORD (0 allocation records of job 1001 on fakecluster)"),
                 (dict(FAKE_SACCT_ROWS="2"), "NO SINGLE RECORD (2 allocation records of job 1001 on fakecluster)"),
                 (dict(FAKE_SACCT_CLUSTER="other"), "OTHER CLUSTER (the record names cluster 'other')"),
                 (dict(FAKE_SACCT_NAME="mcl-chase"), "OTHER JOB (the record of job 1001 is named 'mcl-chase', "
                                                     "not mcl-smoke)"))
        for env, state in cases:
            with self.subTest(env=env):
                p = self.collect(**env)
                self.assertIn("jobs: NOT ALL COMPLETED: smoke/1001:%s" % state, p.stdout)
                self.assertNotIn("status: COMPLETE", p.stdout)

    def test_accounting_selector_variables_are_removed(self):
        p = self.collect(SACCT_FEDERATION="1", SACCT_LOCAL="1", SLURM_CLUSTERS="other")
        self.assertIn("status: COMPLETE", p.stdout)
        (call,) = self.sacct_calls()
        env_part = call.split(" | ", 1)[1]
        self.assertNotIn("SACCT_", env_part)
        self.assertNotIn("SLURM_CLUSTERS", env_part)


class TestOnly(SlurmTestBase):
    def submitted(self):
        return [c.rsplit("/", 1)[1] for c in self.sbatch_calls()]

    def test_a_tab_separates_jobs(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only $'smoke\\tchase'")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.submitted(), ["smoke.sbatch", "chase.sbatch"])

    def test_whitespace_only_is_refused(self):
        self.smoke_evidence("555")
        for only in ("'   '", "$'\\t'", "$' \\n '"):
            with self.subTest(only=only):
                p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only %s --smoke-passed 555 "
                            "--host-size 64KiB" % only)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn("--only names no job", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])
        self.assertEqual(self.manifests(), [])

    def test_a_wildcard_is_a_word_not_file_names(self):
        with open(os.path.join(self.root, "chase"), "w") as f:
            f.write("x\n")
        for only in ("smoke ch*", "smoke *", "smoke ?hase"):
            with self.subTest(only=only):
                p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only '%s'" % only)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn("--only names a job that does not exist", p.stderr)
                self.assertNotIn("ch*", p.stderr)
        self.assertEqual(self.sbatch_calls(), [])

    def test_duplicates_submit_once_in_canonical_order(self):
        p = self.sh("bash code/measure-cost-law/slurm/run_all.sh --only 'chase  smoke\tchase smoke'")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.submitted(), ["smoke.sbatch", "chase.sbatch"])


if __name__ == "__main__":
    unittest.main()
