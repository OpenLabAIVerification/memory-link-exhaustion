import os
import shutil
import tempfile
import unittest

import helpers
from mcl import report


def tmpdir(test):
    d = tempfile.mkdtemp(prefix="report-tables-1201-", dir=helpers.build_dir())
    test.addCleanup(shutil.rmtree, d, True)
    return d


class WithoutTheOption(unittest.TestCase):
    def test_an_unknown_bundle_name_is_refused(self):
        out = tmpdir(self)
        with self.assertRaises(SystemExit) as cm:
            report.tables(["runs-a"], out, peer_reference_bundle="nope")
        self.assertIn("is not one of the given runs directories", str(cm.exception))
        self.assertEqual(os.listdir(out), [])


class Manifests(unittest.TestCase):
    def manifest(self, lines):
        root = tmpdir(self)
        os.makedirs(os.path.join(root, "slurm-logs"))
        with open(os.path.join(root, "slurm-logs", "submitted-X"), "w") as f:
            f.write("\n".join(lines) + "\n")
        return report.manifests(root)

    def test_smoke_job_from_the_job_line(self):
        m = self.manifest(["# campaign: cluster=cluster-a", "# gate: smoke job submitted now", "job smoke 11 ",
                           "job latency 12 --dependency=afterok:11"])
        self.assertEqual(m[0][1:3], ("cluster-a", "11"))

    def test_smoke_job_from_the_gate_line_of_a_production_only_submission(self):
        m = self.manifest(["# campaign: cluster=cluster-a", "# gate: GATE OPEN: smoke job 7855 passed and binds this "
                           "submission (code 1121); report /x/smoke-report-j7855.json sha256 7e", "job cpu_route_64 7857 ",
                           "job cpu_route_128 7858 --dependency=afterany:7857"])
        self.assertEqual(m[0][1:3], ("cluster-a", "7855"))
        self.assertEqual(m[0][3], [("cpu_route_64", "7857"), ("cpu_route_128", "7858")])

    def test_no_smoke_job_without_either(self):
        m = self.manifest(["# campaign: cluster=cluster-a", "# gate: nothing", "job latency 12 "])
        self.assertIsNone(m[0][2])

    def test_a_job_line_wins_over_a_gate_line(self):
        m = self.manifest(["# campaign: cluster=cluster-a", "# gate: GATE OPEN: smoke job 5 passed and more", "job smoke 6 "])
        self.assertEqual(m[0][2], "6")


if __name__ == "__main__":
    unittest.main()
