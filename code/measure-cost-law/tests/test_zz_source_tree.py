import os
import unittest

import helpers


class TestSourceTreeAfterTheSuite(unittest.TestCase):
    def test_nothing_written_in_the_source_tree(self):
        self.assertEqual(helpers.source_tree_changes(), [])
        if not helpers.SOURCE_HAD_BUILD:
            self.assertFalse(os.path.exists(os.path.join(helpers.CODE_DIR, "build")),
                             "a test built the CPU program in the source tree")
        if not helpers.REPO_HAD_EXPERIMENTS:
            self.assertFalse(os.path.exists(helpers.REPO_EXPERIMENTS),
                             "a test left experiments/ in the repository root")


if __name__ == "__main__":
    unittest.main()
