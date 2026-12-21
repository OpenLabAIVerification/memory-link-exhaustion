"""Tests of paper_numbers.py: the formats, the comparison, and one run over data/.

Run from the repository root: python3 -m unittest discover -s reproduce
"""
import contextlib
import csv
import io
import os
import tempfile
import unittest

import paper_numbers as pn


class Formats(unittest.TestCase):
    def test_rounding_as_printed(self):
        self.assertEqual(pn.dec(3)(0.218128), "0.218")
        self.assertEqual(pn.dec(0)(1675.69), "1,676")
        self.assertEqual(pn.pct(2)(0.0015891), "0.16%")
        self.assertEqual(pn.sci(1)(22090170000.0), "2.2e10")
        self.assertEqual(pn.sci(1)(505822866), "5.1e8")
        self.assertEqual(pn.share("0.001"), "0.1%")
        self.assertEqual(pn.share("0.5"), "50%")
        self.assertEqual(pn.integer(131072), "131,072")

    def test_a_row_is_ok_only_when_the_rounded_value_equals_the_printed_one(self):
        ok = pn.evaluate({"place": "x", "quantity": "q", "printed": "8.2", "fmt": pn.dec(1), "fn": lambda: 8.158})
        bad = pn.evaluate({"place": "x", "quantity": "q", "printed": "8.2", "fmt": pn.dec(1), "fn": lambda: 8.25001})
        err = pn.evaluate({"place": "x", "quantity": "q", "printed": "8.2", "fmt": pn.dec(1), "fn": lambda: 1 / 0})
        self.assertEqual((ok["status"], ok["rounded"]), ("OK", "8.2"))
        self.assertEqual((bad["status"], bad["rounded"]), ("MISMATCH", "8.3"))
        self.assertEqual(err["status"], "MISMATCH")
        self.assertIn("ZeroDivisionError", err["computed"])

    def test_one(self):
        self.assertEqual(pn.one([3, 3, 3]), 3)
        self.assertEqual(pn.one([3, 1]), [1, 3])


class WholeRun(unittest.TestCase):
    """One run over data/ (about 15 s of processor time)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.csv = os.path.join(cls.tmp, "rows.csv")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cls.status = pn.main(["--csv", cls.csv])
        cls.stdout = out.getvalue()
        with open(cls.csv, newline="") as f:
            cls.rows = list(csv.DictReader(f))

    @classmethod
    def tearDownClass(cls):
        os.remove(cls.csv)
        os.rmdir(cls.tmp)

    def test_every_row_is_ok_and_the_exit_status_is_zero(self):
        bad = [r for r in self.rows if r["status"] != "OK"]
        self.assertEqual(bad, [])
        self.assertEqual(self.status, 0)

    def test_every_place_has_rows(self):
        for place in pn.PLACES:
            self.assertTrue(any(r["place"] == place for r in self.rows), place)

    def test_csv_and_printed_output_agree(self):
        self.assertIn("%d rows, %d OK, 0 MISMATCH" % (len(self.rows), len(self.rows)), self.stdout)

    def test_only_restricts_the_rows(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = pn.main(["--only", "Table 3"])
        lines = out.getvalue().splitlines()
        self.assertEqual(status, 0)
        self.assertTrue(all(ln.startswith("Table 3") for ln in lines[:-1]))
        self.assertEqual(len(lines) - 1, sum(1 for r in self.rows if r["place"] == "Table 3"))

    def test_a_wrong_printed_value_gives_exit_status_one(self):
        saved = pn.define_rows

        def with_wrong_row(d):
            saved(d)
            pn.row("Table 2", "deliberately wrong", "8.3", pn.dec(1), lambda: 8.158)
        pn.define_rows = with_wrong_row
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                status = pn.main(["--only", "Table 2"])
        finally:
            pn.define_rows = saved
        self.assertEqual(status, 1)
        self.assertIn("1 MISMATCH", out.getvalue())


if __name__ == "__main__":
    unittest.main()
