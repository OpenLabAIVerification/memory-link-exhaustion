import json
import os
import unittest

import test_cpu_placement_late as late_tests

DETECT = late_tests.DETECT

SITE_HOOK = r'''
# test_placement_observation (test only). Imported at start-up by the bound child alone (the stand-in numactl puts this
# directory first on the launched program's PYTHONPATH). Wraps the two placement readers of mcl.numa and changes the
# reads made at ONE set-up site: the file that called numa.record.
import json, os, sys, warnings
warnings.filterwarnings("ignore", message=".*found in sys.modules.*", category=RuntimeWarning)  # -m mcl.numa
import mcl.numa as _numa

_SITE = os.environ.get("FAKE_SITE")                 # "runlog" or "detect"
_CPUS = os.environ.get("FAKE_SITE_CPUS")
_POLICY = os.environ.get("FAKE_SITE_POLICY")
_THEN = os.environ.get("FAKE_SITE_THEN")            # "unreadable": every policy read after the changed one
_LOG = os.environ.get("FAKE_LATE_LOG")
_n = {"cpus": 0, "policy": 0}
_seen = {"cpus": 0, "policy": 0}                    # reads made at the site
_after = {"policy": False}
_real_cpus, _real_policy = _numa.allowed_cpus, _numa.mempolicy_now


def _site():
    """The file (runlog, detect, ...) whose code called numa.record, or None outside numa.record."""
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_name == "record" and f.f_code.co_filename.endswith(os.path.join("mcl", "numa.py")):
            caller = f.f_back
            return os.path.splitext(os.path.basename(caller.f_code.co_filename))[0] if caller else None
        f = f.f_back
    return None


def _log(which, value, site):
    if _LOG:
        with open(_LOG, "a") as fh:
            fh.write(json.dumps({"reader": which, "read": _n[which], "value": value, "site": site}) + "\n")


def allowed_cpus():
    _n["cpus"] += 1
    site = _site()
    v = _real_cpus()
    if site == _SITE:
        _seen["cpus"] += 1
        if _CPUS and _seen["cpus"] == 1:
            v = _numa.parse_cpulist(_CPUS)
    _log("cpus", _numa.format_cpulist(v) if v is not None else None, site)
    return v


def mempolicy_now(proc=None):
    _n["policy"] += 1
    site = _site()
    v = _real_policy(proc)
    if _after["policy"]:
        v = (None, "unreadable (test hook)")
    elif site == _SITE:
        _seen["policy"] += 1
        if _POLICY and _seen["policy"] == 1:
            v = (None, "unreadable (test hook)") if _POLICY == "unreadable" else (_POLICY, None)
            if _THEN == "unreadable":
                _after["policy"] = True
    _log("policy", v[0], site)
    return v


_numa.allowed_cpus, _numa.mempolicy_now = allowed_cpus, mempolicy_now
'''


class Site(late_tests.Late):
    def setUp(self):
        late_tests.Late.setUp(self)
        with open(os.path.join(self.hook, "sitecustomize.py"), "w") as f:
            f.write(SITE_HOOK)

    def site_reads(self, which):
        if not os.path.exists(self.late_log):
            return []
        with open(self.late_log) as f:
            recs = [json.loads(line) for line in f if line.strip()]
        return [(r["site"], r["value"]) for r in recs if r["reader"] == which]

    def assertChangedAtSite(self, which, site, value):
        reads = self.site_reads(which)
        self.assertIn((site, value), reads, reads)
        first = reads[0]
        self.assertEqual(first, (None, "4-5" if which == "cpus" else "bind:1"), reads)


class MismatchConfinedToOneRead(Site):
    def test_cpu_mask_at_run_set_up(self):
        p = self.run_late(DETECT, self.out, FAKE_SITE="runlog", FAKE_SITE_CPUS="4")
        self.assertLateRefusal(p, self.out, "detect", "CPU mask 4, not 4-5")
        self.assertChangedAtSite("cpus", "runlog", "4")

    def test_policy_at_run_set_up(self):
        p = self.run_late(DETECT, self.out, FAKE_SITE="runlog", FAKE_SITE_POLICY="bind:0")
        self.assertLateRefusal(p, self.out, "detect", "memory policy bind:0, not bind:1")
        self.assertChangedAtSite("policy", "runlog", "bind:0")

    def test_cpu_mask_at_the_programs_record(self):
        p = self.run_late(DETECT, self.out, FAKE_SITE="detect", FAKE_SITE_CPUS="4")
        self.assertLateRefusal(p, self.out, "detect", "CPU mask 4, not 4-5")
        self.assertChangedAtSite("cpus", "detect", "4")

    def test_policy_at_the_programs_record(self):
        p = self.run_late(DETECT, self.out, FAKE_SITE="detect", FAKE_SITE_POLICY="bind:0")
        self.assertLateRefusal(p, self.out, "detect", "memory policy bind:0, not bind:1")
        self.assertChangedAtSite("policy", "detect", "bind:0")

    def test_one_read_per_check(self):
        p = self.run_late(DETECT, self.out, FAKE_SITE="none")
        meta = self.assertBoundRun(p, self.out, "detect", True)
        for which in ("cpus", "policy"):
            sites = [s for s, _ in self.site_reads(which)]
            self.assertEqual(sites.count("runlog"), 1, sites)
            self.assertEqual(sites.count("detect"), 1, sites)
        self.assertEqual((meta["numa"]["allowed_cpus_now"], meta["numa"]["mempolicy_now"]), ("4-5", "bind:1"))


class MismatchThenUnreadable(Site):
    def test_at_run_set_up(self):
        p = self.run_late(DETECT, self.out, FAKE_SITE="runlog", FAKE_SITE_POLICY="bind:0", FAKE_SITE_THEN="unreadable")
        self.assertLateRefusal(p, self.out, "detect", "memory policy bind:0, not bind:1")
        self.assertChangedAtSite("policy", "runlog", "bind:0")

    def test_at_the_programs_record(self):
        p = self.run_late(DETECT, self.out, FAKE_SITE="detect", FAKE_SITE_POLICY="bind:0", FAKE_SITE_THEN="unreadable")
        self.assertLateRefusal(p, self.out, "detect", "memory policy bind:0, not bind:1")
        self.assertChangedAtSite("policy", "detect", "bind:0")


class UnreadableIsNotAContradiction(Site):
    def test_policy_unreadable_at_each_site(self):
        for site in ("runlog", "detect"):
            out = "%s-%s" % (self.out, site)
            if os.path.exists(self.late_log):
                os.remove(self.late_log)
            if os.path.exists(self.log):
                os.remove(self.log)
            p = self.run_late(DETECT, out, FAKE_SITE=site, FAKE_SITE_POLICY="unreadable")
            meta = self.assertBoundRun(p, out, "detect", None if site == "detect" else True)
            self.assertIn((site, None), self.site_reads("policy"))
            if site == "detect":
                self.assertIn("memory policy cannot be read", meta["numa"]["binding_verified_reason"])


if __name__ == "__main__":
    unittest.main()
