import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unittest

import helpers
from mcl import linkpool as LP
from mcl import spec

RUN_DIR = helpers.run_dir()
FAKE = os.path.join(RUN_DIR, "tests", "fakegpu")
CODE = helpers.CODE_DIR
SLURM = os.path.join(CODE, "slurm")

TINY = ["--numa-node", "none", "--pool-size", "96KiB", "--region-size", "64KiB", "--window-bytes", "4KiB",
        "--ring-windows", "8", "--guard", "2", "--inflight", "2", "--chains", "4", "--rounds", "3", "--fanouts", "8,4",
        "--reps", "4", "--passes", "2", "--warmup", "1", "--calib-windows", "16"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_prog(args, out_root, extra_env=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = FAKE + os.pathsep + RUN_DIR
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("SLURM_JOB_ID", "MCL_SMOKE_JOB", "MCL_HOST_SIZE", "MCL_CONSTRAINT", "SLURM_CLUSTER_NAME",
              "MCL_DEADLINE_UNIX", "MCL_DEADLINE_FROM"):
        env.pop(k, None)
    env.update(extra_env or {})
    cmd = [helpers.gpu_python(), "-m", "mcl.linkpool"] + list(args) + ["--out-root", out_root]
    return subprocess.run(cmd, cwd=RUN_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                          env=env)


def run_dirs(out_root):
    return sorted(os.path.join(out_root, d) for d in os.listdir(out_root) if d.startswith("linkpool-"))


class TestReference(unittest.TestCase):
    def test_skip_params(self):
        self.assertEqual(LP.skip_params("0"), (0, 0))
        self.assertEqual(LP.skip_params("1"), (0, 1))
        self.assertEqual(LP.skip_params("0.5"), (1 << 63, 0))
        self.assertEqual(LP.skip_params("0.01"), (spec.threshold("0.01"), 0))
        with self.assertRaises(ValueError):
            LP.skip_params("1.5")

    def test_buf_reads(self):
        self.assertEqual(LP.buf_reads("0.25", 64), 16)
        self.assertEqual(LP.buf_reads("0.25", 8), 2)
        self.assertEqual(LP.buf_reads("0.25", 2), 1)
        self.assertEqual(LP.buf_reads("0.1", 8), 1)
        self.assertEqual(LP.buf_reads("1", 8), 8)

    def test_skip_choice_share_and_determinism(self):
        key = LP.skip_key(11)
        for om in ("0.01", "0.1", "0.5"):
            thr, al = LP.skip_params(om)
            n = sum(LP.is_skipped(i, key, thr, al) for i in range(20000))
            self.assertAlmostEqual(n / 20000.0, float(om), delta=0.01, msg=om)
            again = sum(LP.is_skipped(i, key, thr, al) for i in range(20000))
            self.assertEqual(n, again)
        self.assertTrue(all(LP.is_skipped(i, key, 0, 1) for i in range(100)))
        self.assertFalse(any(LP.is_skipped(i, key, 0, 0) for i in range(100)))

    def test_chain_independent_of_mode_ondemand_counted(self):
        a = dict(dkey=spec.data_key(1), M=1000, W=8, pkey=LP.pool_key(1), win_lines=64, NP=24, R=8, n_read=6, head=30,
                 nonce_value=spec.nonce(1, 5), i=3, rounds=3, nu=8, kb=2)
        key = LP.skip_key(11)
        v0, n0 = LP.lp_chain_final(**a)
        v1, n1 = LP.lp_chain_final(skey=key, thr=0, all_=1, **a)
        thr, _ = LP.skip_params("0.5")
        v2, n2 = LP.lp_chain_final(skey=key, thr=thr, all_=0, **a)
        self.assertEqual(v0, v1)
        self.assertEqual(v0, v2)
        self.assertEqual(n0, 0)
        self.assertEqual(n1, 3 * 2)
        self.assertTrue(0 <= n2 <= n1)
        b = dict(a, head=31)
        self.assertNotEqual(LP.lp_chain_final(**b)[0], v0)


_EMU = {}


def emu_binary(W):
    if W not in _EMU:
        out = os.path.join(helpers.build_dir(), "emu_linkpool_%d" % W)
        helpers.compile_cmd(["c++", "-std=c++17", "-O1", "-pthread", "-DLINE_WORDS=%d" % W, "-DMCL_DETECT=0",
                             "-o", out, os.path.join(CODE, "tests", "emu", "emu_linkpool.cpp")])
        _EMU[W] = out
    return _EMU[W]


def emu_run(W, mode, M, dkey, pkey, NP, wl, R, n_read, head, nonce, c, rounds, nu, kb, block, skey, thr, all_,
            ring_thr=None):
    args = [mode] + [str(x) for x in (M, dkey, pkey, NP, wl, R, n_read, head, nonce, c, rounds, nu, kb, block, skey,
                                      thr, all_)]
    if ring_thr is not None:
        args.append(str(ring_thr))
    out = helpers.run([emu_binary(W)] + args)
    ans, finals, od = None, {}, {}
    for line in out.splitlines():
        p = line.split()
        if p[0] == "answer":
            ans = int(p[1], 16)
        elif p[0] == "final":
            finals[int(p[1])] = int(p[2], 16)
        elif p[0] == "ondemand":
            od[int(p[1])] = int(p[2])
    return ans, [finals[i] for i in range(c)], [od[i] for i in range(c)]


class TestEmulatedKernel(unittest.TestCase):
    M, NP, WL, R, NREAD, HEAD = 1000, 24, 64, 8, 6, 30

    def case(self, W, mode, nu, kb, omega, c=40, rounds=3, block=64):
        dkey, pkey, skey = spec.data_key(3), LP.pool_key(3), LP.skip_key(5)
        thr, al = LP.skip_params(omega)
        nonce = spec.nonce(3, 17)
        ans, finals, od = emu_run(W, mode, self.M, dkey, pkey, self.NP, self.WL, self.R, self.NREAD, self.HEAD, nonce,
                                  c, rounds, nu, kb, block, skey, thr, al)
        for i in range(c):
            v, n = LP.lp_chain_final(dkey, self.M, W, pkey, self.WL, self.NP, self.R, self.NREAD, self.HEAD, nonce, i,
                                     rounds, nu, kb, skey, thr, al)
            self.assertEqual(finals[i], v, "chain %d (%s, W=%d, nu=%d, omega=%s)" % (i, mode, W, nu, omega))
            self.assertEqual(od[i], n, "on-demand reads of chain %d" % i)
        self.assertEqual(ans, spec.answer_from_finals(finals))
        return ans, od

    def test_warp_every_mode_64B(self):
        answers = set()
        for omega in ("0", "0.5", "1"):
            for nu, kb in ((8, 2), (64, 16)):
                ans, od = self.case(8, "warp", nu, kb, omega)
                answers.add((nu, ans))
                if omega == "0":
                    self.assertEqual(sum(od), 0)
                if omega == "1":
                    self.assertEqual(sum(od), 40 * 3 * kb)
        self.assertEqual(len(answers), 2)

    def test_thread_mode_and_128B_lines(self):
        self.case(8, "thread", 8, 2, "0.5", block=32)
        self.case(16, "warp", 8, 2, "0.5", c=8)

    def test_negative_control_missing_windows_change_the_answer(self):
        dkey, pkey, skey = spec.data_key(3), LP.pool_key(3), LP.skip_key(5)
        nonce = spec.nonce(3, 17)
        ans, finals, od = emu_run(8, "warp", self.M, dkey, pkey, self.NP, self.WL, self.R, self.NREAD, self.HEAD,
                                  nonce, 40, 3, 8, 2, 64, skey, 0, 0, ring_thr=1 << 63)
        ref = [LP.lp_chain_final(dkey, self.M, 8, pkey, self.WL, self.NP, self.R, self.NREAD, self.HEAD, nonce, i,
                                 3, 8, 2)[0] for i in range(40)]
        self.assertGreater(sum(1 for a, b in zip(finals, ref) if a != b), 10)
        self.assertEqual(sum(od), 0)


def stream_rows(n, period=1000, skipped=(), issue_lead=500):
    rows = []
    for i in range(n):
        sk = i in skipped
        pub = 10000 + i * period
        rows.append({"index": i, "skipped": int(sk), "issue_ns": "" if sk else pub - issue_lead, "publish_ns": pub})
    return rows


class TestValidity(unittest.TestCase):
    R, NREAD = 8, 6

    def test_valid(self):
        v = LP.StreamView(stream_rows(40))
        self.assertEqual(LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 31000), [])

    def test_overwrite_of_a_readable_slot(self):
        v = LP.StreamView(stream_rows(40))
        why = LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 32600)
        self.assertEqual(len(why), 1)
        self.assertIn("index 23 into readable slot 7", why[0])

    def test_guard_windows_may_be_written(self):
        v = LP.StreamView(stream_rows(40))
        self.assertEqual(LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 32400), [])

    def test_withheld_index_writes_nothing(self):
        v = LP.StreamView(stream_rows(40, skipped={23, 24}))
        self.assertEqual(LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 34400), [])
        self.assertTrue(LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 34600))

    def test_overwrite_two_rounds_later_when_the_next_was_withheld(self):
        v = LP.StreamView(stream_rows(60, skipped=set(range(21, 29))))
        self.assertEqual(LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 40400), [])
        why = LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 41000)
        self.assertEqual(len(why), 1)
        self.assertIn("index 31 into readable slot 7 (window 15)", why[0])

    def test_slot_of_a_withheld_readable_window_may_be_written(self):
        v = LP.StreamView(stream_rows(40, skipped={15}))
        self.assertEqual(LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 33400), [])
        self.assertIn("index 24", LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 33600)[0])

    def test_everything_withheld_reads_no_slot(self):
        v = LP.StreamView(stream_rows(200, skipped=set(range(0, 190))))
        self.assertEqual(LP.launch_validity(v, 20, self.NREAD, self.R, 0, 30100, 10**9), [])

    def test_head_published_late_stale_and_block(self):
        v = LP.StreamView(stream_rows(40))
        self.assertIn("published after", LP.launch_validity(v, 20, self.NREAD, self.R, 0, 29000, 29500)[0])
        self.assertIn("older", LP.launch_validity(v, 20, self.NREAD, self.R, 0, 31500, 31600)[0])
        self.assertIn("before this block", LP.launch_validity(v, 20, self.NREAD, self.R, 16, 30100, 31000)[0])
        self.assertIn("never published", LP.launch_validity(v, 45, self.NREAD, self.R, 0, 30100, 31000)[0])

    def test_end_of_log_is_after_the_launch(self):
        v = LP.StreamView(stream_rows(22))
        self.assertEqual(LP.launch_validity(v, 21, self.NREAD, self.R, 0, 31100, 99999), [])

    def test_log_must_be_contiguous(self):
        rows = stream_rows(5)
        rows[3]["index"] = 4
        with self.assertRaises(ValueError):
            LP.StreamView(rows)


def write_rows(path, rows):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def synthetic_run(d):
    os.makedirs(d)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"program": "linkpool", "args": {"modes": ["nostream", "honest", "withhold:0.5", "withhold:1"]},
                   "calibration": {"rate_Bps": 5e10}}, f)
    rows = []

    def add(mode, ms, valid=1, hold=1, warm=0):
        rows.append({"launch": len(rows), "mode": mode, "fanout": 8, "kb": 2, "warmup": warm, "timing": "service",
                     "device_service_ms": ms, "chain_ms": ms * 0.9, "hold_ok": hold, "valid": valid,
                     "check_ok": 1, "ondemand_total": 0 if mode in ("nostream", "honest") else 5,
                     "delivered_bytes_during": 200, "t_enq_ns": 0, "t_done_ns": 2000})
    for ms in (0.9, 1.0, 1.1):
        add("nostream", ms)
    for ms in (1.0, 1.1, 1.2):
        add("honest", ms)
    add("honest", 9.0, warm=1)
    for ms in (2.0, 2.2):
        add("withhold:1", ms)
    add("withhold:1", 0.5, valid=0)
    for ms in (1.15, 1.3, 1.25):
        add("withhold:0.5", ms)
    add("withhold:0.5", 50.0, hold=0)
    write_rows(os.path.join(d, "results.csv"), rows)
    srows = []
    t0 = 10**9
    for k in range(300):
        srows.append({"index": k, "pool_window": k, "slot": k % 8, "mode": "honest", "skipped": 0, "bytes": 100,
                      "issue_ns": t0 + k * 10**7 - 5, "complete_ns": t0 + k * 10**7 - 1, "publish_ns": t0 + k * 10**7})
    write_rows(os.path.join(d, "stream.csv"), srows)
    write_rows(os.path.join(d, "blocks.csv"), [
        {"pass": 0, "block": 0, "mode": "honest", "first_index": 0, "switch_ns": 0, "ready_ns": t0,
         "launches_end_ns": t0 + 10, "end_ns": t0 + 3 * 10**9 + 5, "head_at_ready": 0, "head_at_end": 299},
        {"pass": 0, "block": 1, "mode": "nostream", "first_index": 300, "switch_ns": t0 + 3 * 10**9 + 5,
         "ready_ns": t0 + 4 * 10**9, "launches_end_ns": 0, "end_ns": t0 + 6 * 10**9, "head_at_ready": 299,
         "head_at_end": 299}])
    return d


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.join(helpers.build_dir(), "summary-%d" % time.monotonic_ns())
        self.rdir = synthetic_run(os.path.join(self.tmp, "linkpool-x"))

    def test_cells(self):
        rows, srows = LP.write_summary(self.rdir)
        by = {r["mode"]: r for r in rows}
        self.assertEqual(by["honest"]["n_valid"], 3)
        self.assertAlmostEqual(by["honest"]["median_ms"], 1.1)
        self.assertAlmostEqual(by["honest"]["honest_cost_vs_nostream_ms"], 0.1)
        self.assertAlmostEqual(by["honest"]["honest_share_above_nostream_max"], 1 / 3.0)
        w1 = by["withhold:1"]
        self.assertEqual((w1["n_timed"], w1["n_valid"], w1["n_invalid"]), (3, 2, 1))
        self.assertAlmostEqual(w1["median_ms"], 2.1)
        self.assertEqual(w1["share_above_honest_max"], 1.0)
        self.assertEqual(w1["auc_vs_honest"], 1.0)
        self.assertEqual(by["honest"]["auc_vs_honest"], 0.5)
        self.assertAlmostEqual(w1["share_above_honest_max_all_usable"], 2 / 3.0)
        w5 = by["withhold:0.5"]
        self.assertEqual((w5["n_hold_failures"], w5["n_valid"]), (1, 3))
        self.assertAlmostEqual(w5["share_above_honest_max"], 2 / 3.0)
        self.assertTrue(os.path.isfile(os.path.join(self.rdir, "summary.csv")))

    def test_stream_rates_and_link(self):
        link = os.path.join(self.tmp, "link-y")
        os.makedirs(link)
        rows = []
        for k, (z, s, ms) in enumerate([(2**25, 1, 0.64), (2**25, 1, 0.62), (2**25, 1, 0.66), (2**30, 1, 20.0),
                                        (2**30, 1, 19.0), (2**30, 1, 19.5)]):
            rows.append({"kind": "bulk", "direction": "h2d", "bytes": z, "streams": s, "warmup": 0, "verified": 1,
                         "event_ms": ms, "host_ns": int(ms * 1.1e6)})
        rows.append({"kind": "bulk", "direction": "h2d", "bytes": 2**30, "streams": 1, "warmup": 0, "verified": 0,
                     "event_ms": 1.0, "host_ns": 1100000})
        write_rows(os.path.join(link, "results.csv"), rows)
        _, srows = LP.write_summary(self.rdir, link_run=link)
        by = {r["mode"]: r for r in srows}
        for k in ("bins_1s", "rate_GBps_median", "rate_GBps_p10", "rate_GBps_p90"):
            self.assertNotIn(k, by["honest"])
        self.assertAlmostEqual(by["honest"]["delivered_GBps_launches"], 100 / 10.0)
        self.assertAlmostEqual(by["honest"]["delivered_GBps_refs"], 299 * 100 / (3e9 - 5))
        self.assertAlmostEqual(by["honest"]["delivered_GBps_block"], 300 * 100 / (3e9 + 5))
        self.assertEqual(by["honest"]["n_blocks_launches"], 1)
        self.assertEqual((by["nostream"]["n_blocks_launches"], by["nostream"]["delivered_GBps_launches"]), (0, ""))
        self.assertEqual(by["nostream"]["delivered_GBps_block"], 0.0)
        self.assertAlmostEqual(by["honest"]["calibration_GBps"], 50.0)
        self.assertAlmostEqual(by["honest"]["link_h2d_GBps"], 2**30 / 0.0195 / 1e9, places=3)
        self.assertIn("bulk h2d 1073741824 bytes", by["honest"]["link_source"])

    def test_offline_command(self):
        out = os.path.join(self.tmp, "offline")
        os.makedirs(out)
        env = dict(os.environ, PYTHONPATH=RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-m", "mcl.linkpool", "summarize", self.rdir, "--out", out], cwd=RUN_DIR,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("withhold:1", p.stdout)
        self.assertIn("honest vs nostream", p.stdout)
        self.assertTrue(os.path.isfile(os.path.join(out, "linkpool-x", "summary.csv")))
        self.assertFalse(os.path.exists(os.path.join(self.rdir, "summary.csv")))

    def test_old_records_without_the_new_inputs(self):
        rows, _ = LP.write_summary(self.rdir)
        w1 = {r["mode"]: r for r in rows}["withhold:1"]
        self.assertNotIn("n_withheld_in_view", w1)
        self.assertEqual(w1["censor_horizon_ms"], "")
        self.assertEqual(w1["censored"], "CENSORED")
        self.assertIn("not known for this run directory", w1["note"])


def summary_run(d, cells, honest_ms, meta_extra=None, blocks=None, stream=None):
    os.makedirs(d)
    modes = ["honest"] + sorted(cells)
    meta = {"program": "linkpool", "args": {"modes": modes, "ring_windows": 128, "guard": 64, "inflight": 4},
            "plan": {"ring": {"window_bytes": 100}},
            "calibration": {"rate_Bps": 1e4, "pace_ns": 610000.0, "median_window_ns": 600000}}
    for k, v in (meta_extra or {}).items():
        meta[k] = v
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f)
    rows = []

    def add(mode, ms, valid, rw, why=""):
        rows.append({"launch": len(rows), "block": 0, "mode": mode, "omega": LP.omega_of(mode), "fanout": 64,
                     "kb": 16, "warmup": 0, "timing": "service", "device_service_ms": ms, "chain_ms": ms * 0.9,
                     "hold_ok": 1, "valid": valid, "invalid_reason": why, "check_ok": 1, "n_read": 64,
                     "readable_withheld": rw, "ondemand_total": 0 if rw == 0 else 100 * rw,
                     "delivered_bytes_during": 0, "t_enq_ns": 0, "t_done_ns": 1000})
    for ms in honest_ms:
        add("honest", ms, 1, 0)
    for mode in sorted(cells):
        for c in cells[mode]:
            add(mode, *c)
    write_rows(os.path.join(d, "results.csv"), rows)
    write_rows(os.path.join(d, "stream.csv"), stream or [
        {"index": 0, "pool_window": 0, "slot": 0, "mode": "honest", "skipped": 0, "bytes": 100, "issue_ns": 1,
         "complete_ns": 2, "due_ns": "", "publish_ns": 3}])
    write_rows(os.path.join(d, "blocks.csv"), blocks or [
        {"pass": 0, "block": 0, "mode": "honest", "first_index": 0, "switch_ns": 0, "ready_ns": 0,
         "launches_end_ns": 5, "end_ns": 10, "head_at_ready": 0, "head_at_end": 0}])
    return d


def summarize_printed(d):
    env = dict(os.environ, PYTHONPATH=RUN_DIR, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-m", "mcl.linkpool", "summarize", d], cwd=RUN_DIR, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True, env=env)
    return p


OVERWRITE = "the copy of index 999 into readable slot 7 (window 871) was issued 1.000 ms before the launch ended"


class TestSummaryColumns(unittest.TestCase):
    HONEST = [1.0 + 0.01 * k for k in range(21)]

    def tmp(self, name):
        return os.path.join(helpers.build_dir(), "columns-%s-%d" % (name, time.monotonic_ns()))

    def test_omega_001_half_the_launches_see_nothing_withheld(self):
        cell = [(1.0 + 0.01 * k, 1, 0) for k in range(20)] + [(5.0 + 0.05 * k, 1, 1 + k % 3) for k in range(20)]
        d = summary_run(self.tmp("w001"), {"withhold:0.01": cell}, self.HONEST)
        rows, _ = LP.write_summary(d)
        w = {r["mode"]: r for r in rows}["withhold:0.01"]
        self.assertEqual((w["n_nothing_withheld_in_view"], w["n_withheld_in_view"]), (20, 20))
        self.assertEqual(w["n_nothing_withheld_in_view_all_usable"], 20)
        self.assertAlmostEqual(w["share_nothing_withheld_in_view"], 0.5)
        self.assertAlmostEqual(w["expected_share_nothing_withheld_in_view"], 0.99 ** 64)
        self.assertAlmostEqual(w["expected_share_nothing_withheld_in_view"], 0.5256, places=4)
        self.assertEqual((w["n_read"], w["R"], w["guard"]), (64, 128, 64))
        self.assertAlmostEqual(w["share_above_honest_max"], 0.5)
        self.assertAlmostEqual(w["share_above_honest_max_withheld_in_view"], 1.0)
        self.assertAlmostEqual(w["auc_vs_honest_withheld_in_view"], 1.0)
        self.assertLess(w["auc_vs_honest"], 0.8)
        self.assertAlmostEqual(w["median_ms_withheld_in_view"], 5.475)
        self.assertAlmostEqual(w["ratio_to_honest_withheld_in_view"], 5.475 / 1.10)
        self.assertAlmostEqual(w["share_above_honest_max_all_usable_withheld_in_view"], 1.0)
        self.assertIn("(1 - omega)^(R - g) = (1 - 0.01)^64 = 0.5256", w["note"])
        self.assertIn("n_read = R - g = 128 - 64 = 64", w["note"])
        self.assertIn("exposure, not a recorded fetch", w["note"])
        self.assertIn("no on-demand reads", w["note"])
        self.assertIn("at least one withheld window in view", w["note"])
        self.assertIn("ondemand_total counts the observed fetches", w["note"])
        self.assertNotIn("an honest launch", w["note"])
        p = summarize_printed(d)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("no withheld window in view (no on-demand reads; exposure, not a fetch count: ondemand_total): "
                      "20 of 40 valid launches (20 of 40 usable); "
                      "expected share (1 - omega)^(R - g) = (1 - 0.01)^(128 - 64) = 0.5256 (n_read 64)", p.stdout)
        self.assertIn("launches with >= 1 withheld window in view: n 20; median 5.4750, x_hon 4.977, share 1.00, "
                      "auc 1.00", p.stdout)
        h = {r["mode"]: r for r in rows}["honest"]
        self.assertNotIn("n_withheld_in_view", h)

    def test_conditional_columns_with_invalid_launches_and_omega_1(self):
        cell = [(1.05, 1, 0), (3.0, 1, 2), (4.0, 1, 1), (9.0, 0, 1, OVERWRITE)]
        d = summary_run(self.tmp("wcond"), {"withhold:0.1": cell, "withhold:1": [(8.0, 1, 64), (8.5, 1, 64)]}, self.HONEST)
        by = {r["mode"]: r for r in LP.write_summary(d)[0]}
        w = by["withhold:0.1"]
        self.assertEqual((w["n_withheld_in_view"], w["n_withheld_in_view_all_usable"]), (2, 3))
        self.assertEqual(w["n_nothing_withheld_in_view"], 1)
        self.assertAlmostEqual(w["median_ms_withheld_in_view"], 3.5)
        self.assertAlmostEqual(w["median_all_usable_ms_withheld_in_view"], 4.0)
        self.assertAlmostEqual(w["expected_share_nothing_withheld_in_view"], 0.9 ** 64)
        w1 = by["withhold:1"]
        self.assertEqual((w1["n_nothing_withheld_in_view"], w1["expected_share_nothing_withheld_in_view"]), (0, 0.0))

    def test_expected_share_against_the_actual_skip_choice(self):
        key = LP.skip_key(12345)
        thr, al = LP.skip_params("0.01")
        n_read, n = 64, 3000
        none = sum(1 for h in range(n_read - 1, n_read * n, n_read)
                   if not any(LP.is_skipped(i, key, thr, al) for i in range(h + 1 - n_read, h + 1)))
        expected = 0.99 ** 64
        sd = (expected * (1 - expected) / n) ** 0.5
        self.assertLess(abs(none / float(n) - expected), 4 * sd, (none, n, expected))

    def test_invalids_exactly_the_slowest_launches(self):
        cell = [(10.0 + k, 1, 30) for k in range(10)] + [(40.0 + k, 0, 30, OVERWRITE) for k in range(10)]
        d = summary_run(self.tmp("cens"), {"withhold:0.5": cell}, self.HONEST)
        rows, _ = LP.write_summary(d)
        w = {r["mode"]: r for r in rows}["withhold:0.5"]
        self.assertEqual((w["n_valid"], w["n_invalid"], w["n_invalid_overwrite"]), (10, 10, 10))
        self.assertAlmostEqual(w["median_ms"], 14.5)
        self.assertAlmostEqual(w["max_ms"], 19.0)
        self.assertAlmostEqual(w["median_all_usable_ms"], 29.5)
        self.assertAlmostEqual(w["max_all_usable_ms"], 49.0)
        self.assertAlmostEqual(w["p99_all_usable_ms"], 48.81)
        self.assertGreater(w["p99_all_usable_ms"], w["p99_ms"])
        self.assertAlmostEqual(w["ratio_to_honest_all_usable"], 29.5 / 1.10)
        self.assertAlmostEqual(w["invalid_share"], 0.5)
        self.assertEqual(w["censored"], "CENSORED")
        self.assertAlmostEqual(w["censor_horizon_ms"], (64 + 1 - 4) * 0.61)
        self.assertIn("(64 + 1 - 4) x 610000 ns (meta.json calibration pace_ns) = 37.210 ms", w["note"])
        h = {r["mode"]: r for r in rows}["honest"]
        self.assertEqual(h["censored"], "")
        self.assertIn("(not censored here)", h["note"])
        p = summarize_printed(d)
        self.assertEqual(p.returncode, 0, p.stderr)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("64     withhold:0.5")][0]
        for s in ("14.5000", "29.5000", "49.0000", "26.818", "CENSORED"):
            self.assertIn(s, line)
        self.assertIn("CENSORED: 10 of 20 usable launches invalid (50.0 % > 5 %; 10 by a copy into a read slot): "
                      "selection may bias the valid-only times; nominal time to a possible overwrite under steady "
                      "delivery (not a bound on valid times) about (g + 1 - inflight) x T_w = 37.210 ms; "
                      "read invalid_reason / n_invalid_overwrite and both distributions", p.stdout)
        for text in (w["note"], p.stdout):
            for old in ("are cut at", "understate", "whatever else", "cannot exceed", "guaranteed"):
                self.assertNotIn(old, text)
        self.assertIn("POSSIBLE overwrite under steady delivery", w["note"])
        self.assertIn("not a bound on valid times", w["note"])
        self.assertIn("selection may bias the valid-only times", w["note"])
        self.assertIn("read invalid_reason / n_invalid_overwrite", w["note"])

    def test_censoring_threshold_and_horizon_fallback(self):
        ok = [(1.5 + 0.01 * k, 1, 3) for k in range(19)] + [(9.0, 0, 3, OVERWRITE)]
        bad = [(1.5 + 0.01 * k, 1, 3) for k in range(18)] + [(9.0, 0, 3, OVERWRITE), (9.5, 0, 3, "head 5 ...")]
        d = summary_run(self.tmp("thr"), {"withhold:0.1": ok, "withhold:1": bad}, self.HONEST,
                   meta_extra={"calibration": {"median_window_ns": 500000}})
        by = {r["mode"]: r for r in LP.write_summary(d)[0]}
        self.assertEqual(by["withhold:0.1"]["censored"], "")
        self.assertAlmostEqual(by["withhold:0.1"]["invalid_share"], 0.05)
        self.assertEqual(by["withhold:1"]["censored"], "CENSORED")
        self.assertEqual(by["withhold:1"]["n_invalid_overwrite"], 1)
        self.assertAlmostEqual(by["withhold:1"]["censor_horizon_ms"], 61 * 0.5)
        self.assertIn("meta.json calibration median_window_ns", by["withhold:1"]["note"])

    def test_launch_period_and_reference_phase_apart(self):
        srows, brows = [], []
        t = 10**9

        def stream(t0, t1, period):
            k = 0
            while t0 + k * period < t1:
                srows.append({"index": len(srows), "pool_window": 0, "slot": 0, "mode": "honest", "skipped": 0,
                              "bytes": 100, "issue_ns": "", "complete_ns": "", "due_ns": "",
                              "publish_ns": t0 + k * period})
                k += 1
        stream(t, t + 10**9, 10**7)
        stream(t + 10**9, t + 3 * 10**9, 2 * 10**7)
        brows.append({"pass": 0, "block": 0, "mode": "honest", "first_index": 0, "switch_ns": t - 10, "ready_ns": t,
                      "launches_end_ns": t + 10**9, "end_ns": t + 3 * 10**9, "head_at_ready": 0, "head_at_end": 0})
        t2 = t + 4 * 10**9
        stream(t2, t2 + 5 * 10**8, 5 * 10**6)
        stream(t2 + 5 * 10**8, t2 + 10**9, 10**7)
        brows.append({"pass": 1, "block": 1, "mode": "honest", "first_index": 0, "switch_ns": t2 - 10, "ready_ns": t2,
                      "launches_end_ns": t2 + 5 * 10**8, "end_ns": t2 + 10**9, "head_at_ready": 0, "head_at_end": 0})
        d = summary_run(self.tmp("rate"), {}, self.HONEST, blocks=brows, stream=srows)
        raw = LP.pace_rates(srows, brows, [])["honest"]
        for i in range(3):
            self.assertEqual(raw["launches"][i] + raw["refs"][i], raw["block"][i])
        _, ss = LP.write_summary(d)
        s = {r["mode"]: r for r in ss}["honest"]
        launches = (100 + 100) * 100 / 1.5e9
        refs = (100 + 50) * 100 / 2.5e9
        self.assertAlmostEqual(s["delivered_GBps_launches"], launches)
        self.assertAlmostEqual(s["delivered_GBps_refs"], refs)
        self.assertAlmostEqual(s["refs_vs_launches_delivered"], refs / launches - 1)
        self.assertAlmostEqual(s["delivered_GBps_block"], 350 * 100 / 4e9)
        self.assertEqual(s["n_blocks_launches"], 2)
        self.assertAlmostEqual(s["delivered_GBps_launches_block_min"], 1e4 / 1e9)
        self.assertAlmostEqual(s["delivered_GBps_launches_block_max"], 2e4 / 1e9)
        self.assertAlmostEqual(s["delivered_GBps_launches_block_median"], 1.5e4 / 1e9)
        self.assertAlmostEqual(s["indices_per_s_launches"], 200 / 1.5)
        self.assertIn("INCLUDES THE HARNESS'S REFERENCE PHASE", s["pace_note"])
        p = summarize_printed(d)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("over the whole block (includes the harness's reference phase) | the launch train", p.stdout)
        self.assertIn("in the broad launch period [ready, launches end]", p.stdout)
        self.assertIn("read delivered_GBps_train below beside it", p.stdout)
        self.assertIn("BROAD launch period", s["pace_note"])
        self.assertIn("CPU reference chains, before the first recorded enqueue", s["pace_note"])
        self.assertIn("read delivered_GBps_train beside it", s["pace_note"])
        self.assertNotIn("1 s bins", p.stdout)


class FakeRunBase(unittest.TestCase):
    extra_env = None
    extra_args = ()

    @classmethod
    def setUpClass(cls):
        cls.out = os.path.join(helpers.build_dir(), "%s-%d" % (cls.__name__, time.monotonic_ns()))
        os.makedirs(cls.out)
        cls.p = run_prog(TINY + list(cls.extra_args), cls.out, cls.extra_env)
        dirs = run_dirs(cls.out)
        cls.d = dirs[0] if dirs else None
        if cls.d:
            with open(os.path.join(cls.d, "meta.json")) as f:
                cls.meta = json.load(f)
            cls.rows = read_csv(os.path.join(cls.d, "results.csv"))
            cls.stream = read_csv(os.path.join(cls.d, "stream.csv"))
            cls.blocks = read_csv(os.path.join(cls.d, "blocks.csv"))


class TestFakeRun(FakeRunBase):
    extra_env = {"MCL_DEADLINE_UNIX": str(int(time.time()) + 7200), "MCL_DEADLINE_FROM": "test"}

    def test_exit_and_records(self):
        self.assertEqual(self.p.returncode, 0, self.p.stderr[-3000:])
        self.assertEqual(self.meta["status"], "ok")
        self.assertTrue(self.meta["checks_ok"])
        for f in ("results.csv", "stream.csv", "blocks.csv", "summary.csv", "stream_summary.csv", "meta.json",
                  "stdout.log", "stderr.log"):
            self.assertTrue(os.path.isfile(os.path.join(self.d, f)), f)
        plan = self.meta["plan"]
        self.assertEqual(plan["pool"]["windows_NP"], 24)
        self.assertEqual(plan["host_pinned_bytes_max"], 96 * 1024)
        self.assertIn("no other work", self.meta["no_secret_workload"])
        self.assertIn("calibration", self.meta)
        self.assertGreater(self.meta["calibration"]["median_window_ns"], 0)

    def test_stream_order_and_ring_bookkeeping(self):
        R, NP = 8, 24
        last = -1
        for k, r in enumerate(self.stream):
            i = int(r["index"])
            self.assertEqual(i, k)
            self.assertEqual(int(r["slot"]), i % R)
            self.assertEqual(int(r["pool_window"]), i % NP)
            pub = int(r["publish_ns"])
            self.assertGreaterEqual(pub, last)
            last = pub
            if r["skipped"] == "0":
                self.assertLessEqual(int(r["issue_ns"]), int(r["complete_ns"]))
                self.assertLessEqual(int(r["complete_ns"]), pub)
                self.assertEqual(int(r["bytes"]), 4096)
            else:
                self.assertEqual((r["issue_ns"], r["complete_ns"], r["bytes"]), ("", "", "0"))

    def test_withheld_choice_recorded_and_paced(self):
        key = int(self.meta["plan"]["skip_key"], 16)
        pace = self.meta["calibration"]["pace_ns"]
        self.assertGreater(pace, 0)
        self.assertEqual(self.meta["streamer"]["pacing"]["pace_ns"], pace)
        seen = set()
        prev = None
        for r in self.stream:
            mode = r["mode"]
            if mode.startswith("withhold:"):
                thr, al = LP.skip_params(LP.omega_of(mode))
                self.assertEqual(r["skipped"] == "1", LP.is_skipped(int(r["index"]), key, thr, al))
                seen.add(mode)
                self.assertGreaterEqual(int(r["publish_ns"]), int(r["due_ns"]), r)
                if prev is not None and prev["mode"] == mode:
                    self.assertGreaterEqual(int(r["due_ns"]) - int(prev["due_ns"]), int(pace) - 1, r)
            else:
                self.assertEqual(r["skipped"], "0", r)
                self.assertEqual(r["due_ns"], "", r)
            prev = r
        self.assertEqual(seen, {"withhold:0", "withhold:0.01", "withhold:0.1", "withhold:0.5", "withhold:1"})
        self.assertFalse(any(r["skipped"] == "1" for r in self.stream if r["mode"] == "withhold:0"))

    def test_budget_enforced_admits_every_unit_in_the_driver_order(self):
        b = self.meta["budget"]
        self.assertTrue(b["enforced"])
        self.assertEqual(b["decision"], {"stopped": False})
        self.assertEqual(b["units_done"], b["plan"]["units"])
        self.assertEqual(b["plan"]["by_kind"], {"launch": len(self.rows), "block": len(self.blocks)})

    def test_stream_summary_pace_columns(self):
        with open(os.path.join(self.d, "stream_summary.csv")) as f:
            srows = {r["mode"]: r for r in csv.DictReader(f)}
        self.assertEqual(srows["withhold:0"]["bandwidth_comparison"], "control (paced, nothing withheld)")
        self.assertEqual(srows["honest"]["bandwidth_comparison"], "reference (honest)")
        for m in ("honest", "withhold:0", "withhold:1"):
            self.assertGreater(float(srows[m]["indices_per_s_block"]), 0, m)
            self.assertNotEqual(srows[m]["indices_per_s_train"], "", m)
        self.assertEqual(float(srows["withhold:1"]["delivered_GBps_block"]), 0.0)
        for m in ("withhold:0.01", "withhold:0.1", "withhold:0.5", "withhold:1"):
            self.assertTrue(srows[m]["bandwidth_comparison"] == "OK"
                            or srows[m]["bandwidth_comparison"].startswith("DIAGNOSTIC: "), m)
            self.assertNotEqual(srows[m]["publish_late_ms_median"], "", m)

    def test_summary_columns_on_the_fake_run(self):
        with open(os.path.join(self.d, "summary.csv")) as f:
            cells = list(csv.DictReader(f))
        horizon = (2 + 1 - 2) * self.meta["calibration"]["pace_ns"] / 1e6
        for c in cells:
            nv, ni = int(c["n_valid"]), int(c["n_invalid"])
            self.assertEqual(c["censored"] == "CENSORED", ni > 0.05 * (nv + ni), c["mode"])
            self.assertAlmostEqual(float(c["censor_horizon_ms"]), horizon)
            if nv + ni:
                self.assertNotEqual(c["median_all_usable_ms"], "")
                self.assertGreaterEqual(float(c["max_all_usable_ms"]), float(c["max_ms"] or 0))
            if c["mode"].startswith("withhold:"):
                mine = [r for r in self.rows if r["mode"] == c["mode"] and r["fanout"] == c["fanout"]
                        and r["warmup"] == "0" and r["valid"] == "1" and r["hold_ok"] == "1"]
                self.assertEqual(int(c["n_nothing_withheld_in_view"]),
                                 sum(1 for r in mine if r["readable_withheld"] == "0"), c["mode"])
                om = float(LP.omega_of(c["mode"]))
                self.assertAlmostEqual(float(c["expected_share_nothing_withheld_in_view"]), (1 - om) ** 6)
            else:
                self.assertEqual(c.get("n_nothing_withheld_in_view", ""), "")
        with open(os.path.join(self.d, "stream_summary.csv")) as f:
            srows = {r["mode"]: r for r in csv.DictReader(f)}
        self.assertNotIn("bins_1s", srows["honest"])
        self.assertGreater(float(srows["honest"]["delivered_GBps_launches"]), 0)
        self.assertNotEqual(srows["honest"]["delivered_GBps_refs"], "")
        self.assertEqual(int(srows["honest"]["n_blocks_launches"]), 2)

    def test_nostream_blocks_issue_nothing(self):
        issued = sorted(int(r["issue_ns"]) for r in self.stream if r["issue_ns"])
        n = 0
        for b in self.blocks:
            if b["mode"] == "nostream":
                n += 1
                lo, hi = int(b["ready_ns"]), int(b["end_ns"])
                self.assertFalse([t for t in issued if lo <= t < hi], b)
                self.assertEqual(b["head_at_ready"], b["head_at_end"])
        self.assertEqual(n, 2)

    def test_blocks_in_the_seeded_order(self):
        import argparse
        a = argparse.Namespace(order_seed=12345, reps=4, passes=2, modes=list(LP.MODES), warmup=1, fanouts=[8, 4])
        plan = LP.plan_launches(a)
        self.assertEqual([(int(b["pass"]), b["mode"]) for b in self.blocks], [(ps, m) for ps, m, _ in plan])
        self.assertEqual([(int(r["pass"]), r["mode"], int(r["fanout"]), int(r["warmup"])) for r in self.rows],
                         [(ps, m, nu, wu) for ps, m, items in plan for nu, wu, _, _ in items])

    def test_launch_rows(self):
        self.assertEqual(len(self.rows), 14 * (2 + 2 * 2) // 1)
        for r in self.rows:
            kb = int(r["kb"])
            self.assertEqual(int(r["buf_reads"]), 4 * 3 * kb)
            h = int(r["head_gpu"])
            self.assertEqual(int(r["i_lo"]), h + 1 - 6)
            self.assertGreaterEqual(h, int(r["head_pub_before"]))
            self.assertLessEqual(h, int(r["head_pub_after"]))
            if r["valid"] == "1":
                self.assertEqual(r["check_ok"], "1", r)
            self.assertEqual(r["answer_kernel_ok"], "1")
            od = int(r["ondemand_total"])
            if r["mode"] in ("nostream", "honest"):
                self.assertEqual(od, 0)
            elif r["mode"] == "withhold:1":
                self.assertEqual(od, int(r["buf_reads"]))
                self.assertEqual(int(r["readable_withheld"]), 6)
            if int(r["readable_withheld"]) == 0:
                self.assertEqual(od, 0)
            self.assertIn(r["valid"], ("0", "1"))
            self.assertEqual(r["valid"] == "1", r["invalid_reason"] == "")
        cov = self.meta["coverage"]
        self.assertEqual(cov["missing"], [])
        pl = self.meta["checks"]["per_launch"]
        self.assertEqual(pl["launches"], len(self.rows))
        self.assertEqual(pl["failed_valid"], [])
        self.assertEqual(pl["ok"] + len(pl["failed_invalid"]), len(self.rows))
        for k, v in self.meta["checks"].items():
            if k != "per_launch":
                self.assertTrue(v["ok"], k)

class TestFakeInvalidLaunches(FakeRunBase):
    extra_env = {"FAKE_LP_CHASE_SLEEP_S": "0.03"}
    extra_args = ("--modes", "honest,withhold:0.5", "--passes", "1", "--reps", "2")

    def test_invalid_flagged_not_dropped(self):
        self.assertEqual(self.p.returncode, 0, self.p.stderr[-3000:])
        inv = [r for r in self.rows if r["valid"] == "0"]
        self.assertTrue(inv)
        for r in inv:
            self.assertIn("readable slot", r["invalid_reason"])
        self.assertEqual(len(self.rows), 2 * (1 + 2) * 2)
        with open(os.path.join(self.d, "summary.csv")) as f:
            summ = list(csv.DictReader(f))
        self.assertEqual(sum(int(r["n_invalid"]) for r in summ),
                         sum(1 for r in inv if r["warmup"] == "0"))
        self.assertEqual(self.meta["checks"]["per_launch"]["failed_valid"], [])


class TestFakeWrongWindowFails(FakeRunBase):
    extra_env = {"FAKE_H2D_SHIFT": "1"}
    extra_args = ("--modes", "nostream,honest", "--passes", "1", "--reps", "2")

    def test_checks_fail(self):
        self.assertEqual(self.p.returncode, 3, self.p.stderr[-3000:])
        self.assertEqual(self.meta["status"], "check_failed")
        self.assertTrue(self.meta["checks"]["per_launch"]["failed_valid"])
        for k in ("honest/nu=8", "nostream/nu=8"):
            c = self.meta["checks"][k]
            self.assertTrue(c["chain_mismatches"], k)
            self.assertEqual(c["ok"], not c["valid"], k)
        self.assertTrue(any(r["check_ok"] == "0" and r["valid"] == "1" for r in self.rows))


def script_args(name):
    with open(os.path.join(SLURM, name)) as f:
        text = f.read().replace("\\\n", " ")
    line = [ln for ln in text.splitlines() if ln.startswith("mcl linkpool ")][0]
    words = line.split()[2:]
    out = []
    for w in words:
        w = w.strip('"')
        if w in ("$@",):
            continue
        out.append({"$MCL_NUMA_NODE": "none", "$POOL": "60GiB"}.get(w, w))
    return out


class TestBudgetAndJobs(unittest.TestCase):
    def estimate(self, args):
        a = LP.build_parser().parse_args(args)
        LP.check_args(a)
        return LP.estimate(a)

    def test_production_estimate_fits_45_minutes(self):
        args = script_args("linkpool.sbatch")
        self.assertIn("--region-size", args)
        e = self.estimate(args)
        self.assertLess(e["total_s"], 2700)
        a = LP.build_parser().parse_args(args)
        self.assertEqual((a.reps, a.fanouts, a.chains, a.rounds, a.ring_windows, a.guard, a.window_bytes),
                         (100, [64, 8], 1024, 64, 128, 16, 32 * 2**20))
        self.assertEqual(a.modes, list(LP.MODES))

    def test_smoke_estimate_under_10_minutes_every_mode(self):
        args = script_args("linkpool_smoke.sbatch")
        e = self.estimate(args)
        self.assertLess(e["total_s"], 600)
        a = LP.build_parser().parse_args(args)
        self.assertEqual(a.modes, list(LP.MODES))
        self.assertEqual(a.fanouts, [64, 8])

    def test_limits_agree(self):
        for name, limit in (("linkpool.sbatch", 2700), ("linkpool_smoke.sbatch", 900)):
            with open(os.path.join(SLURM, name)) as f:
                text = f.read()
            h, m, s = re.search(r"#SBATCH --time=(\d+):(\d+):(\d+)", text).groups()
            self.assertEqual(int(h) * 3600 + int(m) * 60 + int(s), limit, name)
            self.assertIn("MCL_TIME_LIMIT_S=%d" % limit, text)
            self.assertIn('mcl_deadline "$MCL_TIME_LIMIT_S"', text)
            p = subprocess.run(["bash", "-n", os.path.join(SLURM, name)], stderr=subprocess.PIPE,
                               universal_newlines=True)
            self.assertEqual(p.returncode, 0, p.stderr)

    def test_estimate_that_does_not_fit_stops_before_measuring(self):
        out = os.path.join(helpers.build_dir(), "budget-%d" % time.monotonic_ns())
        os.makedirs(out)
        p = run_prog(TINY, out, {"MCL_DEADLINE_UNIX": str(int(time.time()) + 200)})
        self.assertEqual(p.returncode, 9, p.stderr[-2000:])
        (d,) = run_dirs(out)
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta["status"], "stopped_budget")
        self.assertIn("estimated", meta["stopped_before_measuring"]["reason"])
        self.assertFalse(os.path.exists(os.path.join(d, "results.csv")))

    def test_finish_job_summary_and_sha256sums(self):
        root = os.path.join(helpers.build_dir(), "finish-%d" % time.monotonic_ns())
        exp = os.path.join(root, "experiments", "measure-cost-law")
        lp = synthetic_run(os.path.join(exp, "linkpool-20261204T100000-node-j77-lp"))
        other = synthetic_run(os.path.join(exp, "linkpool-20261204T100000-node-j78-lp"))
        script = os.path.join(root, "t.sh")
        with open(script, "w") as f:
            f.write("set -u\nMCL_FAILED=0\nsource %s\nsource %s\nlp_finish_job lp\necho failed=$MCL_FAILED\n"
                    % (os.path.join(SLURM, "lib.sh"), os.path.join(SLURM, "linkpool_lib.sh")))
        env = dict(os.environ, MCL_ROOT=root, PY=sys.executable, SLURM_JOB_ID="77", PYTHONPATH=RUN_DIR,
                   PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run(["bash", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           env=env, cwd=RUN_DIR)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("failed=0", p.stdout)
        self.assertIn("link-pool summary", p.stdout)
        sums = os.path.join(lp, "SHA256SUMS")
        self.assertTrue(os.path.isfile(sums))
        self.assertFalse(os.path.exists(os.path.join(other, "SHA256SUMS")))
        with open(sums) as f:
            lines = f.read().splitlines()
        names = sorted(n for n in os.listdir(lp) if n != "SHA256SUMS")
        self.assertEqual([ln.split("  ", 1)[1] for ln in lines], names)
        for ln in lines:
            h, n = ln.split("  ", 1)
            with open(os.path.join(lp, n), "rb") as f:
                self.assertEqual(h, hashlib.sha256(f.read()).hexdigest(), n)
        self.assertIn("summary.csv", names)


class _ModelClock(object):
    def __init__(self, copy_ns, late=lambda k: 0, burst=1):
        self.now, self.done, self.copy_ns, self.late, self.k, self.burst = 0, 0, copy_ns, late, 0, burst

    def monotonic_ns(self):
        self.now += 10
        return self.now

    def sleep(self, seconds):
        self.now += int(round(seconds * 1e9)) + self.late(self.k)
        self.k += 1

    def memcpyAsync(self, *a):
        self.done = max(self.now, self.done) + self.copy_ns

    def visible(self, t):
        q = self.burst * self.copy_ns
        return -(-t // q) * q


def model_stream(clock, n, mode, inflight=4, **kw):
    import ctypes
    from types import SimpleNamespace as NS

    class Dev(object):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Stream(object):
        ptr = 0

        def __init__(self, *a, **k):
            pass

    class Ev(object):
        def __init__(self, *a, **k):
            self.t = 0

        def record(self, s):
            self.t = clock.done

        def synchronize(self):
            clock.now = max(clock.now, clock.visible(self.t))

    word = ctypes.c_uint64()
    old = LP.time
    LP.time = clock
    try:
        st = LP.Streamer(NS(cp=NS(cuda=NS(Stream=Stream, Event=Ev, runtime=clock)), device=Dev()), 0, 0,
                         ctypes.addressof(word), 32 * 2**20, 128, 1920, inflight)

        class QuitLog(list):
            def append(self, row):
                list.append(self, row)
                if len(self) == n:
                    st.command("exit")
        st.log = QuitLog()
        st.command(mode, **kw)
        st._loop()
    finally:
        LP.time = old
    st.word = word
    return st


def rates(rows):
    dt = rows[-1][-1] - rows[0][-1]
    return (len(rows) - 1) * 1e9 / dt, sum(r[5] for r in rows[1:]) * 1e9 / dt


class TestPacing(unittest.TestCase):
    R, N = 128, 2048

    def calibrated(self, clock_args):
        st = model_stream(_ModelClock(**clock_args), self.N, "honest")
        rows = list(st.log[self.R:])
        pace, med, _ = LP.calibration_pace([r[-1] for r in rows])
        return rows, pace, med

    def withhold(self, clock_args, omega, pace):
        thr, al = LP.skip_params(omega)
        st = model_stream(_ModelClock(**clock_args), self.N, "withhold", skip_key=LP.skip_key(11), skip_thr=thr,
                          skip_all=al, pace_ns=pace, tag="withhold:%s" % omega)
        return st, list(st.log[self.R:])

    def test_zero_withholding_keeps_the_honest_pace(self):
        ck = {"copy_ns": 610000, "late": lambda k: 50000}
        hon, pace, _ = self.calibrated(ck)
        h_idx, h_bps = rates(hon)
        st, w0 = self.withhold(ck, "0", pace)
        idx, bps = rates(w0)
        self.assertAlmostEqual(idx / h_idx, 1.0, delta=1e-3)
        self.assertAlmostEqual(bps / h_bps, 1.0, delta=1e-3)
        self.assertFalse(any(r[4] for r in w0))
        for r in w0:
            self.assertGreaterEqual(r[-1], r[8])
            self.assertLessEqual(r[-1] - r[8], 60000)
        self.assertEqual(st.pace_stats["withhold:0"]["reanchors"], 0)
        _, w1 = self.withhold(ck, "0.01", pace)
        i1, b1 = rates(w1)
        self.assertAlmostEqual(i1 / h_idx, 1.0, delta=1e-3)
        share = sum(r[4] for r in w1[1:]) / float(len(w1) - 1)
        self.assertAlmostEqual(b1 / h_bps, 1.0 - share, delta=1e-3)

    def test_sustained_pace_bursty_completions_and_jittery_wakeups(self):
        import random
        rng = random.Random(7)
        jitter = [rng.randrange(0, 300000) for _ in range(10 * self.N)]
        ck = {"copy_ns": 610000, "burst": 4, "late": lambda k: jitter[k % len(jitter)]}
        hon, pace, med = self.calibrated(ck)
        self.assertLess(med, pace / 10.0)
        h_idx, _ = rates(hon)
        self.assertAlmostEqual(1e9 / pace / h_idx, 1.0, delta=1e-9)
        for om in ("0", "0.1", "0.5", "1"):
            _, w = self.withhold(ck, om, pace)
            idx, _ = rates(w)
            self.assertAlmostEqual(idx / h_idx, 1.0, delta=2e-3, msg=om)
            for k in range(0, len(w) - 128, 128):
                el = w[k + 128][-1] - w[k][-1]
                self.assertAlmostEqual(el / (128 * pace), 1.0, delta=0.02, msg=(om, k))

    def test_a_stall_catches_up_at_most_inflight_windows(self):
        ck = {"copy_ns": 610000, "late": lambda k: 100 * 10**6 if k == 500 else 0}
        _, pace, _ = self.calibrated({"copy_ns": 610000})
        st, w = self.withhold(ck, "1", pace)
        gaps = [b[-1] - a[-1] for a, b in zip(w, w[1:])]
        run, longest = 0, 0
        for gp in gaps:
            run = run + 1 if gp < pace / 2 else 0
            longest = max(longest, run)
        self.assertLessEqual(longest, 4)
        ps = st.pace_stats["withhold:1"]
        self.assertEqual(ps["reanchors"], 1)
        self.assertAlmostEqual(ps["reanchor_ns"], 100 * 10**6 - 4 * pace, delta=2 * pace)



def model_blocks(clock, steps, inflight=4):
    import ctypes
    import threading
    from types import SimpleNamespace as NS

    class Dev(object):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Stream(object):
        ptr = 0

        def __init__(self, *a, **k):
            pass

    class Ev(object):
        def __init__(self, *a, **k):
            self.t = 0

        def record(self, s):
            self.t = clock.done

        def synchronize(self):
            clock.now = max(clock.now, clock.visible(self.t))

    def until(pred, what):
        t_end = time.time() + 30
        while not pred():
            if st.error is not None or time.time() > t_end:
                raise AssertionError("%s (streamer error: %s)" % (what, st.error))
            time.sleep(0.001)

    word = ctypes.c_uint64()
    old = LP.time
    LP.time = clock
    try:
        st = LP.Streamer(NS(cp=NS(cuda=NS(Stream=Stream, Event=Ev, runtime=clock)), device=Dev()), 0, 0,
                         ctypes.addressof(word), 32 * 2**20, 128, 1920, inflight)
        st.start()
        marks = []
        for mode, kw, wait, gap_ns in steps:
            gen = st.command(mode, **kw)
            until(lambda: gen in st.first_index and st.published >= st.first_index[gen] + wait - 1,
                  "%d rows of %s" % (wait, mode))
            st.command("pause")
            until(lambda: st.idle and not st.pending, "idle after %s" % mode)
            marks.append((gen, clock.now))
            clock.now += gap_ns
        st.command("exit")
        st.join(30)
        if st.error is not None or st.is_alive():
            raise AssertionError("the streamer did not end: %s" % st.error)
    finally:
        LP.time = old
    st.marks = marks
    return st


class TestPacingAnchor(unittest.TestCase):
    COPY = 610000
    GAP = 2 * 10**9

    def after_gap(self, first, omega):
        thr, al = LP.skip_params(omega)
        tag = "withhold:%s" % omega
        steps = [first, ("withhold", dict(skip_key=LP.skip_key(11), skip_thr=thr, skip_all=al, pace_ns=self.COPY,
                                            tag=tag), 600, 0)]
        st = model_blocks(_ModelClock(copy_ns=self.COPY), steps)
        rows = [r for r in st.log if r[3] == tag]
        self.assertGreaterEqual(len(rows), 600)
        gap_start = st.marks[0][1]
        return st, rows, gap_start, tag

    def check(self, st, rows, gap_start, tag):
        before = [r for r in st.log if r[3] != tag]
        taken = gap_start + self.GAP
        self.assertGreaterEqual(taken - before[-1][-1], self.GAP)
        self.assertGreaterEqual(rows[0][8], taken)
        self.assertLessEqual(rows[0][8] - taken, 2 * self.COPY)
        ps = st.pace_stats[tag]
        self.assertEqual(ps["paced"], len(rows))
        self.assertEqual(ps["reanchors"], 0)
        self.assertEqual(ps["reanchor_ns"], 0)
        self.assertLessEqual(ps["late_ns_max"], 2 * self.COPY)
        late = max(r[-1] - r[8] for r in rows)
        self.assertEqual(late, ps["late_ns_max"])
        self.assertLessEqual(late, 2 * self.COPY)
        for r in rows:
            self.assertGreaterEqual(r[-1], r[8])
        for a, b in zip(rows, rows[1:]):
            self.assertEqual(b[8] - a[8], self.COPY)
            self.assertGreaterEqual(b[-1] - a[-1], self.COPY // 2)

    def test_withholding_block_after_nostream(self):
        for om in ("0.5", "1"):
            self.check(*self.after_gap(("fill", dict(count=128, tag="nostream-fill"), 128, self.GAP), om))

    def test_withholding_block_after_the_calibration_pause(self):
        for om in ("1", "0"):
            self.check(*self.after_gap(("honest", dict(tag="calibration"), 128 + 16, self.GAP), om))

    def test_without_a_gap_the_anchor_is_the_last_publication(self):
        st, rows, g0, tag = self.after_gap(("honest", dict(tag="calibration"), 144, 0), "1")
        self.assertEqual(st.pace_stats[tag]["reanchors"], 0)
        prev = [r for r in st.log if r[3] != tag][-1]
        self.assertGreaterEqual(rows[0][8], prev[-1] + self.COPY)
        self.assertLessEqual(rows[0][8] - prev[-1], 2 * self.COPY)
        self.assertLessEqual(st.pace_stats[tag]["late_ns_max"], 2 * self.COPY)


def pace_run(d, modes, periods, skip_every=None):
    os.makedirs(d)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"program": "linkpool", "args": {"modes": modes}, "plan": {"ring": {"window_bytes": 100}},
                   "calibration": {"rate_Bps": 1e4}}, f)
    srows, brows, rows = [], [], []
    t = 10**9
    for b, m in enumerate(modes):
        t0 = t + b * 3 * 10**9
        k = 0
        while m != "nostream" and k * periods[m] < 2 * 10**9:
            sk = bool(skip_every and skip_every.get(m) and k % skip_every[m] == 1)
            srows.append({"index": len(srows), "pool_window": 0, "slot": 0, "mode": m, "skipped": int(sk),
                          "bytes": 0 if sk else 100, "issue_ns": "", "complete_ns": "", "due_ns": "",
                          "publish_ns": t0 + k * periods[m]})
            k += 1
        brows.append({"pass": 0, "block": b, "mode": m, "first_index": 0, "switch_ns": t0 - 10, "ready_ns": t0,
                      "launches_end_ns": t0 + 15 * 10**8, "end_ns": t0 + 2 * 10**9, "head_at_ready": 0,
                      "head_at_end": 0})
        for j in range(4):
            rows.append({"launch": len(rows), "block": b, "mode": m, "fanout": 8, "kb": 2, "warmup": 0,
                         "timing": "service", "device_service_ms": 1.0 + j * 0.1, "chain_ms": 0.9, "hold_ok": 1,
                         "valid": 1, "check_ok": 1, "ondemand_total": 0, "delivered_bytes_during": 0,
                         "t_enq_ns": t0 + 5 * 10**8 + j * 25 * 10**7, "t_done_ns": t0 + 5 * 10**8 + (j + 1) * 25 * 10**7})
    write_rows(os.path.join(d, "results.csv"), rows)
    write_rows(os.path.join(d, "stream.csv"), srows)
    write_rows(os.path.join(d, "blocks.csv"), brows)
    return d


class TestPaceSummary(unittest.TestCase):
    MODES = ["honest", "withhold:0", "withhold:0.01"]

    def run_case(self, name, periods, modes=None):
        d = pace_run(os.path.join(helpers.build_dir(), "pace-%s-%d" % (name, time.monotonic_ns())),
                     modes or self.MODES, periods, skip_every={"withhold:0.01": 50})
        _, srows = LP.write_summary(d)
        return {r["mode"]: r for r in srows}

    def test_control_at_the_honest_pace_ok(self):
        s = self.run_case("ok", {"honest": 10**7, "withhold:0": 10**7, "withhold:0.01": 10**7})
        self.assertAlmostEqual(s["honest"]["indices_per_s_block"], 100.0)
        self.assertAlmostEqual(s["honest"]["delivered_GBps_block"], 1e4 / 1e9)
        self.assertAlmostEqual(s["honest"]["indices_per_s_train"], 100.0)
        w = s["withhold:0.01"]
        self.assertAlmostEqual(w["indices_per_s_block"], 100.0)
        self.assertAlmostEqual(w["delivered_GBps_block"], 196 * 100 / 2.0 / 1e9)
        self.assertAlmostEqual(w["freed_GBps_block"], 200 / 1e9)
        self.assertAlmostEqual(w["pacing_diff_GBps_block"], 0.0)
        self.assertEqual(w["bandwidth_comparison"], "OK")
        self.assertEqual(s["withhold:0"]["bandwidth_comparison"], "control (paced, nothing withheld)")

    def test_control_slower_than_honest_makes_the_comparison_diagnostic(self):
        s = self.run_case("slow", {"honest": 10**7, "withhold:0": 10526316, "withhold:0.01": 10**7})
        w = s["withhold:0.01"]
        self.assertTrue(w["bandwidth_comparison"].startswith("DIAGNOSTIC: "), w["bandwidth_comparison"])
        self.assertIn("block: pacing difference", w["bandwidth_comparison"])
        self.assertLess(s["withhold:0"]["index_rate_vs_honest_block"], -0.04)

    def test_mode_own_pace_and_missing_control(self):
        s = self.run_case("own", {"honest": 10**7, "withhold:0": 10**7, "withhold:0.01": 9 * 10**6})
        self.assertTrue(s["withhold:0.01"]["bandwidth_comparison"].startswith("DIAGNOSTIC: "))
        s = self.run_case("noctl", {"honest": 10**7, "withhold:0.01": 10**7}, modes=["honest", "withhold:0.01"])
        self.assertIn("no withhold:0 control", s["withhold:0.01"]["bandwidth_comparison"])


def replay_budget(a, limit_s, cost=1.0, ref_cost=1.0, old_accounting=False):
    import types
    from mcl import budget
    blocks = LP.plan_launches(a)
    est = LP.estimate(a)
    if old_accounting:
        units = [("launch", ps, "%s/nu=%d" % (m, nu), LP.launch_estimate_s(a, m, nu))
                 for ps, m, items in blocks for nu, _, _, _ in items]
    else:
        units = LP.budget_units(a, blocks)
    now = [0.0]
    old = budget.clock
    budget.clock = lambda: now[0]
    try:
        bud = budget.Budget(types.SimpleNamespace(meta={}), {"MCL_DEADLINE_UNIX": str(int(limit_s))})
        bud.plan(units)
        now[0] += cost * sum(est[k] for k in ("setup_s", "pin_pool_s", "fill_pool_s", "fill_region_s",
                                              "calibration_s"))
        seen, stop = set(), None
        for b, (ps, mode, items) in enumerate(blocks):
            now[0] += cost * LP.block_start_s(a)
            if mode not in seen:
                seen.add(mode)
                now[0] += cost * LP.check_launches_s(a, mode)
            n_done = 0
            for nu, _, _, _ in items:
                stop = bud.admit("launch", ps, "%s/nu=%d" % (mode, nu))
                if stop:
                    break
                now[0] += cost * LP.launch_cost_s(a, mode, nu)
                bud.done()
                n_done += 1
            admitted = False
            if stop is None and not old_accounting:
                stop = bud.admit("block", ps, LP.block_unit_key(b, ps, mode))
                admitted = stop is None
            now[0] += ref_cost * sum(LP.ref_cost_s(a, nu) for nu, _, _, _ in items[:n_done])
            if admitted:
                bud.done()
            if stop:
                break
        return stop, bud, now[0] + cost * est["finish_s"], len(units)
    finally:
        budget.clock = old


class TestBudgetReplay(unittest.TestCase):
    def earlier_grid(self, *extra):
        a = LP.build_parser().parse_args(script_args("linkpool.sbatch") + ["--guard", "64"] + list(extra))
        LP.check_args(a)
        return a

    def test_the_stated_model_completes_the_earlier_grid(self):
        for seed in (12345, 0, 1, 2, 3):
            a = self.earlier_grid("--order-seed", str(seed))
            self.assertEqual((a.pool_size, a.region_size, a.guard, a.reps, a.passes), (60 * 2**30, 60 * 2**30, 64,
                                                                                         100, 4))
            for cost, ref_cost in ((1.0, 1.0), (0.4, 0.4), (1.0, 3.0)):
                stop, bud, end, n = replay_budget(a, 2700, cost, ref_cost)
                self.assertIsNone(stop, (seed, cost, ref_cost, stop))
                self.assertEqual(bud.i, n)
                self.assertLess(end, 2700 - 120)
        self.assertEqual(n, 7 * 2 * (3 + 25) * 4 + 7 * 4)

    def test_other_block_lengths_complete(self):
        for passes in ("1", "2", "10", "20", "25"):
            stop, bud, end, n = replay_budget(self.earlier_grid("--passes", passes), 2700)
            self.assertIsNone(stop, (passes, stop))
            self.assertEqual(bud.i, n)

    def test_negative_control_the_old_accounting_stops_the_same_grid(self):
        stop, bud, _, n = replay_budget(self.earlier_grid(), 2700, old_accounting=True)
        self.assertIsNotNone(stop)
        self.assertLess(bud.i, n)

    def test_genuinely_short_time_still_stops(self):
        a = self.earlier_grid()
        stop, bud, end, n = replay_budget(a, 2700, cost=10.0, ref_cost=10.0)
        self.assertIsNotNone(stop)
        self.assertLess(bud.i, n)
        self.assertGreater(bud.rec["decision"]["left_s"], 120)
        stop, bud, _, n = replay_budget(a, 400)
        self.assertIsNotNone(stop)
        self.assertGreater(bud.rec["decision"]["left_s"], 0)


if __name__ == "__main__":
    unittest.main()
