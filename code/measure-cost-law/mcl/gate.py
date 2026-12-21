"""gate: may an earlier smoke job release this submission? Used by run_all.sh --smoke-passed.

Exit status 0 only if the smoke job's last report is a full pass, the files it judged are unchanged on disk, and the
smoke job ran this code, on this cluster, with this node feature and a pinned region at least the host size asked
for now. Otherwise exit status 3, with every reason.

Example:  python -m mcl.gate --smoke-passed 123456 --constraint FEATURE --host-size 60GiB --cluster NAME
"""
import argparse
import sys

from . import evidence, params, smoke_report
from .runlog import code_tree_sha256


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mcl.gate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-passed", required=True, type=params.int_range(1, (1 << 32) - 1))
    p.add_argument("--constraint", required=True)
    p.add_argument("--host-size", required=True, type=params.parse_size)
    p.add_argument("--cluster", default="", help="this cluster's name ('' = unknown: refused)")
    p.add_argument("--out-root", default=params.DEFAULT_OUT_ROOT)
    p.add_argument("--programs", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], default=[],
                   help="the optional programs this submission runs (link, detect_batched, detect_peer, detect_regen, remote, remote_peer): "
                        "their own "
                        "smoke items must pass too")
    p.add_argument("--remote-spin", choices=("0", "1"), default=None,
                   help="the spin mode of the production remote / remote_peer jobs (run_all.sh --remote-spin: "
                        "1, else 0); the smoke job must have run THAT mode. Required when remote or remote_peer is in "
                        "--programs (not told: refused, never 'either')")
    a = p.parse_args(argv)
    for prog in a.programs:
        if prog not in evidence.OPTIONAL_PROGRAMS:
            p.error("--programs: %r is not one of %s" % (prog, ", ".join(evidence.OPTIONAL_PROGRAMS)))
    if a.remote_spin is None and any(x in a.programs for x in (evidence.REMOTE_PROGRAM, evidence.REMOTE_PEER_PROGRAM)):
        p.error("--remote-spin 0|1 is required with --programs remote / remote_peer")
    job = str(a.smoke_passed)
    rep, path, err = evidence.load_report(a.out_root, job)
    if rep is None:
        print("GATE CLOSED: %s" % err)
        return 3
    why = ["report: " + x for x in evidence.report_problems(rep, job)]
    why += ["files: " + x for x in evidence.report_file_problems(a.out_root, rep)]
    now = smoke_report.evaluate(a.out_root, job, quiet=True)
    why += ["evidence now: " + x for x in evidence.report_problems(now, job)]
    for prog in a.programs:
        sp = (a.remote_spin == "1") if prog in (evidence.REMOTE_PROGRAM, evidence.REMOTE_PEER_PROGRAM) \
            else evidence.SPIN_UNCHECKED
        why += ["%s: %s" % (prog, x) for x in evidence.gate_problems(rep, prog, sp)]
        why += ["%s, evidence now: %s" % (prog, x) for x in evidence.gate_problems(now, prog, sp)]
    b = rep.get("binding") or {}
    here = code_tree_sha256()
    if b.get("code_tree_sha256") != here:
        why.append("binding: the smoke job ran code tree %s, this checkout is %s" % (b.get("code_tree_sha256"), here))
    if not a.cluster:
        why.append("binding: this cluster's name is unknown (scontrol show config gave no ClusterName)")
    elif b.get("cluster") != a.cluster:
        why.append("binding: the smoke job ran on cluster %r, this is %r" % (b.get("cluster"), a.cluster))
    if b.get("constraint") != a.constraint:
        why.append("binding: the smoke job ran with constraint %r, this submission asks for %r"
                   % (b.get("constraint"), a.constraint))
    probed = b.get("pinned_bytes_probed")
    if not isinstance(probed, int) or probed < a.host_size:
        why.append("binding: the smoke job pinned %r bytes, this submission's host size is %d bytes"
                   % (probed, a.host_size))
    if why:
        print("GATE CLOSED for smoke job %s (%s):\n  %s" % (job, path, "\n  ".join(why)))
        return 3
    print("GATE OPEN: smoke job %s passed and binds this submission (code %s, cluster %s, constraint %s, "
          "pinned %d >= host size %d; attempt %s judged; optional programs' own items passed: %s); "
          "report %s sha256 %s" % (
              job, here[:12], a.cluster, a.constraint, probed, a.host_size, b.get("attempt_judged"),
              ",".join(a.programs) or "none selected", path, evidence.sha256_file(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
