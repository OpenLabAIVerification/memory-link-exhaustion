"""pinprobe: can this job page-lock and map a host region of the intended size?

Allocates a pinned, mapped host region of --size exactly as latency, throughput and detect do, fills it from the GPU,
records the times and the limits, frees it and exits 0. On failure it records the requested size and the error.

Example:  python -m mcl.pinprobe --size 60GiB
"""
import argparse
import sys

from . import common, params, spec
from .runlog import RunContext, dry_run


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.pinprobe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="pinned host region to allocate (default 60GiB, the production size)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    W = a.line_bytes // 8
    M = params.lines_in(a.size, a.line_bytes)
    plan = {"size_bytes": a.size, "size": params.fmt_size(a.size), "lines_M": M,
            "line_bytes": a.line_bytes, "route": "host (cudaHostAlloc Portable|Mapped, one call)"}
    if a.dry_run:
        dry_run("pinprobe", plan)
        return 0
    from . import gpu as G
    with RunContext("pinprobe", a, a.out_root, a.run_tag, nonces=False) as run:
        run.meta["plan"] = plan
        g = G.Gpu(a.device)
        G.record_gpu_start(run, [g], a)
        region = G.Region(g, "host", M, W, spec.data_key(a.seed))
        run.meta["region"] = region.info
        run.meta["regions"] = [region.info]
        region.free()
        run.meta["pinned_ok"] = True
        common.finish_checks(run, True)
        print("pinned and mapped %s (%d bytes): alloc %.2f s, GPU fill %.2f s" % (
            params.fmt_size(a.size), region.nbytes, region.info["alloc_seconds"],
            region.info["fill_seconds"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
