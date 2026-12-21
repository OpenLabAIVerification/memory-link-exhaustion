import argparse
import os
import re

_UNITS = {
    "": 1, "B": 1,
    "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12,
    "KIB": 2**10, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40,
}

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(CODE_DIR))
DEFAULT_OUT_ROOT = os.path.join(REPO_ROOT, "experiments", "measure-cost-law")

MAX_REPS = 100000
MAX_WARMUP = 10000
MAX_CHAINS = 1 << 24
MAX_ROUNDS = (1 << 32) - 1
MAX_FANOUT = 1 << 16
MAX_READS = 1 << 26
MAX_WARM_READS = 1 << 26
MAX_THREADS = 4096
MAX_GROUP = 4096
NONCE_RANGE_BITS = 24
MAX_LAUNCHES_PER_RUN = (1 << NONCE_RANGE_BITS) - 1
MAX_CPU_CONFIGS = 256
MAX_CPU_SCRATCH_BYTES = 64 << 20


def cpu_scratch_bytes(group, fanout):
    return 8 * group * (1 + fanout)


def parse_size(text):
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*", str(text))
    if not m or m.group(2).upper() not in _UNITS:
        raise argparse.ArgumentTypeError("bad size %r (use e.g. 60GiB, 8GB, 4096)" % (text,))
    value = float(m.group(1)) * _UNITS[m.group(2).upper()]
    if value != int(value) or value <= 0:
        raise argparse.ArgumentTypeError("size must be a positive whole number of bytes: %r" % (text,))
    return int(value)


def fmt_size(n):
    for unit, f in (("TiB", 2**40), ("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if n >= f and n % f == 0:
            return "%d%s" % (n // f, unit)
    return "%dB" % n


def _int(text):
    s = str(text).strip()
    if not re.fullmatch(r"[+-]?[0-9]+", s):
        raise argparse.ArgumentTypeError("not an integer: %r" % (text,))
    return int(s)


def int_range(lo, hi):
    def conv(text):
        v = _int(text)
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError("%d is outside [%d, %d]" % (v, lo, hi))
        return v
    conv.__name__ = "int in [%d, %d]" % (lo, hi)
    return conv


def int_list_range(lo, hi):
    one = int_range(lo, hi)

    def conv(text):
        out = [one(x) for x in str(text).split(",") if x.strip()]
        if not out:
            raise argparse.ArgumentTypeError("empty list")
        return out
    conv.__name__ = "list of int in [%d, %d]" % (lo, hi)
    return conv


def int_list(text):
    out = [_int(x) for x in str(text).split(",") if x.strip()]
    if not out:
        raise argparse.ArgumentTypeError("empty list")
    return out


def float_list(text):
    try:
        out = [float(x) for x in str(text).split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("bad number list %r" % (text,))
    if not out:
        raise argparse.ArgumentTypeError("empty list")
    return out


def str_list(text):
    out = [x.strip() for x in str(text).split(",") if x.strip()]
    if not out:
        raise argparse.ArgumentTypeError("empty list")
    return out


def size_list(text):
    out = []
    for x in str(text).split(","):
        if x.strip():
            s = parse_size(x)
            if s not in out:
                out.append(s)
    if not out:
        raise argparse.ArgumentTypeError("empty list")
    return out


def line_bytes(text):
    b = _int(text)
    if b not in (64, 128, 256):
        raise argparse.ArgumentTypeError("line size must be 64, 128 or 256 bytes")
    return b


reps_t = int_range(1, MAX_REPS)
warmup_t = int_range(0, MAX_WARMUP)
chains_list_t = int_list_range(1, MAX_CHAINS)
chains_t = int_range(1, MAX_CHAINS)
rounds_list_t = int_list_range(1, MAX_ROUNDS)
rounds_t = int_range(1, MAX_ROUNDS)
fanout_list_t = int_list_range(1, MAX_FANOUT)
fanout_t = int_range(1, MAX_FANOUT)
block_t = int_range(32, 1024)
seed_t = int_range(0, (1 << 64) - 1)
threads_t = int_range(0, MAX_THREADS)
groups_t = int_list_range(1, MAX_GROUP)


def check_block(block):
    if block % 32 != 0:
        raise SystemExit("--block must be a multiple of 32 in [32, 1024], got %d" % block)


def check_launches(n, what="this run"):
    if n > MAX_LAUNCHES_PER_RUN:
        raise SystemExit("%s plans %d launches; at most %d fit in one run's nonce range "
                         "(split the sweep over several runs)" % (what, n, MAX_LAUNCHES_PER_RUN))


def add_common(p, gpu=True):
    p.add_argument("--seed", type=seed_t, default=1, help="master seed (data, nonces); default 1")
    p.add_argument("--line-bytes", type=line_bytes, default=64, help="line size b: 64, 128 or 256")
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT,
                   help="results go to <out-root>/<run-id>/ (default: experiments/measure-cost-law)")
    p.add_argument("--run-tag", default="", help="extra text appended to the run id")
    p.add_argument("--dry-run", action="store_true", help="print the configuration and exit")
    if gpu:
        p.add_argument("--device", type=int_range(0, 63), default=0, help="CUDA device index (default 0)")
    return p


def add_numa(p):
    p.add_argument("--numa-node", choices=("near", "far", "none"), default="near",
                   help="near (default): bind CPUs and memory to the GPU's NUMA node; far: CPUs on the GPU's node, "
                        "memory on another node, on purpose. If the binding cannot be made, nothing is measured "
                        "(exit status 7, the reason on stderr). none: binding off, unbound on purpose "
                        "(recorded as 'disabled by option')")
    return p


def timings_list(text):
    out = str_list(text)
    for t in out:
        if t not in ("service", "response"):
            raise argparse.ArgumentTypeError("timing must be service or response, got %r" % t)
    return sorted(set(out), key=out.index)


def check_cpu_plan(configs):
    if len(configs) > MAX_CPU_CONFIGS:
        raise SystemExit("%d CPU configurations in one call; the CPU program takes at most %d "
                         "(fewer --groups/--cpu-groups, chains or fan-outs)" % (len(configs), MAX_CPU_CONFIGS))
    for c, l, nu, g in configs:
        need = cpu_scratch_bytes(g, nu)
        if need > MAX_CPU_SCRATCH_BYTES:
            raise SystemExit("CPU configuration group %d x fan-out %d needs %d bytes of scratch per "
                             "worker thread; the limit is %d (smaller group or fan-out)"
                             % (g, nu, need, MAX_CPU_SCRATCH_BYTES))


def lines_in(size_bytes, b):
    M = size_bytes // b
    if M < 1:
        raise SystemExit("region of %d bytes holds no line of %d bytes" % (size_bytes, b))
    return M
