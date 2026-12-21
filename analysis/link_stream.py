"""The link-stream run: service times per mode, the answers that read a skipped chunk, and the stream's rate.

Modes: nostream (no stream at all), honest (the stream copies every chunk), withhold:0 (paced like the adversary,
skipping nothing), withhold:w (skips a share w of the chunks and fetches the skipped lines from host memory when a
challenge reads them). A launch counts when it is not a warm-up, its service time is usable and it is valid (no
copy into a slot it reads was issued before it ended). An answer "reads a skipped chunk" when at least one of the
chunks readable at its launch was skipped (results.csv readable_withheld >= 1). The stream's rate is the delivered
bytes per elapsed second over each block's launch period [ready_ns, launches_end_ns), pooled over the mode's blocks.
The link's bulk rate is the highest configuration median of verified host-to-GPU bulk copies (GPU events).

Usage: python3 analysis/link_stream.py OUT   writes link_stream.csv for the link-stream run of data/.
"""
import bisect
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import records  # noqa: E402

FOLDER = "2026-12-04-link-stream"


def run_dirs(data=records.DATA):
    folder = os.path.join(data, FOLDER)
    return records.subdirs(folder, "linkpool-")[0], records.subdirs(folder, "link-")[0]


def usable(rows):
    return [r for r in rows if r["warmup"] == "0" and records.valid_service(r)]


def times(rows, fanout, mode, valid_only=True, withheld=None):
    """Service times (ms) of the usable launches of one fan-out and mode; withheld: None (all), True (at least one
    skipped chunk readable), False (none)."""
    out = []
    for r in usable(rows):
        if r["fanout"] != str(fanout) or r["mode"] != mode:
            continue
        if valid_only and r["valid"] != "1":
            continue
        if withheld is not None and (int(r["readable_withheld"]) >= 1) != withheld:
            continue
        out.append(float(r["device_service_ms"]))
    return out


def summary(rows, fanout, mode):
    """Median, count, share above the slowest valid honest launch, and the same over the launches with a skipped
    chunk readable."""
    hon = times(rows, fanout, "honest")
    v = times(rows, fanout, mode)
    out = {"n": len(v), "median": records.median(v), "honest_median": records.median(hon),
           "above_honest_max": sum(1 for x in v if x > max(hon))}
    if mode.startswith("withhold:"):
        seen = times(rows, fanout, mode, withheld=True)
        unseen = times(rows, fanout, mode, withheld=False)
        out.update({"n_withheld_in_view": len(seen), "n_nothing_in_view": len(unseen),
                    "above_honest_max_withheld_in_view": sum(1 for x in seen if x > max(hon)),
                    "above_honest_max_nothing_in_view": sum(1 for x in unseen if x > max(hon)),
                    "median_withheld_in_view": records.median(seen) if seen else None})
    return out


def delivered_rate(stream_rows, block_rows, mode):
    """Delivered bytes per second over the launch periods [ready_ns, launches_end_ns) of the mode's blocks, pooled.
    Chunks are counted by their publication time."""
    pub = [int(r["publish_ns"]) for r in stream_rows]
    cum = [0]
    for r in stream_rows:
        cum.append(cum[-1] + int(r["bytes"]))
    nbytes, ns = 0, 0
    for b in block_rows:
        if b["mode"] != mode:
            continue
        lo_t, hi_t = int(b["ready_ns"]), int(b["launches_end_ns"])
        if not (int(b["ready_ns"]) <= hi_t <= int(b["end_ns"])) or hi_t <= lo_t:
            continue
        lo, hi = bisect.bisect_left(pub, lo_t), bisect.bisect_left(pub, hi_t)
        nbytes += cum[hi] - cum[lo]
        ns += hi_t - lo_t
    return nbytes * 1e9 / ns


def bulk_rate(link_rows, direction="h2d"):
    """The highest median, over (bytes, streams) configurations, of verified bulk copies in bytes per second, timed by
    GPU events; returns (rate, bytes, streams, n)."""
    groups = {}
    for r in link_rows:
        if (r.get("kind") == "bulk" and r.get("direction") == direction and r.get("warmup") == "0"
                and r.get("verified") == "1" and records.finite_pos(r.get("event_ms"))
                and records.finite_pos(r.get("host_ns"))):
            groups.setdefault((r["bytes"], r["streams"]), []).append(int(r["bytes"]) / (float(r["event_ms"]) / 1e3))
    best = max(((records.median(v), k, len(v)) for k, v in groups.items()), key=lambda t: t[0])
    return best[0], best[1][0], best[1][1], best[2]


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: python3 analysis/link_stream.py OUT")
    os.makedirs(argv[1], exist_ok=True)
    lp, link = run_dirs()
    rows = records.read_rows(os.path.join(lp, "results.csv"))
    srows = records.read_rows(os.path.join(lp, "stream.csv"))
    brows = records.read_rows(os.path.join(lp, "blocks.csv"))
    out = []
    for nu in (64, 8):
        for mode in ("nostream", "honest", "withhold:0", "withhold:0.01", "withhold:0.1", "withhold:0.5", "withhold:1"):
            s = summary(rows, nu, mode)
            out.append(dict({"fanout": nu, "mode": mode,
                             "delivered_GBps": "%.3f" % (delivered_rate(srows, brows, mode) / 1e9)},
                            **{k: ("%.12g" % v if isinstance(v, float) else v) for k, v in s.items()}))
    cols = []
    for r in out:
        cols += [c for c in r if c not in cols]
    with open(os.path.join(argv[1], "link_stream.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    rate = bulk_rate(records.read_rows(os.path.join(link, "results.csv")))
    print("link bulk host-to-GPU: %.3f GB/s (%s bytes, %s stream(s), median of %d)" % (rate[0] / 1e9, rate[1], rate[2],
                                                                                         rate[3]))


if __name__ == "__main__":
    main(sys.argv)
