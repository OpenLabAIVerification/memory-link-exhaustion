"""summarize: recompute summary.csv (and tslow.csv, best_observed.csv) of run directories from their raw files,
without a GPU. Standard library only.

The derived tables are written only for a run directory that is complete evidence by its final record; otherwise
they are removed and summary-withheld.json says why.

Example:  python -m mcl.summarize RUN_DIR [RUN_DIR ...]
"""
import json
import os
import sys

DERIVED = ("summary.csv", "tslow.csv", "best_observed.csv")
WITHHELD = "summary-withheld.json"


def writers():
    from . import chase, cpu_route, detect, detect_batched, latency, link, throughput
    return {"chase": chase.write_summary, "latency": latency.write_summary,
            "throughput": throughput.write_summary, "cpu_route": cpu_route.write_summary,
            "detect": detect.write_summary,
            "link": link.write_summary, "detect_batched": detect_batched.write_summary}


def _clear(d):
    for name in DERIVED + (WITHHELD,):
        p = os.path.join(d, name)
        if os.path.lexists(p):
            os.remove(p)


def _withhold(d, prog, why, error=None):
    rec = {"withheld": True, "program": prog, "finding": "not evidence by its final record",
           "reason": "this run directory is not evidence by its final record: no summary is derived from it",
           "problems": list(why), "raw_files_kept": sorted(f for f in os.listdir(d) if f not in DERIVED + (WITHHELD,))}
    if error:
        rec["summary_error"] = error
    tmp = os.path.join(d, WITHHELD + ".tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, os.path.join(d, WITHHELD))


RAW = ("results.csv", "launches.csv", "meta.json")


def summarize_dir(d):
    from . import evidence
    meta, err = evidence.read_meta(d)
    if meta is None:
        if os.path.isdir(d) and any(os.path.lexists(os.path.join(d, n)) for n in DERIVED + RAW + (WITHHELD,)):
            _clear(d)
            _withhold(d, None, [err])
            return False, [err]
        return None, [err]
    prog = meta.get("program")
    w = writers().get(prog)
    if w is None:
        return None, ["nothing to summarise (%s)" % prog]
    probs = evidence.run_problems(d, prog)
    _clear(d)
    if probs:
        _withhold(d, prog, probs)
        return False, probs
    try:
        w(d)
    except Exception as e:
        for name in DERIVED:
            p = os.path.join(d, name)
            if os.path.lexists(p):
                os.remove(p)
        _withhold(d, prog, ["the summary could not be computed"], error="%s: %s" % (type(e).__name__, e))
        return False, ["the summary could not be computed (%s: %s)" % (type(e).__name__, e)]
    return True, []


def main(argv=None):
    dirs = (argv if argv is not None else sys.argv[1:])
    if not dirs:
        print(__doc__)
        return 2
    rc = 0
    for d in dirs:
        written, probs = summarize_dir(d)
        if written is None:
            print("%s: %s" % (d, "; ".join(probs)))
            if probs and probs[0].startswith("no readable meta.json"):
                rc = 1
            continue
        if written:
            print("%s: summary written" % d)
        else:
            rc = 1
            print("%s: summaries WITHHELD, not evidence (%s): %s" % (d, WITHHELD, "; ".join(probs)))
    return rc


if __name__ == "__main__":
    sys.exit(main())
