import csv
import math
import os

QUANTILES = (("p1", 0.01), ("p5", 0.05), ("median", 0.5), ("p95", 0.95), ("p99", 0.99),
             ("p99_9", 0.999))


def quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    h = (n - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return float(sorted_vals[lo]) + (h - lo) * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def describe(values):
    v = [float(x) for x in values]
    bad = sum(1 for x in v if not math.isfinite(x))
    if bad:
        raise ValueError("%d of %d values are not finite (NaN or infinite): refused, not ranked"
                         % (bad, len(v)))
    v.sort()
    n = len(v)
    out = {"n": n}
    if n == 0:
        return out
    mean = sum(v) / n
    var = sum((x - mean) ** 2 for x in v) / (n - 1) if n > 1 else 0.0
    out.update({"min": v[0], "max": v[-1], "mean": mean, "std": math.sqrt(var)})
    for name, q in QUANTILES:
        out[name] = quantile(v, q)
    return out


STAT_COLS = ("n", "min", "p1", "p5", "median", "mean", "p95", "p99", "p99_9", "max", "std")


def group_rows(rows, keys, pred=None):
    groups = {}
    for r in rows:
        if pred is not None and not pred(r):
            continue
        k = tuple(r[key] for key in keys)
        groups.setdefault(k, []).append(r)
    return groups


def summary_table(rows, keys, value, pred=None, extra=None):
    out = []
    for k, grp in sorted(group_rows(rows, keys, pred).items(), key=lambda kv: _sortkey(kv[0])):
        empty = sum(1 for r in grp if r.get(value) in ("", None))
        if empty:
            raise ValueError("%d of %d selected rows of %s have no %s value: refused, n is never shrunk silently" % (empty, len(grp), "/".join(str(x) for x in k), value))
        vals = [float(r[value]) for r in grp]
        d = dict(zip(keys, k))
        d["value"] = value
        d.update(describe(vals))
        if extra:
            d.update(extra(grp, vals))
        out.append(d)
    return out


def _sortkey(k):
    out = []
    for x in k:
        try:
            out.append((0, float(x), ""))
        except (TypeError, ValueError):
            out.append((1, 0.0, str(x)))
    return out


def write_csv(path, rows):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = "%s.tmp-%d" % (path, os.getpid())
    try:
        with open(tmp, "w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in rows:
                    w.writerow({k: _fmt(r.get(k, "")) for k in fields})
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.lexists(tmp):
            os.remove(tmp)
        raise


def _fmt(x):
    if isinstance(x, float):
        return "%.9g" % x
    return x


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
