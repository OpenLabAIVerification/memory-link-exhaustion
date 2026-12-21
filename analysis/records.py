"""Reading the records in data/ and the order statistics used throughout.

Every CSV can be read whether it is stored plain or gzip-compressed: read_rows("x/results.csv") opens
x/results.csv or, if that does not exist, x/results.csv.gz. Quantiles interpolate linearly between order
statistics at position q(n - 1), as NumPy's default does; the median of an even count is therefore the mean of
the two middle values.
"""
import csv
import gzip
import io
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))


def find(path):
    """path, or path + '.gz' if only the compressed file exists."""
    if os.path.exists(path):
        return path
    if os.path.exists(path + ".gz"):
        return path + ".gz"
    raise FileNotFoundError(path)


def read_text(path):
    path = find(path)
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read().decode("utf-8")
    with open(path, newline="") as f:
        return f.read()


def read_rows(path):
    """The rows of a CSV file as dicts of strings."""
    return list(csv.DictReader(io.StringIO(read_text(path), newline="")))


def read_json(path):
    with open(find(path)) as f:
        return json.load(f)


def subdirs(folder, prefix=""):
    """The subdirectories of folder whose names start with prefix, sorted by name."""
    return [os.path.join(folder, d) for d in sorted(os.listdir(folder))
            if d.startswith(prefix) and os.path.isdir(os.path.join(folder, d))]


def quantile(sorted_vals, q):
    """Linear interpolation between the order statistics at position q(n - 1)."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("quantile of no values")
    if n == 1:
        return float(sorted_vals[0])
    h = (n - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return float(sorted_vals[lo]) + (h - lo) * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def median(vals):
    return quantile(sorted(vals), 0.5)


def finite_pos(x):
    """x (a CSV string or a number) is a finite number above zero."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


def valid_service(row):
    """A service-time observation: GPU events around the work, the hold before it in place, both intervals usable."""
    return (row.get("timing") == "service" and row.get("hold_ok") == "1"
            and finite_pos(row.get("device_service_ms")) and finite_pos(row.get("chain_ms")))


def valid_response(row):
    """A response-time observation: the host's time from the challenge to a readable answer."""
    return row.get("timing") == "response" and finite_pos(row.get("host_response_ms"))


def time_ms(row):
    """The row's time on its own clock: service time or response time, in milliseconds."""
    return float(row["device_service_ms"] if row["timing"] == "service" else row["host_response_ms"])


def separated(slow, honest):
    """The detection rule: every answer at the share took longer than every honest answer."""
    return min(slow) > max(honest)
