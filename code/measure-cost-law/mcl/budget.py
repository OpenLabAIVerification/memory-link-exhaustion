import math
import os
import time

MARGIN_S = 120.0
MIN_SAMPLE_UNITS = 3
MIN_SAMPLE_FRACTION = 0.1
PROJECTION_TOLERANCE = 1.0
REG_MIN_UNITS = 6
REG_VAR_FRACTION = 0.05
EXIT_STOPPED_BUDGET = 9
RULE = ("before anything large is allocated a run with at most "
        "margin_s left stops at once; after the set-up (and before each p of detect_batched's check phase) the same; "
        "before EVERY planned unit (detect_batched: a launch; link: a bulk transfer or a gathered delivery) the unit "
        "does not start when at most margin_s is left (the reserve is gone), and the projected time of every planned "
        "unit still to come, of every kind, must fit in (deadline - now) - margin_s: a unit counts the longest "
        "measured time of its item (the work between units that follows it included), else its offline estimate "
        "(mcl/unit_cost.py) x the ratio of measured to estimated time over the units of its kind seen so far, once "
        "the kind has sample_units measured, else zero (a lower bound); work between units still to come (link's "
        "region check) is counted at its offline estimate; durations are monotonic; link merges its first bulk and "
        "first gathered repetition so that both are sampled early. Each variant of a job admits only its own plan "
        "(README, 'The stop budget'). Otherwise the run measures nothing more and ends with status "
        "'stopped_budget' (exit 9, not evidence: an incomplete grid is diagnostic only; the grid is never reduced)")


def _wall():
    return time.time()


def clock():
    return _wall()


def mono():
    return time.monotonic() if clock is _REAL_CLOCK else clock()


_REAL_CLOCK = clock


def sample_units(per_repetition):
    return min(per_repetition, max(MIN_SAMPLE_UNITS, int(math.ceil(MIN_SAMPLE_FRACTION * per_repetition))))


class Budget(object):
    def __init__(self, run, environ=None):
        env = os.environ if environ is None else environ
        raw = env.get("MCL_DEADLINE_UNIX", "")
        self.deadline = int(raw) if isinstance(raw, str) and raw.isdigit() else None
        self.margin = MARGIN_S
        self.stopped = None
        self.units = []
        self.i = 0
        self.t_mark = None
        self.longest = {}
        self.kinds = {}
        self.remaining = {}
        self.key_info = {}
        self.need = {}
        self.pass_size = {}
        self.passes = {}
        self.after = {}
        self._seen_sum, self._unseen_n, self._unseen_w = {}, {}, {}
        self._reg = {}
        self._open = None
        self.rec = {"rule": RULE, "margin_s": self.margin, "deadline_unix": self.deadline,
                    "deadline_from": env.get("MCL_DEADLINE_FROM") or None,
                    "enforced": self.deadline is not None, "plan": None, "passes": [], "decision": None}
        if self.deadline is None:
            self.rec["note"] = ("no MCL_DEADLINE_UNIX (not started by a job script that gives its deadline): not "
                                "enforced" if not raw else "MCL_DEADLINE_UNIX %r is not a number of seconds: not "
                                                           "enforced" % (raw,))
        run.meta["budget"] = self.rec

    def plan(self, units, order=None, after=None):
        self.units = [(u[0], int(u[1]), u[2], float(u[3]) if len(u) > 3 else 1.0) for u in units]
        first, per_rep, by_kind = {}, {}, {}
        for kind, rep, key, w in self.units:
            first.setdefault(kind, rep)
            if rep == first[kind]:
                per_rep[kind] = per_rep.get(kind, 0) + 1
            by_kind[kind] = by_kind.get(kind, 0) + 1
            self.pass_size[(kind, rep)] = self.pass_size.get((kind, rep), 0) + 1
            self.remaining[key] = self.remaining.get(key, 0) + 1
            if self.key_info.setdefault(key, (kind, w)) != (kind, w):
                raise ValueError("budget plan: item %r planned with two kinds or weights" % (key,))
        self.need = {k: sample_units(n) for k, n in per_rep.items()}
        self._seen_sum, self._unseen_n, self._unseen_w = {}, {}, {}
        for key, n in self.remaining.items():
            kind, w = self.key_info[key]
            self._unseen_n[kind] = self._unseen_n.get(kind, 0) + n
            self._unseen_w[kind] = self._unseen_w.get(kind, 0.0) + n * w
        self.after = {int(k): float(v) for k, v in (after or {}).items()}
        self.rec["plan"] = {"units": len(self.units), "by_kind": by_kind, "per_repetition": per_rep,
                            "sample_units": dict(self.need), "order": order,
                            "work_between_units_s": {str(k): v for k, v in sorted(self.after.items())}}

    def left(self):
        return None if self.deadline is None else self.deadline - clock()

    def _fit(self, kind):
        n, St, Sw = self.kinds[kind]
        ratio = (0.0, St / Sw)
        reg = self._reg.get(kind)
        if n < REG_MIN_UNITS or not reg:
            return ratio
        Sww, Swt = reg
        mw, mt = Sw / n, St / n
        var = Sww / n - mw * mw
        if var <= REG_VAR_FRACTION * mw * mw:
            return ratio
        b = (Swt / n - mw * mt) / var
        if b <= 0.0:
            return (mt, 0.0)
        a = mt - b * mw
        return (a, b) if a >= 0.0 else ratio

    def projection(self):
        total, by_kind, unprojected = 0.0, {}, {}
        for kind in sorted(set(self._seen_sum) | set(self._unseen_n)):
            t = max(0.0, self._seen_sum.get(kind, 0.0))
            un = self._unseen_n.get(kind, 0)
            if un > 0:
                ks = self.kinds.get(kind)
                if not ks or ks[0] < self.need.get(kind, 1) or ks[2] <= 0:
                    unprojected[kind] = un
                else:
                    if ks[0] < REG_MIN_UNITS:
                        m, r = ks[1] / ks[0], ks[1] / ks[2]
                        for key, n in self.remaining.items():
                            if n > 0 and key not in self.longest and self.key_info[key][0] == kind:
                                t += n * min(m, r * self.key_info[key][1])
                    else:
                        a, b = self._fit(kind)
                        t += a * un + b * max(0.0, self._unseen_w.get(kind, 0.0))
            if t > 0.0 or self._seen_sum.get(kind) or (un > 0 and kind not in unprojected):
                total += t
                by_kind[kind] = by_kind.get(kind, 0.0) + t
        for idx, s in self.after.items():
            if idx >= self.i or (idx == self.i - 1 and self._open is not None):
                total += s
                by_kind["between units"] = by_kind.get("between units", 0.0) + s
        return total, by_kind, unprojected

    def check_start(self):
        left = self.left()
        if left is None or left > self.margin:
            return None
        return self._stop("start", None, left, 0.0, "%.0f s left before the job's deadline, at most the margin of "
                                                    "%.0f s: nothing measured" % (left, self.margin))

    def reserve(self, where):
        self._settle()
        left = self.left()
        if left is None or left > self.margin:
            return None
        return self._stop(self._after(), where, left, 0.0,
                          "%s: %.0f s left before the job's deadline, at most the reserve of %.0f s kept for the "
                          "finalisation: stopped cleanly, nothing more measured" % (where, left, self.margin))

    def admit(self, kind=None, rep=None, key=None):
        if self.i >= len(self.units):
            raise RuntimeError("budget: a unit admitted beyond the plan of %d units" % len(self.units))
        u = self.units[self.i]
        for given, planned, what in ((kind, u[0], "kind"), (rep, u[1], "repetition"), (key, u[2], "item")):
            if given is not None and given != planned:
                raise RuntimeError("budget: unit %d's %s is %r, the plan's is %r" % (self.i, what, given, planned))
        self._settle()
        self.t_mark = mono()
        left = self.left()
        if left is None:
            return None
        where = "before %s unit %d of %d (repetition %d)" % (u[0], self.i + 1, len(self.units), u[1])
        if left <= self.margin:
            return self._stop(self._after(), where, left, 0.0,
                              "%s: %.0f s left before the job's deadline, at most the reserve of %.0f s kept for the "
                              "finalisation: the unit does not start; stopped cleanly, nothing more measured"
                              % (where, left, self.margin))
        total, by_kind, unproj = self.projection()
        tol = 1.0 + PROJECTION_TOLERANCE / math.sqrt(max(1, self.i))
        if total > (left - self.margin) * tol:
            return self._stop(self._after(), where, left, total,
                              "%s: the %d planned units still to come (every kind) are projected at %.0f s (%s%s), "
                              "%.0f s are left before the deadline, %.0f s of them kept as the reserve: stopped "
                              "cleanly, nothing more measured" % (
                                  where, len(self.units) - self.i, total,
                                  ", ".join("%s %.0f s" % kv for kv in sorted(by_kind.items())),
                                  "; not yet projectable: %s" % ", ".join("%d %s" % (n, k) for k, n in
                                                                          sorted(unproj.items())) if unproj else "",
                                  left, self.margin),
                              projected_by_kind={k: round(v, 6) for k, v in by_kind.items()},
                              not_yet_projectable=unproj)
        return None

    def done(self):
        self._settle()
        t = mono()
        dur = max(0.0, t - (self.t_mark if self.t_mark is not None else t))
        self.t_mark = None
        kind, rep, key, w = self.units[self.i]
        n = self.remaining[key]
        if key in self.longest:
            old = self.longest[key]
            new = max(old, dur)
            self._seen_sum[kind] = self._seen_sum.get(kind, 0.0) + (n - 1) * new - n * old
        else:
            new = dur
            self._unseen_n[kind] -= n
            self._unseen_w[kind] -= n * w
            self._seen_sum[kind] = self._seen_sum.get(kind, 0.0) + (n - 1) * new
        self.longest[key] = new
        ks = self.kinds.setdefault(kind, [0, 0.0, 0.0])
        ks[0] += 1
        ks[1] += dur
        ks[2] += w
        reg = self._reg.setdefault(kind, [0.0, 0.0])
        reg[0] += w * w
        reg[1] += w * dur
        self.remaining[key] -= 1
        p = self.passes.get((kind, rep))
        if p is None:
            p = {"kind": kind, "rep": rep, "units": 0, "of": self.pass_size[(kind, rep)], "seconds": 0.0}
            self.passes[(kind, rep)] = p
            self.rec["passes"].append(p)
        p["units"] += 1
        p["seconds"] += dur
        self.i += 1
        self._open = (key, kind, p, dur, t)
        if p["units"] == p["of"]:
            p["seconds"] = round(p["seconds"], 6)
            left = self.left()
            if left is not None:
                p["left_s"] = round(left, 6)
                p["projected_s"] = round(self.projection()[0], 6)

    def _settle(self):
        o, self._open = self._open, None
        if o is None:
            return
        key, kind, p, dur, t_done = o
        extra = max(0.0, mono() - t_done)
        if extra <= 0.0:
            return
        old = self.longest.get(key, 0.0)
        new = max(old, dur + extra)
        self._seen_sum[kind] = self._seen_sum.get(kind, 0.0) + self.remaining.get(key, 0) * (new - old)
        self.longest[key] = new
        self.kinds[kind][1] += extra
        self._reg[kind][1] += self.key_info[key][1] * extra
        p["seconds"] += extra
        p["between_s"] = p.get("between_s", 0.0) + extra
        self.rec["between_units_s"] = self.rec.get("between_units_s", 0.0) + extra

    def _after(self):
        return self.units[self.i - 1][0] if self.i > 0 else "set-up"

    def _stop(self, after, before, left, projected, why, **extra):
        self.stopped = why
        self.rec["decision"] = dict(extra, stopped=True, after=after, before=before, units_done=self.i,
                                    units_planned=len(self.units), left_s=round(left, 6),
                                    projected_s=round(projected, 6), why=why)
        print("STOPPED (time budget): %s" % why)
        return why

    def finish(self, run):
        self._open = None
        for p in self.rec["passes"]:
            p["seconds"] = round(p["seconds"], 6)
            if "between_s" in p:
                p["between_s"] = round(p["between_s"], 6)
        self.rec["units_done"] = self.i
        if self.stopped is None:
            self.rec["decision"] = {"stopped": False}
            return
        if run.meta.get("status_override") != "check_failed":
            run.meta["status_override"] = "stopped_budget"
