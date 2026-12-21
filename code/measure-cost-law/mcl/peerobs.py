import math

GPU_IDLE = 0x1
REASON_NAMES = {0x1: "GpuIdle", 0x2: "ApplicationsClocksSetting", 0x4: "SwPowerCap", 0x8: "HwSlowdown",
                0x10: "SyncBoost", 0x20: "SwThermalSlowdown", 0x40: "HwThermalSlowdown",
                0x80: "HwPowerBrakeSlowdown", 0x100: "DisplayClockSetting"}
SAMPLE_KEYS = ("sm_mhz", "mem_mhz", "temp_c", "power_w", "clock_reasons")


def parse_apps(out):
    apps = []
    lines = [x for x in (out or "").splitlines() if x.strip()]
    if not lines:
        return [], "empty output"
    head = [h.strip().lower() for h in lines[0].split(",")]
    if not head or head[0] != "pid":
        return [], "unexpected first line %r" % lines[0][:80]
    for line in lines[1:]:
        f = [x.strip() for x in line.split(",")]
        if len(f) < 2 or not f[0].isdigit():
            return [], "unreadable line %r" % line[:80]
        apps.append({"pid": int(f[0]), "name": f[1], "used_memory": f[2] if len(f) > 2 else None})
    return apps, None


def idle_observation(rec, own_pid=None):
    rec = rec if isinstance(rec, dict) else {}
    q = rec.get("compute_apps_before_allocation")
    pid = rec.get("this_process_pid", own_pid)
    pid = pid if isinstance(pid, int) and not isinstance(pid, bool) else None
    when = rec.get("observed_at") or "time not recorded (a record without observed_at)"
    scope = rec.get("scope") or ("the peer GPU only, by UUID or PCI id (nvidia-smi -i); one sample before the "
                                 "mirror was allocated; not monitoring")
    out = {"observed_at": rec.get("observed_at"), "when": when, "scope": scope, "listed": [], "foreign": [],
           "own": [], "error": None, "own_pid": pid, "schema": 2 if "state" in rec else 1}
    if not isinstance(q, dict) or "rc" not in q:
        out["error"] = (q or {}).get("not_queried") if isinstance(q, dict) else "no query result recorded"
        out.update(state="unknown", supported=False)
    elif q.get("rc") != 0:
        out["error"] = "nvidia-smi exit status %r: %s" % (q.get("rc"), str(q.get("out"))[:200])
        out.update(state="unknown", supported=False)
    else:
        apps, prob = parse_apps(q.get("out"))
        if prob:
            out["error"] = "the query output could not be read (%s)" % prob
            out.update(state="unknown", supported=False)
        else:
            out["listed"] = apps
            if not apps:
                out.update(state="no_compute_application_listed", supported=True)
            elif pid is None:
                out.update(state="listed_not_attributable", supported=False)
            else:
                out["own"] = [a for a in apps if a["pid"] == pid]
                out["foreign"] = [a for a in apps if a["pid"] != pid]
                out.update(state="foreign_compute_application_listed" if out["foreign"] else "only_this_process_listed",
                           supported=not out["foreign"])
    out["text"] = observation_text(out)
    return out


def observation_text(o):
    head = "peer GPU compute applications, sampled once (%s); scope: %s" % (o["when"], o["scope"])
    s = o["state"]
    if s == "no_compute_application_listed":
        tail = "none listed at that instant (an instant, not the whole run)"
    elif s == "only_this_process_listed":
        tail = "only this run's own process (pid %s) listed at that instant" % o["own_pid"]
    elif s == "foreign_compute_application_listed":
        tail = "FOREIGN compute application(s) listed at that instant: %s" % ", ".join(
            "pid %s %s" % (a["pid"], a["name"]) for a in o["foreign"][:4])
    elif s == "listed_not_attributable":
        tail = ("%d compute application(s) listed (pid %s) and the record does not name the measuring process: "
                "this run's own context cannot be told from another process's" % (
                    len(o["listed"]), ", ".join(str(a["pid"]) for a in o["listed"][:6])))
    else:
        tail = "UNKNOWN: %s" % (o["error"] or "not queried")
    return "%s: %s; best-case label %s" % (head, tail, "supported at that instant" if o["supported"] else "NOT supported")


def _num(x):
    if x is None or str(x).strip() == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _reasons(x):
    s = "" if x is None else str(x).strip()
    if not s:
        return None
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return None


def reason_names(bits):
    names = [n for b, n in sorted(REASON_NAMES.items()) if bits & b]
    rest = bits & ~sum(REASON_NAMES)
    if rest:
        names.append("0x%x" % rest)
    return "+".join(names) or "none"


def coverage(rows, prefix="", sm_max=None, expect=None):
    rows = [r for r in rows if expect is None or expect(r)]
    n = len(rows)
    cov = {"launch_rows": n, "endpoints_expected": 2 * n, "fields": {k: {"before": 0, "after": 0} for k in SAMPLE_KEYS},
           "endpoints_complete": 0, "missing": 0, "idle": 0, "adverse": 0, "sm_below_max": 0,
           "rows_with_both_sm": 0, "sm": [], "mem": [], "temp": [], "power": [], "reasons_seen": {},
           "idle_rows": [], "adverse_rows": [], "missing_rows": [], "sm_max": sm_max}
    for r in rows:
        both = 0
        for w in ("before", "after"):
            vals = {}
            for k in SAMPLE_KEYS:
                v = _reasons(r.get(prefix + k + "_" + w)) if k == "clock_reasons" else _num(r.get(prefix + k + "_" + w))
                vals[k] = v
                if v is not None:
                    cov["fields"][k][w] += 1
            if vals["sm_mhz"] is not None:
                both += 1
                cov["sm"].append(vals["sm_mhz"])
            for key, k in (("mem", "mem_mhz"), ("temp", "temp_c"), ("power", "power_w")):
                if vals[k] is not None:
                    cov[key].append(vals[k])
            if any(v is None for v in vals.values()):
                cov["missing"] += 1
                if len(cov["missing_rows"]) < 5:
                    cov["missing_rows"].append("launch %s %s" % (r.get("launch"), w))
            else:
                cov["endpoints_complete"] += 1
            rs = vals["clock_reasons"]
            if rs is not None:
                cov["reasons_seen"][rs] = cov["reasons_seen"].get(rs, 0) + 1
                if rs & ~GPU_IDLE:
                    cov["adverse"] += 1
                    if len(cov["adverse_rows"]) < 5:
                        cov["adverse_rows"].append("launch %s %s: %s" % (r.get("launch"), w, reason_names(rs)))
                elif rs & GPU_IDLE:
                    cov["idle"] += 1
                    if len(cov["idle_rows"]) < 5:
                        cov["idle_rows"].append("launch %s %s" % (r.get("launch"), w))
            if sm_max is not None and vals["sm_mhz"] is not None and vals["sm_mhz"] < sm_max:
                cov["sm_below_max"] += 1
        if both == 2:
            cov["rows_with_both_sm"] += 1
    cov["complete"] = n > 0 and cov["missing"] == 0
    return cov


def coverage_text(cov):
    if cov["launch_rows"] == 0:
        return "no launch row"
    f = cov["fields"]
    parts = ["%d launch rows, %d endpoints expected (before + after), %d with all five fields" % (
        cov["launch_rows"], cov["endpoints_expected"], cov["endpoints_complete"])]
    parts.append("per field before/after: " + ", ".join("%s %d/%d" % (k, f[k]["before"], f[k]["after"])
                                                       for k in SAMPLE_KEYS))
    parts.append("missing observations: %d endpoint(s)%s" % (
        cov["missing"], (" (e.g. %s)" % ", ".join(cov["missing_rows"][:3])) if cov["missing"] else ""))
    parts.append("idle-SM behaviour (GpuIdle reason only): %d endpoint(s); SM below the maximum%s: %d endpoint(s)" % (
        cov["idle"], (" %s MHz" % _fmt(cov["sm_max"])) if cov["sm_max"] is not None else " (maximum not recorded)",
        cov["sm_below_max"]))
    parts.append("adverse clock/power events (any other reason): %d endpoint(s)%s" % (
        cov["adverse"], (" (e.g. %s)" % "; ".join(cov["adverse_rows"][:3])) if cov["adverse"] else ""))
    if cov["mem"]:
        parts.append("memory clock %s-%s MHz" % (_fmt(min(cov["mem"])), _fmt(max(cov["mem"]))))
    else:
        parts.append("memory clock: no sample")
    if cov["sm"]:
        parts.append("SM clock %s-%s MHz" % (_fmt(min(cov["sm"])), _fmt(max(cov["sm"]))))
    return "; ".join(parts)


def _fmt(x):
    return ("%d" % x) if float(x).is_integer() else ("%.6g" % x)
