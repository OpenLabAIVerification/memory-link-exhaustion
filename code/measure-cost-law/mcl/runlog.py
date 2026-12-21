import csv
import datetime
import hashlib
import json
import os
import platform
import resource
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

from . import numa, params


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def run_cmd(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, universal_newlines=True)
        return {"cmd": " ".join(cmd), "rc": p.returncode, "out": p.stdout}
    except Exception as e:
        return {"cmd": " ".join(cmd), "rc": None, "out": "%s: %s" % (type(e).__name__, e)}


def code_tree_sha256(root=params.CODE_DIR):
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("build", "__pycache__", ".pytest_cache"))
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".o")):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            h.update(rel.encode() + b"\0")
            with open(path, "rb") as f:
                h.update(f.read())
            h.update(b"\0")
    return h.hexdigest()


def git_info():
    head = run_cmd(["git", "-C", params.CODE_DIR, "rev-parse", "HEAD"])
    status = run_cmd(["git", "-C", params.CODE_DIR, "status", "--porcelain", "--", "."])
    commit = head["out"].strip() if head["rc"] == 0 else None
    dirty = None if status["rc"] != 0 else bool(status["out"].strip())
    return {"commit": commit, "code_dir_dirty": dirty,
            "status_porcelain": status["out"] if status["rc"] == 0 else None}


ENV_ALLOWLIST = (
    "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST",
    "SLURM_NODELIST", "SLURMD_NODENAME", "SLURM_JOB_NUM_NODES", "SLURM_NNODES", "SLURM_NTASKS",
    "SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK", "SLURM_JOB_CPUS_PER_NODE",
    "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_MEM_PER_GPU", "SLURM_GPUS",
    "SLURM_GPUS_ON_NODE", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "SLURM_GPUS_PER_NODE",
    "SLURM_CLUSTER_NAME", "SLURM_JOB_QOS", "SLURM_JOB_RESERVATION", "SLURM_TOPOLOGY_ADDR",
    "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT",
    "SLURM_JOB_START_TIME", "SLURM_JOB_END_TIME",
    "SLURM_JOB_CONSTRAINTS",
    "CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING", "OMP_NUM_THREADS", "MCL_VENV",
    "CUPY_CACHE_DIR", "MCL_CONSTRAINT", "MCL_HOST_SIZE", "MCL_SMOKE_JOB",
    "MCL_NUMA_NODE",
    "MCL_SMOKE_BATCHED",
)
_SECRET_HINTS = ("TOKEN", "JWT", "SECRET", "PASS", "KEY", "AUTH", "CRED", "COOKIE", "SESSION")


def recorded_env(environ=None):
    environ = os.environ if environ is None else environ
    out = {}
    for k in ENV_ALLOWLIST:
        if k in environ and not any(h in k.upper() for h in _SECRET_HINTS):
            out[k] = environ[k]
    return out


def host_info():
    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "python_executable": sys.executable,
        "cpu_count_os": os.cpu_count(),
        "env": recorded_env(),
        "env_policy": "allowlist (mcl/runlog.py ENV_ALLOWLIST); no other variable is recorded",
    }
    try:
        info["sched_getaffinity_count"] = len(os.sched_getaffinity(0))
    except AttributeError:
        info["sched_getaffinity_count"] = None
    info["rlimit_memlock"] = memlock_limit()
    info["meminfo"] = meminfo()
    for name, path in (("thp_enabled", "/sys/kernel/mm/transparent_hugepage/enabled"),
                       ("thp_defrag", "/sys/kernel/mm/transparent_hugepage/defrag")):
        try:
            with open(path) as f:
                info[name] = f.read().strip()
        except OSError:
            info[name] = None
    return info


def memlock_limit():
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        return [soft, hard]
    except Exception:
        return None


def meminfo():
    try:
        with open("/proc/meminfo") as f:
            return [l.rstrip() for l in f
                    if l.split(":")[0] in ("MemTotal", "MemFree", "MemAvailable", "HugePages_Total",
                                           "HugePages_Free", "Hugepagesize", "AnonHugePages",
                                           "Mlocked", "Unevictable")]
    except OSError:
        return None


class _Tee(object):
    def __init__(self, stream, path):
        self.stream = stream
        self.file = open(path, "x", buffering=1)

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.stream.fileno()


class CsvLog(object):
    def __init__(self, path, fields):
        self.fields = list(fields)
        self.f = open(path, "x", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.fields, extrasaction="raise")
        self.w.writeheader()
        self.f.flush()
        self.n = 0

    def row(self, d):
        self.w.writerow({k: d.get(k, "") for k in self.fields})
        self.f.flush()
        self.n += 1

    def rows(self, ds):
        for d in ds:
            self.w.writerow({k: d.get(k, "") for k in self.fields})
            self.n += 1
        self.f.flush()

    def close(self):
        self.f.close()


def create_new(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


def create_unique(directory, stem, ext, text):
    n = 1
    while True:
        name = "%s%s%s" % (stem, "" if n == 1 else "-%d" % n, ext)
        try:
            return create_new(os.path.join(directory, name), text)
        except FileExistsError:
            n += 1
            if n > 10000:
                raise


def slurm_job_number():
    job = os.environ.get("SLURM_JOB_ID", "")
    if job.isdigit() and 0 < int(job) < (1 << 32):
        return int(job)
    return 0


class NonceRange(object):
    def __init__(self, out_root, run_id, program):
        self.job = slurm_job_number()
        rdir = os.path.join(out_root, "nonce-ranges")
        os.makedirs(rdir, exist_ok=True)
        for k in range(256):
            base = (self.job << 32) | (k << params.NONCE_RANGE_BITS)
            rec = {"job": self.job, "k": k, "base": base, "size": 1 << params.NONCE_RANGE_BITS,
                   "first": base, "last_usable": base + params.MAX_LAUNCHES_PER_RUN - 1,
                   "run_id": run_id, "program": program, "time": now_iso(),
                   "cluster": os.environ.get("SLURM_CLUSTER_NAME")}
            try:
                self.path = create_new(os.path.join(rdir, "j%d-k%d.json" % (self.job, k)),
                                       json.dumps(rec, indent=2) + "\n")
            except FileExistsError:
                continue
            self.k, self.base, self.record = k, base, rec
            return
        raise SystemExit("no free nonce range for job %d (256 runs already reserved)" % self.job)

    def index(self, launch):
        if not 0 <= launch < params.MAX_LAUNCHES_PER_RUN:
            raise SystemExit("launch %d outside this run's nonce range" % launch)
        return self.base + launch


class _TermState(object):
    def __init__(self):
        self.raised = None
        self.deferred = []
        self.finalised = False
        self.int_prev = None


_TERM = _TermState()
_EXIT_CODES = set()


def _entering_finalisation(frame):
    f, depth = frame, 0
    while f is not None and depth < 64:
        if f.f_code in _EXIT_CODES:
            return True
        f, depth = f.f_back, depth + 1
    return False


def _sigterm(signum, frame):
    if _TERM.raised is not None or (not _TERM.finalised and _entering_finalisation(frame)):
        _TERM.deferred.append(signum)
        return
    _TERM.raised = signum
    raise SystemExit(128 + signum)


def _sigint(signum, frame):
    if _TERM.raised is not None or (not _TERM.finalised and _entering_finalisation(frame)):
        _TERM.deferred.append(signum)
        return
    prev = _TERM.int_prev
    if callable(prev) and prev is not signal.default_int_handler:
        _TERM.raised = signum
        return prev(signum, frame)
    _TERM.raised = signum
    raise KeyboardInterrupt


def _body_int_stop(exc_type):
    if (isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
            and _TERM.raised is not None and int(_TERM.raised) == int(signal.SIGINT)):
        return 128 + int(signal.SIGINT)
    return None


FINAL_SIGNALS = (signal.SIGTERM, signal.SIGINT)


class _SignalRecorder(object):
    def __init__(self):
        self.before = []
        self.after = []
        self._published = False
        self.installed = False
        self._old = {}
        try:
            for s in FINAL_SIGNALS:
                self._old[s] = signal.signal(s, self)
            self.installed = True
        except ValueError:
            pass

    def restore(self):
        for s, h in self._old.items():
            try:
                signal.signal(s, h if h is not None else signal.SIG_DFL)
            except (ValueError, TypeError):
                pass
        self._old = {}

    def __call__(self, signum, frame):
        (self.after if self._published else self.before).append(signum)

    def first(self):
        return self.before[0] if self.before else None

    def publish(self):
        self._published = True


EXIT_FAIL_CLOSED = 11


class _FailClosedLatch(object):
    def __init__(self):
        self.reasons = []
        self.signals = []
        self._held = []
        self._prov = []

    def __bool__(self):
        return bool(self.reasons)

    __nonzero__ = __bool__

    def reason(self):
        return "; ".join(self.reasons) if self.reasons else None

    def _record(self, signum, frame):
        self.signals.append(signum)

    def set(self, reason, *held):
        for s in FINAL_SIGNALS:
            try:
                if not isinstance(signal.getsignal(s), _SignalRecorder):
                    signal.signal(s, self._record)
            except (ValueError, TypeError, OSError):
                pass
        self._held.extend(held)
        self.reasons.append(str(reason))


FAIL_CLOSED = _FailClosedLatch()


def latch_fail_closed(reason, *held):
    FAIL_CLOSED.set(reason, *held)


class _Provisional(object):
    def __init__(self, latch, reason, held):
        self.latch, self.reason, self.held = latch, str(reason), held
        self.saved = {}
        self.sig_index = len(latch.signals)
        self.done = False
        for s in FINAL_SIGNALS:
            try:
                cur = signal.getsignal(s)
                if not isinstance(cur, _SignalRecorder) and cur != latch._record:
                    self.saved[s] = cur
                    signal.signal(s, latch._record)
            except (ValueError, TypeError, OSError):
                pass
        latch._held.append(held)
        latch.reasons.append(self.reason)
        latch._prov.append(self)

    def disarm(self):
        if self.done:
            return []
        self.done = True
        l = self.latch
        if self not in l._prov:
            return []
        l._prov.remove(self)
        if self.reason in l.reasons:
            l.reasons.remove(self.reason)
        if self.held in l._held:
            l._held.remove(self.held)
        if l.reasons:
            return []
        try:
            for s, h in self.saved.items():
                try:
                    if signal.getsignal(s) == l._record:
                        signal.signal(s, h if h is not None else signal.SIG_DFL)
                except (ValueError, TypeError, OSError):
                    pass
        finally:
            for s, h in self.saved.items():
                try:
                    if signal.getsignal(s) == l._record:
                        signal.signal(s, h if h is not None else signal.SIG_DFL)
                except (ValueError, TypeError, OSError):
                    pass
        pending = l.signals[self.sig_index:]
        del l.signals[self.sig_index:]
        return pending

    def commit(self, reason=None):
        if self.done:
            return
        self.done = True
        l = self.latch
        if self in l._prov:
            l._prov.remove(self)
        if reason is not None and self.reason in l.reasons:
            l.reasons[l.reasons.index(self.reason)] = str(reason)


def honour_signals(signums):
    for s in signums:
        signal.raise_signal(s)


def provisional_owner(reason, *held):
    return _Provisional(FAIL_CLOSED, reason, list(held))


BATCHED_PROGRAMS = ("link", "detect_batched")
DEFAULT_DRIVER_WAIT_S = 300.0
SIGNAL_GRACE_S = 20.0
WATCH_POLL_S = 1.0


def _env_float(name):
    try:
        v = float(os.environ.get(name, ""))
        return v if v > 0 else None
    except ValueError:
        return None


class DriverWatch(object):
    def __init__(self):
        self.armed = None
        self.thread = None
        self.fired = False
        self.run = None
        self.sig_sock = None
        self.sig_during = None
        self.on_fire = None
        self.enabled = False
        self._lock = threading.Lock()

    def start(self, run=None):
        if run is not None:
            self.run = run
        if self.sig_sock is None:
            try:
                r, w = socket.socketpair()
                r.setblocking(False)
                w.setblocking(False)
                signal.set_wakeup_fd(w.fileno(), warn_on_full_buffer=False)
                self.sig_sock = (r, w)
            except (ValueError, OSError):
                self.sig_sock = False
        self.ensure()

    def ensure(self):
        if self.thread is None:
            with self._lock:
                if self.thread is None:
                    t = threading.Thread(target=self._loop, name="mcl-driver-watch", daemon=True)
                    self.thread = t
                    t.start()

    def _loop(self):
        while True:
            try:
                if self.sig_sock:
                    select.select([self.sig_sock[0]], [], [], WATCH_POLL_S)
                    try:
                        data = self.sig_sock[0].recv(64)
                    except (BlockingIOError, OSError):
                        data = b""
                    for sig in bytearray(data):
                        if sig in (int(s) for s in FINAL_SIGNALS) and self.armed is not None and self.sig_during is None:
                            self.sig_during = (sig, time.monotonic(), self.armed)
                else:
                    time.sleep(WATCH_POLL_S)
                a, now = self.armed, time.monotonic()
                sd = self.sig_during
                if sd is not None and a is not sd[2]:
                    self.sig_during = sd = None
                if a is not None and now > a[0]:
                    self._expire(a, "did not return within its bound of %g s" % a[2])
                elif sd is not None and now - sd[1] > (_env_float("MCL_SIGNAL_GRACE_S") or SIGNAL_GRACE_S):
                    self._expire(a, "signal %d arrived during the wait and it did not return within the grace period of "
                                    "%g s (the Python handler cannot run inside a driver call)"
                                 % (sd[0], _env_float("MCL_SIGNAL_GRACE_S") or SIGNAL_GRACE_S))
            except Exception:
                time.sleep(WATCH_POLL_S)

    def _expire(self, a, why):
        with self._lock:
            if self.fired:
                return
            self.fired = True
        what = a[1] if a else "?"
        reason = "a driver wait (%s) %s: quiescence not shown, FAIL CLOSED" % (what, why)
        try:
            FAIL_CLOSED.set(reason)
        except BaseException:
            pass
        run = self.run
        try:
            if run is not None:
                run.meta["driver_wait"] = {"what": what, "why": why, "bound_s": a[2] if a else None,
                                           "rule": "a wait in "
                                                   "the driver that does not return is bounded; the process fails "
                                                   "closed (nothing freed, os._exit(%d)): the driver releases "
                                                   "everything at process exit" % EXIT_FAIL_CLOSED}
                run.meta["shared_failure"] = {"what": "driver wait (%s)" % what, "reason": reason, "fail_closed": True,
                                              "kind": "quiescence not shown", "exit_status": EXIT_FAIL_CLOSED,
                                              "latch": reason}
                run.meta["status"] = "failed"
                run.meta["error"] = reason + "\n"
                run.meta["end_time"] = now_iso()
                run.meta["fail_closed_latch"] = {"reasons": list(FAIL_CLOSED.reasons),
                                                 "signals_deferred": list(FAIL_CLOSED.signals)}
                run.write_meta()
        except BaseException:
            pass
        try:
            sys.stderr.write("FAIL CLOSED: %s; os._exit(%d)\n" % (reason, EXIT_FAIL_CLOSED))
            sys.stderr.flush()
            sys.stdout.flush()
        except BaseException:
            pass
        if self.on_fire is not None:
            self.on_fire(reason)
            return
        os._exit(EXIT_FAIL_CLOSED)


WATCH = DriverWatch()


class driver_wait(object):
    __slots__ = ("a", "prev")

    def __init__(self, bound_s, what):
        b = _OVERRIDE_BOUND_S if _OVERRIDE_BOUND_S else bound_s
        self.a = (time.monotonic() + b, what, b)
        self.prev = None

    def __enter__(self):
        self.prev = WATCH.armed
        WATCH.armed = self.a
        if WATCH.thread is None and WATCH.enabled:
            WATCH.ensure()
        return self

    def __exit__(self, *exc):
        WATCH.armed = self.prev
        return False


_OVERRIDE_BOUND_S = _env_float("MCL_DRIVER_WAIT_BOUND_S")


class RunContext(object):
    def __init__(self, program, args, out_root=None, tag="", nonces=True):
        self.program = program
        self.args = args
        self.out_root = out_root or params.DEFAULT_OUT_ROOT
        job = os.environ.get("SLURM_JOB_ID")
        stamp = time.strftime("%Y%m%dT%H%M%S")
        host = socket.gethostname().split(".")[0]
        rid = "%s-%s-%s%s" % (program, stamp, host, ("-j" + job) if job else "")
        if tag:
            rid += "-" + "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in tag)
        self.run_id = rid
        self.dir = os.path.join(self.out_root, rid)
        self.meta = {}
        self._finalizers = []
        self._required = []
        self._report_errors = []
        self._want_nonces = nonces
        self.nonces = None

    def path(self, name):
        return os.path.join(self.dir, name)

    def add_finalizer(self, fn):
        self._finalizers.append(fn)

    def require_cleanup(self, name, done):
        self._required.append((name, done))

    def nonce_index(self, launch):
        return self.nonces.index(launch)

    def write_meta(self):
        tmp = self.path("meta.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.meta, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        os.replace(tmp, self.path("meta.json"))

    def __enter__(self):
        os.makedirs(self.out_root, exist_ok=True)
        base, n = self.dir, 1
        while True:
            try:
                os.mkdir(self.dir)
                break
            except FileExistsError:
                n += 1
                self.dir = "%s-%d" % (base, n)
        self.run_id = os.path.basename(self.dir)
        self._old = (sys.stdout, sys.stderr)
        sys.stdout = _Tee(sys.stdout, self.path("stdout.log"))
        sys.stderr = _Tee(sys.stderr, self.path("stderr.log"))
        _TERM.raised, _TERM.deferred, _TERM.finalised = None, [], False
        self._old_sig = signal.signal(signal.SIGTERM, _sigterm)
        self._old_int = signal.getsignal(signal.SIGINT)
        if self._old_int is not signal.SIG_IGN:
            if self._old_int is not _sigint:
                _TERM.int_prev = self._old_int
            signal.signal(signal.SIGINT, _sigint)
        self.meta.update({
            "program": self.program,
            "run_id": self.run_id,
            "status": "running",
            "start_time": now_iso(),
            "argv": sys.argv,
            "args": vars(self.args),
            "git": git_info(),
            "code_tree_sha256": code_tree_sha256(),
            "host": host_info(),
        })
        try:
            numa.record(self)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        if self._want_nonces:
            self.nonces = NonceRange(self.out_root, self.run_id, self.program)
            self.meta["nonce_range"] = dict(self.nonces.record, reservation_file=self.nonces.path)
        self.write_meta()
        print("run %s -> %s" % (self.run_id, self.dir))
        if self.program in BATCHED_PROGRAMS:
            WATCH.enabled = True
            WATCH.start(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        sigs = _SignalRecorder()
        deferred, _TERM.deferred = list(_TERM.deferred), []
        if deferred:
            sigs.before.extend(deferred)
            self.meta["signals_deferred_before_finalisation"] = deferred
        state = None
        try:
            state = self._finalise(sigs, exc_type, exc, tb)
        except BaseException as e:
            if not FAIL_CLOSED:
                code = self._job_wide_status(sigs, exc_type, exc)
                if code is None:
                    raise
                self._record_lost(sigs, e, code)
                raise SystemExit(code)
        finally:
            if FAIL_CLOSED:
                self._hard_exit(sigs)
        term, shared, clean, contradicted = state
        _TERM.finalised = True
        sigs.restore()
        code = self._decided_status(term, sigs.after, shared, clean, contradicted)
        if sigs.after:
            try:
                sys.stderr.write("note: signal(s) %s arrived after run %s's verdict (%s) was decided and published; "
                                 "the record is final, the signal does not change it; exit status 128 + %d"
                                 "\n" % (", ".join(str(s) for s in sigs.after), self.run_id,
                                                         self.meta.get("status"), sigs.after[0]))
                sys.stderr.flush()
            except Exception:
                pass
        if code is not None:
            raise SystemExit(code)
        return False

    JOB_WIDE_STATUSES = (6, 7, 8, 9, 10, 11)

    @staticmethod
    def _decided_status(term, after, shared, clean, contradicted):
        if term is not None:
            return 128 + int(term)
        if after:
            return 128 + int(after[0])
        if isinstance(shared, dict):
            try:
                return int(shared.get("exit_status") or EXIT_FAIL_CLOSED)
            except (TypeError, ValueError):
                return EXIT_FAIL_CLOSED
        if clean and contradicted:
            return numa.REFUSED_STATUS
        return None

    def _job_wide_status(self, sigs, exc_type, exc):
        term = sigs.first() if sigs is not None else None
        after = list(getattr(sigs, "after", []) or []) if sigs is not None else []
        n = self.meta.get("numa")
        n = n if isinstance(n, dict) else {}
        contradicted = n.get("binding_verified") is False
        clean = exc_type is None or (exc_type is SystemExit and exc is not None and exc.code in (0, None))
        code = self._decided_status(term, after, self.meta.get("shared_failure"), clean, contradicted)
        if code is not None:
            return code
        code = _body_int_stop(exc_type)
        if code is not None:
            return code
        if exc_type is SystemExit and exc is not None and isinstance(exc.code, int) and (
                exc.code in self.JOB_WIDE_STATUSES or exc.code > 128):
            return exc.code
        return None

    def _record_lost(self, sigs, err, code):
        try:
            sys.stderr.write("RECORD INCOMPLETE: run %s's finalisation failed (%s: %s) after a job-wide status was "
                             "decided; its meta.json may be incomplete (status 'running', no summary); exit status %d "
                             "kept (job-wide)\n" % (self.run_id, type(err).__name__,
                                                                                     err, code))
        except BaseException:
            pass
        try:
            if sys.stdout is not self._old[0]:
                out, er = sys.stdout, sys.stderr
                sys.stdout, sys.stderr = self._old
                for t in (out, er):
                    try:
                        getattr(t, "file").close()
                    except BaseException:
                        pass
        except BaseException:
            pass
        _TERM.finalised = True
        try:
            sigs.restore()
        except BaseException:
            pass

    def _best(self, fn, *a):
        if not FAIL_CLOSED:
            return fn(*a)
        try:
            return fn(*a)
        except BaseException as e:
            try:
                self._report_errors.append("%s: %s" % (type(e).__name__, e))
            except BaseException:
                pass
            return None

    def _say(self, text):
        self._best(sys.stderr.write, text)

    def _hard_exit(self, sigs):
        try:
            try:
                late = list(getattr(sigs, "after", [])) + list(FAIL_CLOSED.signals)
                sys.stderr.write("FAIL CLOSED: run %s ends by os._exit(%d) (%s)%s%s\n" % (
                    self.run_id, EXIT_FAIL_CLOSED, FAIL_CLOSED.reason(),
                    "; signal(s) %s recorded, not acted on" % ", ".join(str(s) for s in late) if late else "",
                    "; reporting errors: %s" % "; ".join(self._report_errors) if self._report_errors else ""))
            except BaseException:
                pass
            for s in [sys.stdout, sys.stderr] + list(getattr(self, "_old", ())):
                for f in (getattr(s, "file", None), getattr(s, "stream", None), s):
                    try:
                        if f is not None:
                            f.flush()
                    except BaseException:
                        pass
        finally:
            os._exit(EXIT_FAIL_CLOSED)

    def _finalise(self, sigs, exc_type, exc, tb):
        for fn in list(reversed(self._finalizers)):
            try:
                fn()
            except BaseException as e:
                self.meta.setdefault("finalizer_errors", []).append(repr(e))
        for name, done in self._required:
            try:
                ok = bool(done())
            except BaseException as e:
                ok, name = False, "%s (its check raised %r)" % (name, e)
            if not ok:
                latch_fail_closed("a mandatory teardown step did not complete: %s" % name)
                self.meta.setdefault("cleanup_failures", []).append({
                    "step": name, "kind": "quiescence not shown",
                    "error": "the step did not complete (never ran, or ended without a verdict of its own)"})
        shared = self.meta.get("shared_failure")
        if isinstance(shared, dict) and shared.get("fail_closed") and not FAIL_CLOSED:
            latch_fail_closed("meta.json shared_failure: %s" % shared.get("what"))
        if FAIL_CLOSED:
            sf = dict(shared) if isinstance(shared, dict) else {
                "what": "fail closed", "reason": FAIL_CLOSED.reason(), "exit_status": EXIT_FAIL_CLOSED}
            if sf.get("kind") not in (None, "quiescence not shown"):
                sf["also"] = sf.get("kind")
            sf["fail_closed"] = True
            sf["exit_status"] = EXIT_FAIL_CLOSED
            sf["kind"] = "quiescence not shown"
            sf["latch"] = FAIL_CLOSED.reason()
            self.meta["shared_failure"] = sf
        self.meta["end_time"] = now_iso()
        n = self.meta.get("numa")
        n = n if isinstance(n, dict) else {}
        contradicted = n.get("binding_verified") is False
        clean = exc_type is None or (exc_type is SystemExit and exc is not None and exc.code in (0, None))
        refused = self.meta.get("refused") if isinstance(self.meta.get("refused"), dict) else None
        stopped = self.meta.get("stopped_before_measuring")
        stopped = stopped if isinstance(stopped, dict) else None
        shared = self.meta.get("shared_failure")
        shared = shared if isinstance(shared, dict) else None
        if shared:
            self.meta["status"] = "failed"
            tail = ""
            if exc_type is not None and not (exc_type is SystemExit and exc is not None and
                                              exc.code == shared.get("exit_status")):
                tail = "\n" + "".join(traceback.format_exception(exc_type, exc, tb))
            self.meta["error"] = ("SHARED PREREQUISITE FAILED (exit status %s, job-wide%s): %s: %s%s\n"
                                  % (shared.get("exit_status"), ", FAIL CLOSED" if shared.get("fail_closed") else "",
                                     shared.get("what"), shared.get("reason"), tail))
            self._say(self.meta["error"])
        elif refused and exc_type is SystemExit and exc is not None and exc.code not in (0, None):
            self.meta["status"] = "failed"
            self.meta["error"] = "REFUSED (exit status %s): %s\n" % (exc.code, refused.get("reason"))
        elif stopped and exc_type is SystemExit and exc is not None and exc.code == stopped.get("exit_status"):
            self.meta["status"] = stopped.get("status") or "not_measured"
            self.meta["error"] = "NOT MEASURED (exit status %s): %s" % (exc.code, stopped.get("reason"))
        elif exc_type is SystemExit and exc is not None and exc.code == numa.REFUSED_STATUS:
            self.meta["status"] = "not_measured"
            self.meta["error"] = "NOT MEASURED (exit status %d): %s" % (numa.REFUSED_STATUS, n.get("numa_bound_reason"))
        elif clean and not contradicted:
            self.meta["status"] = self.meta.get("status_override", "ok")
        elif clean:
            self.meta["status"] = "failed"
            self.meta["error"] = ("binding_verified is false (%s): a run whose placement check contradicts the "
                                  "requested binding is never a successful run; exit status %d\n"
                                  % (n.get("binding_verified_reason"), numa.REFUSED_STATUS))
            self._say(self.meta["error"])
        else:
            self.meta["status"] = "failed"
            self.meta["error"] = "".join(traceback.format_exception(exc_type, exc, tb))
            if exc_type is SystemExit and exc is not None and isinstance(exc.code, int) and exc.code > 128:
                self.meta["terminated_by_signal"] = exc.code - 128
            elif _body_int_stop(exc_type) is not None:
                self.meta["terminated_by_signal"] = int(signal.SIGINT)
            self._say(self.meta["error"])
        sigs.publish()
        term = sigs.first()
        if term is not None:
            name = signal.Signals(term).name
            self.meta["terminated_during_finalisation"] = {
                "signal": int(term), "name": name, "status_before": self.meta.get("status"),
                "rule": "a termination signal recorded before the verdict was decided: the run is not a completed "
                        "run, no summary is derived from it, exit status 128 + the signal"}
            if self.meta.get("status") == "ok":
                self.meta["status"] = "failed"
            self.meta["error"] = ("terminated by signal %d (%s) during finalisation, before the run's verdict was "
                                  "decided: not a completed run\n%s" % (term, name, self.meta.get("error") or ""))
            self._say("TERMINATED by signal %d (%s) during finalisation: run %s is not a completed run\n"
                      % (term, name, self.run_id))
        if FAIL_CLOSED:
            self.meta["fail_closed_latch"] = {
                "reasons": list(FAIL_CLOSED.reasons), "signals_deferred": list(FAIL_CLOSED.signals),
                "rule": "the process ends by os._exit(%d) whatever its reporting "
                        "does; the owners stay referenced and SIGTERM/SIGINT are only recorded until then"
                        % EXIT_FAIL_CLOSED}
        self._best(self.write_meta)
        self._best(print, "run %s finished: %s" % (self.run_id, self.meta["status"]))
        if self.program in ("chase", "latency", "throughput", "cpu_route", "detect", "link", "detect_batched"):
            try:
                from . import summarize
                written, probs = summarize.summarize_dir(self.dir)
                if written is False:
                    self._say("summaries WITHHELD (%s): this run is not evidence: %s\n"
                              % (summarize.WITHHELD, "; ".join(probs)[:2000]))
            except Exception as e:
                self._say("summaries not written: %s: %s\n" % (type(e).__name__, e))
        if FAIL_CLOSED:
            return None
        sys.stdout.flush()
        sys.stderr.flush()
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = self._old
        out.file.close()
        err.file.close()
        return term, shared, clean, contradicted


_EXIT_CODES.add(RunContext.__exit__.__code__)


def dry_run(program, config):
    print("dry run: %s" % program)
    print(json.dumps(config, indent=2, sort_keys=True, default=str))
