"""remote: the GPU side of the outside auditor.

Holds the declared region in GPU memory as detect does, with the slow lines on the host route (a pinned mirror) or on
another GPU (--slow-route peer), and answers the challenges that an auditor on another machine sends over TCP
(pi/auditor.py). After the reference checks it serves one session on one connection: pings are echoed at once on
the processor, and each challenge is computed with the nonce the auditor sent.

Example:  python -m mcl.remote --size 1GiB --chains 256 --rounds 8 --fanout 8 --p 0,0.01,0.1 --loopback
"""
import argparse
import json
import os
import random
import socket
import subprocess
import sys
import time

from . import common, detect, numa, params, spec
from .runlog import RunContext, dry_run
from pi import auditor as A

DEFAULT_P = ["0", "0.001", "0.003", "0.01", "0.03", "0.1"]
RESULT_FIELDS = ("seq", "block", "p", "nonce", "answer", "line_bytes", "fanout", "chains", "rounds", "lines_M",
                 "t_recv_ns", "t_launch_ns", "t_done_ns", "t_sent_ns", "gpu_span_ms", "slow_reads_total", "status")
PEER_EXTRA_FIELDS = ("slow_route",)
SAMPLE_COLS = tuple("%s_at_block_start" % k for k in common._SAMPLE_KEYS)
PEER_BLOCK_EXTRA = SAMPLE_COLS + tuple("peer_" + c for c in SAMPLE_COLS)
PING_FIELDS = ("seq", "size", "t_recv_ns", "t_sent_ns")
BLOCK_FIELDS = ("block", "p", "thr", "planned", "t_ack_ns")
STATUS_OK = 0


class CsvOut(object):
    def __init__(self, path, fields):
        import csv
        self.f = open(path, "x", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(fields)
        self.n = 0

    def row(self, vals):
        self.w.writerow(vals)
        self.n += 1
        if self.n % 100 == 0:
            self.f.flush()

    def close(self):
        self.f.flush()
        self.f.close()


class GpuBackend(object):
    extra_fields = ()
    block_fields = ()

    def __init__(self, g, ch, hbm, host, M, rounds, nu, pkey, spin=False, sampler=None):
        self.g, self.ch, self.hbm, self.host, self.M, self.rounds, self.nu, self.pkey = g, ch, hbm, host, M, rounds, nu, pkey
        self.spin = bool(spin)
        self.sampler = sampler
        if sampler is not None:
            self.extra_fields = PEER_EXTRA_FIELDS
            self.block_fields = PEER_BLOCK_EXTRA

    def serve(self, nonce, thr):
        from . import gpu as G
        ch, g = self.ch, self.g
        np = g.np
        s = g.stream
        rt = g.cp.cuda.runtime
        with g.device, s:
            args = ch._args(self.hbm.ptr, self.host.ptr, self.M, nonce, self.rounds, self.nu, self.pkey, thr)
            ch.ev0.record(s)
            ch.kern((ch.grid,), (ch.block,), args)
            ch.fns["mcl_answer"]((ch.agrid,), (256,), (ch.finals, np.uint32(ch.c), ch.ans))
            rt.memcpyAsync(ch.slot.hptr, ch.ans.data.ptr, 8, G.CUDA_MEMCPY_DEVICE_TO_HOST, s.ptr)
            ch.ev2.record(s)
            if self.spin:
                while not s.done:
                    pass
            s.synchronize()
            answer = ch.slot.answer()
            span = g.cp.cuda.get_elapsed_time(ch.ev0, ch.ev2)
        return answer, span

    def rearm(self):
        ch, g = self.ch, self.g
        with g.device, g.stream:
            ch.ans.fill(0)
            g.stream.synchronize()
            ch.slot.clear()

    def slow_reads(self):
        return sum(int(x) for x in self.ch.counts_host())

    def row_extra(self):
        return ["peer"] if self.sampler is not None else []

    def block_extra(self):
        if self.sampler is None:
            return []
        smp = self.sampler()
        return [smp[k] for k in self.block_fields]


class ReferenceBackend(object):
    extra_fields = ()
    block_fields = ()

    def row_extra(self):
        return []

    def block_extra(self):
        return []

    def __init__(self, seed, M, W, chains, rounds, nu, pkey):
        self.seed, self.M, self.W, self.c, self.rounds, self.nu, self.pkey = seed, M, W, chains, rounds, nu, pkey

    def serve(self, nonce, thr):
        ans, _ = spec.challenge(self.seed, self.M, self.W, nonce, self.c, self.rounds, self.nu)
        return ans, 0.0

    def rearm(self):
        pass

    def slow_reads(self):
        return 0


class SessionResult(object):
    def __init__(self):
        self.status = "running"
        self.problems = []
        self.counts = {"pings": 0, "challenges": 0, "blocks": 0, "errors": 0}
        self.per_p = {}
        self.plan = None
        self.session_id = None
        self.slow_reads_total = 0
        self.peer = None


def serve_connection(conn, backend, geometry, allowed_p, out, deadline, res):
    thr_of = {p: spec.threshold(p) for p in allowed_p}
    cur = None
    idle = 120.0
    nonce_seen = set()
    while True:
        if time.monotonic() > deadline:
            res.status = "incomplete"
            res.problems.append("the session time limit was reached (--max-session-s)")
            try:
                conn.send(A.jframe(A.ERROR, {"error": "session time limit reached"}))
            except OSError:
                pass
            return
        try:
            typ, payload, t_recv = conn.recv_frame(idle)
        except socket.timeout:
            res.status = "incomplete"
            res.problems.append("no frame from the auditor for %.0f s" % idle)
            return
        except A.Early as e:
            res.status = "incomplete"
            res.problems.append("the auditor closed the connection before BYE (%s)" % e)
            return
        except A.ProtocolError as e:
            res.status = "incomplete"
            res.problems.append("protocol error: %s" % e)
            return
        except OSError as e:
            res.status = "incomplete"
            res.problems.append("socket error: %s" % e)
            return
        try:
            if typ == A.PING:
                if len(payload) < 8:
                    raise A.ProtocolError("ping shorter than 8 bytes")
                conn.send(A.frame(A.PONG, payload))
                t_sent = time.monotonic_ns()
                seq = int.from_bytes(payload[:8], "big")
                out["pings"].row([seq, len(payload), t_recv, t_sent])
                res.counts["pings"] += 1
            elif typ == A.CHALLENGE:
                seq, nonce, blk, _r = A._CHAL.unpack(payload)
                if cur is None or blk != cur[0]:
                    raise A.ProtocolError("challenge %d names block %d, current block is %s" % (
                        seq, blk, cur[0] if cur else None))
                if nonce in nonce_seen:
                    raise A.ProtocolError("nonce %016x sent twice" % nonce)
                nonce_seen.add(nonce)
                t_launch = time.monotonic_ns()
                answer, span = backend.serve(nonce, cur[2])
                t_done = time.monotonic_ns()
                conn.send(A.frame(A.ANSWER, A._ANS.pack(seq, nonce, answer, blk, STATUS_OK)))
                t_sent = time.monotonic_ns()
                extra = backend.row_extra()
                slow = backend.slow_reads()
                backend.rearm()
                res.slow_reads_total += slow
                out["results"].row([seq, blk, cur[1], "%016x" % nonce, "%016x" % answer, geometry["line_bytes"],
                                    geometry["fanout"], geometry["chains"], geometry["rounds"], geometry["lines_M"],
                                    t_recv, t_launch, t_done, t_sent, "%.6f" % span if span is not None else "", slow,
                                    STATUS_OK] + extra)
                res.counts["challenges"] += 1
                res.per_p[cur[1]] = res.per_p.get(cur[1], 0) + 1
            elif typ == A.BLOCK:
                b = json.loads(payload.decode("utf-8"))
                p = str(b.get("p"))
                if p not in thr_of:
                    raise A.ProtocolError("share p=%r is not one of the shares this job checked (%s)" % (
                        p, ", ".join(allowed_p)))
                cur = (int(b["block"]), p, thr_of[p])
                bextra = backend.block_extra()
                conn.send(A.jframe(A.BLOCK_ACK, {"block": cur[0], "p": p, "thr": str(cur[2])}))
                out["blocks"].row([cur[0], p, str(cur[2]), b.get("n"), time.monotonic_ns()] + bextra)
                res.counts["blocks"] += 1
            elif typ == A.HELLO:
                h = json.loads(payload.decode("utf-8"))
                if h.get("magic") != A.MAGIC or h.get("proto") != A.PROTO:
                    raise A.ProtocolError("HELLO is not this protocol: %r" % (h,))
                res.plan = h.get("plan")
                res.session_id = h.get("session")
                ack = dict(geometry, magic=A.MAGIC, proto=A.PROTO, session=h.get("session"),
                           allowed_p=list(allowed_p), mono_ns=time.monotonic_ns(), wall_ns=time.time_ns())
                conn.send(A.jframe(A.HELLO_ACK, ack))
            elif typ == A.BYE:
                conn.send(A.jframe(A.BYE_ACK, {"counts": res.counts, "per_p": res.per_p}))
                res.status = "ok"
                return
            else:
                raise A.ProtocolError("unexpected frame type %s" % A.TYPE_NAMES.get(typ, typ))
        except (A.ProtocolError, ValueError, KeyError, TypeError) as e:
            res.counts["errors"] += 1
            res.status = "incomplete"
            res.problems.append("protocol error: %s" % e)
            try:
                conn.send(A.jframe(A.ERROR, {"error": str(e)}))
            except OSError:
                pass
            return
        except OSError as e:
            res.status = "incomplete"
            res.problems.append("socket error: %s" % e)
            return


def build_parser():
    p = argparse.ArgumentParser(prog="python -m mcl.remote", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    params.add_common(p)
    params.add_numa(p)
    p.add_argument("--size", type=params.parse_size, default=params.parse_size("60GiB"),
                   help="region size: in HBM AND as a pinned host mirror of the same size (as detect)")
    p.add_argument("--chains", type=params.chains_t, default=1024)
    p.add_argument("--rounds", type=params.rounds_t, default=64)
    p.add_argument("--fanout", type=params.fanout_t, default=64)
    p.add_argument("--mode", choices=("warp", "thread"), default="warp")
    p.add_argument("--p", type=params.str_list, default=list(DEFAULT_P),
                   help="the shares of lines in host memory this job accepts blocks for (each is reference-checked "
                        "before the session; the auditor's --p-grid must be among them)")
    p.add_argument("--placement-seed", type=params.seed_t, default=7)
    p.add_argument("--block", type=params.block_t, default=256)
    p.add_argument("--warmup", type=params.warmup_t, default=5, help="untimed launches before the session (default 5)")
    p.add_argument("--slow-route", choices=("host", "peer"), default="host",
                   help="where the slow lines are read from: host (default: a pinned host mirror) or peer (a mirror on "
                        "another GPU, exactly as mcl.detect --slow-route peer). Never a fallback from one "
                        "to the other")
    p.add_argument("--peer-device", type=params.int_range(0, 63), default=1,
                   help="CUDA device index of the peer GPU (--slow-route peer; default 1)")
    p.add_argument("--spin", action="store_true",
                   help="never sleep: poll a non-blocking socket for the next frame and the GPU's stream for the end of "
                        "a launch (about one core). Default off: blocking recv and blocking synchronize")
    g = p.add_argument_group("connection (exactly one, or --loopback)")
    g.add_argument("--listen", metavar="ADDR:PORT", help="listen here (ADDR explicit) for the auditor to connect; PORT "
                   "a number or auto (a free port of 20000-29999, chosen at start and recorded)")
    g.add_argument("--connect", metavar="HOST:PORT", help="connect to an auditor that listens")
    g.add_argument("--connect-rendezvous", metavar="FILE", default="",
                   help="connect to an auditor that listens and wrote its address and port in FILE "
                        "(pi/auditor.py --listen ADDR:auto --rendezvous-out FILE)")
    g.add_argument("--loopback", action="store_true", help="smoke: listen on 127.0.0.1 and start pi/auditor.py as a child")
    p.add_argument("--any-interface", action="store_true", help="allow --listen on 0.0.0.0 / :: (refused otherwise)")
    p.add_argument("--accept-from", default="", help="with --listen: comma-separated peer addresses that may connect")
    p.add_argument("--token-file", default="", metavar="FILE",
                   help="the run's pairing token (32 hex characters, mode 600, written by slurm/remote.sbatch before "
                        "the first listener): required of the auditor that connects (--listen), sent first to the "
                        "auditor that listens (--connect*). --listen on a non-loopback address is refused without it")
    p.add_argument("--rendezvous-file", default="", help="with --listen: write {host, port} here once listening")
    p.add_argument("--accept-timeout-s", type=float, default=900.0, help="how long to wait for the auditor")
    p.add_argument("--max-session-s", type=float, default=900.0, help="the session's time limit after the connection")
    p.add_argument("--loopback-pings", type=int, default=200, help="--loopback: pings per size")
    p.add_argument("--loopback-blocks-per-p", type=int, default=2)
    p.add_argument("--loopback-challenges", type=int, default=5, help="--loopback: challenges per block")
    return p


def split_addr(text, what):
    try:
        return A.split_hostport(text, what)
    except ValueError as e:
        raise SystemExit("%s (ADDR:PORT, PORT a number or auto)" % e)


def check_connection_args(a):
    modes = [bool(a.listen), bool(a.connect), bool(a.connect_rendezvous), bool(a.loopback)]
    if sum(modes) != 1:
        raise SystemExit("give exactly one of --listen, --connect, --connect-rendezvous, --loopback (no default: bind "
                         "or contact nothing that was not named)")
    if a.rendezvous_file and not (a.listen or a.loopback):
        raise SystemExit("--rendezvous-file goes with --listen (or --loopback) only")
    if a.listen:
        host, port = split_addr(a.listen, "--listen")
        if host in ("0.0.0.0", "::", "*") and not a.any_interface:
            raise SystemExit("--listen on all interfaces is refused: give the address of one interface")
        if port == 0 and not host.startswith("127."):
            raise SystemExit("--listen port 0 (an ephemeral port) is only allowed on a loopback address; use auto (a "
                             "free port of %d-%d)" % A.PORT_RANGE)
        if not a.token_file and not A.is_loopback(host):
            raise SystemExit("--listen on %s needs --token-file: a listener without the run's token would serve any "
                             "peer that connects" % host)
        return host, port
    if a.connect:
        host, port = split_addr(a.connect, "--connect")
        if port in (0, "auto"):
            raise SystemExit("--connect needs a port number")
        return host, port
    if a.connect_rendezvous:
        return "rendezvous", 0
    return "127.0.0.1", 0


def open_listener(host, port):
    return A.bind_listener(host, port)[0]


def wait_for_peer(srv, timeout_s, allowed, token=None, stats=None):
    return A.wait_accept(srv, timeout_s, allowed, token, stats)


def make_loopback_token(path):
    t = "%032x" % random.SystemRandom().getrandbits(128)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, (t + "\n").encode("ascii"))
    finally:
        os.close(fd)
    return t


def write_rendezvous(path, rec):
    A.write_rendezvous(path, dict(rec, side="job", time=time.strftime("%Y-%m-%dT%H:%M:%S%z")))


def start_loopback_auditor(a, port, run_dir, token_file=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(here, "pi", "auditor.py")
    cmd = [sys.executable, script, "--connect", "127.0.0.1:%d" % port, "--session-dir", os.path.join(run_dir, "auditor"),
           ] + (["--token-file", token_file] if token_file else []) + [
           "--nonce-seed", str(a.seed + 1000003), "--schedule-seed", str(a.seed + 17), "--tag", "loopback",
           "--pings", str(a.loopback_pings), "--ping-gap-ms", "2", "--p-grid", ",".join(a.p),
           "--blocks-per-p", str(a.loopback_blocks_per_p), "--challenges-per-block", str(a.loopback_challenges),
           "--gap-ms", "5", "--connect-timeout-s", "60", "--reply-timeout-s", "60"] + (["--spin"] if a.spin else [])
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True), cmd


def main(argv=None):
    a = build_parser().parse_args(argv)
    params.check_block(a.block)
    W = a.line_bytes // 8
    M = params.lines_in(a.size, a.line_bytes)
    spec.validate(M, W, a.chains, a.rounds, a.fanout)
    thrs = {}
    for ps in a.p:
        try:
            thrs[ps] = spec.threshold(ps)
        except (ValueError, ArithmeticError) as e:
            raise SystemExit("bad --p value %r: %s" % (ps, e))
    host_addr, port = check_connection_args(a)
    peer_route = a.slow_route == "peer"
    pinned = 0 if peer_route else M * a.line_bytes
    pkey = spec.place_key(a.placement_seed)
    plan = {"region": {"lines_M": M, "line_bytes": a.line_bytes, "bytes_used": M * a.line_bytes, "hbm_copy": True,
                       "host_mirror_bytes": pinned},
            "host_pinned_bytes_max": pinned, "p": a.p, "thresholds": {k: str(v) for k, v in thrs.items()},
            "placement_seed": a.placement_seed, "place_key": "%016x" % pkey, "chains": a.chains, "rounds": a.rounds,
            "fanout": a.fanout, "mode": a.mode, "k_lines": a.chains * a.rounds * a.fanout, "seed": a.seed,
            "connection": ("loopback" if a.loopback else ("listen" if a.listen else "connect")),
            "address": ("rendezvous %s" % a.connect_rendezvous) if a.connect_rendezvous else "%s:%s" % (host_addr, port),
            "warmup": a.warmup, "spin": a.spin}
    if peer_route:
        plan["slow_route"] = "peer"
        plan["peer_device"] = a.peer_device
        plan["region"]["peer_mirror_bytes"] = M * a.line_bytes
    if a.dry_run:
        dry_run("remote", plan)
        return 0
    token = None
    if a.token_file:
        try:
            token = A.read_token(a.token_file)
        except OSError as e:
            raise SystemExit("refused: %s" % e)
    numa_plan = numa.maybe_bind(a, "mcl.remote", argv, uses_host=True)
    campaign = common.campaign_check(a.out_root, "remote_peer" if peer_route else "remote", pinned,
                                    spin=bool(a.spin))

    from . import gpu as G
    with RunContext("remote", a, a.out_root, a.run_tag) as run:
        numa.record(run, numa_plan)
        run.meta["plan"] = plan
        run.meta["campaign"] = campaign
        cp, np = G.cupy()
        g = G.Gpu(a.device)
        run.meta["spin"] = a.spin
        peer_gpu, peer_reason = None, None
        if peer_route:
            peer_gpu, peer_reason = detect.open_peer(cp, G, a.device, a.peer_device)
        nv = G.record_gpu_start(run, [g] + ([peer_gpu] if peer_gpu is not None else []), a)
        dkey = spec.data_key(a.seed)
        if peer_route:
            detect.setup_peer_route(run, cp, G, g, peer_gpu, peer_reason, a.device, a.peer_device)
            run.meta["slow_route"]["clock_samples"] = (
                "mcl.remote: ONE NVML sample of each GPU per BLOCK, taken when the block's BLOCK frame arrived, before its "
                "acknowledgement (no timed message waits for it): blocks.csv sm_mhz_at_block_start, ... for the measuring "
                "GPU, peer_sm_mhz_at_block_start, ... for the peer GPU (detect samples before and after every launch)")
            run.write_meta()
            hbm = G.Region(g, "hbm", M, W, dkey)
            host = G.Region(g, "peer", M, W, dkey, peer=peer_gpu, enable=False)
        else:
            hbm = G.Region(g, "hbm", M, W, dkey)
            host = G.Region(g, "host", M, W, dkey)
        run.meta["regions"] = [hbm.info, host.info]
        fns = g.functions(W, True)
        realised = {}
        cnt = g.zeros(1, cp.uint64)
        with g.device, g.stream:
            for ps, thr in thrs.items():
                cnt.fill(0)
                fns["mcl_count_slow"]((g.sm_count * 8,), (256,), (np.uint64(M), np.uint64(pkey), np.uint64(thr), cnt))
                g.stream.synchronize()
                n = int(cnt.get(stream=g.stream)[0])
                realised[ps] = {"slow_lines": n, "fraction": n / float(M)}
        run.meta["realised_slow_lines"] = realised
        ch = G.Chaser(g, W, a.mode, a.chains, block=a.block, detect=True)
        checks, ok, answers = {}, True, set()
        for i, (ps, thr) in enumerate(thrs.items()):
            res, _ = G.check_chains(ch, hbm.ptr, M, W, a.seed, a.rounds, a.fanout, slow_ptr=host.ptr, pkey=pkey,
                                    thr=thr, rng=random.Random(a.seed + i))
            checks[ps] = res
            answers.add(res["answer_gpu"])
            ok = ok and res["ok"]
            print("check p=%s: %s answer=%s" % (ps, "ok" if res["ok"] else "FAILED", res["answer_gpu"]))
        checks["answer_independent_of_p"] = len(answers) == 1
        ok = ok and len(answers) == 1
        run.meta["checks"] = checks
        sampler = None
        if peer_route:
            def sampler():
                smp = {}
                for k, v in common.clocks(nv, g, "at_block_start").items():
                    smp[k] = v
                for k, v in common.clocks(nv, peer_gpu, "at_block_start").items():
                    smp["peer_" + k] = v
                return smp
        backend = GpuBackend(g, ch, hbm, host, M, a.rounds, a.fanout, pkey, spin=a.spin, sampler=sampler)
        for i in range(a.warmup):
            backend.serve(spec.nonce(a.seed, run.nonce_index(i)), thrs[a.p[i % len(a.p)]])
            backend.rearm()
        geometry = {"hostname": socket.gethostname(), "run_id": run.run_id, "line_bytes": a.line_bytes,
                    "fanout": a.fanout, "chains": a.chains, "rounds": a.rounds, "lines_M": M, "pid": os.getpid(),
                    "slow_route": a.slow_route, "data_seed": a.seed, "placement_seed": a.placement_seed,
                    "spin": a.spin}
        if peer_route:
            geometry["peer_device"] = a.peer_device
        res = SessionResult()
        out = {"results": CsvOut(run.path("results.csv"), RESULT_FIELDS + backend.extra_fields),
               "pings": CsvOut(run.path("pings.csv"), PING_FIELDS),
               "blocks": CsvOut(run.path("blocks.csv"), BLOCK_FIELDS + backend.block_fields)}
        child = None
        srv = sock = None
        loop_token_path = None
        if a.loopback:
            loop_token_path = run.path("loopback.token")
            token = make_loopback_token(loop_token_path)
        pair_stats = {"rejected_connections": 0}
        session = {"direction": plan["connection"], "address": plan["address"], "started": None,
                   "node": socket.gethostname().split(".")[0], "cpu_model": A.cpu_model(), "clock": A.clock_record(),
                   "token_required": token is not None, "rejected_connections": 0, "spin": a.spin,
                   "slow_route": a.slow_route}
        run.meta["session"] = session
        run.write_meta()
        try:
            if a.connect or a.connect_rendezvous:
                try:
                    if a.connect:
                        sock = A.connect_to(host_addr, port, a.accept_timeout_s)
                    else:
                        sock, rec = A.connect_via_rendezvous(a.connect_rendezvous, a.accept_timeout_s)
                        session["rendezvous"] = {"file": a.connect_rendezvous, "record": rec}
                    A.send_token(sock, token)
                    peer = sock.getpeername()
                except OSError as e:
                    sock = None
                    res.status = "incomplete"
                    res.problems.append("could not connect to the auditor (%s): %s" % (plan["address"], e))
                    peer = None
            else:
                srv, lport, tried = A.bind_listener(host_addr, port)
                session.update({"listening": "%s:%d" % (host_addr, lport), "port": lport,
                                "port_choice": "auto" if port == "auto" else "given", "ports_tried": tried})
                print("listening on %s:%d (%s port, %d tried)" % (host_addr, lport, session["port_choice"], tried),
                      flush=True)
                if a.rendezvous_file:
                    write_rendezvous(a.rendezvous_file, {"state": "listening", "host": host_addr, "port": lport,
                                                         "run_id": run.run_id, "pid": os.getpid(),
                                                         "ports_tried": tried})
                    session["rendezvous_file"] = a.rendezvous_file
                run.write_meta()
                if a.loopback:
                    child, cmd = start_loopback_auditor(a, lport, run.dir, loop_token_path)
                    session["loopback_auditor_cmd"] = cmd
                try:
                    sock, peer = wait_for_peer(srv, a.accept_timeout_s,
                                               set(x.strip() for x in a.accept_from.split(",") if x.strip()),
                                               token, pair_stats)
                finally:
                    session["rejected_connections"] = pair_stats["rejected_connections"]
                    srv.close()
                    srv = None
                    session["listener_closed_mono_ns"] = time.monotonic_ns()
                    if a.rendezvous_file:
                        try:
                            write_rendezvous(a.rendezvous_file, {
                                "state": "closed", "run_id": run.run_id, "connected": sock is not None,
                                "why": ("an auditor connected: the listener is closed" if sock is not None else
                                        "nobody connected within %.0f s: the job gave up" % a.accept_timeout_s)})
                        except OSError as e:
                            res.problems.append("the rendezvous file could not be marked closed: %s" % e)
                if sock is None:
                    res.status = "incomplete"
                    res.problems.append("nobody connected within %.0f s%s" % (a.accept_timeout_s, (
                        " (%d connection(s) without the run's token were closed)" % pair_stats["rejected_connections"])
                        if pair_stats["rejected_connections"] else ""))
                    session["nobody_connected"] = True
            if sock is not None:
                session["peer"] = {"address": peer[0], "port": peer[1], "local": list(sock.getsockname()[:2])}
                session["started"] = {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
                run.write_meta()
                conn = A.Conn(sock, 60.0, spin=a.spin)
                try:
                    serve_connection(conn, backend, geometry, a.p, out, time.monotonic() + a.max_session_s, res)
                finally:
                    conn.close()
                session["ended"] = {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
        finally:
            for o in out.values():
                o.close()
            if srv is not None:
                srv.close()
            if loop_token_path is not None:
                try:
                    os.unlink(loop_token_path)
                except OSError:
                    pass
            if child is not None:
                try:
                    cout, _ = child.communicate(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    cout, _ = child.communicate()
                session["loopback_auditor_exit_status"] = child.returncode
                sys.stdout.write("--- loopback auditor output ---\n%s--- end ---\n" % (cout or ""))
        planned = None
        if res.plan:
            planned = {p: res.plan.get("blocks_per_p", 0) * res.plan.get("challenges_per_block", 0)
                       for p in res.plan.get("p_grid", [])}
        session.update({"auditor_session_id": res.session_id, "status": res.status, "problems": res.problems, "counts": res.counts, "per_p": res.per_p,
                        "planned_per_p": planned, "auditor_plan": res.plan,
                        "slow_reads_total_all_challenges": res.slow_reads_total})
        common.finish_checks(run, ok)
        requested = ["p=%s" % p for p in (planned or {})] or ["session"]
        measured = {"p=%s" % p: n for p, n in res.per_p.items()}
        if not planned:
            measured = {"session": 0}
        short = [p for p, n in (planned or {}).items() if res.per_p.get(p, 0) < n]
        if res.status != "ok" or short:
            run.meta["session"]["short_of_plan"] = short
            if run.meta.get("status_override") != "check_failed":
                run.meta["status_override"] = "incomplete"
            print("INCOMPLETE: session %s; shares short of the auditor's plan: %s; %s" % (
                res.status, ", ".join(short) or "-", "; ".join(res.problems) or "no problem recorded"), file=sys.stderr)
        common.finish_coverage(run, requested, measured, sum(res.per_p.values()))
        hbm.free()
        host.free()
        rc = common.exit_code(run)
    return rc


if __name__ == "__main__":
    sys.exit(main())
