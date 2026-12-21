#!/usr/bin/env python3
"""auditor.py: the network-delay auditor. It sends small messages to the echo side and records every round trip.

Python 3.6 or later, standard library only. One TCP connection with TCP_NODELAY, or UDP datagrams.

  auditor.py --rendezvous RUN_DIR [--n 10000] [--seed 1]    wait for RUN_DIR/endpoint.txt, connect, measure
  auditor.py --connect HOST:PORT ...                        a given echo address
  auditor.py --listen HOST:PORT ...                         wait for an echo side that connects out

Output: rtt.csv (one row per message), meta.json, summary.json (per payload size: n, min, p1, median, p99, p99.9,
max of the round-trip time). Exit status: 0 all echoes right, 3 an echo differed from its message, 5 incomplete,
6 refused, 128 + n a signal.
"""
import argparse
import os
import random
import re
import socket
import sys
import time

import netlib as nl


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rendezvous", metavar="RUN_DIR", help="run directory on the shared file system")
    g.add_argument("--connect", metavar="HOST:PORT")
    g.add_argument("--listen", metavar="HOST:PORT")
    ap.add_argument("--direction", choices=("a2e", "e2a"), default="a2e",
                    help="who connects: a2e = the auditor connects to the echo (default), e2a = the echo "
                         "connects to the auditor (TCP only)")
    ap.add_argument("--proto", choices=("tcp", "udp"), default="tcp")
    ap.add_argument("--out", metavar="DIR", default=None, help="output directory (default: the rendezvous directory)")
    ap.add_argument("--n", type=int, default=10000, help="messages to send (default 10000)")
    ap.add_argument("--seed", type=int, default=1, help="seed of the gaps and the nonces (default 1)")
    ap.add_argument("--mean-gap-ms", type=float, default=20.0, help="mean of the exponential gaps (default 20; 0 = none)")
    ap.add_argument("--sizes", default="16,64", help="payload sizes in bytes, alternating by block (default 16,64)")
    ap.add_argument("--block", type=int, default=100, help="messages per block of one size (default 100)")
    ap.add_argument("--window", type=int, default=1000, help="drift window in messages (default 1000)")
    ap.add_argument("--wait", type=float, default=600.0, help="seconds to wait for the echo side to appear")
    ap.add_argument("--reply-timeout", type=float, default=None,
                    help="seconds to wait for one echo (default 10 for TCP, 1 for UDP)")
    ap.add_argument("--max-consecutive-lost", type=int, default=20,
                    help="UDP: stop as incomplete after this many lost echoes in a row (the echo side is not there)")
    ap.add_argument("--bind", default="0.0.0.0", help="--rendezvous with e2a: address to listen on")
    ap.add_argument("--advertise", default=None, help="--rendezvous with e2a: host name written to the endpoint file")
    ap.add_argument("--port-range", default="%d-%d" % (nl.PORT_LO, nl.PORT_HI), metavar="LO-HI")
    ap.add_argument("--mode", default="", help="free label copied into meta.json (loopback, login, cluster)")
    ap.add_argument("--token-file", default=None, metavar="FILE",
                    help="the run's pairing token (default: RUN_DIR/token.txt with --rendezvous, if it exists): sent "
                         "first to the echo side, or required of the echo side that connects (e2a)")
    ap.add_argument("--require-different-node", action="store_true",
                    help="refuse to measure if the echo side is on this node (its advertised host name equals "
                         "this node's): a cluster run that landed on one node measures the loopback")
    return ap, ap.parse_args(argv)


class Run(object):
    def __init__(self, args):
        self.args = args
        self.rows = []
        self.status = "not started"
        self.exit_code = nl.EXIT_INCOMPLETE
        self.sock = None
        self.listener = None
        self.port = None
        self.endpoint_host = None
        self.peer = None
        self.local = None
        self.resolved = None
        self.nodelay = None
        self.same_node = None
        self.n_sent = 0
        self.n_late = 0
        self.n_stale = 0
        self.stats = {"rejected": 0}
        self.token = None
        self.bad = {"seq": 0, "nonce": 0, "payload": 0}
        self.first_bad = []
        self.t0_wall = nl.wall_ns()
        self.t0_mono = nl.mono_ns()
        self.t_first_send = None
        self.t_last_recv = None


def say(msg):
    sys.stdout.write("auditor: %s\n" % msg)
    sys.stdout.flush()


def check_reply(st, msg, reply):
    if reply == msg:
        return 0
    seq, nonce, size = nl.HEADER.unpack_from(msg)
    if len(reply) < nl.MIN_SIZE:
        kind = "payload"
    else:
        rseq, rnonce, rsize = nl.HEADER.unpack_from(reply)
        kind = "seq" if rseq != seq else "nonce" if rnonce != nonce else "payload"
    st.bad[kind] += 1
    if len(st.first_bad) < 5:
        st.first_bad.append("seq %d: %s mismatch" % (seq, kind))
    return 1


def recv_exact_tcp(sock, size):
    parts = []
    got = 0
    while got < size:
        d = sock.recv(size - got)
        if not d:
            raise EOFError("the echo side closed the connection")
        parts.append(d)
        got += len(d)
    return b"".join(parts)


def establish(st):
    a = st.args
    lo, hi = nl.parse_range(a.port_range)
    if a.proto == "udp" and (a.direction == "e2a" or a.listen):
        raise nl.NetError(nl.EXIT_REFUSED, "UDP: only --direction a2e (the auditor sends to the echo's port)")
    if a.direction == "e2a" and a.connect:
        raise nl.NetError(nl.EXIT_REFUSED, "--connect goes with a2e; for e2a use --listen or --rendezvous")
    if a.direction == "a2e" and a.listen:
        raise nl.NetError(nl.EXIT_REFUSED, "--listen goes with --direction e2a")
    lhost = None
    if a.direction == "e2a":
        lhost = nl.parse_hostport(a.listen)[0] if a.listen else a.bind
    st.token = nl.find_token(a.token_file, a.rendezvous, lhost)
    if a.direction == "a2e":
        if a.connect:
            host, port = nl.parse_hostport(a.connect)
        else:
            say("waiting up to %.0f s for the echo side's endpoint file in %s" % (a.wait, a.rendezvous))
            host, port = nl.wait_endpoint(a.rendezvous, a.wait, "the echo side")
        st.endpoint_host, st.port = host, port
        same_node_check(st, host)
        addr = nl.resolve(host, port, a.proto)
        st.resolved = addr[0]
        same_node_check(st, addr[0], peer_is_ip=True)
        if a.proto == "tcp":
            st.sock = nl.connect_tcp(host, port)
            nl.send_token(st.sock, st.token)
            st.peer = "%s:%d" % st.sock.getpeername()
            st.local = "%s:%d" % st.sock.getsockname()
            st.nodelay = nl.set_nodelay(st.sock)
            same_node_check(st, st.peer.rsplit(":", 1)[0], peer_is_ip=True, local_ip=st.local.rsplit(":", 1)[0])
        else:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(addr)
            st.sock = s
            st.peer = "%s:%d" % addr
            st.local = "%s:%d" % s.getsockname()
            same_node_check(st, st.peer.rsplit(":", 1)[0], peer_is_ip=True, local_ip=st.local.rsplit(":", 1)[0])
            if st.token is not None:
                udp_handshake(s, st.token)
        return
    if a.listen:
        host, port = nl.parse_hostport(a.listen)
        st.listener, st.port = nl.listen_at(host, port, "tcp")
        adv = a.advertise or host
    else:
        nl.ensure_dir(a.rendezvous)
        st.listener, st.port = nl.listen_in_range(a.bind, lo, hi, "tcp")
        adv = a.advertise or socket.gethostname()
        path = nl.write_endpoint(a.rendezvous, adv, st.port)
        say("endpoint %s %d written to %s" % (adv, st.port, path))
    st.endpoint_host = adv
    say("listening on %s:%d (waiting up to %.0f s for the echo side)" % (adv, st.port, a.wait))
    conn, addr = nl.accept_one(st.listener, a.wait, "the echo side", st.token, st.stats)
    st.listener.close()
    st.listener = None
    st.sock = conn
    st.peer = "%s:%d" % addr
    st.local = "%s:%d" % conn.getsockname()
    st.nodelay = nl.set_nodelay(conn)
    same_node_check(st, st.peer.rsplit(":", 1)[0], peer_is_ip=True, local_ip=st.local.rsplit(":", 1)[0])


def udp_handshake(sock, token, tries=5, wait=1.0):
    tok = token.encode()
    for _ in range(tries):
        sock.send(tok)
        sock.settimeout(wait)
        try:
            while True:
                if sock.recv(65535) == tok:
                    return
        except socket.timeout:
            continue
    raise nl.NetError(nl.EXIT_INCOMPLETE, "the echo side did not acknowledge the run's token in %d tries: not the "
                      "paired echo job, or no echo job" % tries)


IPV4 = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$")
_PROBE_ADDR = "192.0.2.1"


def own_resolved_ips():
    ips = set()
    for name in (socket.gethostname(), os.environ.get("SLURMD_NODENAME") or ""):
        if not name:
            continue
        try:
            ips.update(i[4][0] for i in socket.getaddrinfo(name, None, socket.AF_INET, socket.SOCK_STREAM))
        except (socket.gaierror, OSError):
            pass
    return ips


def _can_bind(ip):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((ip, 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


def is_own_ip(ip):
    if not IPV4.match(ip):
        return False
    if ip in own_resolved_ips():
        return True
    if _can_bind(_PROBE_ADDR):
        return False
    return _can_bind(ip)


def same_node_check(st, host, peer_is_ip=False, local_ip=None):
    a = st.args
    mine = nl.node_name(nl.host_facts())
    other = host if (peer_is_ip or IPV4.match(host)) else host.split(".")[0]
    same = (other == mine) or other == "localhost" or other.startswith("127.")
    if not same and IPV4.match(other):
        same = (local_ip is not None and other == local_ip) or is_own_ip(other)
    st.same_node = bool(st.same_node) or bool(same)
    if same and a.require_different_node:
        raise nl.NetError(nl.EXIT_REFUSED,
                          "the echo side (%s) is on this node (%s): this would measure the loopback, not the "
                          "network. Put the two jobs on different nodes (another --constraint, or -w)." % (host, mine))
    if same:
        say("WARNING: the echo side (%s) is on this node (%s): this measures the loopback" % (host, mine))


def measure(st):
    a = st.args
    sizes = [int(s) for s in a.sizes.split(",")]
    gap_rng = random.Random(a.seed)
    nonce_rng = random.Random(a.seed ^ 0x5DEECE66D)
    tcp = a.proto == "tcp"
    sock = st.sock
    rt = a.reply_timeout if a.reply_timeout is not None else (10.0 if tcp else 1.0)
    sock.settimeout(rt)
    due = nl.mono_ns()
    lost_run = 0
    for seq in range(a.n):
        size = sizes[(seq // a.block) % len(sizes)]
        nonce = nonce_rng.getrandbits(64)
        msg = nl.make_message(seq, nonce, size)
        if seq > 0:
            due += int(gap_rng.expovariate(1.0 / a.mean_gap_ms) * 1e6) if a.mean_gap_ms > 0 else 0
            now = nl.mono_ns()
            if due > now:
                time.sleep((due - now) / 1e9)
            else:
                st.n_late += 1
        t_send = nl.mono_ns()
        try:
            sock.send(msg) if not tcp else sock.sendall(msg)
        except (ConnectionResetError, BrokenPipeError, ConnectionRefusedError) as e:
            st.rows.append((seq, nonce, size, t_send, None, None, 0))
            raise nl.NetError(nl.EXIT_INCOMPLETE, "the echo side is gone (send failed after %d echoes: %s)"
                              % (len(st.rows) - 1, e))
        st.n_sent += 1
        if st.t_first_send is None:
            st.t_first_send = t_send
        try:
            if tcp:
                reply = recv_exact_tcp(sock, size)
            else:
                while True:
                    reply = sock.recv(65535)
                    if len(reply) >= nl.MIN_SIZE and nl.HEADER.unpack_from(reply)[0] != seq:
                        st.n_stale += 1
                        continue
                    break
        except socket.timeout:
            st.rows.append((seq, nonce, size, t_send, None, None, 0))
            if tcp:
                raise nl.NetError(nl.EXIT_INCOMPLETE, "no echo for message %d within %.1f s: the echo side stopped "
                                  "answering" % (seq, rt))
            lost_run += 1
            if lost_run >= a.max_consecutive_lost:
                raise nl.NetError(nl.EXIT_INCOMPLETE, "%d echoes lost in a row (up to message %d): the echo side "
                                  "is not answering" % (lost_run, seq))
            continue
        except (EOFError, ConnectionResetError, ConnectionRefusedError, BrokenPipeError) as e:
            st.rows.append((seq, nonce, size, t_send, None, None, 0))
            raise nl.NetError(nl.EXIT_INCOMPLETE, "the echo side died: %s (after %d echoes)"
                              % (e, sum(1 for r in st.rows if r[6] == 1)))
        t_recv = nl.mono_ns()
        st.t_last_recv = t_recv
        lost_run = 0
        bad = check_reply(st, msg, reply)
        st.rows.append((seq, nonce, size, t_send, t_recv, t_recv - t_send, 0 if bad else 1))
    if not tcp:
        end = nl.make_message(nl.END_SEQ, 0, nl.MIN_SIZE)
        for _ in range(3):
            try:
                sock.send(end)
            except OSError:
                break
            time.sleep(0.01)


def write_outputs(st, out_dir):
    a = st.args
    nl.write_csv(os.path.join(out_dir, "rtt.csv"), nl.CSV_FIELDS, st.rows)
    rows = [dict(zip(nl.CSV_FIELDS, r)) for r in st.rows]
    summary = nl.summarize(rows, a.window)
    nl.write_json_atomic(os.path.join(out_dir, "summary.json"), summary)
    facts = nl.host_facts()
    meta = {
        "unit": "net-delay", "tool": "auditor.py", "argv": sys.argv,
        "mode": a.mode, "proto": a.proto, "direction": a.direction,
        "seed": a.seed, "n_requested": a.n, "n_sent": st.n_sent,
        "n_rows": len(rows), "n_ok": summary["n_ok"], "n_bad": summary["n_bad"], "n_lost": summary["n_lost"],
        "n_late_sends": st.n_late, "n_stale_udp_echoes": st.n_stale,
        "bad_echoes": st.bad, "first_bad_echoes": st.first_bad,
        "sizes": [int(s) for s in a.sizes.split(",")], "block": a.block, "mean_gap_ms": a.mean_gap_ms,
        "window": a.window, "reply_timeout_s": a.reply_timeout,
        "port": st.port, "endpoint_host": st.endpoint_host, "endpoint_resolved_ip": st.resolved,
        "peer_addr": st.peer, "local_addr": st.local, "tcp_nodelay": st.nodelay,
        "same_node_as_echo": st.same_node,
        "token_used": st.token is not None, "rejected_connections": st.stats["rejected"],
        "auditor_node": nl.node_name(facts),
        "hosts": {"auditor": facts},
        "status": st.status, "exit_code": st.exit_code,
        "start_utc": nl.utc_iso(st.t0_wall), "end_utc": nl.utc_iso(),
        "start_mono_ns": st.t0_mono, "end_mono_ns": nl.mono_ns(),
        "first_send_mono_ns": st.t_first_send, "last_recv_mono_ns": st.t_last_recv,
        "files": {"raw": "rtt.csv", "summary": "summary.json", "echo_log": "echo-log.csv",
                  "echo_meta": "echo-meta.json"},
    }
    nl.write_json_atomic(os.path.join(out_dir, "meta.json"), meta)
    return summary


def us(ns):
    return "%d.%03d" % (ns // 1000, ns % 1000) if ns is not None else "-"


def print_summary(summary):
    for key in sorted(k for k in summary["rtt_ns"] if k != "all") + ["all"]:
        r = summary["rtt_ns"][key]
        if r["n"] == 0:
            say("payload %s: no round trip" % key)
            continue
        say("payload %-4s n=%-6d RTT us: min %s  p1 %s  median %s  p99 %s  p99.9 %s  max %s" % (
            key + ("" if key == "all" else " B"), r["n"], us(r["min"]), us(r["p1"]), us(r["median"]),
            us(r["p99"]), us(r["p99.9"]), us(r["max"])))


def main(argv=None):
    ap, a = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        sizes = [int(s) for s in a.sizes.split(",")]
        if not sizes or any(s < nl.MIN_SIZE or s > 1400 for s in sizes):
            raise ValueError
    except ValueError:
        ap.error("--sizes: comma-separated byte counts, each %d..1400" % nl.MIN_SIZE)
    if a.n < 1 or a.block < 1 or a.window < 1 or a.mean_gap_ms < 0 or a.wait <= 0:
        ap.error("--n, --block, --window >= 1; --mean-gap-ms >= 0; --wait > 0")
    st = Run(a)
    out_dir = a.out or a.rendezvous
    if not out_dir:
        ap.error("--out is required with --connect/--listen")
    nl.install_signal_handlers()
    summary = None
    try:
        try:
            nl.ensure_dir(out_dir)
            if os.path.exists(os.path.join(out_dir, "rtt.csv")):
                raise nl.NetError(nl.EXIT_REFUSED, "%s/rtt.csv exists: a run directory is used once" % out_dir)
            establish(st)
            say("%s connected: local %s, peer %s, TCP_NODELAY=%s; %d messages, sizes %s, mean gap %g ms (about %.0f s)"
                % (a.proto, st.local, st.peer, st.nodelay, a.n, a.sizes, a.mean_gap_ms, a.n * a.mean_gap_ms / 1e3))
            measure(st)
            st.status = "complete"
            st.exit_code = nl.EXIT_BAD_ECHO if sum(st.bad.values()) else nl.EXIT_OK
            if not any(r[6] == 1 for r in st.rows):
                st.status = "incomplete: no echo received"
                st.exit_code = nl.EXIT_INCOMPLETE
            elif sum(st.bad.values()):
                st.status = "complete, but %d echoes were not what was sent: %s" % (sum(st.bad.values()),
                                                                                  ", ".join(st.first_bad))
        except nl.NetError as e:
            st.status = "incomplete: " + e.msg
            st.exit_code = e.code
            sys.stderr.write("auditor: %s\n" % e.msg)
        except nl.Terminated as t:
            nl.ignore_signals()
            st.status = "incomplete: signal %d" % t.signum
            st.exit_code = 128 + t.signum
            say("stopped by signal %d" % t.signum)
        except OSError as e:
            st.status = "incomplete: socket error: %s" % e
            st.exit_code = nl.EXIT_INCOMPLETE
            sys.stderr.write("auditor: %s\n" % st.status)
        except Exception as e:
            st.status = "incomplete: unexpected %s: %s" % (type(e).__name__, e)
            st.exit_code = nl.EXIT_INCOMPLETE
            sys.stderr.write("auditor: %s\n" % st.status)
    finally:
        nl.ignore_signals()
        for s in (st.sock, st.listener):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        if os.path.isdir(out_dir):
            try:
                summary = write_outputs(st, out_dir)
            except OSError as e:
                sys.stderr.write("auditor: cannot write the results in %s: %s\n" % (out_dir, e))
    if summary is not None:
        print_summary(summary)
        say("%d rows (ok %d, bad %d, lost %d), late sends %d; status: %s" % (
            summary["n_rows"], summary["n_ok"], summary["n_bad"], summary["n_lost"], st.n_late, st.status))
    return st.exit_code


if __name__ == "__main__":
    sys.exit(main())
