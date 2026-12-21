#!/usr/bin/env python3
"""echo.py: the network-delay echo side. It echoes every message at once, on the processor.

Python 3.6 or later, standard library only. One TCP connection with TCP_NODELAY, or UDP datagrams.

  echo.py --rendezvous RUN_DIR            pick a free port, write HOST PORT to RUN_DIR/endpoint.txt, accept one peer
  echo.py --listen HOST:PORT              listen at a given address
  echo.py --connect HOST:PORT             connect out to an auditor that listens

Only the peer that sends the run's token first is served. Logs: RUN_DIR/echo-log.csv and RUN_DIR/echo-meta.json.
Exit status: 0 ended normally, 5 the peer did not appear or died, 6 refused, 128 + n a signal.
"""
import argparse
import os
import socket
import sys
import time

import netlib as nl


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rendezvous", metavar="RUN_DIR", help="run directory on the shared file system")
    g.add_argument("--listen", metavar="HOST:PORT")
    g.add_argument("--connect", metavar="HOST:PORT")
    ap.add_argument("--direction", choices=("a2e", "e2a"), default="a2e",
                    help="who connects: a2e = the auditor connects to the echo (default), e2a = the echo "
                         "connects to the auditor (TCP only)")
    ap.add_argument("--proto", choices=("tcp", "udp"), default="tcp")
    ap.add_argument("--bind", default="0.0.0.0", help="address to listen on with --rendezvous (default 0.0.0.0)")
    ap.add_argument("--advertise", default=None,
                    help="host name written to the endpoint file (default: this node's host name)")
    ap.add_argument("--port-range", default="%d-%d" % (nl.PORT_LO, nl.PORT_HI), metavar="LO-HI")
    ap.add_argument("--out", metavar="DIR", default=None,
                    help="where echo-log.csv and echo-meta.json go (default: the rendezvous directory)")
    ap.add_argument("--count", type=int, default=0, help="stop after N messages (0 = no limit)")
    ap.add_argument("--idle", type=float, default=120.0, help="stop after S seconds without a message")
    ap.add_argument("--duration", type=float, default=0.0, help="stop S seconds after the first message (0 = no limit)")
    ap.add_argument("--wait", type=float, default=600.0,
                    help="seconds to wait for the other side to appear (endpoint file, connection)")
    ap.add_argument("--mode", default="", help="free label copied into echo-meta.json (loopback, login, cluster)")
    ap.add_argument("--token-file", default=None, metavar="FILE",
                    help="the run's pairing token (default: RUN_DIR/token.txt with --rendezvous, if it exists). "
                         "Only a peer that sends it first is served; a listener on a non-loopback address needs it")
    return ap, ap.parse_args(argv)


class Echo(object):
    def __init__(self, args):
        self.args = args
        self.log = []
        self.reason = "not started"
        self.exit_code = nl.EXIT_INCOMPLETE
        self.listener = None
        self.conn = None
        self.sock = None
        self.port = None
        self.peer = None
        self.local = None
        self.nodelay = None
        self.endpoint_host = None
        self.bad_frames = 0
        self.stats = {"rejected": 0}
        self.token = None
        self.t0_mono = nl.mono_ns()
        self.t0_wall = nl.wall_ns()
        self.first_mono = None


def say(msg):
    sys.stdout.write("echo: %s\n" % msg)
    sys.stdout.flush()


def serve_tcp(st, conn):
    a = st.args
    buf = bytearray()
    n = 0
    deadline = None
    while True:
        tmo = a.idle
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                st.reason = "duration"
                return
            tmo = min(tmo, left)
        conn.settimeout(tmo)
        try:
            data = conn.recv(65536)
        except socket.timeout:
            st.reason = "duration" if (deadline is not None and time.monotonic() >= deadline) else "idle"
            return
        except (ConnectionResetError, BrokenPipeError):
            st.reason = "peer reset the connection"
            return
        t = nl.mono_ns()
        w = nl.wall_ns()
        if not data:
            st.reason = "peer closed the connection"
            return
        if deadline is None and a.duration > 0:
            deadline = time.monotonic() + a.duration
        buf += data
        while len(buf) >= nl.MIN_SIZE:
            seq, nonce, size = nl.parse_header(buf)
            if size < nl.MIN_SIZE or size > nl.MAX_SIZE:
                raise nl.NetError(nl.EXIT_INCOMPLETE, "bad frame from the peer (size field %d)" % size)
            if len(buf) < size:
                break
            msg = bytes(buf[:size])
            del buf[:size]
            try:
                conn.sendall(msg)
            except (ConnectionResetError, BrokenPipeError):
                st.reason = "peer reset the connection"
                return
            st.log.append((seq, size, t, w))
            n += 1
            if st.first_mono is None:
                st.first_mono = t
            if a.count and n >= a.count:
                st.reason = "count"
                return


def serve_udp(st, sock):
    a = st.args
    tok = st.token.encode() if st.token else None
    paired = None
    n = 0
    deadline = None
    last_ok = None
    t_wait_end = time.monotonic() + a.wait
    while True:
        end = t_wait_end if last_ok is None else last_ok + a.idle
        if deadline is not None:
            end = min(end, deadline)
        left = end - time.monotonic()
        if left <= 0:
            st.reason = "duration" if (deadline is not None and time.monotonic() >= deadline) else "idle"
            return
        sock.settimeout(left)
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        t = nl.mono_ns()
        w = nl.wall_ns()
        if tok is not None:
            if data == tok and paired is None:
                paired = addr
                st.peer = "%s:%d" % addr
            if data == tok and addr == paired:
                sock.sendto(data, addr)
                last_ok = time.monotonic()
                continue
            if paired is None or addr != paired:
                st.stats["rejected"] += 1
                continue
        if len(data) < nl.MIN_SIZE:
            st.bad_frames += 1
            continue
        seq, nonce, size = nl.parse_header(data)
        if size != len(data):
            st.bad_frames += 1
            continue
        if deadline is None and a.duration > 0:
            deadline = time.monotonic() + a.duration
        if seq == nl.END_SEQ:
            sock.sendto(data, addr)
            st.reason = "end marker"
            return
        sock.sendto(data, addr)
        st.log.append((seq, size, t, w))
        st.peer = "%s:%d" % addr
        last_ok = time.monotonic()
        n += 1
        if st.first_mono is None:
            st.first_mono = t
        if a.count and n >= a.count:
            st.reason = "count"
            return


def establish(st):
    a = st.args
    lo, hi = nl.parse_range(a.port_range)
    if a.proto == "udp" and a.direction == "e2a":
        raise nl.NetError(nl.EXIT_REFUSED, "UDP has no connection to open: --direction e2a is TCP only")
    if a.proto == "udp" and a.connect:
        raise nl.NetError(nl.EXIT_REFUSED, "--connect is TCP only")
    if a.listen:
        lhost = nl.parse_hostport(a.listen)[0]
    elif a.rendezvous and a.direction == "a2e":
        lhost = a.bind
    else:
        lhost = None
    st.token = nl.find_token(a.token_file, a.rendezvous, lhost)
    if (a.rendezvous and a.direction == "a2e") or a.listen:
        if a.listen:
            host, port = nl.parse_hostport(a.listen)
            st.listener, st.port = nl.listen_at(host, port, a.proto)
            adv = a.advertise or host
        else:
            nl.ensure_dir(a.rendezvous)
            st.listener, st.port = nl.listen_in_range(a.bind, lo, hi, a.proto)
            adv = a.advertise or socket.gethostname()
            path = nl.write_endpoint(a.rendezvous, adv, st.port)
            say("endpoint %s %d written to %s" % (adv, st.port, path))
        st.endpoint_host = adv
        say("%s listening on %s:%d (waiting up to %.0f s for the auditor)" % (a.proto, adv, st.port, a.wait))
        if a.proto == "udp":
            st.sock = st.listener
            st.sock.settimeout(a.wait)
            return
        conn, addr = nl.accept_one(st.listener, a.wait, "the auditor", st.token, st.stats)
        st.listener.close()
        st.listener = None
        st.conn = conn
        st.peer = "%s:%d" % addr
        st.local = "%s:%d" % conn.getsockname()
        st.nodelay = nl.set_nodelay(conn)
        return
    if a.connect:
        host, port = nl.parse_hostport(a.connect)
    else:
        say("waiting up to %.0f s for the auditor's endpoint file" % a.wait)
        host, port = nl.wait_endpoint(a.rendezvous, a.wait, "the auditor")
    st.endpoint_host = host
    st.port = port
    conn = nl.connect_tcp(host, port)
    st.conn = conn
    nl.send_token(conn, st.token)
    st.peer = "%s:%d" % conn.getpeername()
    st.local = "%s:%d" % conn.getsockname()
    st.nodelay = nl.set_nodelay(conn)


def write_outputs(st, out_dir):
    a = st.args
    nl.write_csv(os.path.join(out_dir, "echo-log.csv"), nl.ECHO_LOG_FIELDS, st.log)
    meta = {
        "unit": "net-delay", "tool": "echo.py",
        "argv": sys.argv,
        "mode": a.mode, "proto": a.proto, "direction": a.direction,
        "port": st.port, "advertised_host": st.endpoint_host,
        "peer_addr": st.peer, "local_addr": st.local,
        "tcp_nodelay": st.nodelay,
        "token_required": st.token is not None, "rejected_connections": st.stats["rejected"],
        "messages_echoed": len(st.log), "bad_frames": st.bad_frames,
        "stop_reason": st.reason, "exit_code": st.exit_code,
        "start_utc": nl.utc_iso(st.t0_wall), "end_utc": nl.utc_iso(),
        "start_mono_ns": st.t0_mono, "end_mono_ns": nl.mono_ns(),
        "first_message_mono_ns": st.first_mono,
        "host": nl.host_facts(),
        "limits": {"count": a.count, "idle_s": a.idle, "duration_s": a.duration, "wait_s": a.wait},
    }
    nl.write_json_atomic(os.path.join(out_dir, "echo-meta.json"), meta)


def main(argv=None):
    ap, a = parse_args(sys.argv[1:] if argv is None else argv)
    if a.count < 0 or a.idle <= 0 or a.duration < 0 or a.wait <= 0:
        ap.error("--count and --duration must be >= 0, --idle and --wait > 0")
    st = Echo(a)
    out_dir = a.out or a.rendezvous
    nl.install_signal_handlers()
    try:
        try:
            if out_dir:
                nl.ensure_dir(out_dir)
            establish(st)
            say("serving %s" % ("TCP, TCP_NODELAY=%s, peer %s" % (st.nodelay, st.peer) if a.proto == "tcp"
                                else "UDP on port %d" % st.port))
            if a.proto == "tcp":
                serve_tcp(st, st.conn)
            else:
                serve_udp(st, st.sock)
            st.exit_code = nl.EXIT_OK
            if st.reason == "idle" and not st.log:
                st.exit_code = nl.EXIT_INCOMPLETE
                st.reason = "no message arrived"
                if st.stats["rejected"]:
                    st.reason += " from the paired auditor (%d datagram(s) without the token were dropped)" % st.stats["rejected"]
            elif st.reason.startswith("peer reset"):
                st.exit_code = nl.EXIT_INCOMPLETE
        except nl.NetError as e:
            st.reason = e.msg
            st.exit_code = e.code
            sys.stderr.write("echo: %s\n" % e.msg)
        except socket.timeout:
            st.reason = "the auditor sent nothing within %.0f s" % a.wait
            st.exit_code = nl.EXIT_INCOMPLETE
            sys.stderr.write("echo: %s\n" % st.reason)
        except nl.Terminated as t:
            nl.ignore_signals()
            st.reason = "signal %d" % t.signum
            st.exit_code = 128 + t.signum
            say("stopped by signal %d" % t.signum)
        except OSError as e:
            st.reason = "socket error: %s" % e
            st.exit_code = nl.EXIT_INCOMPLETE
            sys.stderr.write("echo: %s\n" % st.reason)
        except Exception as e:
            st.reason = "unexpected %s: %s" % (type(e).__name__, e)
            st.exit_code = nl.EXIT_INCOMPLETE
            sys.stderr.write("echo: %s\n" % st.reason)
    finally:
        nl.ignore_signals()
        for s in (st.conn, st.listener, st.sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        if out_dir:
            try:
                write_outputs(st, out_dir)
            except OSError as e:
                sys.stderr.write("echo: cannot write the log in %s: %s\n" % (out_dir, e))
        say("done: %d messages echoed, stop reason: %s" % (len(st.log), st.reason))
    return st.exit_code


if __name__ == "__main__":
    sys.exit(main())
