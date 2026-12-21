import json
import os
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)


def serve(portfile):
    from mcl import remote, spec
    from pi import auditor as A
    import tempfile
    srv = remote.open_listener("127.0.0.1", 0)
    with open(portfile, "w") as f:
        f.write(str(srv.getsockname()[1]))
    d = tempfile.mkdtemp(prefix="probe-job-")
    out = {"results": remote.CsvOut(os.path.join(d, "results.csv"), remote.RESULT_FIELDS),
           "pings": remote.CsvOut(os.path.join(d, "pings.csv"), remote.PING_FIELDS),
           "blocks": remote.CsvOut(os.path.join(d, "blocks.csv"), remote.BLOCK_FIELDS)}
    sock, _ = remote.wait_for_peer(srv, 120, None)
    res = remote.SessionResult()
    be = remote.ReferenceBackend(1, 64, 8, 2, 1, 2, spec.place_key(7))
    remote.serve_connection(A.Conn(sock, 60.0), be, {"hostname": "probe", "run_id": "probe", "line_bytes": 64, "fanout": 2,
                                                     "chains": 2, "rounds": 1, "lines_M": 64},
                            ["0", "0.001", "0.003", "0.01", "0.03", "0.1"], out, __import__("time").monotonic() + 3600, res)
    for o in out.values():
        o.close()
    print("stand-in job: %s, %d pings, %d challenges" % (res.status, res.counts["pings"], res.counts["challenges"]))


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--serve":
        serve(sys.argv[2])
        return 0
    out = sys.argv[1]
    scale = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 1.0
    os.makedirs(out)
    portfile = os.path.join(out, "port.txt")
    srv = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serve", portfile], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
    import time
    for _ in range(200):
        if os.path.exists(portfile) and open(portfile).read().strip():
            break
        time.sleep(0.05)
    port = int(open(portfile).read())
    pings, after, per_block = int(2000 * scale), int(500 * scale), max(1, int(100 * scale))
    cmd = [sys.executable, os.path.join(CODE, "pi", "auditor.py"), "--connect", "127.0.0.1:%d" % port, "--out-dir", out,
           "--nonce-seed", "20261201", "--schedule-seed", "7", "--tag", "cpu-probe", "--pings", str(pings),
           "--pings-after", str(after), "--ping-gap-ms", "10", "--blocks-per-p", "4",
           "--challenges-per-block", str(per_block), "--gap-ms", "50", "--p-grid", "0,0.001,0.003,0.01,0.03,0.1"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    sout, _ = srv.communicate(timeout=120)
    (d,) = [x for x in os.listdir(out) if x.startswith("auditor-")]
    with open(os.path.join(out, d, "meta.json")) as f:
        m = json.load(f)
    c = m["cpu"]
    text = ("command: %s\nauditor exit status %d, session status %s\n%s\nauditor CPU: %.3f s over %.1f s of wall time "
            "= %.3f%% of one core (messages: %d pings, %d challenges); max RSS %s (%s)\npython %s on %s\n"
            % (" ".join(cmd), p.returncode, m["status"], sout.strip(), c["process_cpu_seconds"], c["wall_seconds"],
               100 * c["cpu_share_of_one_core"], m["counts"]["pings_sent"], m["counts"]["challenges_sent"],
               c.get("max_rss_kib_or_bytes"), c.get("max_rss_note"), ".".join(map(str, m["python_version"])),
               m["host"]["platform"]))
    with open(os.path.join(out, "probe.txt"), "w") as f:
        f.write(text)
    print(text)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
