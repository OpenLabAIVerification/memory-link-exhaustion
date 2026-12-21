import os
import subprocess
import sys

import helpers

EMU = os.path.join(helpers.CODE_DIR, "tests", "emu")
WIDTHS = (8, 16, 32)
FLAGS = ["-O1", "-pthread", "-Wall", "-Wextra", "-Werror"]
_DIR = []


def build():
    if _DIR:
        return _DIR[0]
    out = os.path.join(helpers.build_dir(), "batched-emu")
    os.makedirs(out, exist_ok=True)
    lib_o = os.path.join(out, "mcl_batched.o")
    helpers.compile_cmd(["cc", "-std=c11"] + FLAGS + ["-DMCLB_TEST_HOOKS", "-c",
                                                     os.path.join(helpers.CODE_DIR, "cpu", "mcl_batched.c"),
                                                     "-o", lib_o])
    for W in WIDTHS:
        d = ["-DLINE_WORDS=%d" % W, "-DMCL_DETECT=0"]
        obj = os.path.join(out, "emu_batched_%d.o" % W)
        helpers.compile_cmd(["c++", "-std=c++17"] + FLAGS + d + ["-DMCLB_TEST_HOOKS", "-c",
                                                                 os.path.join(EMU, "emu_batched.cpp"), "-o", obj])
        helpers.compile_cmd(["c++", "-pthread", obj, lib_o, "-o", os.path.join(out, "emu_batched_%d" % W)])
        helpers.compile_cmd(["c++", "-std=c++17", "-shared", "-fPIC"] + FLAGS + d +
                            [os.path.join(EMU, "emu_batched_lib.cpp"), "-o", os.path.join(out, "libmclb_emu_%d.so" % W)])
    _DIR.append(out)
    return out


def emu(W):
    return os.path.join(build(), "emu_batched_%d" % W)


def run_emu(W, args, timeout=600):
    p = subprocess.run([emu(W)] + [str(x) for x in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=timeout)
    return p


def parse_runs(out):
    head, runs, cur = {"final": {}, "slow": {}, "index": {}}, [], None
    for line in out.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "run":
            cur = {"final": {}, "slow": {}, "index": {}}
            runs.append(cur)
            continue
        tgt = cur if cur is not None else head
        if p[0] == "answer":
            tgt["answer"] = int(p[1], 16)
        elif p[0] == "final":
            tgt["final"][int(p[1])] = int(p[2], 16)
        elif p[0] in ("slow", "index"):
            tgt[p[0]][int(p[1])] = int(p[2])
        elif len(p) == 2:
            try:
                tgt[p[0]] = int(p[1])
            except ValueError:
                tgt[p[0]] = p[1]
    return head, runs


def fake_env(extra=None):
    env = {"FAKE_REAL_MEMORY": "1", "FAKE_MCLB_EMU_DIR": build()}
    env.update(extra or {})
    return env


if __name__ == "__main__":
    print(build())
    sys.exit(0)
