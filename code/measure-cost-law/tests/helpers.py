import os
import shutil
import subprocess
import sys
import tempfile

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

_BUILD = None
_RUN = None


def source_snapshot():
    skip_cache = not sys.dont_write_bytecode
    out = {}
    for dirpath, dirnames, files in os.walk(CODE_DIR):
        if skip_cache:
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for n in dirnames + files:
            p = os.path.join(dirpath, n)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            out[os.path.relpath(p, CODE_DIR)] = (st.st_mode >> 12, st.st_size, st.st_mtime_ns)
    return out


SOURCE_AT_START = source_snapshot()
SOURCE_HAD_BUILD = os.path.isdir(os.path.join(CODE_DIR, "build"))
REPO_EXPERIMENTS = os.path.join(os.path.dirname(os.path.dirname(CODE_DIR)), "experiments")
REPO_HAD_EXPERIMENTS = os.path.isdir(REPO_EXPERIMENTS)


def source_tree_changes():
    now = source_snapshot()
    out = ["added %s" % k for k in sorted(set(now) - set(SOURCE_AT_START))]
    out += ["removed %s" % k for k in sorted(set(SOURCE_AT_START) - set(now))]
    out += ["changed %s" % k for k in sorted(set(now) & set(SOURCE_AT_START)) if now[k] != SOURCE_AT_START[k]]
    return out


def build_dir():
    global _BUILD
    if _BUILD is None:
        _BUILD = tempfile.mkdtemp(prefix="mcl-test-", dir=os.environ.get("MCL_TEST_TMP"))
    return _BUILD


def run_dir():
    global _RUN
    if _RUN is None:
        dst = os.path.join(build_dir(), "code-copy", "measure-cost-law")
        shutil.copytree(CODE_DIR, dst, ignore=shutil.ignore_patterns("build", "__pycache__", ".pytest_cache", "*.pyc"))
        _RUN = dst
    return _RUN


def compile_cmd(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if p.returncode != 0:
        raise AssertionError("compile failed: %s\n%s" % (" ".join(cmd), p.stdout))
    return p.stdout


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode != 0:
        raise AssertionError("failed (%d): %s\n%s" % (p.returncode, " ".join(cmd), p.stderr))
    return p.stdout


NVRTC_DIST = "nvidia-cuda-nvrtc-cu12"
NVRTC_PIN = "12.6.77"
NVRTC_LIB_REL = "nvidia/cuda_nvrtc/lib"
STUB_C = "int mcl_stub_nvrtc_%s(void) { return 126; }\n"


def compile_stub(path, tag):
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    src = path + ".c"
    with open(src, "w") as f:
        f.write(STUB_C % tag)
    name = os.path.basename(path)
    link = ["-Wl,-install_name,%s" % path] if sys.platform == "darwin" else ["-Wl,-soname,%s" % name]
    compile_cmd(["cc", "-shared", "-fPIC", "-o", path, src] + link)
    os.remove(src)
    return path


def site_packages(venv):
    return subprocess.run([os.path.join(venv, "bin", "python"), "-I", "-c",
                           "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.strip()


def install_nvrtc_standin(site, version=NVRTC_PIN, files=None, record=None, builtins="12.6"):
    lib = os.path.join(site, *NVRTC_LIB_REL.split("/"))
    names = files if files is not None else ["libnvrtc-builtins.so.%s" % builtins, "libnvrtc.so.12"]
    for i, name in enumerate(names):
        compile_stub(os.path.join(lib, name), "w%d" % i)
    di = os.path.join(site, "nvidia_cuda_nvrtc_cu12-%s.dist-info" % version)
    os.makedirs(di)
    with open(os.path.join(di, "METADATA"), "w") as f:
        f.write("Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (NVRTC_DIST, version))
    rows = record if record is not None else ["%s/%s,," % (NVRTC_LIB_REL, n) for n in names]
    rows = rows + ["%s/METADATA,," % os.path.basename(di), "%s/RECORD,," % os.path.basename(di)]
    with open(os.path.join(di, "RECORD"), "w") as f:
        f.write("\n".join(rows) + "\n")
    return lib


_GPU_PY = None


def gpu_python():
    global _GPU_PY
    if _GPU_PY is None:
        venv = os.path.join(build_dir(), "gpu-venv")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True)
        install_nvrtc_standin(site_packages(venv))
        _GPU_PY = os.path.join(os.path.realpath(venv), "bin", "python")
    return _GPU_PY
