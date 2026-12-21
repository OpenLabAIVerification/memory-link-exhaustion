#!/bin/bash
# Create the Python virtual environment of the programs and install the pinned packages of
# code/measure-cost-law/requirements.txt. Run once on the login node, from the repository root:
#
#     bash code/measure-cost-law/slurm/setup.sh
#
# Option: --no-install  create or validate the environment and verify it, without pip (no network).
# Environment variables (all optional):
#   MCL_VENV     where the environment goes (default: $HOME/mcl-venv; an absolute path)
#   PYTHON       the interpreter to build it from (default: python3); it must be 3.9 to 3.12
#   MCL_MODULES  environment modules to load first, for example "python/3.11 cuda/12.4"
#
# An existing MCL_VENV is used only if setup.sh made it (its marker file .mcl-venv is there) and it
# is a virtual environment whose own Python is 3.9 to 3.12, with MCL_VENV as its prefix. Anything
# else is refused and left untouched. pip runs only inside that environment, without a cache.
# The verification stamp $MCL_VENV/.mcl-verified is removed at the start of every run and written
# only at the end, after pip and the import and version checks succeeded. It names the environment
# and the sha256 of requirements.txt and of pyvenv.cfg. run_all.sh and every job refuse an
# environment without a valid stamp, or one that is not this virtual environment: pyvenv.cfg
# missing or changed, or an interpreter whose prefix is not MCL_VENV (slurm/lib.sh mcl_verified).
# NVRTC comes from the pinned wheel nvidia-cuda-nvrtc-cu12 and is verified here too: its version
# and the file loaded. The device checks run on the GPU node (smoke.sbatch's selfcheck).
# Each pip freeze goes to a new file mcl-pip-freeze-<time>-<random> in the environment.
#
# Exit status: 0 ok; 2 refused (nothing changed); 3 pip failed; 4 verification failed (a package
# missing or not at its pinned version, or NVRTC not loaded from the pinned wheel). No stamp is
# written after 3 or 4. Running setup.sh again on an existing environment installs a newly pinned
# package. No sudo. The only network access is pip downloading the pinned packages from PyPI.
#
# The jobs and run_all.sh find the environment through MCL_VENV, which run_all.sh passes to every
# job.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(cd "$HERE/.." && pwd)"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
VENV="${MCL_VENV:-$HOME/mcl-venv}"
PYTHON="${PYTHON:-python3}"
MARK="$VENV/.mcl-venv"
STAMP="$VENV/.mcl-verified"
INSTALL=1
refuse() { echo "setup.sh: REFUSED: $*" >&2; echo "setup.sh: nothing was changed." >&2; exit 2; }

for arg in "$@"; do
    case "$arg" in
        --no-install) INSTALL=0 ;;
        -h|--help) sed -n '2,31p' "$0"; exit 0 ;;
        *) refuse "unknown option '$arg'" ;;
    esac
done

if [ -n "${MCL_MODULES:-}" ] && command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    module load $MCL_MODULES
fi

case "$VENV" in /*) ;; *) refuse "MCL_VENV must be an absolute path, got '$VENV'" ;; esac

if [ -e "$VENV" ] || [ -L "$VENV" ]; then
    if [ -L "$VENV" ] || [ ! -d "$VENV" ]; then
        refuse "$VENV exists and is not a directory"
    fi
    if [ ! -f "$MARK" ] || [ ! -f "$VENV/pyvenv.cfg" ] || [ ! -x "$VENV/bin/python" ]; then
        refuse "$VENV exists but is not an environment made by setup.sh (no $MARK or no pyvenv.cfg)." \
               "Choose another place with MCL_VENV=/absolute/new/path, or move that directory away yourself."
    fi
    echo "reusing the environment $VENV (made by setup.sh: $(head -1 "$MARK"))"
else
    echo "interpreter: $(command -v "$PYTHON" || echo "$PYTHON not found")"
    "$PYTHON" - <<'EOF' || refuse "unsuitable interpreter: set PYTHON=... or MCL_MODULES=..."
import sys
v = sys.version_info
print("python %d.%d.%d" % v[:3])
if not ((3, 9) <= v[:2] <= (3, 12)):
    sys.exit("ERROR: need Python 3.9 to 3.12 for the pinned wheels (numpy 1.26.4, cupy-cuda12x 13.3.0)")
EOF
    mkdir -p "$(dirname "$VENV")"
    mkdir "$VENV"
    "$PYTHON" -m venv "$VENV"
    echo "made by code/measure-cost-law/slurm/setup.sh on $(date +%Y-%m-%dT%H:%M:%S%z) from $PYTHON" > "$MARK"
    echo "created the environment $VENV"
fi

"$VENV/bin/python" -I - "$VENV" <<'EOF' || refuse "$VENV/bin/python is not a usable interpreter of this environment"
import os, sys
v = sys.version_info
venv = os.path.realpath(sys.argv[1])
print("environment python %d.%d.%d at %s" % (v[0], v[1], v[2], sys.executable))
if not ((3, 9) <= v[:2] <= (3, 12)):
    sys.exit("ERROR: the environment's Python is %d.%d; need 3.9 to 3.12" % v[:2])
if sys.prefix == sys.base_prefix:
    sys.exit("ERROR: %s is not a virtual environment (sys.prefix == sys.base_prefix)" % sys.executable)
if os.path.realpath(sys.prefix) != venv:
    sys.exit("ERROR: the interpreter's prefix %s is not %s" % (sys.prefix, venv))
EOF

rm -f "$STAMP"

if [ $INSTALL -eq 1 ]; then
    export PIP_REQUIRE_VIRTUALENV=1
    if ! "$VENV/bin/python" -m pip install --no-cache-dir --upgrade "pip==24.2" \
       || ! "$VENV/bin/python" -m pip install --no-cache-dir -r "$CODE/requirements.txt"; then
        echo "setup.sh: pip failed (see above); the environment is NOT verified" >&2
        exit 3
    fi
    FREEZE="$(mktemp "$VENV/mcl-pip-freeze-$(date +%Y%m%dT%H%M%S)-XXXXXX")"
    "$VENV/bin/python" -m pip freeze > "$FREEZE"
    echo "installed (recorded in $FREEZE):"
    cat "$FREEZE"
else
    echo "--no-install: pip not run"
fi

if ! "$VENV/bin/python" -I - "$CODE/requirements.txt" "$CODE" <<'EOF'; then
import sys
sys.path.insert(0, sys.argv[2])
from mcl import nvrtc
nvrtc.preload()
pins = {}
with open(sys.argv[1]) as f:
    for line in f:
        line = line.split("#")[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            pins[name.strip()] = ver.strip()
try:
    from importlib.metadata import version
except ImportError:
    sys.exit("ERROR: importlib.metadata missing")
bad = []
for name, ver in sorted(pins.items()):
    try:
        got = version(name)
    except Exception as e:
        bad.append("%s: not installed (%s)" % (name, e))
        continue
    if got != ver:
        bad.append("%s: %s installed, %s pinned" % (name, got, ver))
for mod in ("numpy", "cupy", "pynvml"):
    try:
        __import__(mod)
    except Exception as e:
        bad.append("import %s failed: %s: %s" % (mod, type(e).__name__, e))
if bad:
    print("VERIFICATION FAILED:\n  " + "\n  ".join(bad))
    sys.exit(1)
import cupy, numpy
print("verified: numpy %s, cupy %s, pinned versions as in requirements.txt" % (numpy.__version__, cupy.__version__))
rec = nvrtc.check(cupy.cuda.nvrtc.getVersion)
if not rec["ok"]:
    print("VERIFICATION FAILED: NVRTC is not the pinned wheel's:\n  " + "\n  ".join(rec["problems"]))
    sys.exit(1)
print("nvrtc %s loaded from %s (%s %s)" % (".".join(str(x) for x in rec["version"]), " ".join(rec["loaded"]),
                                          nvrtc.DIST, rec["dist_version"]))
EOF
    echo "setup.sh: the environment $VENV is NOT usable (above). If NVRTC is missing, run setup.sh" \
         "again without --no-install (it installs the pinned nvidia-cuda-nvrtc-cu12)." >&2
    exit 4
fi
(cc --version 2>/dev/null || gcc --version 2>/dev/null || echo "no C compiler found on this node") | head -1

TMPSTAMP="$(mktemp "$VENV/.mcl-verified.tmp-XXXXXX")"
{
    echo "verified=$(date +%Y-%m-%dT%H:%M:%S%z)"
    echo "venv=$(cd "$VENV" && pwd -P)"
    echo "python=$("$VENV/bin/python" -I -V 2>&1)"
    echo "requirements_sha256=$(mcl_sha256 "$CODE/requirements.txt")"
    echo "pyvenv_cfg_sha256=$(mcl_sha256 "$VENV/pyvenv.cfg")"
    echo "installed_now=$INSTALL"
} > "$TMPSTAMP"
mv -f "$TMPSTAMP" "$STAMP"
echo "verification stamp: $STAMP"
echo "setup done: MCL_VENV=$VENV"
