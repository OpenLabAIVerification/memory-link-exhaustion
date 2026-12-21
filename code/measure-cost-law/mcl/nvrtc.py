import ctypes
import json
import os
import re
import sys

DIST = "nvidia-cuda-nvrtc-cu12"
LIB_REL = "nvidia/cuda_nvrtc/lib"
EXIT_REFUSED = 6

_STATE = {}
_HANDLES = []


def deps_problems(deps_rec):
    probs = (deps_rec or {}).get("problems") if isinstance(deps_rec, dict) else None
    return [str(x) for x in (probs or []) if DIST in str(x) or "NVRTC" in str(x)]


def pinned():
    from . import deps
    try:
        return deps.pins().get(DIST)
    except OSError:
        return None


def expected_version(pin):
    m = re.match(r"^(\d+)\.(\d+)\.", str(pin or ""))
    if not m:
        raise ValueError("not a pinned NVRTC version: %r" % (pin,))
    return int(m.group(1)), int(m.group(2))


def wanted_files(pin):
    major, minor = expected_version(pin)
    return ["libnvrtc-builtins.so.%d.%d" % (major, minor), "libnvrtc.so.%d" % major]


def _inside(path, prefix):
    p, r = os.path.realpath(path), os.path.realpath(prefix)
    return p == r or p.startswith(r + os.sep)


def locate():
    rec = {"distribution": DIST, "pinned": pinned(), "dist_version": None, "lib_dir": None, "files": [],
           "prefix": sys.prefix, "problems": []}
    probs = rec["problems"]
    if not rec["pinned"]:
        probs.append("requirements.txt pins no %s" % DIST)
        return rec
    try:
        want = wanted_files(rec["pinned"])
    except ValueError as e:
        probs.append(str(e))
        return rec
    try:
        from importlib import metadata
    except ImportError:
        probs.append("importlib.metadata is missing")
        return rec
    try:
        dist = metadata.distribution(DIST)
    except metadata.PackageNotFoundError:
        probs.append("%s is not installed in this environment (%s): run setup.sh" % (DIST, sys.prefix))
        return rec
    except Exception as e:
        probs.append("%s: its metadata cannot be read (%s: %s)" % (DIST, type(e).__name__, e))
        return rec
    rec["dist_version"] = dist.version
    if dist.version != rec["pinned"]:
        probs.append("%s: distribution version %s, pinned %s" % (DIST, dist.version, rec["pinned"]))
    files = dist.files
    if files is None:
        probs.append("%s has no RECORD: its files cannot be located" % DIST)
        return rec
    by_rel = {str(f).replace("\\", "/"): f for f in files}
    for name in want:
        f = by_rel.get(LIB_REL + "/" + name)
        if f is None:
            probs.append("%s: %s/%s is not in the distribution's RECORD (it lists %s)"
                         % (DIST, LIB_REL, name, ", ".join(sorted(os.path.basename(k) for k in by_rel
                                                                  if k.startswith(LIB_REL + "/"))) or "nothing there"))
            continue
        path = os.path.realpath(str(dist.locate_file(f)))
        if not os.path.isfile(path):
            probs.append("%s: %s is missing" % (DIST, path))
            continue
        if not _inside(path, sys.prefix):
            probs.append("%s: %s is outside the environment %s" % (DIST, path, sys.prefix))
            continue
        rec["files"].append(path)
    main = [p for p in rec["files"] if os.path.basename(p) == want[-1]]
    if main:
        rec["lib_dir"] = os.path.dirname(main[0])
    return rec


def preload(loader=None):
    if _STATE:
        return dict(_STATE)
    rec = locate()
    rec["preloaded"] = []
    if not rec["problems"]:
        mode = getattr(os, "RTLD_GLOBAL", ctypes.RTLD_GLOBAL) | getattr(os, "RTLD_NOW", 2)
        for path in rec["files"]:
            try:
                _HANDLES.append((loader or ctypes.CDLL)(path, mode=mode))
            except OSError as e:
                rec["problems"].append("cannot load %s: %s" % (path, e))
                break
            rec["preloaded"].append(path)
    _STATE.update(rec)
    return dict(rec)


def _maps_paths(path):
    with open(path, "rb") as f:
        data = f.read()
    out = []
    for line in data.split(b"\n"):
        w = line.split(None, 5)
        if len(w) == 6 and w[5].startswith(b"/"):
            p = w[5].decode("utf-8", "backslashreplace")
            if p not in out:
                out.append(p)
    return out


def loaded_images():
    root = os.environ.get("MCL_NVRTC_MAPS_ROOT")
    if root or sys.platform.startswith("linux"):
        path = os.path.join(root or "/proc", "self", "maps")
        try:
            return _maps_paths(path), None
        except OSError as e:
            return None, "cannot read %s: %s" % (path, type(e).__name__)
    if sys.platform == "darwin":
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            lib._dyld_image_count.restype = ctypes.c_uint32
            lib._dyld_get_image_name.restype = ctypes.c_char_p
            lib._dyld_get_image_name.argtypes = [ctypes.c_uint32]
            names = [lib._dyld_get_image_name(i) for i in range(lib._dyld_image_count())]
            return [n.decode("utf-8", "backslashreplace") for n in names if n], None
        except (OSError, AttributeError) as e:
            return None, "cannot list dyld's images: %s" % type(e).__name__
    return None, "no way to list the loaded libraries on %s" % sys.platform


def check(version_fn):
    rec = preload()
    rec.update(version=None, loaded=[], foreign=[])
    probs = list(rec["problems"])
    want = None
    try:
        want = expected_version(rec.get("pinned"))
    except ValueError:
        pass
    try:
        v = version_fn()
        rec["version"] = [int(x) for x in v]
    except Exception as e:
        probs.append("NVRTC could not be loaded or asked for its version (%s: %s)" % (type(e).__name__, e))
    if rec["version"] is not None and want is not None and tuple(rec["version"]) != want:
        probs.append("NVRTC reports version %s, pinned %d.%d (%s)"
                     % (".".join(str(x) for x in rec["version"]), want[0], want[1], rec.get("pinned")))
    images, err = loaded_images()
    hook = os.environ.get("MCL_NVRTC_MAPS_ROOT")
    rec["images_source"] = (os.path.join(hook, "self", "maps") + " (test hook MCL_NVRTC_MAPS_ROOT)" if hook else
                            "/proc/self/maps" if sys.platform.startswith("linux") else "dyld image list")
    if images is None:
        probs.append("which NVRTC library this process loaded cannot be established (%s)" % err)
    else:
        nv = sorted({os.path.realpath(p) for p in images if os.path.basename(p).startswith("libnvrtc")})
        rec["loaded"] = nv
        allowed = set(rec.get("files") or [])
        rec["authorised"] = sorted(allowed)
        rec["foreign"] = [p for p in nv if p not in allowed]
        if rec["foreign"]:
            probs.append("an NVRTC library outside the pinned wheel is loaded: %s" % ", ".join(rec["foreign"]))
        main = [p for p in rec.get("files") or [] if os.path.basename(p).startswith("libnvrtc.so.")]
        if main and main[0] not in nv:
            probs.append("the pinned wheel's %s is not loaded" % main[0])
        if not nv:
            probs.append("no NVRTC library is loaded in this process")
    rec["problems"] = probs
    rec["ok"] = not probs
    return rec


def describe(rec):
    v = ".".join(str(x) for x in rec.get("version") or []) or "?"
    if rec.get("ok"):
        return "NVRTC %s loaded from %s (the pinned wheel %s %s)" % (
            v, ", ".join(rec.get("loaded") or []), DIST, rec.get("dist_version"))
    return "NVRTC NOT the pinned one: " + "; ".join(rec.get("problems") or ["unknown"])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv:
        print("usage: python -m mcl.nvrtc", file=sys.stderr)
        return 2
    preload()

    def version():
        import cupy
        return cupy.cuda.nvrtc.getVersion()
    rec = check(version)
    print(json.dumps(rec, indent=2, sort_keys=True))
    print(describe(rec), file=sys.stdout if rec["ok"] else sys.stderr)
    return 0 if rec["ok"] else EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
