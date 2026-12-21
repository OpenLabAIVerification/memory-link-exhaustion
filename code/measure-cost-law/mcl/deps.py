import json
import os
import sys

from . import params

EXIT_REFUSED = 6
MODULES = {"cupy-cuda12x": "cupy", "numpy": "numpy", "nvidia-ml-py": "pynvml"}
GPU_DISTS = ("cupy-cuda12x", "nvidia-ml-py")


def pins(path=None):
    path = path or os.path.join(params.CODE_DIR, "requirements.txt")
    out = {}
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if "==" in line:
                name, ver = line.split("==", 1)
                out[name.strip()] = ver.strip()
    return out


def _inside(path, prefix):
    try:
        p, r = os.path.realpath(path), os.path.realpath(prefix)
    except (TypeError, ValueError):
        return False
    return p == r or p.startswith(r + os.sep)


def _locate(modname):
    import importlib.util
    try:
        sp = importlib.util.find_spec(modname)
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)
    if sp is None or not sp.origin:
        return None, "not found"
    return sp.origin, None


def check(no_gpu=False):
    try:
        from importlib.metadata import version as dist_version
    except ImportError:
        dist_version = None
    out = {"prefix": sys.prefix, "base_prefix": sys.base_prefix, "executable": sys.executable,
           "sys_path": list(sys.path), "no_user_site": bool(sys.flags.no_user_site),
           "pythonpath_set": "PYTHONPATH" in os.environ, "packages": {}, "problems": [],
           "no_gpu": bool(no_gpu)}
    try:
        wanted = pins()
    except OSError as e:
        out["problems"].append("requirements.txt unreadable: %s" % e)
        wanted = {}
    from . import nvrtc
    if not no_gpu:
        nvrtc.preload()
    for dist, pin in sorted(wanted.items()):
        modname = MODULES.get(dist, dist)
        rec = {"module": modname, "pinned": pin}
        out["packages"][dist] = rec
        if dist == nvrtc.DIST:
            continue
        try:
            rec["dist_version"] = dist_version(dist) if dist_version else None
        except Exception as e:
            rec["dist_version"] = None
            rec["dist_error"] = "%s: %s" % (type(e).__name__, e)
        if no_gpu and dist in GPU_DISTS:
            rec["imported"] = False
            rec["module_version"] = None
            rec["module_file"], why = _locate(modname)
            if why:
                rec["import_error"] = why
                out["problems"].append("%s: module %s cannot be located (%s)" % (dist, modname, why))
                continue
        else:
            try:
                mod = __import__(modname)
            except Exception as e:
                rec["import_error"] = "%s: %s" % (type(e).__name__, e)
                out["problems"].append("%s: import %s failed (%s)" % (dist, modname, rec["import_error"]))
                continue
            rec["module_version"] = getattr(mod, "__version__", None)
            rec["module_file"] = getattr(mod, "__file__", None)
        if rec["dist_version"] != pin:
            out["problems"].append("%s: distribution version %s, pinned %s" % (dist, rec["dist_version"], pin))
        if rec["module_version"] is not None and str(rec["module_version"]) != pin:
            out["problems"].append("%s: module %s.__version__ %s, pinned %s"
                                   % (dist, modname, rec["module_version"], pin))
        if not _inside(rec["module_file"], sys.prefix):
            out["problems"].append("%s: module %s %s %s, outside the environment %s"
                                   % (dist, modname, "located at" if rec.get("imported") is False else "imported from",
                                      rec["module_file"], sys.prefix))
    if nvrtc.DIST in out["packages"]:
        rec = out["packages"][nvrtc.DIST]
        if no_gpu:
            n = nvrtc.locate()
            n["loaded"] = None
        elif "cupy" in sys.modules and not out["packages"].get("cupy-cuda12x", {}).get("import_error"):
            n = nvrtc.check(lambda: sys.modules["cupy"].cuda.nvrtc.getVersion())
        else:
            n = nvrtc.preload()
            n["problems"] = list(n["problems"]) + ["NVRTC not checked: CuPy could not be imported"]
        rec.update({k: n.get(k) for k in ("dist_version", "lib_dir", "files", "version", "loaded", "foreign",
                                          "preloaded")})
        rec["module"] = None
        rec["imported"] = False if no_gpu else None
        out["problems"].extend("%s: %s" % (nvrtc.DIST, x) for x in n["problems"])
    out["ok"] = not out["problems"]
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv not in ([], ["--no-gpu"]):
        print("usage: python -m mcl.deps [--no-gpu]", file=sys.stderr)
        return 2
    rec = check(no_gpu=(argv == ["--no-gpu"]))
    print(json.dumps(rec, indent=2, sort_keys=True))
    if rec["ok"]:
        print("dependencies: OK (pinned versions, %s from %s)"
              % ("GPU packages located, not imported;" if rec["no_gpu"] else "imported", sys.prefix))
        return 0
    print("dependencies: REFUSED, the imported packages are not the pinned ones:\n  "
          + "\n  ".join(rec["problems"]), file=sys.stderr)
    return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
