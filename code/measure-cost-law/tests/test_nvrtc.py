import json
import os
import shutil
import subprocess
import sys
import unittest

import helpers
from helpers import CODE_DIR
from test_gpu_paths import FAKE, load, py
import test_slurm

DIST = helpers.NVRTC_DIST
PIN = helpers.NVRTC_PIN
LIB_REL = helpers.NVRTC_LIB_REL
compile_stub = helpers.compile_stub
site_packages = helpers.site_packages
install_nvrtc_standin = helpers.install_nvrtc_standin


def install_package_standins(site, nvrtc_version=True):
    pins = {"numpy": ("numpy", "1.26.4"), "cupy": ("cupy_cuda12x", "13.3.0"), "pynvml": ("nvidia_ml_py", "12.560.30")}
    for mod, (dist, ver) in pins.items():
        os.makedirs(os.path.join(site, mod))
        with open(os.path.join(site, mod, "__init__.py"), "w") as f:
            f.write("__version__ = %r\n" % ver)
            if mod == "cupy" and nvrtc_version:
                f.write("import os as _os\n"
                        "class _N(object):\n"
                        "    @staticmethod\n"
                        "    def getVersion():\n"
                        "        import ctypes\n"
                        "        for p in filter(None, _os.environ.get('FAKE_NVRTC_LOAD', '').split(_os.pathsep)):\n"
                        "            ctypes.CDLL(p)\n"
                        "        return tuple(int(x) for x in _os.environ.get('FAKE_NVRTC_VERSION', '12.6').split('.'))\n"
                        "class cuda(object):\n"
                        "    nvrtc = _N\n")
        di = os.path.join(site, "%s-%s.dist-info" % (dist, ver))
        os.makedirs(di)
        with open(os.path.join(di, "METADATA"), "w") as f:
            f.write("Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (dist.replace("_", "-"), ver))


class VenvBase(unittest.TestCase):
    def setUp(self):
        self.base = os.path.join(helpers.build_dir(), "nvrtc-%s" % self._testMethodName)
        os.makedirs(self.base)
        self.venv = os.path.join(self.base, "venv")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", self.venv], check=True)
        self.site = site_packages(self.venv)
        self.python = os.path.join(self.venv, "bin", "python")

    def run_module(self, module, args=(), fake_cupy=True, **env):
        e = dict(os.environ)
        for k in list(e):
            if k.startswith(("PYTHON", "FAKE_NVRTC", "MCL_PROC_ROOT", "MCL_NVRTC_MAPS_ROOT")):
                e.pop(k)
        e["PYTHONPATH"] = (FAKE + os.pathsep if fake_cupy else "") + helpers.run_dir()
        e["PYTHONNOUSERSITE"] = "1"
        e["PYTHONDONTWRITEBYTECODE"] = "1"
        e.update(env)
        return subprocess.run([self.python, "-m", module] + list(args), cwd=self.base, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, env=e, timeout=120)

    def record(self, p):
        text = p.stdout
        return json.loads(text[:text.rindex("}") + 1])

    def wheel_files(self, lib):
        return [os.path.realpath(os.path.join(lib, n)) for n in ("libnvrtc-builtins.so.12.6", "libnvrtc.so.12")]


class TestPreload(VenvBase):
    def test_pinned_wheel_is_loaded_and_recorded(self):
        lib = install_nvrtc_standin(self.site)
        p = self.run_module("mcl.nvrtc")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        rec = self.record(p)
        want = self.wheel_files(lib)
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["preloaded"], want)
        self.assertEqual(rec["loaded"], sorted(want))
        self.assertEqual(rec["foreign"], [])
        self.assertEqual(rec["version"], [12, 6])
        self.assertEqual(rec["dist_version"], PIN)
        self.assertEqual(rec["lib_dir"], os.path.realpath(lib))
        self.assertTrue(rec["lib_dir"].startswith(os.path.realpath(self.venv) + os.sep))
        self.assertIn("NVRTC 12.6 loaded from", p.stdout)

    def test_not_installed(self):
        p = self.run_module("mcl.nvrtc")
        self.assertEqual(p.returncode, 6)
        self.assertIn("%s is not installed in this environment" % DIST, p.stderr)
        self.assertFalse(self.record(p)["ok"])

    def test_wrong_distribution_version(self):
        install_nvrtc_standin(self.site, version="12.4.127", builtins="12.4")
        p = self.run_module("mcl.nvrtc")
        self.assertEqual(p.returncode, 6)
        self.assertIn("distribution version 12.4.127, pinned 12.6.77", p.stderr)
        self.assertEqual(self.record(p)["preloaded"], [])

    def test_nvrtc_reports_another_version(self):
        install_nvrtc_standin(self.site)
        p = self.run_module("mcl.nvrtc", FAKE_NVRTC_VERSION="12.4")
        self.assertEqual(p.returncode, 6)
        self.assertIn("NVRTC reports version 12.4, pinned 12.6", p.stderr)

    def test_another_nvrtc_loaded_is_refused_and_named(self):
        lib = install_nvrtc_standin(self.site)
        system = compile_stub(os.path.join(self.base, "system", "usr", "lib", "libnvrtc.so.12"), "sys")
        p = self.run_module("mcl.nvrtc", FAKE_NVRTC_LOAD=system)
        self.assertEqual(p.returncode, 6, p.stdout + p.stderr)
        rec = self.record(p)
        self.assertEqual(rec["foreign"], [os.path.realpath(system)])
        self.assertEqual(rec["loaded"], sorted(self.wheel_files(lib) + [os.path.realpath(system)]))
        self.assertIn("an NVRTC library outside the pinned wheel is loaded: %s" % os.path.realpath(system), p.stderr)

    def test_file_missing_from_record(self):
        install_nvrtc_standin(self.site, record=["%s/libnvrtc.so.12,," % LIB_REL])
        p = self.run_module("mcl.nvrtc")
        self.assertEqual(p.returncode, 6)
        self.assertIn("libnvrtc-builtins.so.12.6 is not in the distribution's RECORD", p.stderr)
        self.assertEqual(self.record(p)["preloaded"], [])

    def test_wheel_file_outside_the_environment(self):
        lib = install_nvrtc_standin(self.site)
        outside = compile_stub(os.path.join(self.base, "elsewhere", "libnvrtc.so.12"), "out")
        os.remove(os.path.join(lib, "libnvrtc.so.12"))
        os.symlink(outside, os.path.join(lib, "libnvrtc.so.12"))
        p = self.run_module("mcl.nvrtc")
        self.assertEqual(p.returncode, 6)
        self.assertIn("is outside the environment", p.stderr)

    def test_linux_maps_parser(self):
        lib = install_nvrtc_standin(self.site)
        want = self.wheel_files(lib)
        proc = os.path.join(self.base, "proc")
        os.makedirs(os.path.join(proc, "self"))
        lines = ["7f00-7f10 r-xp 00000000 08:01 11 %s" % want[0],
                 "7f10-7f20 r-xp 00000000 08:01 12 %s" % want[1],
                 "7f20-7f30 rw-p 00000000 00:00 0 ",
                 "7f30-7f40 r--p 00000000 08:01 13 /opt/my libs/libc.so.6",
                 "7ffc-7ffd rw-p 00000000 00:00 0 [stack]"]
        with open(os.path.join(proc, "self", "maps"), "w") as f:
            f.write("\n".join(lines) + "\n")
        p = self.run_module("mcl.nvrtc", MCL_NVRTC_MAPS_ROOT=proc)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.record(p)["loaded"], sorted(want))
        with open(os.path.join(proc, "self", "maps"), "a") as f:
            f.write("7f50-7f60 r-xp 00000000 08:01 14 /usr/lib/x86_64-linux-gnu/libnvrtc.so.12.0.76\n")
        p = self.run_module("mcl.nvrtc", MCL_NVRTC_MAPS_ROOT=proc)
        self.assertEqual(p.returncode, 6)
        self.assertEqual(self.record(p)["foreign"], ["/usr/lib/x86_64-linux-gnu/libnvrtc.so.12.0.76"])
        os.remove(os.path.join(proc, "self", "maps"))
        p = self.run_module("mcl.nvrtc", MCL_NVRTC_MAPS_ROOT=proc)
        self.assertEqual(p.returncode, 6)
        self.assertIn("which NVRTC library this process loaded cannot be established", p.stderr)

    def test_found_from_the_environment_not_a_python_version(self):
        with open(os.path.join(CODE_DIR, "mcl", "nvrtc.py")) as f:
            text = f.read()
        self.assertNotRegex(text, r"python3\.\d")
        self.assertIn("metadata.distribution(DIST)", text)


class TestDeps(VenvBase):
    def deps(self, *args, **env):
        p = self.run_module("mcl.deps", args, fake_cupy=False, **env)
        return p, self.record(p)

    def test_all_pins_with_the_wheel(self):
        install_package_standins(self.site)
        lib = install_nvrtc_standin(self.site)
        p, rec = self.deps()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        n = rec["packages"][DIST]
        self.assertEqual((n["pinned"], n["dist_version"]), (PIN, PIN))
        self.assertEqual(n["loaded"], sorted(self.wheel_files(lib)))
        self.assertEqual(n["version"], [12, 6])
        p, rec = self.deps("--no-gpu")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        n = rec["packages"][DIST]
        self.assertIsNone(n["loaded"])
        self.assertEqual(n["files"], self.wheel_files(lib))
        self.assertEqual(n["preloaded"], None)

    def test_missing_wheel_refused(self):
        install_package_standins(self.site)
        for args in ((), ("--no-gpu",)):
            p, rec = self.deps(*args)
            self.assertEqual(p.returncode, 6, args)
            self.assertIn("%s: %s is not installed" % (DIST, DIST), p.stderr)

    def test_other_nvrtc_refused(self):
        install_package_standins(self.site)
        install_nvrtc_standin(self.site)
        system = compile_stub(os.path.join(self.base, "sys", "libnvrtc.so.12"), "sys")
        p, rec = self.deps(FAKE_NVRTC_LOAD=system)
        self.assertEqual(p.returncode, 6)
        self.assertIn("outside the pinned wheel is loaded", p.stderr)
        p, rec = self.deps(FAKE_NVRTC_VERSION="12.8")
        self.assertEqual(p.returncode, 6)
        self.assertIn("NVRTC reports version 12.8, pinned 12.6", p.stderr)


class TestSetupVerifiesNvrtc(test_slurm.SlurmTestBase):
    def setup_sh(self, venv):
        return self.sh("bash code/measure-cost-law/slurm/setup.sh --no-install", MCL_VENV=venv, PYTHON=sys.executable)

    def test_no_stamp_without_the_wheel_and_stamp_with_it(self):
        venv = os.path.join(self.base, "fresh-venv")
        stamp = os.path.join(venv, ".mcl-verified")
        p = self.setup_sh(venv)
        self.assertEqual(p.returncode, 4)
        site = site_packages(venv)
        install_package_standins(site)
        p = self.setup_sh(venv)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertIn("VERIFICATION FAILED", p.stdout)
        self.assertIn(DIST, p.stdout)
        self.assertNotIn("deferred", p.stdout + p.stderr)
        self.assertFalse(os.path.exists(stamp))
        lib = install_nvrtc_standin(site)
        system = compile_stub(os.path.join(self.base, "sys", "libnvrtc.so.12"), "sys")
        p = self.sh("bash code/measure-cost-law/slurm/setup.sh --no-install", MCL_VENV=venv, PYTHON=sys.executable,
                    FAKE_NVRTC_LOAD=system)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertIn("outside the pinned wheel", p.stdout)
        self.assertFalse(os.path.exists(stamp))
        p = self.setup_sh(venv)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("nvrtc 12.6 loaded from %s" % " ".join(sorted(
            os.path.realpath(os.path.join(lib, n)) for n in ("libnvrtc-builtins.so.12.6", "libnvrtc.so.12"))), p.stdout)
        self.assertIn("setup done", p.stdout)
        self.assertTrue(os.path.exists(stamp))


class TestMetaRecordsTheLibrary(unittest.TestCase):
    def test_recorded_in_meta(self):
        out = os.path.join(helpers.build_dir(), "nvrtc-meta")
        p = py(["mcl.selfcheck", "--size", "32KiB", "--chains", "2", "--rounds", "1", "--fanouts", "1"], out)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        (d,) = [os.path.join(out, x) for x in os.listdir(out)]
        meta, _ = load(d)
        rec = meta["versions"]["nvrtc_library"]
        for k in ("version", "loaded", "foreign", "lib_dir", "files", "ok", "problems", "pinned"):
            self.assertIn(k, rec)
        self.assertEqual(rec["pinned"], PIN)
        self.assertEqual(rec["version"], [12, 6])
        self.assertTrue(rec["ok"], rec["problems"])
        self.assertEqual(rec["foreign"], [])
        self.assertEqual(sorted(rec["loaded"]), sorted(rec["files"]))
        shutil.rmtree(out)


if __name__ == "__main__":
    unittest.main()
