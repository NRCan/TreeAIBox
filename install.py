#!/usr/bin/env python3
"""
TreeAIBox cross-platform installer (Windows / macOS / Linux).

Why this exists
---------------
CloudCompare ships its own *embedded* Python (via the PythonRuntime plugin).
A CloudCompare upgrade can change that embedded Python's version (e.g. 3.10 ->
3.12), which silently invalidates every compiled wheel (torch, PyQt6, ...)
installed against the old one. Installing straight into the embedded
site-packages also needs admin rights on Windows and gets wiped by reinstalls.

This script instead builds an **isolated virtual environment outside the app**,
matching CloudCompare's embedded Python version, and installs the TreeAIBox
package with its dependencies there. On Windows it also sets CloudCompare to use that
environment; on macOS and Linux you point CloudCompare at it once (plugins ->
Python Plugin -> Show Settings -> "local" -> the env directory). CloudCompare
finds the plugin in the environment by itself.
Because the env lives in user space, it:
  * needs no admin rights, and
  * survives CloudCompare reinstalls/upgrades. When an upgrade changes
    CloudCompare's Python version, run this script again: it sees that the env
    was built for another Python and builds it anew.

The Windows installer (.exe) runs this same script, so both install the same way.

Everything is read from the CloudCompare installation (found automatically, or
given with --cc-python):
  * its Python version -> the validated versions of the packages for that
    Python (constraints.txt), and
  * its Qt version     -> the PySide6 release to install.
The torch build is matched to the computer:
  * Windows / Linux + NVIDIA GPU -> the first CUDA build that has the validated
                                     torch for this Python and that the NVIDIA
                                     driver supports
  * otherwise                     -> CPU wheels
  * macOS                         -> default PyPI wheels (CPU + Metal/MPS; CUDA
                                     does not exist on macOS)

Usage
-----
    python install.py                      # auto-detect everything
    python install.py --gpu cpu            # force CPU torch
    python install.py --qt 6.8.3           # force exact PySide6/Qt version (else auto)
    python install.py --cc-python <path>   # point at CloudCompare's python
    python install.py --env <dir>          # choose where the venv is created
    python install.py --recreate           # delete & rebuild the venv
    python install.py --wheel <file>       # install this built package instead of the folder's source
    python install.py --uninstall          # remove the env + CloudCompare setting

The GUI is built from native PySide6 widgets. PySide6 is pinned to CloudCompare's
EXACT Qt version (auto-detected from its native Qt library) so the plugin's Qt is
identical to the host's and renders correctly inside CloudCompare's process.

Run it with any Python 3 you have; it only orchestrates subprocesses. The venv
itself is built from CloudCompare's embedded Python so the version always
matches.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Where the builds of torch come from. The torch version itself, like every other
# validated version, is set in constraints.txt, per Python version. Which CUDA
# build carries that version differs: 2.5.1 (Python up to 3.12) was validated
# from cu121, and 2.6.0 (Python 3.13) exists from cu124 on. The CUDA builds are
# tried in this order; a build named cuXYZ needs a driver that supports CUDA X.Y.Z.
PYTORCH_INDEX = "https://download.pytorch.org/whl/"
CUDA_BUILDS = ("cu121", "cu124")

# The GUI uses PySide6, whose bundled Qt tracks the exact Qt version it is
# numbered after (PySide6 X.Y.Z ships Qt X.Y.Z). We install the PySide6 release
# matching the Qt that CloudCompare itself ships, so the plugin's Qt is identical
# to the host's and native widgets render correctly in-process. The version is
# auto-detected from CloudCompare's native Qt library (see detect_cc_qt); this is
# the fallback when detection fails.
DEFAULT_QT_VERSION = "6.8.3"

HERE = Path(__file__).resolve().parent
CONSTRAINTS = HERE / "constraints.txt"


# --------------------------------------------------------------------------- #
# Discovery helpers
# --------------------------------------------------------------------------- #
def candidate_cc_pythons() -> list[Path]:
    """Best-effort list of where CloudCompare's embedded python might live."""
    cands: list[Path] = []
    if sys.platform.startswith("win"):
        roots = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            r"C:\CloudCompare",
            r"D:\CloudCompare",
            r"E:\CloudCompare",
        ]
        for r in roots:
            cands.append(Path(r) / "CloudCompare" / "plugins" / "Python" / "python.exe")
            cands.append(Path(r) / "plugins" / "Python" / "python.exe")
        # CloudCompare PythonRuntime stores the active env folder in the registry.
        try:
            import winreg  # type: ignore

            key = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"SOFTWARE\CCCorp\CloudCompare:PythonRuntime.Settings",
            )
            env_path, _ = winreg.QueryValueEx(key, "EnvPath")
            if env_path:
                cands.insert(0, Path(env_path) / "python.exe")
        except OSError:
            pass
    elif sys.platform == "darwin":
        for app in ("/Applications/CloudCompare.app", str(Path.home() / "Applications/CloudCompare.app")):
            base = Path(app) / "Contents"
            cands += [
                base / "plugins" / "Python" / "bin" / "python3",
                base / "Frameworks" / "Python" / "bin" / "python3",
                base / "Resources" / "python" / "bin" / "python3",
            ]
    else:  # Linux
        cands += [
            Path("/app/plugins/Python/bin/python3"),  # flatpak (inside sandbox)
            Path("/usr/lib/cloudcompare/plugins/Python/bin/python3"),
            Path.home() / ".local/share/CloudCompare/plugins/Python/bin/python3",
        ]
    return [c for c in cands if c.exists()]


def detect_cc_python(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            sys.exit(f"--cc-python does not exist: {p}")
        return p
    found = candidate_cc_pythons()
    if found:
        return found[0]
    msg = [
        "Could not auto-detect CloudCompare's embedded Python.",
        "Pass it explicitly, e.g.:",
    ]
    if sys.platform.startswith("win"):
        msg.append(r'    python install.py --cc-python "C:\Program Files\CloudCompare\plugins\Python\python.exe"')
    elif sys.platform == "darwin":
        msg.append("    python install.py --cc-python /Applications/CloudCompare.app/Contents/plugins/Python/bin/python3")
        msg.append("  (macOS often ships Python 3.11 inside the .app; or build a 3.11 venv yourself.)")
    else:
        msg.append("    # Linux flatpak runs Python inside the sandbox; you can also build a venv")
        msg.append("    # with a system python matching CloudCompare's version and point CC at it.")
        msg.append("    python install.py --base-python $(which python3.12)")
    sys.exit("\n".join(msg))


def python_version(py: Path) -> tuple[int, int, int]:
    out = subprocess.check_output(
        [str(py), "-c", "import sys;print('%d %d %d' % sys.version_info[:3])"],
        text=True,
    ).split()
    return tuple(int(x) for x in out)  # type: ignore[return-value]


def _file_version(path: Path) -> str | None:
    """Best-effort read of a native library's version string, per OS."""
    # Windows: read the PE VersionInfo from Qt6Core.dll.
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            ver = ctypes.windll.version
            size = ver.GetFileVersionInfoSizeW(str(path), None)
            if not size:
                return None
            buf = ctypes.create_string_buffer(size)
            ver.GetFileVersionInfoW(str(path), 0, size, buf)
            ffi = ctypes.c_void_p()
            length = wintypes.UINT()
            if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ffi), ctypes.byref(length)):
                return None

            class FFI(ctypes.Structure):
                _fields_ = [
                    ("dwSignature", wintypes.DWORD),
                    ("dwStrucVersion", wintypes.DWORD),
                    ("dwFileVersionMS", wintypes.DWORD),
                    ("dwFileVersionLS", wintypes.DWORD),
                    ("dwProductVersionMS", wintypes.DWORD),
                    ("dwProductVersionLS", wintypes.DWORD),
                    ("dwFileFlagsMask", wintypes.DWORD),
                    ("dwFileFlags", wintypes.DWORD),
                    ("dwFileOS", wintypes.DWORD),
                    ("dwFileType", wintypes.DWORD),
                    ("dwFileSubtype", wintypes.DWORD),
                    ("dwFileDateMS", wintypes.DWORD),
                    ("dwFileDateLS", wintypes.DWORD),
                ]

            info = ctypes.cast(ffi, ctypes.POINTER(FFI)).contents
            ms = info.dwFileVersionMS
            return f"{ms >> 16}.{ms & 0xFFFF}.{info.dwFileVersionLS >> 16}"
        except Exception:
            return None
    # macOS / Linux: parse a "6.8.3" style version out of the dylib/so filename
    # (e.g. libQt6Core.so.6.8.3) or a sibling symlink target.
    import re

    m = re.search(r"(\d+)\.(\d+)\.(\d+)", path.name)
    if m:
        return ".".join(m.groups())
    return None


def detect_cc_qt(cc_python: Path) -> str | None:
    """Return CloudCompare's native Qt version (e.g. '6.8.3'), or None.

    CloudCompare bundles Qt as a native library next to its executable. We read
    that library's version so PySide6 can be pinned to the exact same Qt version,
    making the plugin's Qt identical to the host's.
    """
    # cc_python is .../plugins/Python/python(.exe); the app dir is a few levels up.
    app_dir = cc_python.parent.parent.parent  # .../CloudCompare (win) or Contents

    if sys.platform.startswith("win"):
        for root in (app_dir, cc_python.parent):
            dll = root / "Qt6Core.dll"
            if dll.exists():
                v = _file_version(dll)
                if v:
                    return v
    elif sys.platform == "darwin":
        # Look for a versioned Qt6Core inside the .app bundle.
        for pat in ("Qt6Core", "QtCore"):
            for lib in app_dir.rglob(f"*{pat}*"):
                v = _file_version(lib)
                if v and v.startswith("6"):
                    return v
    else:  # Linux
        for name in ("libQt6Core.so.6", "libQt6Core.so"):
            for base in (app_dir, Path("/app/lib"), Path("/usr/lib")):
                for lib in base.rglob(name + "*") if base.exists() else []:
                    v = _file_version(lib)
                    if v:
                        return v
    return None


def default_env_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "TreeAIBox" / "env"


def nvidia_report() -> str:
    """What `nvidia-smi` prints; empty without an NVIDIA GPU and a working driver."""
    if sys.platform == "darwin" or shutil.which("nvidia-smi") is None:
        return ""
    done = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else ""


def driver_cuda(report: str) -> tuple[int, int] | None:
    """The newest CUDA version the NVIDIA driver supports, read from nvidia-smi's
    report ("... CUDA Version: 12.6 ..."); None when there is no such line."""
    found = re.search("CUDA Version: *([0-9]+)[.]([0-9]+)", report)
    return (int(found.group(1)), int(found.group(2))) if found else None


def usable_cuda_builds(driver: tuple[int, int] | None) -> list[str]:
    """The CUDA builds of torch a driver can run, oldest first: cu124 holds the
    CUDA 12.4 libraries, so the driver has to support CUDA 12.4 or later."""
    if driver is None:
        return []
    return [build for build in CUDA_BUILDS if (int(build[2:-1]), int(build[-1])) <= driver]


def env_python(env_dir: Path) -> tuple[int, int] | None:
    """(major, minor) of the Python an existing environment was built for."""
    cfg = env_dir / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    found = re.search("^version(?:_info)? *= *([0-9]+)[.]([0-9]+)", cfg.read_text(encoding="utf-8", errors="replace"), re.M)
    return (int(found.group(1)), int(found.group(2))) if found else None


def venv_python(env_dir: Path) -> Path:
    if sys.platform.startswith("win"):
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
def run(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call(cmd)


def make_venv_selfcontained(base_python: Path, env_dir: Path) -> None:
    """Copy the base interpreter's standard library into the venv (Windows).

    Why: CloudCompare's PythonRuntime points PYTHONHOME at the venv root and then
    loads the stdlib from <venv>/Lib using its OWN embedded interpreter. A normal
    Windows venv does NOT contain the stdlib (it relies on pyvenv.cfg's 'home',
    which CloudCompare's embedded interpreter ignores), so startup fails with
    "Failed to initialize Python codec of the filesystem encoding"
    (CloudCompare issue #2093). Copying the base Lib/* (minus site-packages) and
    DLLs/ into the venv makes it self-contained so PYTHONHOME=<venv> resolves.
    """
    if not sys.platform.startswith("win"):
        return  # POSIX venvs symlink the stdlib via 'home'; not affected.
    base_dir = base_python.parent  # ...\plugins\Python
    base_lib = base_dir / "Lib"
    venv_lib = env_dir / "Lib"
    if not base_lib.exists() or (venv_lib / "encodings").exists():
        return  # nothing to do / already self-contained
    print("[*] Making venv self-contained (copying stdlib for CloudCompare)...")
    venv_lib.mkdir(parents=True, exist_ok=True)
    for item in base_lib.iterdir():
        if item.name == "site-packages":
            continue  # keep the venv's own (isolated) site-packages
        dest = venv_lib / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        elif not dest.exists():
            shutil.copy2(item, dest)
    base_dlls = base_dir / "DLLs"
    if base_dlls.exists():
        shutil.copytree(base_dlls, env_dir / "DLLs", dirs_exist_ok=True)


def create_venv(base_python: Path, env_dir: Path, recreate: bool) -> Path:
    """The environment for CloudCompare's Python. One built for another Python
    version cannot be repaired in place (its copy of the standard library and its
    compiled packages belong to that version), so it is removed and built anew."""
    wanted = python_version(base_python)[:2]
    if env_dir.exists():
        built_for = env_python(env_dir)
        if recreate or built_for != wanted:
            if recreate:
                print(f"[*] Removing existing env: {env_dir}")
            else:
                was = "an unknown Python" if built_for is None else f"Python {built_for[0]}.{built_for[1]}"
                print(f"[*] The existing env was built for {was}; CloudCompare now has "
                      f"Python {wanted[0]}.{wanted[1]}. Building it anew: {env_dir}")
            try:
                shutil.rmtree(env_dir)
            except OSError as failure:
                sys.exit(f"[!] Could not remove {env_dir} ({failure}). Close CloudCompare and run the installer again.")
    if not env_dir.exists():
        print(f"[*] Creating isolated venv at: {env_dir}")
        env_dir.parent.mkdir(parents=True, exist_ok=True)
        # No --system-site-packages on purpose: we do NOT want CloudCompare's
        # (possibly stale/mismatched) embedded packages leaking into the env.
        run([str(base_python), "-m", "venv", str(env_dir)])
    else:
        print(f"[*] Reusing existing venv at: {env_dir} (use --recreate to rebuild)")
    make_venv_selfcontained(base_python, env_dir)
    return venv_python(env_dir)


def pip(py: Path, *args: str) -> None:
    run([str(py), "-m", "pip", *args])


def offers_torch(py: Path, build: str) -> bool:
    """Whether a build's index has any torch for this Python. Asked quietly first,
    so that a build that does not exist for it is passed over without a failed install."""
    asked = subprocess.run([str(py), "-m", "pip", "index", "versions", "torch", "--index-url", PYTORCH_INDEX + build],
                           capture_output=True, text=True)
    return asked.returncode == 0 and "Available versions" in asked.stdout


def install_torch(py: Path, gpu_mode: str) -> str:
    """Install torch + torchvision at the versions constraints.txt names for this
    Python, and return the build installed ("cu124", "cpu", ...).

    Only these two wheels come from the PyTorch index (--no-deps); their own
    dependencies are installed from PyPI together with the package's.
    --force-reinstall lets a later run change the build (CPU to CUDA, say): pip
    would otherwise call the installed one good enough.
    """
    cmd = ["install", "--force-reinstall", "--no-deps", "-c", str(CONSTRAINTS), "torch", "torchvision"]
    if sys.platform == "darwin":
        print("[*] Installing torch (macOS: default PyPI wheels, CPU + MPS)...")
        pip(py, *cmd)
        return "default"

    if gpu_mode == "cpu":
        builds = ["cpu"]
    elif gpu_mode == "cuda":                       # asked for: whatever the driver says
        builds = list(CUDA_BUILDS)
    else:
        driver = driver_cuda(nvidia_report())
        if driver is None:
            print("[*] No NVIDIA GPU with a working driver found: torch will run on the CPU.")
        else:
            usable = usable_cuda_builds(driver)
            print(f"[*] The NVIDIA driver supports CUDA up to {driver[0]}.{driver[1]}; "
                  f"torch builds it can run: {', '.join(usable) or 'none'}")
        builds = usable_cuda_builds(driver) + ["cpu"]

    for build in builds:
        if build != "cpu" and not offers_torch(py, build):
            print(f"[*] There is no {build} build of torch for this Python.")
            continue
        print(f"[*] Installing torch ({build} build) ...")
        try:
            pip(py, *cmd, "--index-url", PYTORCH_INDEX + build)
            return build
        except subprocess.CalledProcessError:
            print(f"[*] The {build} build of the torch version validated for this Python could not be installed.")
    sys.exit("[!] torch could not be installed. If pip reported no matching version, constraints.txt "
             "names no torch release that exists for this Python.")


def install_package(py: Path, qt_version: str, source: Path) -> None:
    """Install TreeAIBox itself (window and command line) from `source`, a built
    wheel or the repository folder, with its remaining dependencies and PySide6.

    PySide6 X.Y.Z bundles Qt X.Y.Z, so pinning it to the host's Qt makes the
    plugin's Qt identical to CloudCompare's, which native widgets need to work
    inside CloudCompare's process. torch is already installed and satisfies the
    package's requirement, so pip leaves that build in place.
    """
    print(f"[*] Installing TreeAIBox with PySide6 {qt_version} (CloudCompare's Qt) ...")
    # The package first, whatever is there: pip skips a wheel whose version is already installed.
    pip(py, "install", "--force-reinstall", "--no-deps", str(source))
    pip(py, "install", "-c", str(CONSTRAINTS), f"PySide6=={qt_version}", f"{source}[gui,cli]")


def gpu_usable(py: Path) -> bool:
    """Whether the installed torch can use the GPU."""
    return subprocess.run([str(py), "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def verify(py: Path) -> bool:
    print("\n[*] Verifying the new environment...")
    probe = r"""
import importlib, pkgutil, sys
import treeaibox
ok = True
for m in pkgutil.walk_packages(treeaibox.__path__, "treeaibox."):
    if m.name == "treeaibox.cc_plugin":  # needs pycc, which only exists inside CloudCompare
        continue
    try:
        importlib.import_module(m.name)
        print("  OK  ", m.name)
    except Exception as e:
        ok = False
        print("  FAIL", m.name, "->", type(e).__name__, str(e)[:120])
try:
    import torch
    print("  torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
          "| mps:", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
except Exception:
    pass
try:
    from PySide6 import __version__ as _pv
    from PySide6.QtCore import qVersion
    print("  PySide6", _pv, "| bundled Qt:", qVersion())
except Exception:
    pass
sys.exit(0 if ok else 1)
"""
    return subprocess.run([str(py), "-c", probe]).returncode == 0


def _point_cc_at(env_dir: Path) -> bool:
    """Make CloudCompare use the environment (Windows: the two values its Python
    plugin reads; EnvPath is the env's root folder, written with forward slashes).
    False where this has to be done by hand."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"SOFTWARE\CCCorp\CloudCompare:PythonRuntime.Settings") as key:
            winreg.SetValueEx(key, "EnvType", 0, winreg.REG_SZ, "Local")
            winreg.SetValueEx(key, "EnvPath", 0, winreg.REG_SZ, env_dir.as_posix())
        return True
    except OSError as failure:
        print(f"[!] Could not write CloudCompare's settings: {failure}")
        return False


def _clear_cc_setting_if_ours(env_dir: Path) -> None:
    """Clear CloudCompare's EnvType/EnvPath, but only if it still points at our
    venv (so we don't disturb a different environment the user later selected)."""
    target = str(env_dir)
    if sys.platform.startswith("win"):
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"SOFTWARE\CCCorp\CloudCompare:PythonRuntime.Settings",
                0,
                winreg.KEY_ALL_ACCESS,
            )
            try:
                cur, _ = winreg.QueryValueEx(key, "EnvPath")
            except OSError:
                cur = ""
            if cur and Path(cur) == env_dir:
                for name in ("EnvType", "EnvPath"):
                    try:
                        winreg.DeleteValue(key, name)
                    except OSError:
                        pass
                print("[*] Reset CloudCompare to its embedded Python.")
            else:
                print(f"[*] CloudCompare EnvPath points elsewhere ({cur or 'unset'}); left unchanged.")
            winreg.CloseKey(key)
        except OSError as e:
            print(f"[!] Could not update CloudCompare registry settings: {e}")
    else:
        # macOS/Linux: QSettings is an INI/plist file. We only NOTE it, because
        # the path/format varies; clearing the GUI setting by hand is trivial.
        print("[*] On macOS/Linux, clear the environment via CloudCompare:")
        print('    Plugins -> Python Plugin -> Show Settings -> set type back to "Bundled".')


def uninstall(env_dir: Path) -> None:
    print("=" * 70)
    print(" TreeAIBox uninstaller")
    print("=" * 70)
    if env_dir.exists():
        print(f"[*] Removing environment: {env_dir}")
        shutil.rmtree(env_dir, ignore_errors=True)
    else:
        print(f"[*] No environment found at {env_dir} (nothing to remove).")
    _clear_cc_setting_if_ours(env_dir)
    # Remove the parent TreeAIBox dir only if now empty (keeps any user logs).
    parent = env_dir.parent
    try:
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        pass
    print("\nDone. Restart CloudCompare to apply.")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Install TreeAIBox and its dependencies into an isolated venv.")
    ap.add_argument("--cc-python", help="Path to CloudCompare's embedded python (auto-detected if omitted).")
    ap.add_argument("--base-python", help="Python used to create the venv (defaults to CloudCompare's python so the version matches).")
    ap.add_argument("--env", help="Directory for the virtual environment (default: per-OS user data dir).")
    ap.add_argument("--gpu", choices=["auto", "cuda", "cpu"], default="auto", help="torch build to install (default: auto-detect NVIDIA GPU).")
    ap.add_argument("--qt", default="auto", help="Exact Qt version for PySide6 (e.g. 6.8.3). Default 'auto' matches CloudCompare's bundled Qt.")
    ap.add_argument("--recreate", action="store_true", help="Delete and rebuild the venv from scratch.")
    ap.add_argument("--wheel", help="Install this built TreeAIBox wheel instead of the source in this folder.")
    ap.add_argument("--uninstall", action="store_true", help="Remove the TreeAIBox environment and CloudCompare settings, then exit.")
    ap.add_argument("--no-verify", action="store_true", help="Skip the post-install import check.")
    args = ap.parse_args()

    env_dir = Path(args.env) if args.env else default_env_dir()

    if args.uninstall:
        uninstall(env_dir)
        return

    source = Path(args.wheel) if args.wheel else HERE
    for needed in (CONSTRAINTS, source if args.wheel else HERE / "pyproject.toml"):
        if not needed.exists():
            sys.exit(f"{needed.name} not found ({needed}). Run install.py from a complete copy of the "
                     f"TreeAIBox repository, or give the built package with --wheel.")

    print("=" * 70)
    print(" TreeAIBox installer")
    print("=" * 70)

    cc_python = detect_cc_python(args.cc_python)
    cc_ver = python_version(cc_python)
    print(f"[*] CloudCompare Python : {cc_python}  (v{cc_ver[0]}.{cc_ver[1]}.{cc_ver[2]})")

    base_python = Path(args.base_python) if args.base_python else cc_python
    if args.base_python:
        b = python_version(base_python)
        if b[:2] != cc_ver[:2]:
            print(f"[!] WARNING: base python is {b[0]}.{b[1]} but CloudCompare uses "
                  f"{cc_ver[0]}.{cc_ver[1]}. Compiled wheels must match CloudCompare's "
                  f"minor version or the plugin will fail to import.")

    # Pin PySide6 to CloudCompare's EXACT Qt version (PySide6 tracks Qt exactly).
    if args.qt != "auto":
        qt_ver = args.qt
        print(f"[*] PySide6 / Qt        : {qt_ver}  (forced via --qt)")
    else:
        cc_qt = detect_cc_qt(cc_python)
        if cc_qt:
            qt_ver = cc_qt
            print(f"[*] PySide6 / Qt        : {qt_ver}  (matches CloudCompare)")
        else:
            qt_ver = DEFAULT_QT_VERSION
            print(f"[!] Could not detect CloudCompare's Qt; using fallback {qt_ver}. "
                  f"If the GUI misbehaves, re-run with --qt <X.Y.Z> matching the "
                  f"Qt6Core version in CloudCompare's folder.")
    print(f"[*] Environment dir     : {env_dir}")

    py = create_venv(base_python, env_dir, args.recreate)
    pip(py, "install", "--upgrade", "pip")
    build = install_torch(py, args.gpu)
    install_package(py, qt_ver, source)

    ok = True
    if not args.no_verify:
        ok = verify(py)

    print("\n" + "=" * 70)
    if ok:
        print(" SUCCESS - TreeAIBox installed.")
    else:
        print(" TreeAIBox installed, but some imports FAILED (see above).")
    print("=" * 70)
    built_for = env_python(env_dir) or cc_ver[:2]
    print(f"Python {built_for[0]}.{built_for[1]} | torch build: {build} | PySide6 {qt_ver}")
    update_driver = "TreeAIBox will run on the CPU. Update the NVIDIA driver, then run the installer again."
    if build.startswith("cu") and not gpu_usable(py):
        print(f"[!] torch cannot use the GPU on this computer; {update_driver}")
    elif build == "cpu" and args.gpu == "auto" and nvidia_report():
        print(f"[!] There is an NVIDIA GPU, but no CUDA build of torch could be installed for it (see above); {update_driver}")

    if _point_cc_at(env_dir):
        print("\nCloudCompare is set to use this environment. Restart CloudCompare: TreeAIBox is")
        print('listed in the Python plugin\'s "Plugins" menu; there is no script to register.')
    else:
        print("\nNext step - point CloudCompare at this environment (one time):")
        print("  1. Launch CloudCompare.")
        print("  2. Menu: Plugins -> Python Plugin -> Show Settings.")
        print('  3. Choose "local" and select this folder:')
        print(f"        {env_dir}")
        print("  4. Restart CloudCompare. TreeAIBox is then listed in the Python")
        print('     plugin\'s "Plugins" menu; there is no script to register.')
    print("\nNote: do NOT launch CloudCompare from a shell that has this venv")
    print("      'activated' (CloudCompare issue #2093).")
    print("\nAfter a CloudCompare upgrade, run the installer again: it builds the")
    print("environment anew when CloudCompare's Python version has changed.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
