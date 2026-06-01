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
matching CloudCompare's embedded Python version, and installs all dependencies
there. You then point CloudCompare at it once
(plugins -> Python Plugin -> Show Settings -> "local" -> the env directory).
Because the env lives in user space, it:
  * needs no admin rights,
  * survives CloudCompare reinstalls/upgrades, and
  * only needs to be recreated if CloudCompare's Python *minor* version changes
    (just re-run this script).

The right torch build is chosen automatically:
  * Windows / Linux + NVIDIA GPU -> CUDA wheels (cu121)
  * Windows / Linux, no GPU       -> CPU wheels
  * macOS                         -> default PyPI wheels (CPU + Metal/MPS; CUDA
                                     does not exist on macOS)

Usage
-----
    python install.py                      # auto-detect everything
    python install.py --gpu cpu            # force CPU torch
    python install.py --qt 6.8             # force PyQt6 Qt series (else auto)
    python install.py --cc-python <path>   # point at CloudCompare's python
    python install.py --env <dir>          # choose where the venv is created
    python install.py --recreate           # delete & rebuild the venv
    python install.py --uninstall          # remove the env + CloudCompare setting

PyQt6 is matched to the Qt that CloudCompare ships (same minor series) so the
plugin's web-based GUI renders correctly; the Qt version is auto-detected from
CloudCompare's native Qt library.

Run it with any Python 3 you have; it only orchestrates subprocesses. The venv
itself is built from CloudCompare's embedded Python so the version always
matches.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Validated dependency versions (Python 3.12). Keep in sync with requirements.txt.
TORCH_VERSION = "2.5.1"
TORCHVISION_VERSION = "0.20.1"
TORCHAUDIO_VERSION = "2.5.1"
CUDA_INDEX = "https://download.pytorch.org/whl/cu121"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"

# PyQt6 is installed to match the Qt that CloudCompare itself ships, so the
# plugin's bundled Qt stays on the same minor series as the host and avoids
# QtWebEngine / styling glitches. The series is auto-detected from CloudCompare's
# native Qt library (see detect_cc_qt); this is the fallback when detection fails.
DEFAULT_QT_SERIES = "6.8"

HERE = Path(__file__).resolve().parent
REQUIREMENTS = HERE / "requirements.txt"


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
    that library's version so the plugin's PyQt6 (which ships its own Qt) can be
    pinned to the same minor series and avoid a host-vs-binding Qt skew.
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


def qt_series(version: str) -> str:
    """'6.8.3' -> '6.8' (the minor series we pin PyQt6 to)."""
    parts = version.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else version


def default_env_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "TreeAIBox" / "env"


def has_nvidia_gpu() -> bool:
    if sys.platform == "darwin":
        return False
    return shutil.which("nvidia-smi") is not None and (
        subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    )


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
    if env_dir.exists() and recreate:
        print(f"[*] Removing existing env: {env_dir}")
        shutil.rmtree(env_dir)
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


def install_torch(py: Path, gpu_mode: str) -> None:
    trio = [
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        f"torchaudio=={TORCHAUDIO_VERSION}",
    ]
    if sys.platform == "darwin":
        print("[*] Installing torch (macOS: default PyPI wheels, CPU + MPS)...")
        pip(py, "install", "--upgrade", *trio)
        return
    if gpu_mode == "cuda":
        print("[*] Installing CUDA torch (cu121)...")
        pip(py, "install", "--upgrade", "--index-url", CUDA_INDEX, *trio)
    else:
        print("[*] Installing CPU torch...")
        pip(py, "install", "--upgrade", "--index-url", CPU_INDEX, *trio)


def install_pyqt(py: Path, series: str) -> None:
    """Install PyQt6 + PyQt6-WebEngine constrained to a Qt minor series.

    e.g. series '6.8' -> PyQt6>=6.8,<6.9, which pulls the matching 6.8.x Qt
    runtime (PyQt6-Qt6, PyQt6-WebEngine-Qt6). Pinning the *binding* package by
    series lets pip pick the newest patch whose bundled Qt is still on that
    minor, which is what we want to match CloudCompare's host Qt.
    """
    try:
        major, minor = (int(x) for x in series.split(".")[:2])
        nxt = f"{major}.{minor + 1}"
        spec_qt = f"PyQt6>={series},<{nxt}"
        spec_web = f"PyQt6-WebEngine>={series},<{nxt}"
    except ValueError:
        # Unrecognized series string; fall back to unconstrained.
        spec_qt, spec_web = "PyQt6", "PyQt6-WebEngine"
    print(f"[*] Installing PyQt6 matched to Qt {series}.x ...")
    pip(py, "install", "--upgrade", spec_qt, spec_web)


def verify(py: Path) -> bool:
    print("\n[*] Verifying imports in the new environment...")
    probe = r"""
import importlib, sys
mods = ["numpy","requests","sklearn","skimage","timm","numpy_indexed",
        "numpy_groupies","circle_fit","cut_pursuit_py",
        "PyQt6.QtCore","PyQt6.QtWebEngineWidgets","torch","torchvision"]
ok = True
for m in mods:
    try:
        importlib.import_module(m)
        print("  OK  ", m)
    except Exception as e:
        ok = False
        print("  FAIL", m, "->", type(e).__name__, str(e)[:120])
try:
    import torch
    print("  torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
          "| mps:", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
except Exception:
    pass
try:
    from PyQt6.QtCore import QT_VERSION_STR, PYQT_VERSION_STR
    print("  PyQt6", PYQT_VERSION_STR, "| bundled Qt:", QT_VERSION_STR)
except Exception:
    pass
sys.exit(0 if ok else 1)
"""
    return subprocess.run([str(py), "-c", probe]).returncode == 0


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
    print("Note: the TreeAIBox plugin script registration (if any) is harmless once")
    print("the files are gone; remove it via Python Plugin -> Register a script if desired.")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Install TreeAIBox dependencies into an isolated venv.")
    ap.add_argument("--cc-python", help="Path to CloudCompare's embedded python (auto-detected if omitted).")
    ap.add_argument("--base-python", help="Python used to create the venv (defaults to CloudCompare's python so the version matches).")
    ap.add_argument("--env", help="Directory for the virtual environment (default: per-OS user data dir).")
    ap.add_argument("--gpu", choices=["auto", "cuda", "cpu"], default="auto", help="torch build to install (default: auto-detect NVIDIA GPU).")
    ap.add_argument("--qt", default="auto", help="Qt minor series for PyQt6 (e.g. 6.8). Default 'auto' matches CloudCompare's bundled Qt.")
    ap.add_argument("--recreate", action="store_true", help="Delete and rebuild the venv from scratch.")
    ap.add_argument("--uninstall", action="store_true", help="Remove the TreeAIBox environment and CloudCompare settings, then exit.")
    ap.add_argument("--no-verify", action="store_true", help="Skip the post-install import check.")
    args = ap.parse_args()

    env_dir = Path(args.env) if args.env else default_env_dir()

    if args.uninstall:
        uninstall(env_dir)
        return

    if not REQUIREMENTS.exists():
        sys.exit(f"requirements.txt not found next to install.py ({REQUIREMENTS})")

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

    # torch only ships wheels for a window of Python versions; warn if outside it.
    if cc_ver[:2] not in {(3, 9), (3, 10), (3, 11), (3, 12)} and sys.platform != "darwin":
        print(f"[!] WARNING: torch {TORCH_VERSION} may not provide wheels for Python "
              f"{cc_ver[0]}.{cc_ver[1]}. If install fails, bump TORCH_VERSION at the top "
              f"of this script to a release that supports {cc_ver[0]}.{cc_ver[1]}.")

    gpu_mode = args.gpu
    if gpu_mode == "auto":
        gpu_mode = "cuda" if has_nvidia_gpu() else "cpu"
    print(f"[*] torch build         : {'CUDA (cu121)' if gpu_mode == 'cuda' and sys.platform != 'darwin' else 'default/CPU+MPS' if sys.platform == 'darwin' else 'CPU'}")

    # Match PyQt6 to CloudCompare's bundled Qt minor series.
    if args.qt != "auto":
        qt_ser = qt_series(args.qt)
        print(f"[*] Qt series (PyQt6)   : {qt_ser}.x  (forced via --qt)")
    else:
        cc_qt = detect_cc_qt(cc_python)
        if cc_qt:
            qt_ser = qt_series(cc_qt)
            print(f"[*] Qt series (PyQt6)   : {qt_ser}.x  (matches CloudCompare Qt {cc_qt})")
        else:
            qt_ser = DEFAULT_QT_SERIES
            print(f"[!] Could not detect CloudCompare's Qt; using fallback {qt_ser}.x. "
                  f"If the GUI misbehaves, re-run with --qt <series> (check Qt6Core "
                  f"version in CloudCompare's folder).")
    print(f"[*] Environment dir     : {env_dir}")

    py = create_venv(base_python, env_dir, args.recreate)
    pip(py, "install", "--upgrade", "pip")
    install_torch(py, gpu_mode)
    install_pyqt(py, qt_ser)
    print("[*] Installing remaining dependencies from requirements.txt...")
    pip(py, "install", "-r", str(REQUIREMENTS))

    ok = True
    if not args.no_verify:
        ok = verify(py)

    print("\n" + "=" * 70)
    if ok:
        print(" SUCCESS - dependencies installed.")
    else:
        print(" Dependencies installed, but some imports FAILED (see above).")
    print("=" * 70)
    print("\nNext step - point CloudCompare at this environment (one time):")
    print("  1. Launch CloudCompare.")
    print("  2. Menu: Plugins -> Python Plugin -> Show Settings.")
    print('  3. Choose "local" and select this folder:')
    print(f"        {env_dir}")
    print("  4. Restart CloudCompare.")
    print("\nNote: do NOT launch CloudCompare from a shell that has this venv")
    print("      'activated' (CloudCompare issue #2093). Just point it via the")
    print("      settings dialog above.")
    print("\nAfter a CloudCompare upgrade: only re-run this script if CloudCompare's")
    print("Python *minor* version changed (this script prints it above).")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
