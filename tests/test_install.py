"""The installer's decisions: which Python an environment was built for, what the
NVIDIA driver supports, and which builds of torch that leaves."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "install.py"
if not SCRIPT.is_file():
    pytest.skip("install.py is not part of an installed package", allow_module_level=True)
spec = importlib.util.spec_from_file_location("treeaibox_install", SCRIPT)
install = importlib.util.module_from_spec(spec)
spec.loader.exec_module(install)

REPORT = """Wed Dec  3 02:00:00 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 560.94                 Driver Version: 560.94         CUDA Version: 12.6     |
|-----------------------------------------+------------------------+----------------------+
"""


def test_the_driver_cuda_version_is_read_from_the_nvidia_report():
    assert install.driver_cuda(REPORT) == (12, 6)
    assert install.driver_cuda("") is None                       # no NVIDIA GPU, or no driver
    assert install.driver_cuda("NVIDIA-SMI has failed") is None


@pytest.mark.parametrize("driver, builds", [
    ((12, 6), ["cu121", "cu124"]),
    ((12, 4), ["cu121", "cu124"]),
    ((12, 2), ["cu121"]),            # too old for the CUDA 12.4 libraries
    ((11, 8), []),
    (None, []),
])
def test_only_builds_the_driver_can_run_are_offered(driver, builds):
    assert install.usable_cuda_builds(driver) == builds


def test_the_python_of_an_environment_is_read_from_its_config(tmp_path):
    assert install.env_python(tmp_path) is None                  # not an environment
    (tmp_path / "pyvenv.cfg").write_text("home = C:\\somewhere\ninclude-system-site-packages = false\nversion = 3.12.12\n")
    assert install.env_python(tmp_path) == (3, 12)


def test_an_environment_built_for_another_python_is_built_anew(tmp_path, monkeypatch, capsys):
    env = tmp_path / "env"
    env.mkdir()
    (env / "pyvenv.cfg").write_text("version = 3.12.12\n")
    (env / "left_over.txt").write_text("from the old Python")
    made = []
    monkeypatch.setattr(install, "python_version", lambda py: (3, 13, 14))
    monkeypatch.setattr(install, "run", lambda cmd: (made.append(cmd), env.mkdir()))
    monkeypatch.setattr(install, "make_venv_selfcontained", lambda base, target: None)
    install.create_venv(Path("python"), env, recreate=False)
    assert made and not (env / "left_over.txt").exists()
    assert "built for Python 3.12" in capsys.readouterr().out


def test_an_environment_of_the_same_python_is_kept(tmp_path, monkeypatch):
    env = tmp_path / "env"
    env.mkdir()
    (env / "pyvenv.cfg").write_text("version = 3.13.2\n")
    monkeypatch.setattr(install, "python_version", lambda py: (3, 13, 14))
    monkeypatch.setattr(install, "run", lambda cmd: pytest.fail("the environment was built again"))
    monkeypatch.setattr(install, "make_venv_selfcontained", lambda base, target: None)
    install.create_venv(Path("python"), env, recreate=False)
    assert (env / "pyvenv.cfg").is_file()


def test_constraints_name_a_torch_for_every_python():
    """Each of torch, torchvision and numpy is pinned once below Python 3.13 and once from it on."""
    lines = [line.split("#")[0].strip() for line in (SCRIPT.parent / "constraints.txt").read_text().splitlines()]
    for name in ("torch", "torchvision", "numpy"):
        markers = sorted(line.split(";")[1].strip() for line in lines if line.startswith(name + "=="))
        assert markers == ['python_version < "3.13"', 'python_version >= "3.13"'], name
