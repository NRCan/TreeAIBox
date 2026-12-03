"""Checks that the installed package is complete: every file the code reads is
shipped, every module imports, and CloudCompare can find the plugin."""
import importlib
import json
import pkgutil
import re
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

import treeaibox

PKG = Path(treeaibox.__file__).parent
MODELS = json.loads((PKG / "model_zoo.json").read_text())
MODULES = [m.name for m in pkgutil.walk_packages(treeaibox.__path__, "treeaibox.")]

# A stand-in for CloudCompare's own module, which only exists inside CloudCompare.
PYCC_STUB = (
    "import sys, types;"
    "pycc = types.ModuleType('pycc');"
    "pycc.PythonPluginInterface = type('PythonPluginInterface', (), {'__init__': lambda self: None});"
    "pycc.Action = lambda **kw: kw;"
    "sys.modules['pycc'] = pycc;"
)


def test_model_list_is_shipped():
    assert MODELS


@pytest.mark.parametrize("name", MODELS)
def test_every_listed_model_has_its_config(name):
    folder = "treeisonet" if name.startswith("treeisonet_") else "filter"
    assert (PKG / folder / f"{name}.json").is_file()


def test_images_named_by_the_gui_are_shipped():
    source = (PKG / "gui.py").read_text(encoding="utf-8")
    names = re.findall(r'_img\(f?"([^"]+)"', source)
    assert names
    for name in names:
        pattern = re.sub(r"\{.*", "*", name)  # f-string names: match the family
        assert list((PKG / "img").glob(pattern)), name
    assert (PKG / "dl_visualization_qt.svg").is_file()


@pytest.mark.parametrize("name", [m for m in MODULES if m != "treeaibox.cc_plugin"])
def test_module_imports(name):
    if name == "treeaibox.gui":
        pytest.importorskip("PySide6")
    importlib.import_module(name)


def test_cloudcompare_finds_the_plugin():
    (entry,) = [e for e in entry_points(group="cloudcompare.plugins") if e.name == "TreeAIBox"]
    assert entry.value == "treeaibox.cc_plugin:TreeAIBox"


def test_plugin_start_up_is_light():
    """CloudCompare loads the plugin class while it starts; that must not pull
    in torch or Qt, and the action must carry an icon that exists."""
    code = PYCC_STUB + (
        "import os;"
        "from treeaibox.cc_plugin import TreeAIBox;"
        "(action,) = TreeAIBox().getActions();"
        "assert action['name'] == 'TreeAIBox' and callable(action['target']);"
        "assert os.path.isfile(action['icon']), action['icon'];"
        "heavy = [m for m in ('torch', 'PySide6') if m in sys.modules];"
        "assert not heavy, heavy"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
