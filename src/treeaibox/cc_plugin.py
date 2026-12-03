"""CloudCompare entry point (entry-point group "cloudcompare.plugins").

CloudCompare imports this module on a background thread while it starts, so it
must stay light: no torch, no Qt widgets. The window and its dependencies are
loaded the first time the menu action is clicked.
"""
import os

import pycc

_ICON = os.path.join(os.path.dirname(os.path.realpath(__file__)), "img", "treeaibox_logo.png")


def _open_window():
    from .gui import launch

    launch()


class TreeAIBox(pycc.PythonPluginInterface):
    def __init__(self):
        pycc.PythonPluginInterface.__init__(self)

    def getIcon(self):
        return _ICON

    def getActions(self):
        return [pycc.Action(name="TreeAIBox", target=_open_window, icon=_ICON)]
