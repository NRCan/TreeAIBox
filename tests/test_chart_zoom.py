"""The network diagram of the TreeisoNet page zooms: mouse wheel and corner buttons."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent


@pytest.fixture(scope="module")
def chart():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from treeaibox import gui
    widget = gui.SelectableSvgChart(os.path.join(os.path.dirname(gui.__file__), "dl_visualization_qt.svg"))
    widget.resize(520, 540)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def turn_wheel(chart, notches, at=QPoint(260, 270)):
    viewport = chart._view.viewport()
    event = QWheelEvent(QPointF(at), QPointF(viewport.mapToGlobal(at)), QPoint(0, 0), QPoint(0, int(120 * notches)),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(viewport, event)
    QtWidgets.QApplication.processEvents()


def test_starts_fitted(chart):
    assert chart.zoom() == 1.0
    assert chart._zoom_in.isEnabled() and not chart._zoom_out.isEnabled() and not chart._zoom_fit.isEnabled()


def test_wheel_zooms_about_the_pointer(chart):
    chart.fit()
    fitted = chart._view.transform().m11()
    for _ in range(6):
        turn_wheel(chart, 1)
    assert chart.zoom() == pytest.approx(chart.ZOOM_STEP ** 6)
    assert chart._view.transform().m11() == pytest.approx(fitted * chart.ZOOM_STEP ** 6)
    at = QPoint(200, 300)
    before = chart._view.mapToScene(at)
    turn_wheel(chart, 1, at)
    after = chart._view.mapToScene(at)
    assert abs(after.x() - before.x()) < 2 and abs(after.y() - before.y()) < 2       # the place under the pointer stays put


def test_zoom_stays_between_fitted_and_the_limit(chart):
    for _ in range(60):
        turn_wheel(chart, 1)
    assert chart.zoom() == chart.ZOOM_MAX and not chart._zoom_in.isEnabled()
    for _ in range(120):
        turn_wheel(chart, -1)
    assert chart.zoom() == 1.0 and not chart._zoom_out.isEnabled()


def test_buttons(chart):
    chart.fit()
    chart._zoom_in.click()
    chart._zoom_in.click()
    assert chart.zoom() == pytest.approx(chart.ZOOM_STEP ** 2)
    chart._zoom_out.click()
    assert chart.zoom() == pytest.approx(chart.ZOOM_STEP)
    chart._zoom_fit.click()
    assert chart.zoom() == 1.0


def test_resizing_keeps_the_zoom(chart):
    chart.fit()
    for _ in range(4):
        turn_wheel(chart, 1)
    zoom = chart.zoom()
    chart.resize(700, 640)
    QtWidgets.QApplication.processEvents()
    assert chart.zoom() == zoom
    chart.fit()
    chart.resize(520, 540)
    QtWidgets.QApplication.processEvents()
