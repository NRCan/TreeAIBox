import sys
import os
from functools import partial
from pathlib import Path
import numpy as np
import torch

from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtCore import QUrl, QObject, Slot, Signal, QByteArray, QThread, QEventLoop
from PySide6.QtGui import QDesktopServices, QClipboard
from PySide6.QtWidgets import QMessageBox

from . import sam3d, steps, storage

# Uses PySide6 (not PyQt6) because its bundled Qt tracks the exact version
# CloudCompare ships. The UI is built from native QtWidgets (no QtWebEngine):
# an embedded web view cannot render inside CloudCompare's process, so the GUI
# is reproduced with native widgets that use CloudCompare's own Qt.

# Import PyCC if available
try:
    import pycc
    import cccorelib

    CC = pycc.GetInstance()
    PYCC_AVAILABLE = True
except ImportError:
    PYCC_AVAILABLE = False
    print("Warning: PyCC not available. Some functionality will be limited.")


# Runs a time-consuming task in a background thread
class Worker(QThread):
    done = Signal(bool, object)  # (success, result); QThread.finished still means "the thread has ended"
    errorOccurred = Signal(str)

    def __init__(self, task_function, *args, **kwargs):
        super().__init__()
        self.task_function = task_function
        self.args = args
        self.kwargs = kwargs
        self.result = None

    def run(self):
        try:
            self.result = self.task_function(*self.args, **self.kwargs)
            self.done.emit(True, self.result)
        except Exception as e:
            self.errorOccurred.emit(str(e))
            self.done.emit(False, None)

    def run_until_finished(self):
        """Start the task and return once its thread has ended.

        Inside CloudCompare the main thread keeps Python's interpreter lock
        whenever it is idle, so a Python thread only advances in the moments the
        main thread happens to be running Python code: a task that needs a second
        on its own then never finishes. An event loop run from Python gives the
        lock up for as long as it runs, and the windows stay responsive meanwhile.
        """
        loop = QEventLoop()
        self.finished.connect(loop.quit)
        self.start()
        loop.exec()

class WebInterface(QObject):
    # Signals for communication with JS
    progressUpdated = Signal(int)
    showNotification = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Initialize paths
        self.model_local_path = self.get_model_storage_dir()
        self.log_local_path = self.get_log_storage_dir()

        # Check CUDA availability
        self.is_cuda_available = torch.cuda.is_available()

        # Workers that are running right now
        self.workers = []

    def run_worker(self, worker):
        """Run a worker to completion. While it runs it is listed in
        self.workers, so that closing the window can stop it."""
        self.workers.append(worker)
        worker.run_until_finished()
        self.workers.remove(worker)

    def cleanup(self):
        """Stop the workers that are still running"""
        for worker in self.workers:
            if worker.isRunning():
                worker.terminate()
                worker.wait(3000)
    
    def __del__(self):
        """Destructor to ensure cleanup"""
        self.cleanup()

    def get_model_storage_dir(self):
        """Create and return the model storage directory path"""
        return str(storage.models_dir())

    def get_log_storage_dir(self):
        """Create and return the log storage directory path"""
        if os.name == 'nt':  # Windows
            appdata_dir = Path(os.getenv('LOCALAPPDATA'))
        else:  # macOS, Linux, etc.
            appdata_dir = Path.home() / '.local' / 'share'

        log_dir = appdata_dir / 'CloudCompare' / 'TreeAIBox' / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        return str(log_dir)

    def checkSelection(self):
        if not PYCC_AVAILABLE:
            self.showNotification.emit("CloudCompare API not available", "error")
            return False
        if not CC.haveSelection():
            self.showNotification.emit("Please select at least one point cloud to proceed", "warning")
            return False
        return True

    def checkModelExistence(self,model_path,model_name):
        if not os.path.exists(model_path):
            self.showNotification.emit(f"Model file not found: {model_name}. Please download it first.", "error")
            return False
        return True

    def checkPointCloudType(self,name):
        """True, with a notice, when the selected entity is not a point cloud"""
        if name!= 'ccPointCloud':
            self.showNotification.emit("Please select a point cloud, not other data types", "warning")
            return True
        return False



    @Slot(result=bool)
    def isCudaAvailable(self):
        """Return True if CUDA is available"""
        return self.is_cuda_available

    @Slot(str, result=bool)
    def openExternalLink(self, url):
        """Open a URL in the system's default browser"""
        try:
            QDesktopServices.openUrl(QUrl(url))
            return True
        except Exception as e:
            self.showNotification.emit(f"Failed to open link: {str(e)}", "error")
            return False
    @Slot(str, result=bool)
    def downloadModel(self, model_name):
        """Download a model file from the server to local storage in a non-blocking way"""

        worker = Worker(storage.download, model_name, self.model_local_path, self.progressUpdated.emit)
        worker.done.connect(lambda success, result:self._handle_download_result(success, result, model_name))
        worker.errorOccurred.connect(lambda error:self.showNotification.emit(f"Error downloading model: {error}", "error"))

        self.run_worker(worker)
        return True

    def _handle_download_result(self, success, result, model_name):
        """Handle the results from the worker thread for model download"""
        if success and result:
            self.showNotification.emit(f"Model {model_name} downloaded successfully.", "success")
        else:
            self.showNotification.emit(f"Failed to download model: {model_name}", "error")

    @Slot(str)
    def openDirectory(self, dir_type):
        """Open the model or log directory in file explorer"""
        if dir_type == "model":
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.model_local_path))
        elif dir_type == "log":
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.log_local_path))

    def confirmCloudSize(self, pcd, block_extent):
        """Ask before a run over more than 600 blocks; False if the user declines."""
        block_sz = np.prod(np.floor((np.max(pcd[:, :2], axis=0) - np.min(pcd[:, :2], axis=0)) / block_extent[:2]).astype(np.int32))
        if block_sz <= 600:
            return True
        response = QMessageBox.question(None, "Confirmation Required", f"The point cloud is quite large — ({int(block_sz)} blocks) at the current voxel resolution — and may take a long time to process. Do you want to continue?",
                                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if response != QMessageBox.StandardButton.Yes:
            self.showNotification.emit("Operation cancelled by user", "info")
            return False
        return True

    def showField(self, pc, name, values):
        """Store per-point values as scalar field `name` of the cloud and display it."""
        index = pc.getScalarFieldIndexByName(name)
        if index < 0:
            index = pc.addScalarField(name)
        pc.getScalarField(index).asArray()[:] = values
        pc.getScalarField(index).computeMinAndMax()  # must be called before the scalar field is updated in CC
        pc.setCurrentDisplayedScalarField(index)
        pc.showSF(True)
        CC.redrawAll()
        CC.updateUI()

    def addChildCloud(self, pc, suffix, points, point_size=None):
        """Add points to the cloud as its child cloud `<cloud><suffix>`."""
        child = pycc.ccPointCloud(f"{pc.getName()}{suffix}")
        for point in points:
            child.addPoint(cccorelib.CCVector3(point[0], point[1], point[2]))
        if point_size:
            child.setPointSize(point_size)
        pc.addChild(child)
        CC.addToDB(child)
        CC.redrawAll()
        CC.updateUI()

    def treeLocations(self, pc):
        """The cloud's tree locations: its latest child cloud with "_loc" in the name
        (TreeLoc names its result `<cloud>_loc`), or None if it has none."""
        children = [pc.getChild(i) for i in range(pc.getChildrenNumber())]
        found = [c for c in children if type(c).__name__ == 'ccPointCloud' and "_loc" in c.getName()]
        return np.array(found[-1].points()) if found else None

    def showBranches(self, pc, branches, obj_path):
        """Add the centre lines of the stem and branches as polylines, and load the tree's mesh."""
        wrapper = pycc.ccHObject(f"{pc.getName()}_branch_medial")
        for i, branch in enumerate(branches):
            medial = pycc.ccPointCloud(f"{pc.getName()}_branch_medial")
            for node in branch:
                medial.addPoint(cccorelib.CCVector3(node[0], node[1], node[2]))
            polyline = pycc.ccPolyline(medial)
            polyline.setClosed(False)
            polyline.addPointIndex(0, medial.size())
            polyline.setName("Stem" if i == 0 else f"Branch_{i}")
            wrapper.addChild(polyline)
            CC.addToDB(polyline)        # hands the polyline over to CloudCompare; without it CloudCompare crashes
        CC.addToDB(wrapper)

        params = pycc.FileIOFilter.LoadParameters()
        params.parentWidget = CC.getMainWindow()
        CC.loadFile(obj_path, params)

    def runStep(self, title, prepare):
        """Run a step of `steps` on each selected cloud and put what it returns into CloudCompare.

        prepare(pc) is called here, on the main thread, and returns the step as a
        function of (cloud, progress), which then runs in a worker; a false value
        cancels. Everything the step reads from CloudCompare is collected before
        the worker starts.
        """
        if not self.checkSelection():
            return False

        try:
            for pc in CC.getSelectedEntities():
                if self.checkPointCloudType(type(pc).__name__):
                    return False
                step = prepare(pc)
                if not step:
                    return False

                fields = {}
                for name in steps.INPUT_FIELDS:
                    index = pc.getScalarFieldIndexByName(name)
                    if index >= 0:
                        fields[name] = np.array(pc.getScalarField(index).asArray())
                cloud = steps.Cloud(pc.points(), fields.get, self.treeLocations(pc))

                self.progressUpdated.emit(5)
                worker = Worker(step, cloud, progress=self.progressUpdated.emit)
                worker.done.connect(lambda success, result, pc=pc: self._handle_step_result(success, result, pc, title))
                worker.errorOccurred.connect(lambda error: self.showNotification.emit(f"Error in {title} processing: {error}", "error"))
                self.run_worker(worker)
            return True

        except Exception as e:
            self.showNotification.emit(f"Error in {title} processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    def _handle_step_result(self, success, result, pc, title):
        """Put what a step returned into CloudCompare: scalar fields, child clouds, polylines"""
        if not success or result is None:
            self.progressUpdated.emit(0)
            return

        try:
            for name, values in result.get("fields", {}).items():
                self.showField(pc, name, values)
            if "locations" in result:
                self.addChildCloud(pc, "_loc", result["locations"], point_size=16)
            if "dtm" in result:
                self.addChildCloud(pc, "_dtm", result["dtm"])
            if "branches" in result:
                self.showBranches(pc, result["branches"], result["files"][0])

            self.progressUpdated.emit(100)
            notice = f"{title} processing completed for {pc.getName()}"
            if "locations" in result:
                notice += f": {len(result['locations'])} tree locations"
            if "files" in result:
                notice += ". Please open the output folder."
            self.showNotification.emit(notice, "success")

        except Exception as e:
            self.showNotification.emit(f"Error updating results: {str(e)}", "error")
            self.progressUpdated.emit(0)

    @Slot(str, bool, result=bool)
    def applyModel(self, model_name, use_gpu, **settings):
        """Run a model on the selected point cloud(s). `settings` are the ones the
        SegFormer TreeLoc and TreeOff models read (see steps.run_model)."""
        if not model_name:
            self.showNotification.emit("No model selected", "error")
            return False
        if not self.checkModelExistence(os.path.join(self.model_local_path, f"{model_name}.pth"), model_name):
            return False
        task = steps.describe(model_name)[0]

        def prepare(pc):
            pcd = pc.points()
            if task == "treeloc" and len(pcd) < 10000:
                response = QMessageBox.question(None, "Confirmation Required", f"The point cloud has only {len(pcd)}. Make sure you select the correct point cloud(s). Do you want to continue?",
                                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                if response != QMessageBox.StandardButton.Yes:
                    self.showNotification.emit("Operation cancelled by user", "info")
                    return None
            if not self.confirmCloudSize(pcd, steps.block_extent(model_name)):
                return None
            return partial(steps.run_model, name=model_name, weights_dir=self.model_local_path,
                           device=torch.device("cuda" if use_gpu else "cpu"), **settings)

        return self.runStep(task, prepare)

    @Slot(float, float, float, float, result=bool)
    def postRefineTreeLoc(self, conf_thresh, min_rad, max_gap, nms_thresh):
        return self.runStep("TreeLoc", lambda pc: partial(steps.tree_tops, confidence=conf_thresh, min_radius=min_rad,
                                                         max_gap=max_gap, nms=nms_thresh))

    @Slot(float, int, result=bool)
    def applyNoiseClean(self, max_gap=3.0, min_pts=100):
        return self.runStep("Small-cluster removal", lambda pc: partial(steps.clean, max_gap=max_gap, min_points=min_pts))

    @Slot(bool, float, float, float, result=bool)
    def createDTM(self, tileEnable, tileSize, bufferSize, resolution):
        return self.runStep("DTM", lambda pc: partial(steps.dtm, resolution=resolution,
                                                     tile_size=tileSize if tileEnable else None, buffer_size=bufferSize))

    @Slot(float, float, result=bool)
    def stemClusterSP(self, resolution=0.06, max_gap=0.3):
        return self.runStep("stemClusterSP", lambda pc: partial(steps.stem_cluster, resolution=resolution, max_gap=max_gap))

    @Slot(float, int, float, float, result=bool)
    def crownClusterSP(self, resolution=0.06, K=5, reg_strength=1.0, max_gap=0.3):
        return self.runStep("crownClusterSP", lambda pc: partial(steps.crown_cluster, resolution=resolution, k=K,
                                                                strength=reg_strength, max_gap=max_gap))

    @Slot(float, result=bool)
    def treeStat(self, dtm_resolution):
        def prepare(pc):
            shift = pc.getGlobalShift()
            return partial(steps.tree_stat, outpath=os.path.join(self.log_local_path, f"{pc.getName()}_treestat.csv"),
                           origin=np.array([-shift.x, -shift.y, -shift.z]), dtm_resolution=dtm_resolution)

        return self.runStep("TreeStat", prepare)

    @Slot(int, float, int, float, result=bool)
    def applyQSMInitSegmentation(self, stem_k, stem_strength, branch_k, branch_strength):
        return self.runStep("Initial segmentation", lambda pc: partial(
            steps.qsm_segments, stem_k=stem_k, stem_strength=stem_strength, branch_k=branch_k, branch_strength=branch_strength))

    @Slot(float, float, result=bool)
    def applyQSM(self, gap_connectivity, max_gap):
        return self.runStep("QSM", lambda pc: partial(
            steps.qsm, obj_path=os.path.join(self.log_local_path, f"{pc.getName()}_woodobj.obj"),
            xml_path=os.path.join(self.log_local_path, f"{pc.getName()}_wood.xml"),
            gap_connectivity=gap_connectivity, max_gap=max_gap))

    @Slot(str, result=bool)
    def copyToClipboard(self, text):
        """Copy text to clipboard"""
        try:
            clipboard = QApplication.clipboard()
            clipboard.setText(text)
            self.showNotification.emit("Text copied to clipboard", "success")
            return True
        except Exception as e:
            self.showNotification.emit(f"Failed to copy text: {str(e)}", "error")
            return False



# ===========================================================================
# Native QtWidgets UI
# ---------------------------------------------------------------------------
# CloudCompare's PythonRuntime loads its own Qt at startup, which makes an
# embedded QtWebEngine view fail/crash in-process (no shared GL context, and the
# host Qt forces all bindings onto its version). The UI below uses ONLY native
# widgets on CloudCompare's own Qt, calling the same WebInterface backend slots
# directly (no QWebChannel). It reproduces treeaibox_ui.html as Qt widgets.
# ===========================================================================

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QTabWidget, QGroupBox,
    QLabel, QPushButton, QComboBox, QCheckBox, QRadioButton, QButtonGroup,
    QDoubleSpinBox, QSpinBox, QProgressBar, QSizePolicy, QScrollArea, QFrame,
    QSplitter, QToolButton,
)
from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QPixmap


class SelectableSvgChart(QWidget):
    """Render an SVG as a true vector chart whose TEXT is selectable, and that zooms.

    QSvgWidget draws everything (including text) as flat graphics, so text cannot
    be selected. Instead we put the SVG's shapes on a QGraphicsScene as the
    background, and add each <text> element as a real selectable QGraphicsTextItem
    on top.

    The chart starts fitted to its panel, keeping aspect ratio. The mouse wheel
    zooms about the pointer; the buttons in the corner zoom about the middle of
    the panel and bring back the fitted view. Zoomed in, the scroll bars move
    the chart. Being vector graphics, it stays sharp at any zoom.
    """

    ZOOM_STEP = 1.25     # one wheel notch, or one press of a button
    ZOOM_MAX = 16.0      # times the fitted size

    def __init__(self, svg_path, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import (QGraphicsScene, QGraphicsView,
                                       QGraphicsTextItem)
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtGui import QFont, QColor, QPainter
        import re as _re

        self._view = QGraphicsView(self)
        self._view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._view.setStyleSheet("background: white; border: none;")
        self._scene = QGraphicsScene(self)
        self._view.setScene(self._scene)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._view)

        self._zoom = 1.0                                    # 1 = fitted to the panel
        self._view.viewport().installEventFilter(self)      # the wheel zooms instead of scrolling
        self._buttons = QWidget(self)                       # floats over the chart's corner
        row = QHBoxLayout(self._buttons)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        self._zoom_in = self._corner_button("+", "Zoom in (or turn the mouse wheel)", lambda: self.zoomBy(self.ZOOM_STEP))
        self._zoom_out = self._corner_button("\u2212", "Zoom out (or turn the mouse wheel)", lambda: self.zoomBy(1 / self.ZOOM_STEP))
        self._zoom_fit = self._corner_button("Fit", "Show the whole diagram", self.fit)
        for button in (self._zoom_in, self._zoom_out):
            button.setAutoRepeat(True)                      # keep it pressed to keep zooming
        self._buttons.setStyleSheet(
            "QToolButton { background: white; color: #333; border: 1px solid #bbb;"
            " border-radius: 3px; min-width: 26px; min-height: 24px; font-size: 14px; font-weight: bold; }"
            "QToolButton:hover { background: #e8f0fe; border-color: #4a86e8; }"
            "QToolButton:pressed { background: #d2e3fc; }"
            "QToolButton:disabled { background: #f4f4f4; color: #bbb; border-color: #ddd; }")
        self._buttons.adjustSize()
        self._buttons.raise_()

        svg = open(svg_path, encoding="utf-8").read()

        # viewBox gives the scene size.
        vb = _re.search(r'viewBox="([\d.\s]+)"', svg)
        if vb:
            _x, _y, vw, vh = (float(n) for n in vb.group(1).split())
        else:
            vw, vh = 950.0, 1350.0
        self._scene.setSceneRect(0, 0, vw, vh)

        # Background = the FULL SVG (including its <text>), so the visible text is
        # rendered by the SVG engine at the size the diagram was designed for and
        # fits its boxes exactly. We overlay a TRANSPARENT, correctly-sized text
        # layer on top purely to make the text selectable (no visual duplication).
        from PySide6.QtSvgWidgets import QGraphicsSvgItem
        self._bg_renderer = QSvgRenderer(bytearray(svg, "utf-8"))
        bg = QGraphicsSvgItem()
        bg.setSharedRenderer(self._bg_renderer)
        bg.setZValue(-1)            # keep below the selectable text overlay
        bg.setAcceptedMouseButtons(Qt.MouseButton.NoButton)  # don't swallow clicks
        self._scene.addItem(bg)

        for tm in _re.finditer(r"<text\b([^>]*)>(.*?)</text>", svg, _re.S):
            attrs, content = tm.group(1), _re.sub(r"<[^>]+>", "", tm.group(2)).strip()
            if not content:
                continue
            def a(name, default=None):
                m = _re.search(r'%s="([^"]*)"' % name, attrs)
                return m.group(1) if m else default
            x = float(a("x", "0")); y = float(a("y", "0"))
            anchor = a("text-anchor", "start")
            size = float((a("font-size", "14") or "14").replace("px", ""))
            weight = a("font-weight", "")
            style = a("font-style", "")

            item = QGraphicsTextItem(content)
            f = QFont("Arial")
            f.setPixelSize(int(round(size)))  # SVG sizes are pixels, not points
            f.setBold(weight == "bold")
            f.setItalic(style == "italic")
            item.setFont(f)
            # Transparent glyphs: invisible, so the visible text is the SVG's own
            # (perfectly fitted); this layer only carries the selection.
            item.setDefaultTextColor(QColor(0, 0, 0, 0))
            item.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            item.setZValue(1)       # above the SVG background so it receives clicks
            br = item.boundingRect()
            tx = x
            if anchor == "middle":
                tx = x - br.width() / 2.0
            elif anchor == "end":
                tx = x - br.width()
            item.setPos(tx, y - size)
            self._scene.addItem(item)

        self._show_zoom()

    def _corner_button(self, text, tip, slot):
        button = QToolButton(self._buttons)
        button.setText(text)
        button.setToolTip(tip)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(slot)
        self._buttons.layout().addWidget(button)
        return button

    def zoom(self):
        """How much larger than the fitted view the chart is shown (1 = fitted)."""
        return self._zoom

    def zoomBy(self, factor, at=None):
        """Zoom by `factor`, about the viewport position `at` (the middle of the panel if not given).
        The zoom stays between the fitted view and ZOOM_MAX times it."""
        from PySide6.QtWidgets import QGraphicsView
        target = min(max(self._zoom * factor, 1.0), self.ZOOM_MAX)
        if abs(target - self._zoom) < 1e-9:
            return
        if target <= 1.0:
            self.fit()
            return
        view = self._view
        at = view.viewport().rect().center() if at is None else at
        before = view.mapToScene(at)
        view.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        view.scale(target / self._zoom, target / self._zoom)
        moved = view.mapToScene(at) - before                 # keep the place under `at` where it was
        view.translate(moved.x(), moved.y())
        self._zoom = target
        self._show_zoom()

    def fit(self):
        """Show the whole chart again."""
        self._zoom = 1.0
        self._view.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._show_zoom()

    def _show_zoom(self):
        self._zoom_out.setEnabled(self._zoom > 1.0)
        self._zoom_fit.setEnabled(self._zoom > 1.0)
        self._zoom_in.setEnabled(self._zoom < self.ZOOM_MAX)
        self._place_buttons()

    def _place_buttons(self):
        bar = self._view.verticalScrollBar()
        beside = bar.width() if bar.isVisible() else 0     # not on top of the scroll bar
        self._buttons.move(max(self.width() - self._buttons.width() - 8 - beside, 0), 8)

    def _refit(self):
        """The panel changed size: fit again, keeping the zoom and the place looked at."""
        view = self._view
        looked_at = view.mapToScene(view.viewport().rect().center())
        view.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        if self._zoom > 1.0:
            view.scale(self._zoom, self._zoom)
            view.centerOn(looked_at)
        self._place_buttons()

    def eventFilter(self, watched, event):
        if watched is self._view.viewport() and event.type() == QEvent.Type.Wheel:
            notches = event.angleDelta().y() / 120.0
            if notches:
                self.zoomBy(self.ZOOM_STEP ** notches, event.position().toPoint())
            return True                                      # the wheel zooms the chart; it does not scroll it
        return super().eventFilter(watched, event)

    def resizeEvent(self, event):
        self._refit()
        super().resizeEvent(event)

    def showEvent(self, event):
        self._refit()
        super().showEvent(event)


class ScalableImage(QLabel):
    """A QLabel that shows an image and rescales it (keeping aspect) on resize -
    the native equivalent of the web UI's <img class="resizable-image">."""

    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumWidth(120)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._pixmap = None
        if path:
            self.setImage(path)

    def setImage(self, path):
        pm = QPixmap(path) if path and os.path.exists(path) else QPixmap()
        self._pixmap = pm if not pm.isNull() else None
        self._rescale()

    def _rescale(self):
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        self._rescale()
        super().resizeEvent(event)

# Styles extracted verbatim from treeaibox_ui.html so the native theme matches.
TAIBOX_QSS = """
* { font-family: Arial, sans-serif; font-size: 14px; }
QMainWindow, QScrollArea, QWidget#page { background: #f5f5f5; color: #222; }
QWidget { color: #222; }
QWidget:disabled { color: #aaa; }

/* Header banner */
QFrame#header { background: #f9f9f9; border-bottom: 1px solid #ddd; }
QLabel#title { font-size: 19px; font-weight: bold; }
QLabel#headerLink { color: #333; font-size: 14px; }
QFrame#gpuOption { border: 1px solid #ccc; border-radius: 4px; background: #f0f0f0; }

/* Tabs: active = white with a 2px blue underline, bold 16px */
QTabWidget::pane { border: 1px solid #ddd; background: white; top: -1px; }
QTabBar::tab {
    background: #f0f0f0; border: none; border-right: 1px solid #ddd;
    padding: 12px 20px; font-size: 16px; font-weight: bold; color: #333;
}
QTabBar::tab:selected { background: white; border-bottom: 2px solid #4a86e8; }
QTabBar::tab:hover:!selected { background: #e8e8e8; }

/* Collapsible option groups */
QWidget#optionGroup { border: 1px solid #ddd; border-radius: 4px; background: #f9f9f9; }
QPushButton#groupHeader {
    background: #eee; border: none; border-bottom: 1px solid #ddd;
    text-align: left; padding: 8px; font-size: 14px; color: #222;
    border-top-left-radius: 4px; border-top-right-radius: 4px;
}
QPushButton#groupHeader:hover { background: #e6e6e6; }
QWidget#groupBody { background: #f9f9f9; }

/* Primary (blue) and accent (orange) buttons, matching the web rules */
QPushButton {
    background: #4a86e8; color: white; border: none; border-radius: 4px;
    padding: 8px 15px; font-size: 14px;
}
QPushButton:hover { background: #3a76d8; }
QPushButton:pressed { background: #2a66c8; }
QPushButton:disabled { background: #ccc; color: #888; }
QPushButton#accent { background: #ff9800; }
QPushButton#accent:hover { background: #e68a00; }
QPushButton#applyBtn { padding: 10px; }
QPushButton#copyIcon {
    background: transparent; border: none; color: rgba(0,0,0,0.5); font-size: 16px;
    padding: 2px;
}
QPushButton#copyIcon:hover { color: rgba(0,0,0,0.8); }

QComboBox, QSpinBox, QDoubleSpinBox {
    border: 1px solid #ccc; border-radius: 3px; padding: 4px 6px; background: white;
}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #4a86e8; }
QProgressBar {
    border: 1px solid #ddd; border-radius: 3px; text-align: center; background: #eee;
}
QProgressBar::chunk { background: #4a86e8; border-radius: 3px; }
QLabel#sectionTitle { font-size: 20px; font-weight: bold; }
QLabel#selectTitle { font-size: 16px; }
QLabel#notify { padding: 6px; border-radius: 4px; }
QFrame#refBox { background: #fff; border: 1px solid #ddd; border-radius: 4px; }
QFrame#warnBox {
    background: #fff3cd; border: 1px solid #ffe69c; border-radius: 4px; color: #664d03;
}
QFrame#moduleBox { border: 1px solid #ddd; border-radius: 4px; background: white; }
QLabel#aboutTitle { font-size: 16px; font-weight: bold; color: #4a86e8; }
"""


class CollapsibleGroup(QWidget):
    """Foldable section = the web UI's <details>/<summary> option-group.

    A clickable header with a triangle that flips, and a body that shows/hides.
    """

    def __init__(self, title, expanded=True, parent=None):
        super().__init__(parent)
        self.setObjectName("optionGroup")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._title = title
        self.header = QPushButton()
        self.header.setObjectName("groupHeader")
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.clicked.connect(self._toggle)
        outer.addWidget(self.header)

        self.body = QWidget()
        self.body.setObjectName("groupBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 10, 10, 10)
        outer.addWidget(self.body)

        self._expanded = expanded
        self._sync()

    def addLayout(self, layout):
        self.body_layout.addLayout(layout)

    def addWidget(self, w):
        self.body_layout.addWidget(w)

    def _toggle(self):
        self._expanded = self.header.isChecked()
        self._sync()

    def _sync(self):
        # ▼ when expanded, ► when collapsed (mirrors the CSS arrow).
        arrow = "▼" if self._expanded else "▶"
        self.header.setText(f"{arrow}  {self._title}")
        self.body.setVisible(self._expanded)


class NoWheelDoubleSpin(QDoubleSpinBox):
    """QDoubleSpinBox that ignores the mouse wheel, so scrolling the panel does
    not accidentally change values (the web <input type=number> did not react to
    wheel-over-while-scrolling either)."""
    def wheelEvent(self, event):
        event.ignore()


class NoWheelSpin(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


def _dspin(value, lo, hi, step, decimals=2, width=90):
    """A configured spin box (native equivalent of <input type=number>); ignores
    the mouse wheel to avoid accidental value changes while scrolling."""
    s = NoWheelDoubleSpin()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(decimals)
    s.setValue(value)
    s.setFixedWidth(width)
    s.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # only change on click/focus, not scroll
    return s


def _ispin(value, lo, hi, step=1, width=90):
    s = NoWheelSpin()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(value)
    s.setFixedWidth(width)
    s.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    return s


class ModelSelector(QWidget):
    """Reusable 'Predefined models' row: dropdown + Model path + Download.

    Lists the models whose name starts with `prefix` and contains every part
    `parts_getter()` returns (the sensor, the module, ...), and wires the buttons
    to the backend slots.
    """

    def __init__(self, backend, prefix, on_selected, parts_getter=lambda: (), parent=None):
        super().__init__(parent)
        self.backend = backend
        self.prefix = prefix
        self.parts_getter = parts_getter
        self.on_selected = on_selected

        # Grid mirrors .select-option: left column = "Predefined models" label (row 0)
        # over the dropdown (row 1); right column = Model path (row 0) over Download
        # (row 1), so the rows line up across both columns.
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)

        title = QLabel("Predefined models")
        title.setObjectName("selectTitle")
        grid.addWidget(title, 0, 0)

        self.combo = QComboBox()
        self.combo.currentTextChanged.connect(self._changed)
        grid.addWidget(self.combo, 1, 0)

        self.path_btn = QPushButton("Model path")
        self.path_btn.setFixedWidth(140)
        self.path_btn.clicked.connect(lambda: backend.openDirectory("model"))
        grid.addWidget(self.path_btn, 0, 1)

        self.dl_btn = QPushButton("Download")
        self.dl_btn.setFixedWidth(140)
        self.dl_btn.clicked.connect(self._download)
        grid.addWidget(self.dl_btn, 1, 1)

        grid.setColumnStretch(0, 1)   # dropdown column expands; buttons stay 140px
        self.refresh()

    def refresh(self):
        """(Re)populate with the models of the prefix and the current name parts."""
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(steps.models(self.prefix, *self.parts_getter()))
        self.combo.blockSignals(False)
        # No model in the list: the selected step does not use one
        self.combo.setEnabled(self.combo.count() > 0)
        self.dl_btn.setEnabled(self.combo.count() > 0)
        if self.combo.count():
            self._changed(self.combo.currentText())

    def _changed(self, name):
        if name and self.on_selected:
            self.on_selected(name)

    def _download(self):
        name = self.combo.currentText()
        if name:
            self.backend.downloadModel(name)

    def current(self):
        return self.combo.currentText()


class TreeAIBoxNative(QMainWindow):
    """Native-widget main window (replaces the QtWebEngine version)."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TreeAIBox")
        self.resize(1100, 800)
        self.setStyleSheet(TAIBOX_QSS)

        self.backend = WebInterface(self)
        self.backend.progressUpdated.connect(self._on_progress)
        self.backend.showNotification.connect(self._on_notify)

        central = QWidget()
        central.setObjectName("page")
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_treefiltering_tab(), "TreeFiltering")
        self.tabs.addTab(self._build_treeisonet_tab(), "TreeisoNet")
        self.tabs.addTab(self._build_woodcls_tab(), "WoodCls")
        self.tabs.addTab(self._build_qsm_tab(), "QSM")
        self.tabs.addTab(self._build_urbanfiltering_tab(), "UrbanFiltering")
        self.tabs.addTab(self._build_about_tab(), "About")
        root.addWidget(self.tabs, 1)

        # Shared bottom bar: progress + notification.
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(15, 4, 15, 8)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        bl.addWidget(self.progress)
        self.notify = QLabel("")
        self.notify.setObjectName("notify")
        self.notify.setWordWrap(True)
        bl.addWidget(self.notify)
        root.addWidget(bottom)

        self.setCentralWidget(central)
        self._apply_hand_cursor()

    def _apply_hand_cursor(self):
        """Show a pointing-hand cursor on all clickable controls (the native
        equivalent of CSS `cursor: pointer`; Qt does not do this by default)."""
        from PySide6.QtWidgets import QAbstractButton
        for w in self.findChildren(QWidget):
            if isinstance(w, (QAbstractButton, QComboBox)):
                w.setCursor(Qt.CursorShape.PointingHandCursor)

    # ----- global header banner -----
    def _build_header(self):
        header = QFrame()
        header.setObjectName("header")
        h = QHBoxLayout(header)
        h.setContentsMargins(10, 10, 10, 10)

        # Left: logo + title
        logo = QLabel()
        logo_path = self._img("treeaibox_logo.svg")
        if not os.path.exists(logo_path):
            logo_path = self._img("treeaibox_logo.png")
        pm = QPixmap(logo_path)
        if not pm.isNull():
            logo.setPixmap(pm.scaledToHeight(40, Qt.TransformationMode.SmoothTransformation))
        h.addWidget(logo)
        h.addSpacing(15)
        title = QLabel("TreeAIBox: A collection of LiDAR processing snippets for forests and trees")
        title.setObjectName("title")
        title.setWordWrap(True)
        self._make_selectable(title)
        h.addWidget(title, 1)

        # Right: GitHub link = the actual github_logo image + "GitHub" label,
        # both clickable (mirrors the web header's <a><img>+<span>).
        gh_url = "https://github.com/NRCan/TreeAIBox"
        gh_icon = QLabel()
        gh_path = self._img("github_logo.svg")
        if not os.path.exists(gh_path):
            gh_path = self._img("github_logo.png")
        gh_pm = QPixmap(gh_path)
        if not gh_pm.isNull():
            gh_icon.setPixmap(gh_pm.scaledToHeight(20, Qt.TransformationMode.SmoothTransformation))
        gh_icon.setCursor(Qt.CursorShape.PointingHandCursor)
        gh_icon.setToolTip("View on GitHub")
        gh_icon.mousePressEvent = lambda _e: self.backend.openExternalLink(gh_url)

        gh_text = QLabel('<a href="%s" style="color:#333; text-decoration:none;">GitHub</a>' % gh_url)
        gh_text.setObjectName("headerLink")
        gh_text.setTextFormat(Qt.TextFormat.RichText)
        gh_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        gh_text.setCursor(Qt.CursorShape.PointingHandCursor)
        gh_text.linkActivated.connect(lambda u: self.backend.openExternalLink(u))

        h.addWidget(gh_icon)
        h.addSpacing(5)
        h.addWidget(gh_text)
        h.addSpacing(15)

        # Global Use GPU (CUDA) - single control for all modules
        gpu_box = QFrame()
        gpu_box.setObjectName("gpuOption")
        gl = QHBoxLayout(gpu_box)
        gl.setContentsMargins(10, 5, 10, 5)
        self.gpu_global = QCheckBox("Use GPU (CUDA)")
        cuda = self.backend.isCudaAvailable()
        self.gpu_global.setChecked(cuda)
        self.gpu_global.setEnabled(cuda)
        gl.addWidget(self.gpu_global)
        h.addWidget(gpu_box)

        return header

    # ----- shared signal handlers -----
    def _on_progress(self, value):
        self.progress.setValue(int(value))

    def _on_notify(self, message, level):
        colors = {"error": "#f8d7da", "warning": "#fff3cd", "success": "#d4edda"}
        self.notify.setStyleSheet(f"background:{colors.get(level, '#eee')}; padding:6px; border-radius:4px;")
        self.notify.setText(message)

    def _ref_box(self, rich_html, url, plain_for_copy):
        """Reference box: rich text (bold/italic) with an in-text DOI hyperlink,
        and a small clipboard icon at the top-right (mirrors .reference-box)."""
        box = QFrame()
        box.setObjectName("refBox")
        grid = QGridLayout(box)
        grid.setContentsMargins(8, 8, 8, 8)

        body = QLabel(
            "Please reference the publication if you find this tool helpful:<br><br>"
            f"{rich_html}<br>"
            f'<a href="{url}" style="color:#4a86e8;">{url}</a>')
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        body.linkActivated.connect(lambda u: self.backend.openExternalLink(u))
        # I-beam cursor signals the text is selectable.
        body.setCursor(Qt.CursorShape.IBeamCursor)
        grid.addWidget(body, 0, 0)

        copy = QPushButton("\U0001F4C4")  # 📄
        copy.setObjectName("copyIcon")
        copy.setToolTip("Copy reference to clipboard")
        copy.setFixedSize(28, 24)
        copy.clicked.connect(lambda: self.backend.copyToClipboard(plain_for_copy))
        # Top-right corner, above the text.
        grid.addWidget(copy, 0, 1, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        grid.setColumnStretch(0, 1)
        return box

    def _img(self, name):
        return os.path.join(os.path.dirname(os.path.realpath(__file__)), "img", name)

    def _make_selectable(self, label):
        """Make a QLabel's text selectable (with links clickable) + I-beam cursor."""
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        label.setCursor(Qt.CursorShape.IBeamCursor)
        try:
            label.linkActivated.connect(lambda u: self.backend.openExternalLink(u))
        except Exception:
            pass
        return label

    def _warn_box(self, text):
        box = QFrame()
        box.setObjectName("warnBox")
        v = QVBoxLayout(box)
        v.setContentsMargins(8, 8, 8, 8)
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        # Make the note selectable, with an I-beam cursor to signal it.
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setCursor(Qt.CursorShape.IBeamCursor)
        v.addWidget(lbl)
        return box

    def _tab_shell(self, image_path, section_title, ref_args, subtitle=None):
        """Common tab scaffold: splitter [ scalable image | scroll(controls) ].
        Returns (splitter, controls_layout, image_widget) so each tab fills in
        its own controls. Mirrors the web .content-row [image | handle | controls]."""
        split = QSplitter(Qt.Orientation.Horizontal)
        image = ScalableImage(image_path)
        split.addWidget(image)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)

        title = QLabel(section_title)
        title.setObjectName("sectionTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._make_selectable(title)
        lay.addWidget(title)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sub.setWordWrap(True)
            self._make_selectable(sub)
            lay.addWidget(sub)
        if ref_args:
            lay.addWidget(self._ref_box(*ref_args))

        split.addWidget(scroll)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        split.setSizes([400, 600])
        return split, lay, image

    # ----- TreeFiltering tab -----
    def _build_treefiltering_tab(self):
        # Left: dynamic image. Right: scrollable controls. Draggable QSplitter
        # between them = the web UI's resizable image|controls "handle".
        split = QSplitter(Qt.Orientation.Horizontal)

        self.tf_image = ScalableImage(self._img("treefiltering_tls.jpg"))
        split.addWidget(self.tf_image)

        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        inner = QWidget()
        ctrl_scroll.setWidget(inner)
        lay = QVBoxLayout(inner)

        title = QLabel("Filtering trees from ground and understory")
        title.setObjectName("sectionTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._make_selectable(title)
        lay.addWidget(title)

        lay.addWidget(self._ref_box(
            'Xi, Zhouxin, Chris Hopkinson, and Laura Chasmer. "Supervised terrestrial '
            'to airborne laser scanner model calibration for 3D individual-tree attribute '
            'mapping using deep neural networks." <i>ISPRS Journal of Photogrammetry and '
            'Remote Sensing</i> 209 (2024): 324-343.',
            "https://doi.org/10.1016/j.isprsjprs.2024.02.010",
            'Xi, Zhouxin, Chris Hopkinson, and Laura Chasmer. "Supervised terrestrial '
            'to airborne laser scanner model calibration for 3D individual-tree attribute '
            'mapping using deep neural networks." ISPRS Journal of Photogrammetry and '
            'Remote Sensing 209 (2024): 324-343. '
            "https://doi.org/10.1016/j.isprsjprs.2024.02.010"))

        # Sensor group (TLS / UAV / ALS) - foldable; switches the image too
        sensor_box = CollapsibleGroup("Sensor", expanded=True)
        sb = QHBoxLayout()
        self.tf_sensor = QButtonGroup(self)
        self.tf_tls = QRadioButton("TLS"); self.tf_tls.setChecked(True)
        self.tf_uav = QRadioButton("UAV")
        self.tf_als = QRadioButton("ALS")
        for b in (self.tf_tls, self.tf_uav, self.tf_als):
            self.tf_sensor.addButton(b)
            sb.addWidget(b)
        sb.addStretch()
        sensor_box.addLayout(sb)
        lay.addWidget(sensor_box)

        # DTM group - foldable
        dtm_box = CollapsibleGroup("DTM", expanded=True)
        dg = QGridLayout()
        self.tf_tile_enable = QCheckBox("Tile size (m)")
        self.tf_tile_size = _dspin(1000, 0, 100000, 1, decimals=0, width=80)
        self.tf_resolution = _dspin(1.0, 0, 100, 0.5, decimals=2, width=80)
        self.tf_buffer = _dspin(1.0, 0, 100, 0.5, decimals=2, width=80)
        create_dtm = QPushButton("Create DTM")
        create_dtm.clicked.connect(self._create_dtm)
        dg.addWidget(self.tf_tile_enable, 0, 0)
        dg.addWidget(self.tf_tile_size, 0, 1)
        dg.addWidget(QLabel("Resolution (m)"), 0, 2)
        dg.addWidget(self.tf_resolution, 0, 3)
        dg.addWidget(QLabel("Buffer size (m)"), 1, 0)
        dg.addWidget(self.tf_buffer, 1, 1)
        dg.addWidget(create_dtm, 1, 3)
        dtm_box.addLayout(dg)
        lay.addWidget(dtm_box)

        # Model selector (filtered by treefiltering_ + sensor)
        self.tf_models = ModelSelector(
            self.backend, "treefiltering",
            on_selected=lambda n: None,
            parts_getter=lambda: (self._tf_sensor_token(),))
        for b in (self.tf_tls, self.tf_uav, self.tf_als):
            b.toggled.connect(lambda _checked: self._tf_sensor_changed())
        lay.addWidget(self.tf_models)

        # Apply (full-width)
        apply_btn = QPushButton("Apply")
        apply_btn.setObjectName("applyBtn")
        apply_btn.clicked.connect(self._apply_treefiltering)
        lay.addWidget(apply_btn)

        lay.addStretch()

        split.addWidget(ctrl_scroll)
        split.setStretchFactor(0, 2)   # image
        split.setStretchFactor(1, 3)   # controls
        split.setSizes([400, 600])
        return split

    def _tf_sensor_token(self):
        if self.tf_uav.isChecked():
            return "uav"
        if self.tf_als.isChecked():
            return "als"
        return "tls"

    def _tf_sensor_changed(self):
        # Swap the image to match the sensor, and re-filter the model list.
        self.tf_image.setImage(self._img(f"treefiltering_{self._tf_sensor_token()}.jpg"))
        self.tf_models.refresh()

    def _create_dtm(self):
        self.backend.createDTM(
            self.tf_tile_enable.isChecked(),
            self.tf_tile_size.value(),
            self.tf_buffer.value(),
            self.tf_resolution.value())

    def _apply_treefiltering(self):
        self.backend.applyModel(self.tf_models.current(), self.gpu_global.isChecked())

    # ===================== TreeisoNet tab =====================
    def _build_treeisonet_tab(self):
        # Custom left panel: the sensor image on top + the network-structure SVG
        # below it (mirrors the web <img> + <object data="dl_visualization.svg">).
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.tin_image = ScalableImage(self._img("treeisonet_tls.jpg"))
        lv.addWidget(self.tin_image, 2)
        # Render the network-structure diagram as a true vector (SVG) chart.
        # Qt's SVG engine only supports SVG Tiny (no <style>/CSS), so the packaged
        # dl_visualization_qt.svg has its CSS classes inlined as attributes.
        # Its labels are small when the whole diagram is fitted to the panel, so the
        # chart zooms (mouse wheel, or the buttons in its corner); the image above does not.
        base_dir = os.path.dirname(os.path.realpath(__file__))
        svg_path = os.path.join(base_dir, "dl_visualization_qt.svg")
        try:
            if os.path.exists(svg_path):
                chart = SelectableSvgChart(svg_path)
                chart.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
                lv.addWidget(chart, 3)
        except Exception as e:
            print(f"Warning: could not load network SVG: {e}")
        split.addWidget(left)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)
        title = QLabel("TreeisoNet")
        title.setObjectName("sectionTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._make_selectable(title)
        lay.addWidget(title)
        lay.addWidget(self._ref_box(
            'Xi, Zhouxin, and Dani Degenhardt. "A new unified framework for supervised '
            '3D crown segmentation (TreeisoNet) using deep neural networks across airborne, '
            'UAV-borne, and terrestrial laser scans." <i>ISPRS Open Journal of '
            'Photogrammetry and Remote Sensing</i> 15 (2025): 100083.',
            "https://doi.org/10.1016/j.ophoto.2025.100083",
            'Xi, Zhouxin, and Dani Degenhardt. "A new unified framework for supervised '
            '3D crown segmentation (TreeisoNet)..." ISPRS Open Journal of Photogrammetry '
            'and Remote Sensing 15 (2025): 100083. https://doi.org/10.1016/j.ophoto.2025.100083'))
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 3)
        split.setSizes([300, 700])

        lay.addWidget(self._warn_box(
            "TreeisoNet steps: 1. classify stems (if any), 2. extract tree locations "
            "(stem bases or tree tops), 3. segment stems or trees, and 4. cluster crowns. "
            "Non-AI methods are also optional. You can manually edit intermediate results. "
            "With a sam2 model, CrownOff3D takes the stems of step 1 and the tree locations "
            "of step 2 directly, so step 3 is not needed for it."))

        # Scene group (Any + Boreal/Mixedwood/Reclamation)
        scene = CollapsibleGroup("Scene", expanded=True)
        srow = QHBoxLayout()
        self.tin_scene_any = QCheckBox("Any")
        self.tin_scene = QButtonGroup(self)
        self.tin_boreal = QRadioButton("Boreal"); self.tin_boreal.setChecked(True)
        self.tin_mixed = QRadioButton("Mixedwood")
        self.tin_recl = QRadioButton("Reclamation")
        srow.addWidget(self.tin_scene_any)
        for b in (self.tin_boreal, self.tin_mixed, self.tin_recl):
            self.tin_scene.addButton(b); srow.addWidget(b)
        srow.addStretch()
        scene.addLayout(srow)
        lay.addWidget(scene)

        # Sensor group + custom voxel
        sensor = CollapsibleGroup("Sensor", expanded=True)
        snr = QHBoxLayout()
        self.tin_sensor = QButtonGroup(self)
        self.tin_tls = QRadioButton("TLS")
        self.tin_uav = QRadioButton("UAV (stem explicit)"); self.tin_uav.setChecked(True)
        self.tin_als = QRadioButton("ALS (stem invisible)")
        for b in (self.tin_tls, self.tin_uav, self.tin_als):
            self.tin_sensor.addButton(b); snr.addWidget(b)
        snr.addStretch()
        sensor.addLayout(snr)
        self.tin_vox_w = QWidget()
        vrow = QHBoxLayout(self.tin_vox_w); vrow.setContentsMargins(0, 0, 0, 0)
        self.tin_vox_custom = QCheckBox("Custom voxel resolution")
        self.tin_vox_xy = _dspin(0, 0, 100, 0.5, 2, 70)
        self.tin_vox_z = _dspin(0, 0, 100, 0.5, 2, 70)
        self.tin_vox_xy.setEnabled(False); self.tin_vox_z.setEnabled(False)
        self.tin_vox_custom.toggled.connect(self.tin_vox_xy.setEnabled)
        self.tin_vox_custom.toggled.connect(self.tin_vox_z.setEnabled)
        vrow.addWidget(self.tin_vox_custom)
        vrow.addWidget(QLabel("XY(m):")); vrow.addWidget(self.tin_vox_xy)
        vrow.addWidget(QLabel("Z(m):")); vrow.addWidget(self.tin_vox_z)
        vrow.addStretch()
        sensor.addWidget(self.tin_vox_w)
        for b in (self.tin_tls, self.tin_uav, self.tin_als):
            b.toggled.connect(lambda _c: self._tin_sensor_changed())
        lay.addWidget(sensor)

        # Modules group: 2-column grid of module boxes (mirrors .module-grid).
        # Each box's params are shown only when its radio is selected; boxes are
        # enabled/disabled per sensor. self._tin_boxes maps key -> (frame, content).
        modules = CollapsibleGroup("Modules", expanded=True)
        grid = QGridLayout()
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(5)
        self.tin_module = QButtonGroup(self)
        self._tin_boxes = {}

        def module_box(key, radio_text):
            frame = QFrame(); frame.setObjectName("moduleBox")
            v = QVBoxLayout(frame)
            radio = QRadioButton(radio_text)
            self.tin_module.addButton(radio)
            v.addWidget(radio)
            content = QWidget()
            cv = QVBoxLayout(content); cv.setContentsMargins(8, 2, 0, 0)
            v.addWidget(content)
            self._tin_boxes[key] = (frame, content, radio)
            radio.toggled.connect(lambda _c: self._tin_update_modules())
            return frame, cv, radio

        # 1. StemCls (+ remove small clusters)
        f1, c1, self.tin_m_stemcls = module_box("stemcls", "1. StemCls")
        self.tin_m_stemcls.setChecked(True)
        nc = QGridLayout()
        self.tin_clean_gap = _dspin(3.0, 0.1, 100, 0.1, 1, 70)
        self.tin_clean_min = _ispin(100, 1, 1000000, 1, 80)
        noise_btn = QPushButton("Remove small clusters")
        noise_btn.clicked.connect(lambda: self.backend.applyNoiseClean(
            self.tin_clean_gap.value(), self.tin_clean_min.value()))
        nc.addWidget(QLabel("Max gap (m)"), 0, 0); nc.addWidget(self.tin_clean_gap, 0, 1)
        nc.addWidget(QLabel("Min points"), 1, 0); nc.addWidget(self.tin_clean_min, 1, 1)
        nc.addWidget(noise_btn, 2, 0, 1, 2)
        c1.addLayout(nc)

        # 2. TreeLoc
        f2, c2, self.tin_m_treeloc = module_box("treeloc", "2. TreeLoc")
        # cutoff content (TLS/UAV) and slider content (ALS) - one shown at a time
        self.tin_cutoff_w = QWidget(); cu = QHBoxLayout(self.tin_cutoff_w); cu.setContentsMargins(0,0,0,0)
        self.tin_cutoff = _dspin(0.3, 0.0, 1.0, 0.1, 2, 70)
        cu.addWidget(QLabel("Cutoff height ratio (0-1)")); cu.addWidget(self.tin_cutoff); cu.addStretch()
        c2.addWidget(self.tin_cutoff_w)
        self.tin_als_w = QWidget(); ag = QGridLayout(self.tin_als_w); ag.setContentsMargins(0,0,0,0)
        self.tin_conf = _dspin(0.3, 0.0, 1.0, 0.1, 2, 70)
        self.tin_nms = _dspin(0.5, 0.0, 1.0, 0.1, 2, 70)
        self.tin_maxgap = _dspin(0.3, 0.0, 100, 0.1, 2, 70)
        self.tin_minrad = _dspin(0.2, 0.0, 100, 0.1, 2, 70)
        ag.addWidget(QLabel("Confidence"), 0, 0); ag.addWidget(self.tin_conf, 0, 1)
        ag.addWidget(QLabel("NMS cutoff"), 0, 2); ag.addWidget(self.tin_nms, 0, 3)
        ag.addWidget(QLabel("Max gap (m)"), 1, 0); ag.addWidget(self.tin_maxgap, 1, 1)
        ag.addWidget(QLabel("Minimum radius"), 1, 2); ag.addWidget(self.tin_minrad, 1, 3)
        rerun = QPushButton("Re-run extraction")
        rerun.clicked.connect(lambda: self.backend.postRefineTreeLoc(
            self.tin_conf.value(), self.tin_minrad.value(),
            self.tin_maxgap.value(), self.tin_nms.value()))
        ag.addWidget(rerun, 2, 0, 1, 4)
        c2.addWidget(self.tin_als_w)

        # 3. TreeOff (no params)
        f3, c3, self.tin_m_treeoff = module_box("treeoff", "3. TreeOff")

        # 3 alt. StemClusterSP
        f3b, c3b, self.tin_m_sp = module_box("sp", "3. StemClusterSP")
        sp = QGridLayout()
        self.tin_sp_res = _dspin(0.06, 0.01, 100, 0.01, 2, 70)
        self.tin_sp_gap = _dspin(0.3, 0.1, 100, 0.1, 2, 70)
        sp.addWidget(QLabel("Resolution (m)"), 0, 0); sp.addWidget(self.tin_sp_res, 0, 1)
        sp.addWidget(QLabel("Max gap (m)"), 1, 0); sp.addWidget(self.tin_sp_gap, 1, 1)
        c3b.addLayout(sp)

        # 4. CrownOff3D (no params)
        f4, c4, self.tin_m_crownoff = module_box("crownoff", "4. CrownOff3D")

        # 4 alt. CrownClusterSP
        f4b, c4b, self.tin_m_treeisosp = module_box("treeisosp", "4. CrownClusterSP (treeiso+SP)")
        cc = QGridLayout()
        self.tin_cc_res = _dspin(0.15, 0.01, 100, 0.01, 2, 70)
        self.tin_cc_k = _ispin(5, 5, 1000, 1, 70)
        self.tin_cc_lambda = _dspin(1.0, 0.01, 100, 0.01, 2, 70)
        self.tin_cc_gap = _dspin(0.4, 0.1, 100, 0.1, 2, 70)
        cc.addWidget(QLabel("Resolution"), 0, 0); cc.addWidget(self.tin_cc_res, 0, 1)
        cc.addWidget(QLabel("Nearest K"), 0, 2); cc.addWidget(self.tin_cc_k, 0, 3)
        cc.addWidget(QLabel("Strength"), 1, 0); cc.addWidget(self.tin_cc_lambda, 1, 1)
        cc.addWidget(QLabel("Max gap (m)"), 1, 2); cc.addWidget(self.tin_cc_gap, 1, 3)
        c4b.addLayout(cc)

        # 2-column grid placement (matches the web module-grid order)
        grid.addWidget(f1, 0, 0); grid.addWidget(f2, 0, 1)
        grid.addWidget(f3, 1, 0); grid.addWidget(f3b, 1, 1)
        grid.addWidget(f4, 2, 0); grid.addWidget(f4b, 2, 1)
        modules.addLayout(grid)
        lay.addWidget(modules)

        # Model selector
        self.tin_models = ModelSelector(
            self.backend, "treeisonet", on_selected=self._tin_model_selected,
            parts_getter=lambda: (self._tin_sensor_token(), self._tin_module_key()))
        self.tin_module.buttonToggled.connect(lambda _button, checked: checked and self.tin_models.refresh())
        lay.addWidget(self.tin_models)

        apply_btn = QPushButton("Apply"); apply_btn.setObjectName("applyBtn")
        apply_btn.clicked.connect(self._apply_treeisonet)
        lay.addWidget(apply_btn)

        # Export group
        export = CollapsibleGroup("Export", expanded=True)
        er = QHBoxLayout()
        self.tin_dtm_res = _dspin(1.0, 0.1, 100, 0.1, 2, 70)
        export_btn = QPushButton("Export stats")
        export_btn.clicked.connect(lambda: self.backend.treeStat(self.tin_dtm_res.value()))
        open_out = QPushButton("Open output path")
        open_out.clicked.connect(lambda: self.backend.openDirectory("log"))
        er.addWidget(QLabel("DTM resolution (m)")); er.addWidget(self.tin_dtm_res)
        er.addWidget(export_btn); er.addWidget(open_out); er.addStretch()
        export.addLayout(er)
        lay.addWidget(export)

        lay.addStretch()
        # Initialize fold/enable state (default sensor = UAV, module = StemCls).
        self._tin_set_enabled({"stemcls", "treeloc", "sp", "crownoff", "treeisosp"})
        self._tin_update_modules()
        return split

    def _tin_sensor_token(self):
        if self.tin_tls.isChecked():
            return "tls"
        if self.tin_als.isChecked():
            return "als"
        return "uav"

    def _tin_module_key(self):
        return next(key for key, (_frame, _content, radio) in self._tin_boxes.items() if radio.isChecked())

    def _tin_model_selected(self, name):
        """The cut-off ratio, the extraction thresholds and the custom voxel size
        are settings of the SegFormer models; a sam2 model does not read them."""
        for widget in (self.tin_cutoff_w, self.tin_als_w, self.tin_vox_w):
            widget.setEnabled(name not in sam3d.SETTINGS)

    def _tin_sensor_changed(self):
        self.tin_image.setImage(self._img(f"treeisonet_{self._tin_sensor_token()}.jpg"))
        self.tin_models.refresh()
        is_als = self.tin_als.isChecked()
        if is_als:
            # ALS: force TreeLoc, enable only TreeLoc+TreeOff, disable the rest.
            self.tin_m_treeloc.setChecked(True)
            self._tin_set_enabled({"treeloc", "treeoff"})
        else:
            # non-ALS: enable all except TreeOff; default to StemCls.
            if not any(b.isChecked() for _, _, b in self._tin_boxes.values()):
                self.tin_m_stemcls.setChecked(True)
            self._tin_set_enabled({"stemcls", "treeloc", "sp", "crownoff", "treeisosp"})
        self._tin_update_modules()

    def _tin_set_enabled(self, enabled_keys):
        for key, (frame, _content, radio) in self._tin_boxes.items():
            on = key in enabled_keys
            frame.setEnabled(on)
            if not on and radio.isChecked():
                # move selection to a sensible enabled default
                for k2, (_f, _c, r2) in self._tin_boxes.items():
                    if k2 in enabled_keys:
                        r2.setChecked(True)
                        break

    def _tin_update_modules(self):
        """Show only the selected module's parameters (fold the others), and for
        TreeLoc show cutoff (TLS/UAV) vs slider params (ALS)."""
        for key, (_frame, content, radio) in self._tin_boxes.items():
            content.setVisible(radio.isChecked())
        if hasattr(self, "tin_cutoff_w"):
            als = self.tin_als.isChecked()
            self.tin_cutoff_w.setVisible(not als)
            self.tin_als_w.setVisible(als)

    def _apply_treeisonet(self):
        if self.tin_m_sp.isChecked():
            self.backend.stemClusterSP(self.tin_sp_res.value(), self.tin_sp_gap.value())
        elif self.tin_m_treeisosp.isChecked():
            self.backend.crownClusterSP(self.tin_cc_res.value(), self.tin_cc_k.value(),
                                        self.tin_cc_lambda.value(), self.tin_cc_gap.value())
        else:
            custom = self.tin_vox_custom.isChecked()
            self.backend.applyModel(
                self.tin_models.current(), self.gpu_global.isChecked(),
                cutoff=self.tin_cutoff.value(), confidence=self.tin_conf.value(), min_radius=self.tin_minrad.value(),
                max_gap=self.tin_maxgap.value(), nms=self.tin_nms.value(),
                voxel=(self.tin_vox_xy.value(), self.tin_vox_z.value()) if custom else (0.0, 0.0))

    # ===================== WoodCls tab =====================
    def _build_woodcls_tab(self):
        split, lay, _img = self._tab_shell(
            self._img("woodcls_branch.jpg"), "Wood filtering from TLS",
            ('Xi, Zhouxin, Chris Hopkinson, and Laura Chasmer. "Filtering stems and '
             'branches from terrestrial laser scanning point clouds using deep 3-D fully '
             'convolutional networks." <i>Remote Sensing</i> 10.8 (2018): 1215.',
             "https://doi.org/10.3390/rs10081215",
             'Xi, Zhouxin, Chris Hopkinson, and Laura Chasmer. "Filtering stems and branches '
             'from terrestrial laser scanning point clouds using deep 3-D fully convolutional '
             'networks." Remote Sensing 10.8 (2018): 1215. https://doi.org/10.3390/rs10081215'))

        comp = CollapsibleGroup("Component", expanded=True)
        cr = QHBoxLayout()
        self.wc_comp = QButtonGroup(self)
        self.wc_stem = QRadioButton("Stem")
        self.wc_branch = QRadioButton("Branch"); self.wc_branch.setChecked(True)
        for b in (self.wc_stem, self.wc_branch):
            self.wc_comp.addButton(b); cr.addWidget(b)
        cr.addStretch()
        comp.addLayout(cr)
        for b in (self.wc_stem, self.wc_branch):
            b.toggled.connect(lambda _c: self._wc_comp_changed())
        lay.addWidget(comp)

        self.wc_image = _img
        self.wc_models = ModelSelector(
            self.backend, "woodcls", on_selected=lambda n: None,
            parts_getter=lambda: (self._wc_comp_token(),))
        lay.addWidget(self.wc_models)

        apply_btn = QPushButton("Apply"); apply_btn.setObjectName("applyBtn")
        apply_btn.clicked.connect(self._apply_woodcls)
        lay.addWidget(apply_btn)
        lay.addStretch()
        return split

    def _wc_comp_token(self):
        return "stem" if self.wc_stem.isChecked() else "branch"

    def _wc_comp_changed(self):
        self.wc_image.setImage(self._img(f"woodcls_{self._wc_comp_token()}.jpg"))
        self.wc_models.refresh()

    def _apply_woodcls(self):
        self.backend.applyModel(self.wc_models.current(), self.gpu_global.isChecked())

    # ===================== QSM tab =====================
    def _build_qsm_tab(self):
        split, lay, _img = self._tab_shell(
            self._img("branchreconstruction.jpg"),
            "Plot-level quantitative structural modeling",
            ('Xi, Zhouxin, Laura Chasmer, and Chris Hopkinson. "Delineating and '
             'Reconstructing 3D Forest Fuel Components and Volumes with Terrestrial Laser '
             'Scanning." <i>Remote Sensing</i> 15.19 (2023): 4778.',
             "https://doi.org/10.3390/rs15194778",
             'Xi, Zhouxin, Laura Chasmer, and Chris Hopkinson. "Delineating and Reconstructing '
             '3D Forest Fuel Components and Volumes with Terrestrial Laser Scanning." '
             'Remote Sensing 15.19 (2023): 4778. https://doi.org/10.3390/rs15194778'))

        lay.addWidget(self._warn_box(
            'Please ensure the selected point cloud(s) have a scalar field of "stemcls" '
            "identifying the stem class (from the TreeisoNet or WoodCls tab). You can also "
            'provide the "branchcls" scalar field (optional) indicating branch classes.'))

        seg = CollapsibleGroup("Initial segmentation: cut-pursuit", expanded=True)
        sg = QGridLayout()
        self.qsm_stem_k = _ispin(20, 3, 100, 1, 70)
        self.qsm_stem_str = _dspin(1.0, 0.01, 100, 0.5, 2, 70)
        self.qsm_branch_k = _ispin(4, 3, 100, 1, 70)
        self.qsm_branch_str = _dspin(0.1, 0.01, 100, 0.5, 2, 70)
        sg.addWidget(QLabel("Stem: Nearest K"), 0, 0); sg.addWidget(self.qsm_stem_k, 0, 1)
        sg.addWidget(QLabel("Strength"), 0, 2); sg.addWidget(self.qsm_stem_str, 0, 3)
        sg.addWidget(QLabel("Branch: Nearest K"), 1, 0); sg.addWidget(self.qsm_branch_k, 1, 1)
        sg.addWidget(QLabel("Strength"), 1, 2); sg.addWidget(self.qsm_branch_str, 1, 3)
        seg.addLayout(sg)
        init_btn = QPushButton("Initial segmentation"); init_btn.setObjectName("applyBtn")
        init_btn.clicked.connect(lambda: self.backend.applyQSMInitSegmentation(
            self.qsm_stem_k.value(), self.qsm_stem_str.value(),
            self.qsm_branch_k.value(), self.qsm_branch_str.value()))
        seg.addWidget(init_btn)
        lay.addWidget(seg)

        skel = CollapsibleGroup("Skeletonization", expanded=True)
        kg = QGridLayout()
        self.qsm_gap_conn = _dspin(0.03, 0, 10, 0.01, 2, 70)
        self.qsm_max_gap = _dspin(0.4, 0, 10, 0.1, 2, 70)
        kg.addWidget(QLabel("Gap defining connectivity (m)"), 0, 0); kg.addWidget(self.qsm_gap_conn, 0, 1)
        kg.addWidget(QLabel("Max gap cutoff (m)"), 0, 2); kg.addWidget(self.qsm_max_gap, 0, 3)
        skel.addLayout(kg)
        skel_btn = QPushButton("Skeletonization and Export"); skel_btn.setObjectName("applyBtn")
        skel_btn.clicked.connect(lambda: self.backend.applyQSM(
            self.qsm_gap_conn.value(), self.qsm_max_gap.value()))
        skel.addWidget(skel_btn)
        out_btn = QPushButton("Open output path (tree structure as xml)")
        out_btn.setObjectName("applyBtn")
        out_btn.clicked.connect(lambda: self.backend.openDirectory("log"))
        skel.addWidget(out_btn)
        lay.addWidget(skel)

        lay.addStretch()
        return split

    # ===================== UrbanFiltering tab =====================
    def _build_urbanfiltering_tab(self):
        split, lay, _img = self._tab_shell(
            self._img("urbanfiltering_als.jpg"), "Filtering seven classes from urban scene",
            ('Movchan, Dmytro, Zhouxin Xi, Angeline Van Dongen, Charumitha Selvaraj, and '
             'Dani Degenhardt. "UAV-based wellsite reclamation monitoring using '
             'transformer-based deep learning on multi-seasonal LiDAR and multispectral data." '
             '<i>Available at SSRN</i>.',
             "http://dx.doi.org/10.2139/ssrn.5369283",
             'Movchan, Dmytro, Zhouxin Xi, et al. "UAV-based wellsite reclamation monitoring '
             'using transformer-based deep learning on multi-seasonal LiDAR and multispectral '
             'data." Available at SSRN. http://dx.doi.org/10.2139/ssrn.5369283'),
            subtitle="(ground, vegetation, car, wiring, fence, pole, building)")

        self.uf_models = ModelSelector(
            self.backend, "urbanfiltering", on_selected=lambda n: None)
        lay.addWidget(self.uf_models)

        apply_btn = QPushButton("Apply"); apply_btn.setObjectName("applyBtn")
        apply_btn.clicked.connect(self._apply_urbanfiltering)
        lay.addWidget(apply_btn)
        lay.addStretch()
        return split

    def _apply_urbanfiltering(self):
        self.backend.applyModel(self.uf_models.current(), self.gpu_global.isChecked())

    # ===================== About tab =====================
    def _build_about_tab(self):
        split, lay, _img = self._tab_shell(
            self._img("logo_wall.jpg"), "About TreeAIBox", None)

        caption = QLabel("TreeAIBox is a collaborative initiative bringing together "
                         "expertise from various institutions")
        caption.setWordWrap(True)
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._make_selectable(caption)
        lay.addWidget(caption)

        def _selectable(lbl):
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            lbl.setCursor(Qt.CursorShape.IBeamCursor)
            return lbl

        about = QFrame(); about.setObjectName("refBox")
        av = QVBoxLayout(about)
        t1 = QLabel("About Us"); t1.setObjectName("aboutTitle"); av.addWidget(_selectable(t1))
        body1 = QLabel(
            "<b>Developer:</b> Zhouxin Xi, Canadian Forest Service, Natural Resources Canada"
            "<br><br><b>Supported modules:</b>"
            "<ul>"
            "<li><b>TreeFiltering / WoodCls / QSM:</b><br>Chris Hopkinson and Laura Chasmer, "
            "ARTEMIS / PEATERS Laboratory, i4Geo, University of Lethbridge</li>"
            "<li><b>TreeisoNet:</b><br>Dani Degenhardt, Canadian Forest Service, "
            "Natural Resources Canada</li>"
            "</ul>")
        body1.setWordWrap(True); body1.setTextFormat(Qt.TextFormat.RichText)
        av.addWidget(_selectable(body1))
        lay.addWidget(about)

        credit = QFrame(); credit.setObjectName("refBox")
        cv = QVBoxLayout(credit)
        t2 = QLabel("Data Credit"); t2.setObjectName("aboutTitle"); cv.addWidget(_selectable(t2))
        body2 = QLabel(
            "Training reference datasets were manually cleaned, originated from:"
            "<ul>"
            '<li><b>TLS:</b> <a href="https://doi.org/10.20383/103.0814">Jasper National Park '
            "plot scans</a> (University of Lethbridge)</li>"
            "<li><b>TLS:</b> Plot scans (University of Lethbridge, 2014-2020) and Finnish "
            "Geodetic Institute scans (2014)</li>"
            "<li><b>ALS:</b> Eastern Slopes of Alberta scans (University of Lethbridge)</li>"
            '<li><b>ALS:</b> <a href="https://doi.org/10.1109/ACCESS.2021.3094127">Plot scans</a> '
            "(University of Dayton Vision Lab)</li>"
            '<li><b>UAV:</b> <a href="https://open.canada.ca/data/en/dataset/15c99460-599b-423a-90e0-1af8a4f81913">'
            "Reclamation UAV scans</a> (Natural Resources Canada)</li>"
            '<li><b>UAV:</b> <a href="https://doi.org/10.5281/zenodo.8287792">FOR-instance '
            "dataset</a> (Puliti S, Pearse G, Surovy P, et al. 2023)</li>"
            "</ul>")
        body2.setWordWrap(True); body2.setTextFormat(Qt.TextFormat.RichText)
        body2.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        body2.linkActivated.connect(lambda u: self.backend.openExternalLink(u))
        cv.addWidget(body2)
        lay.addWidget(credit)

        lay.addStretch()
        return split

    def closeEvent(self, event):
        self.backend.cleanup()
        super().closeEvent(event)


# Keep a module-level reference so the window is not garbage-collected while
# CloudCompare's event loop owns it.
_treeaibox_window = None


def launch():
    """Open the TreeAIBox window, or bring the existing one back to the front."""
    global _treeaibox_window
    app = QApplication.instance()
    running_inside_cc = app is not None  # CloudCompare already has a QApplication

    if app is None:
        # Standalone (python -m treeaibox.gui): we own the app + event loop.
        app = QApplication(sys.argv)

    if _treeaibox_window is None:
        _treeaibox_window = TreeAIBoxNative()
    if _treeaibox_window.isMinimized():
        _treeaibox_window.showNormal()
    else:
        _treeaibox_window.show()
    _treeaibox_window.raise_()
    _treeaibox_window.activateWindow()

    if not running_inside_cc:
        # Only drive our own loop when standalone. Inside CloudCompare we must
        # NOT call app.exec() (it would nest a second event loop) nor sys.exit()
        # (it would raise SystemExit and tear down CloudCompare). CloudCompare's
        # existing event loop drives the window once we return.
        sys.exit(app.exec())


if __name__ == "__main__":
    launch()

