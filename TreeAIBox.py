import sys
import os
import json
import requests
from pathlib import Path
import numpy as np
import torch

from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtCore import QUrl, QObject, Slot, Signal, QByteArray, QThread, QEventLoop
from PySide6.QtGui import QDesktopServices, QClipboard
from PySide6.QtWidgets import QMessageBox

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


# Add this helper class to process events during long operations
class ProcessEvents:
    def __init__(self, msec=100):
        self.msec = msec
        self.last_time = 0

    def __call__(self, progress):
        # Process events periodically to keep UI responsive
        current_time = QApplication.instance().startTimer(0)
        if current_time - self.last_time > self.msec:
            QApplication.instance().processEvents()
            self.last_time = current_time
        return progress


# Add this worker class to run time-consuming tasks in the background
class Worker(QThread):
    progressUpdated = Signal(int)
    finished = Signal(bool, object)
    errorOccurred = Signal(str)

    def __init__(self, task_function, *args, **kwargs):
        super().__init__()
        self.task_function = task_function
        self.args = args
        self.kwargs = kwargs
        self.result = None

    def run(self):
        try:
            # Replace the progress_callback with our thread-safe version
            if 'progress_callback' in self.kwargs:
                original_callback = self.kwargs['progress_callback']

                def thread_safe_callback(progress):
                    self.progressUpdated.emit(progress)
                    return original_callback(progress)

                self.kwargs['progress_callback'] = thread_safe_callback

            # Execute the task
            self.result = self.task_function(*self.args, **self.kwargs)
            self.finished.emit(True, self.result)
        except Exception as e:
            self.errorOccurred.emit(str(e))
            self.finished.emit(False, None)

class WebInterface(QObject):
    # Signals for communication with JS
    progressUpdated = Signal(int)
    showNotification = Signal(str, str)
    updateModelList = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Initialize paths
        self.model_local_path = self.get_model_storage_dir()
        self.log_local_path = self.get_log_storage_dir()
        self.current_directory = os.path.dirname(os.path.realpath(__file__))

        # Load model names
        self.model_json_path = os.path.join(self.current_directory, "model_zoo.json")
        if not os.path.exists(self.model_json_path):
            # Create an empty model list if the file doesn't exist
            with open(self.model_json_path, 'w') as f:
                json.dump([], f)

        with open(self.model_json_path, 'r') as f:
            self.model_names = json.load(f)

        # Server path for models
        # self.model_server_path = "http://xizhouxin.com/static/treeaibox/"
        # self.model_server_path = "https://github.com/truebelief/TreeAIBox/releases/download/v1.0/"
        self.model_server_path = "https://github.com/NRCan/TreeAIBox/releases/download/v1.0/"

        # Check CUDA availability
        self.is_cuda_available = torch.cuda.is_available()

        # Variable to store the selected model
        self.selected_model = ""

        # Add all modules path to system path
        sys.path.append(self.current_directory)

        # Create a process events helper
        self.process_events = ProcessEvents()

        # Keep track of worker threads
        self.workers = []

    def cleanup(self):
        """Clean up resources"""
        for worker in self.workers:
            if worker.isRunning():
                worker.terminate()
                worker.wait(3000)
        self.workers.clear()
    
    def __del__(self):
        """Destructor to ensure cleanup"""
        self.cleanup()

    def get_model_storage_dir(self):
        """Create and return the model storage directory path"""
        if os.name == 'nt':  # Windows
            appdata_dir = Path(os.getenv('LOCALAPPDATA'))
        else:  # macOS, Linux, etc.
            appdata_dir = Path.home() / '.local' / 'share'

        model_dir = appdata_dir / 'CloudCompare' / 'TreeAIBox' / 'models'
        model_dir.mkdir(parents=True, exist_ok=True)
        return str(model_dir)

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

    def checkModelExists(self, model_name):
        """Check if the model file exists locally"""
        file_path = os.path.join(self.model_local_path, f"{model_name}.pth")
        return os.path.exists(file_path)

    def checkPointCloudType(self,name):
        if name!= 'ccPointCloud':
            self.showNotification.emit("Please select a point cloud, not other data types", "warning")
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

        # Set up the download in a worker thread
        def download_task():
            try:
                #Due to the GitHub rule, all brackets in released model names were reformatted. 
                url = f"{self.model_server_path}{model_name}.pth".replace("(", "_").replace(")", "")
                local_path = os.path.join(self.model_local_path, f"{model_name}.pth")

                # If file exists, we'll overwrite it
                # In a real application, you might want to add confirmation

                # Create a temporary file first, in case download is interrupted
                temp_path = local_path + ".temp"

                response = requests.get(url, stream=True)
                response.raise_for_status()

                total_size = int(response.headers.get('content-length', 0))
                downloaded = 0

                with open(temp_path, 'wb') as file:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            file.write(chunk)
                            downloaded += len(chunk)
                            # Update progress
                            if total_size > 0:
                                percent = int((downloaded / total_size) * 100)
                                self.progressUpdated.emit(percent)

                # Rename the temp file to the target file once download is complete
                if os.path.exists(local_path):
                    os.remove(local_path)
                os.rename(temp_path, local_path)

                return True

            except requests.exceptions.RequestException as e:
                self.showNotification.emit(f"Failed to download model: {str(e)}", "error")
                return False

        # Create and configure the worker
        worker = Worker(download_task)
        worker.progressUpdated.connect(self.progressUpdated)
        worker.finished.connect(lambda success, result:self._handle_download_result(success, result, model_name))
        worker.errorOccurred.connect(lambda error:self.showNotification.emit(f"Error downloading model: {error}", "error"))

        # Keep a reference to the worker
        self.workers.append(worker)
        worker.start()

        # Return True to indicate download started (not completed)
        return True

    def _handle_download_result(self, success, result, model_name):
        """Handle the results from the worker thread for model download"""
        if success and result:
            self.showNotification.emit(f"Model {model_name} downloaded successfully.", "success")
            # Update the model list to reflect the newly downloaded model
            self.updateModelList.emit(self.getModelList())
        else:
            self.showNotification.emit(f"Failed to download model: {model_name}", "error")

    @Slot(str)
    def openDirectory(self, dir_type):
        """Open the model or log directory in file explorer"""
        if dir_type == "model":
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.model_local_path))
        elif dir_type == "log":
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.log_local_path))

    @Slot(result=str)
    def getModelList(self):
        """Return the list of available models as JSON string"""
        print("Getting model list from Python backend")

        # Dictionary to track which models are downloaded
        model_status = {}
        for model in self.model_names:
            model_status[model] = self.checkModelExists(model)
            # print(f"Model: {model}, Downloaded: {model_status[model]}")

        result = json.dumps({"models": self.model_names, "status": model_status})
        print(f"Returning model list: {result}")
        return result





    @Slot(bool, str, bool,str, result=bool)
    def compFilter(self, use_gpu, component_type, if_bottom_only=False,subfolder="filter"):
        """Apply component filtering to the selected point cloud using 3D deep learning"""
        print(f"Apply component filtering called with use_gpu={use_gpu}, component_type={component_type}")
        print(f"Currently selected model: {self.selected_model}")

        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()

            model_name = self.selected_model
            print(f"Using model: {model_name}")

            # Configure paths
            config_file = os.path.join(self.current_directory, f'modules/{subfolder}/{model_name}.json')
            model_path = os.path.join(self.model_local_path, f"{model_name}.pth")

            # Check if model exists
            if not self.checkModelExistence(model_path,model_name):
                return False

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd = pc.points()
                # pcd=pcd0[:,:3]-np.min(pcd0[:,:3],0)

                min_res = float(model_name.split("_")[-1].split("cm")[0])#get approx resolution
                nbmat_sz = float(model_name.split("_")[-2])#get approx block size

                block_sz=np.prod(np.floor((np.max(pcd[:,:2],axis=0)-np.min(pcd[:,:2],axis=0))/(min_res*0.01*nbmat_sz)).astype(np.int32))
                if block_sz > 600:
                    response = QMessageBox.question(None, "Confirmation Required", f"The point cloud is quite large — ({int(block_sz)} blocks) at the current voxel resolution — and may take a long time to process. Do you want to continue?",
                                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)

                    if response != QMessageBox.StandardButton.Yes:
                        self.showNotification.emit("Operation cancelled by user", "info")
                        return False

                # Get selected model
                if not self.selected_model:
                    self.showNotification.emit("No model selected", "error")
                    return False

                # Import DL filter module
                from modules.filter.componentFilter import filterPoints

                # Set progress to 0%
                self.progressUpdated.emit(5)

                # Create and set up the worker
                worker = Worker(
                    filterPoints,
                    config_file,
                    pcd,
                    model_path,
                    if_bottom_only=if_bottom_only,
                    use_efficient="esegformer" in model_name,
                    use_cuda=use_gpu,
                    progress_callback=self.process_events
                )
                worker.progressUpdated.connect(self.progressUpdated)
                worker.finished.connect(
                    lambda success, labels: self._handle_compFilter_result(success, labels, pc, component_type))
                worker.errorOccurred.connect(
                    lambda error: self.showNotification.emit(f"Error in {component_type} processing: {error}", "error"))

                # Keep a reference to the worker
                self.workers.append(worker)
                worker.start()

                return True

        except Exception as e:
            self.showNotification.emit(f"Error in {component_type} processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    def _handle_compFilter_result(self, success, labels, pc, component_type):
        """Handle the results from the worker thread for compFilter"""
        if not success or labels is None:
            return

        self.progressUpdated.emit(100)
        try:
            # Update CloudCompare scalar field
            labels_field = pc.getScalarFieldIndexByName(f"{component_type}")
            if labels_field < 0:
                labels_field = pc.addScalarField(f"{component_type}")

            sfArray = pc.getScalarField(labels_field).asArray()
            sfArray[:] = labels
            pc.getScalarField(labels_field).computeMinAndMax()
            pc.setCurrentDisplayedScalarField(labels_field)
            pc.showSF(True)

            # Update UI
            CC.redrawAll()
            CC.updateUI()

            self.showNotification.emit(f"TreeFilter processing completed for {pc.getName()}", "success")

        except Exception as e:
            self.showNotification.emit(f"Error updating results: {str(e)}", "error")
            self.progressUpdated.emit(0)

    @Slot(float, int, result=bool)
    def applyNoiseClean(self,max_gap=3.0,min_pts=100):
        if not self.checkSelection():
            return False

        pcs = CC.getSelectedEntities()

        try:
            for pc in pcs:
                # pc = CC.getSelectedEntities()[0]
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                pcd0 = pc.points()
                pcd=pcd0[:,:3]-np.min(pcd0[:,:3],0)

                # from pathlib import Path
                current_script_path = os.path.dirname(os.path.realpath(__file__))
                sys.path.append(current_script_path)
                # self.show_info_messagebox(str(self.model_choice_key_words), "warning")
                from modules.treeisonet.cleanSmallerClusters import applySmallClusterClean

                self.progressUpdated.emit(10)

                stemcls_field = pc.getScalarFieldIndexByName("stemcls")
                if stemcls_field >= 0:  # ccPointCloud(point cloud),ccHObject(grouped)
                    stemcls = pc.getScalarField(stemcls_field).asArray()
                    stemind = np.array(stemcls).astype(np.int32) >1
                    pcd_stem = pcd[stemind]
                    conn_labels = applySmallClusterClean(pcd_stem, max_gap, min_pts)
                    removal_ind = conn_labels == 0
                    conn_labels[removal_ind] = 1.0
                    conn_labels[~removal_ind] = 2.0
                    conn_cls = np.ones(len(stemcls))
                    conn_cls[stemind] = conn_labels

                    stemcls[:] = conn_cls
                    pc.getScalarField(stemcls_field).computeMinAndMax()  # must call this before the scalar field is updated in CC
                    pc.setCurrentDisplayedScalarField(stemcls_field)
                    pc.showSF(True)

                else:
                    conn_labels = applySmallClusterClean(pcd, max_gap, min_pts)
                    connected_component_field = pc.getScalarFieldIndexByName("connected_component")
                    if connected_component_field < 0:
                        connected_component_field = pc.addScalarField("connected_component")
                    sfArray = pc.getScalarField(connected_component_field).asArray()
                    sfArray[:] = conn_labels
                    pc.getScalarField(connected_component_field).computeMinAndMax()  # must call this before the scalar field is updated in CC
                    pc.setCurrentDisplayedScalarField(connected_component_field)
                    pc.showSF(True)

                CC.redrawAll()
                CC.updateUI()

            self.progressUpdated.emit(100)
            return True
        except Exception as e:
            self.showNotification.emit(f"Error updating results: {str(e)}", "error")
            self.progressUpdated.emit(0)

    @Slot(bool, float, float, float, result=bool)
    def createDTM(self, tileEnable, tileSize, bufferSize,resolution):
        """Apply component filtering to the selected point cloud using 3D deep learning"""
        print(f"Creating DTM")
        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()
            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                treefilter_field = pc.getScalarFieldIndexByName("treefilter")
                if treefilter_field < 0:  # ccPointCloud(point cloud),ccHObject(grouped)
                    self.showNotification.emit("Please extract DTM points by clicking Apply first", "warning")
                    return False

                self.progressUpdated.emit(5)

                treefilter = np.array(pc.getScalarField(treefilter_field).asArray()).astype(np.int32)

                # self.show_info_messagebox("Selected", "warning")
                pcd = pc.points()
                pcd_new = np.concatenate([pcd[:,:3], treefilter[:, np.newaxis]], axis=1)
                current_script_path = os.path.dirname(os.path.realpath(__file__))
                sys.path.append(current_script_path)

                from modules.filter.createDTM import createDtm
                if tileEnable:
                    tile_size = np.array([tileSize, tileSize])
                    buffer_size = np.array([bufferSize, bufferSize])
                else:
                    tile_size = None
                    buffer_size = None

                dtm = createDtm(pcd_new, resolution=np.array([resolution, resolution]), tile_size=tile_size, buffer_size=buffer_size)
                dtm_pcd = pycc.ccPointCloud(f"{pc.getName()}_dtm")
                for dtm_pt in dtm:
                    dtm_pcd.addPoint(cccorelib.CCVector3(dtm_pt[0], dtm_pt[1], dtm_pt[2]))

                self.progressUpdated.emit(100)

                pc.addChild(dtm_pcd)
                CC.addToDB(dtm_pcd)
                CC.redrawAll()
                CC.updateUI()
            return True
        except Exception as e:
            self.showNotification.emit(f"Error in DTM creation: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    @Slot(bool, bool, float,float, float, float, float, float, float, result=bool)
    def treeLoc(self, use_gpu, if_stem, cutoff_thresh, conf_thresh, min_rad, max_gap, nms_thresh,custom_voxel_res_xy,custom_voxel_res_z):
        """Apply component filtering to the selected point cloud using 3D deep learning"""
        print(f"Apply TreeLoc extraction with use_gpu={use_gpu}")
        print(f"Currently selected model: {self.selected_model}")

        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd = pc.points()

                if len(pcd)<10000:
                    response = QMessageBox.question(None, "Confirmation Required", f"The point cloud has only {len(pcd)}. Make sure you select the correct point cloud(s). Do you want to continue?",
                                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                    if response != QMessageBox.StandardButton.Yes:
                        self.showNotification.emit("Operation cancelled by user", "info")
                        return False

                # Get selected model
                if not self.selected_model:
                    self.showNotification.emit("No model selected", "error")
                    return False

                model_name = self.selected_model
                print(f"Using model: {model_name}")

                # Configure paths
                config_file = os.path.join(self.current_directory, f'modules/treeisonet/{model_name}.json')
                model_path = os.path.join(self.model_local_path, f"{model_name}.pth")

                # Check if model exists
                if not self.checkModelExistence(model_path, model_name):
                    return False

                # Import DL filter module
                from modules.treeisonet.treeLoc import treeLoc

                self.progressUpdated.emit(5)

                # Check for tree filter field
                treefilter_field = pc.getScalarFieldIndexByName("treefilter")
                if treefilter_field >= 0:
                    treefilter = np.array(pc.getScalarField(treefilter_field).asArray()).astype(np.int32)
                    treefilter_ind = treefilter > 1.0
                    pcd_abg = pcd[treefilter_ind]
                else:
                    pcd_abg = pcd
                    treefilter_ind = None

                if if_stem:
                    stemcls_field = pc.getScalarFieldIndexByName("stemcls")
                    if stemcls_field < 0:  # ccPointCloud(point cloud),ccHObject(grouped)
                        self.showNotification.emit("Please extract stems points by running stemcls first", "warning")
                        self.progressUpdated.emit(0)
                        return False
                    stemcls = np.array(pc.getScalarField(stemcls_field).asArray()).astype(np.int32)
                    if treefilter_field >= 0:
                        stemcls=stemcls[treefilter_ind]
                    pcd_abg=pcd_abg[stemcls>1]

                # Create and configure the worker
                worker = Worker(treeLoc,
                                config_file,
                                pcd_abg,
                                model_path,
                                use_cuda=use_gpu,
                                if_stem=if_stem,
                                cutoff_thresh=cutoff_thresh,
                                custom_resolution=np.array([custom_voxel_res_xy,custom_voxel_res_xy,custom_voxel_res_z]),
                                progress_callback=self.process_events
                                )
                worker.progressUpdated.connect(self.progressUpdated)
                worker.finished.connect(lambda success, preds:
                                        self._handle_treeLoc_result(success, preds, pc,if_stem,treefilter_ind,conf_thresh,max_gap,min_rad,nms_thresh))
                worker.errorOccurred.connect(lambda error:
                                             self.showNotification.emit(f"Error in TreeLoc processing: {error}","error"))

                # Keep a reference to the worker
                self.workers.append(worker)
                worker.start()

                return True

        except Exception as e:
            self.showNotification.emit(f"Error in TreeLoc processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    def _handle_treeLoc_result(self, success, preds, pc,if_stem,treefilter_ind,conf_thresh,max_gap,min_rad,nms_thresh):
        """Handle the results from the worker thread for treeLoc"""
        if not success or preds is None:
            return

        try:
            # Run the main tree location algorithm
            pcd = pc.points()
            n_pts = len(pcd)
            # Process the results
            if if_stem:
                pred_treeloc_tops=preds
            else:
                pred_treeloc_conf_rads = np.zeros([n_pts, preds.shape[1]], dtype=np.float32)
                if treefilter_ind is not None:
                    pred_treeloc_conf_rads[treefilter_ind, :] = preds
                else:
                    pred_treeloc_conf_rads = preds

                # Post-processing to extract tree locations
                self.progressUpdated.emit(80)
                QApplication.instance().processEvents()

                from modules.treeisonet.treeLoc import postPeakExtraction
                pred_treeloc_tops = postPeakExtraction(
                    pred_treeloc_conf_rads[pred_treeloc_conf_rads[:, -2] > conf_thresh],
                    K=5,
                    max_gap=max_gap,
                    min_rad=min_rad,
                    nms_thresh=nms_thresh
                )
                # pred_treeloc_conf_rads, pred_treeloc_tops = results

                if pred_treeloc_conf_rads is not None:
                    # Update the radius scalar field
                    labels_field = pc.getScalarFieldIndexByName(f"treeloc_radius")
                    if labels_field < 0:
                        labels_field = pc.addScalarField(f"treeloc_radius")

                    sfArray = pc.getScalarField(labels_field).asArray()
                    sfArray[:] = pred_treeloc_conf_rads[:, -1]
                    pc.getScalarField(labels_field).computeMinAndMax()
                    pc.setCurrentDisplayedScalarField(labels_field)

                    # Update the confidence scalar field
                    labels_field = pc.getScalarFieldIndexByName(f"treeloc_conf")
                    if labels_field < 0:
                        labels_field = pc.addScalarField(f"treeloc_conf")

                    sfArray = pc.getScalarField(labels_field).asArray()
                    sfArray[:] = pred_treeloc_conf_rads[:, -2]
                    pc.getScalarField(labels_field).computeMinAndMax()
                    pc.setCurrentDisplayedScalarField(labels_field)
                    pc.showSF(True)

            # Set progress to 100%
            self.progressUpdated.emit(100)
            # Create location point cloud
            loc_pcd = pycc.ccPointCloud(f"{pc.getName()}_loc")
            self.showNotification.emit(f"Number of tree locations extracted: {str(len(pred_treeloc_tops))}", "error")

            for treeloc_top in pred_treeloc_tops:
                loc_pcd.addPoint(cccorelib.CCVector3(treeloc_top[0], treeloc_top[1], treeloc_top[2]))

            loc_pcd.setPointSize(16)

            pc.addChild(loc_pcd)
            CC.addToDB(loc_pcd)

            # Update UI
            CC.redrawAll()
            CC.updateUI()

            self.showNotification.emit(f"TreeLoc processing completed for {pc.getName()}", "success")

        except Exception as e:
            self.showNotification.emit(f"Error updating results: {str(e)}", "error")
            self.progressUpdated.emit(0)



    @Slot(float, float, float, float, result=bool)
    def postRefineTreeLoc(self, conf_thresh, min_rad, max_gap, nms_thresh):
        print(f"Re-run TreeLoc extractions")

        if not self.checkSelection():
            return False

        try:
            pcs = CC.getSelectedEntities()

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd = pc.points()

                conf_field = pc.getScalarFieldIndexByName(f"treeloc_conf")
                if conf_field < 0:
                    self.showNotification.emit("Please apply the TreeLoc first", "warning")
                    return False

                pred_treeloc_conf = np.array(pc.getScalarField(conf_field).asArray()).astype(np.float32)

                rad_field = pc.getScalarFieldIndexByName(f"treeloc_radius")
                if rad_field < 0:
                    self.showNotification.emit("Please apply the TreeLoc first", "warning")
                    return False

                pred_treeloc_rad = np.array(pc.getScalarField(rad_field).asArray()).astype(np.float32)
                pred_treeloc_conf_rads = np.concatenate([pcd[:, :3], pred_treeloc_conf[:, np.newaxis], pred_treeloc_rad[:, np.newaxis]], axis=1)

                from modules.treeisonet.treeLoc import postPeakExtraction

                # Set progress to 5%
                self.progressUpdated.emit(5)

                # Run the peak extraction
                filtered_data = pred_treeloc_conf_rads[pred_treeloc_conf_rads[:, -2] > conf_thresh]
                # QApplication.instance().processEvents()
                self.progressUpdated.emit(10)
                # Create and configure the worker
                worker = Worker(postPeakExtraction,
                                filtered_data,
                                K=5,
                                max_gap=max_gap,
                                min_rad=min_rad,
                                nms_thresh=nms_thresh,
                                progress_callback=self.process_events
                                )
                worker.progressUpdated.connect(self.progressUpdated)
                worker.finished.connect(lambda success, pred_treelocs:
                                        self._handle_postRefineTreeLoc_result(success, pred_treelocs, pc))
                worker.errorOccurred.connect(lambda error:
                                             self.showNotification.emit(f"Error in TreeLoc processing: {error}", "error"))

                # Keep a reference to the worker
                self.workers.append(worker)
                worker.start()

                return True

        except Exception as e:
            self.showNotification.emit(f"Error in TreeLoc processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    def _handle_postRefineTreeLoc_result(self, success, pred_treelocs, pc):
        """Handle the results from the worker thread for postRefineTreeLoc"""
        if not success or pred_treelocs is None:
            return

        try:
            # Set progress to 100%
            self.progressUpdated.emit(100)

            # Create location point cloud
            loc_pcd = pycc.ccPointCloud(f"{pc.getName()}_loc")
            self.showNotification.emit(f"Number of tree locations extracted: {str(len(pred_treelocs))}", "error")

            for pred_treeloc in pred_treelocs:
                loc_pcd.addPoint(cccorelib.CCVector3(pred_treeloc[0], pred_treeloc[1], pred_treeloc[2]))

            loc_pcd.setPointSize(16)

            pc.addChild(loc_pcd)
            CC.addToDB(loc_pcd)

            # Update UI
            CC.redrawAll()
            CC.updateUI()

            self.showNotification.emit(f"TreeLoc processing completed for {pc.getName()}", "success")

        except Exception as e:
            self.showNotification.emit(f"Error updating results: {str(e)}", "error")
            self.progressUpdated.emit(0)

    @Slot(bool, float, float, result=bool)
    def treeOff(self, use_gpu, custom_voxel_res_xy, custom_voxel_res_z):
        """Apply component filtering to the selected point cloud using 3D deep learning"""
        print(f"Apply TreeOff segmentation with use_gpu={use_gpu}")
        print(f"Currently selected model: {self.selected_model}")

        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()
            # Get selected model
            if not self.selected_model:
                self.showNotification.emit("No model selected", "error")
                return False

            model_name = self.selected_model
            print(f"Using model: {model_name}")

            # Configure paths
            config_file = os.path.join(self.current_directory, f'modules/treeisonet/{model_name}.json')
            model_path = os.path.join(self.model_local_path, f"{model_name}.pth")

            # Check if model exists
            if not self.checkModelExistence(model_path,model_name):
                return False

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd = pc.points()

                if pc.getChildrenNumber() == 0:
                    self.showNotification.emit("Please extract tree locations by running TreeLoc first", "warning")
                    return False

                iter = 0
                while (iter < pc.getChildrenNumber()):
                    if type(pc.getChild(iter)).__name__ == 'ccPointCloud':
                        break
                    iter += 1
                if iter == pc.getChildrenNumber():
                    self.showNotification.emit(
                        "Please ensure tree location point cloud placed as a child of the selected point cloud",
                        "warning")
                    self.progressUpdated.emit(0)
                    return False

                treeloc = pc.getChild(iter).points()
                if len(treeloc) == 0:  # ccPointCloud(point cloud),ccHObject(grouped)
                    self.showNotification.emit(
                        "No tree location points. Please extract tree locations by running TreeLoc first", "warning")
                    self.progressUpdated.emit(0)
                    return False

                # Import DL filter module
                from modules.treeisonet.treeOff import treeOff

                # Set progress to 0%
                self.progressUpdated.emit(5)

                treefilter_field = pc.getScalarFieldIndexByName("treefilter")
                if treefilter_field >= 0:
                    treefilter = np.array(pc.getScalarField(treefilter_field).asArray()).astype(np.int32)
                    treefilter_ind = treefilter > 1.0
                    pcd_abg = pcd[treefilter_ind]
                else:
                    pcd_abg = pcd
                    treefilter_ind = None


                # Create and configure the worker
                worker = Worker(treeOff,
                                config_file,
                                pcd_abg,
                                treeloc,
                                model_path,
                                use_cuda=use_gpu,
                                custom_resolution=np.array([custom_voxel_res_xy,custom_voxel_res_xy,custom_voxel_res_z]),
                                progress_callback=self.process_events
                                )
                worker.progressUpdated.connect(self.progressUpdated)
                worker.finished.connect(lambda success, preds:
                                        self._handle_treeOff_result(success, preds, pc, treefilter_ind))
                worker.errorOccurred.connect(lambda error:self.showNotification.emit(f"Error in TreeOff processing: {error}","error"))

                # Keep a reference to the worker
                self.workers.append(worker)
                worker.start()

                return True

        except Exception as e:
            self.showNotification.emit(f"Error in TreeOff processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    def _handle_treeOff_result(self, success, preds, pc, treefilter_ind):
        """Handle the results from the worker thread for treeOff"""
        if not success or preds is None:
            return

        try:
            # Set progress to 100%
            self.progressUpdated.emit(100)

            # Process the results
            pred_treeitc = np.zeros(len(pc.points()), dtype=np.int32)
            if treefilter_ind is not None:
                pred_treeitc[treefilter_ind] = preds
            else:
                pred_treeitc = preds

            # Update CloudCompare scalar field
            labels_field = pc.getScalarFieldIndexByName(f"treeoff")
            if labels_field < 0:
                labels_field = pc.addScalarField(f"treeoff")

            sfArray = pc.getScalarField(labels_field).asArray()
            sfArray[:] = pred_treeitc
            pc.getScalarField(labels_field).computeMinAndMax()
            pc.setCurrentDisplayedScalarField(labels_field)
            pc.showSF(True)

            # Update UI
            CC.redrawAll()
            CC.updateUI()

            self.showNotification.emit(f"TreeOff processing completed for {pc.getName()}", "success")
            return True

        except Exception as e:
            self.showNotification.emit(f"Error in TreeOff processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    @Slot(float,float,result=bool)
    def stemClusterSP(self,resolution=0.06,max_gap=0.3):
        print("Apply stemClusterSP")
        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()
            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False
                # Get point cloud data
                pcd = pc.points()

                self.progressUpdated.emit(5)

                stemcls_field = pc.getScalarFieldIndexByName("stemcls")
                if stemcls_field < 0:  # ccPointCloud(point cloud),ccHObject(grouped)
                    self.showNotification.emit("Please extract stems points by running stemcls first", "warning")
                    self.progressUpdated.emit(0)
                    return False
                stemcls = np.array(pc.getScalarField(stemcls_field).asArray()).astype(np.int32)

                if pc.getChildrenNumber() == 0:
                    self.showNotification.emit("Please extract stems locations by running treeloc first", "warning")
                    self.progressUpdated.emit(0)
                    return False
                iter = 0
                while (iter < pc.getChildrenNumber()):
                    # self.show_info_messagebox((type(pc.getChild(iter)).__name__), "warning")
                    if type(pc.getChild(iter)).__name__ == 'ccPointCloud':
                        break
                    iter += 1
                if iter == pc.getChildrenNumber():
                    self.showNotification.emit("Please ensure stem_base point cloud placed as a child of the selected point cloud", "warning")
                    self.progressUpdated.emit(0)
                    return False

                stembase = pc.getChild(iter).points()
                if len(stembase) == 0:  # ccPointCloud(point cloud),ccHObject(grouped)
                    self.showNotification.emit("No stem points. Please extract stems locations by running treeloc first", "warning")
                    self.progressUpdated.emit(0)
                    return False

                from modules.treeisonet.stemCluster import shortestpath3D

                # Create and configure the worker
                worker = Worker(shortestpath3D,
                                pcd,
                                stemcls,
                                stembase,
                                min_res=resolution,
                                max_isolated_distance=max_gap,
                                progress_callback=self.process_events
                                )

                worker.progressUpdated.connect(self.progressUpdated)
                worker.finished.connect(lambda success, preds:self._handle_stemClusterSP_result(success, preds, pc))
                worker.errorOccurred.connect(lambda error:self.showNotification.emit(f"Error in clustering stem points: {str(error)}", "error"))

                # Keep a reference to the worker
                self.workers.append(worker)
                worker.start()

                return True
        except Exception as e:
            self.showNotification.emit(f"Error in clustering stem points: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    def _handle_stemClusterSP_result(self, success, stemoff, pc):
        """Handle the results from the worker thread for stemClusterSP"""
        if not success or stemoff is None:
            return

        try:
            # Set progress to 100%
            self.progressUpdated.emit(100)
            stemoff_field = pc.getScalarFieldIndexByName("stemoff")
            if stemoff_field < 0:
                stemoff_field = pc.addScalarField("stemoff")
            sfArray = pc.getScalarField(stemoff_field).asArray()
            sfArray[:] = stemoff
            pc.getScalarField(stemoff_field).computeMinAndMax()  # must call this before the scalar field is updated in CC
            pc.setCurrentDisplayedScalarField(stemoff_field)
            pc.showSF(True)

            CC.redrawAll()
            CC.updateUI()

            self.showNotification.emit(f"stemClusterSP processing completed for {pc.getName()}", "success")

            return True
        except Exception as e:
            self.showNotification.emit(f"Error in stemClusterSP processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    @Slot(float,int,float,float,result=bool)
    def crownClusterSP(self,resolution=0.06,K=5,reg_strength=1.0,max_gap=0.3):
        print("Apply crownClusterSP")
        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()
            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd0 = pc.points()
                pcd=pcd0[:,:3]-np.min(pcd0[:,:3],0)
                # n_pts=len(pcd)

                stemoff_field = pc.getScalarFieldIndexByName("stemoff")
                if stemoff_field < 0:  # ccPointCloud(point cloud),ccHObject(grouped)
                    self.showNotification.emit("Please isolate stems points by running stemClusterSP first", "warning")
                    return False
                stemoff = np.array(pc.getScalarField(stemoff_field).asArray()).astype(np.int32)

                self.progressUpdated.emit(5)

                treefilter_field = pc.getScalarFieldIndexByName("treefilter")
                if treefilter_field >= 0:
                    treefilter = np.array(pc.getScalarField(treefilter_field).asArray()).astype(np.int32)
                    treefilter_ind = treefilter > 1.0
                    pcd_abg = pcd[treefilter_ind,:3]
                    stemoff_abg = stemoff[treefilter_ind]
                else:
                    pcd_abg = pcd[:,:3]
                    stemoff_abg = stemoff
                    treefilter_ind = None

                from modules.treeisonet.crownCluster import init_cutpursuit

                    # print("Starting init_segs")
                    # init_segs, n_segs = init_cutpursuit(pcd_abg, K=K, reg_strength=reg_strength, resolution=resolution,progress_callback=wrapped_callback)
                    # print("Finished init_segs")
                    # pred_itc = shortestpath3D(pcd_abg, stemoff_abg, init_segs, min_res=resolution,max_isolated_distance=max_gap,progress_callback=wrapped_callback)
                    # print("Finished clustering")
                    # itc = np.zeros(n_pts, dtype=np.int32)
                    # if treefilter_ind is not None:
                    #     itc[treefilter_ind] = pred_itc
                    # else:
                    #     itc = pred_itc
                    # return itc

                # Create and configure the worker
                worker = Worker(init_cutpursuit,pcd_abg, min_res=resolution, K=K, reg_strength=reg_strength, progress_callback=self.process_events)
                worker.progressUpdated.connect(self.progressUpdated)
                worker.finished.connect(lambda success, results:self._handle_crownClusterSP_result(success, results, pc,pcd_abg,treefilter_ind, stemoff_abg,resolution,max_gap))
                worker.errorOccurred.connect(lambda error:self.showNotification.emit(f"Error in clustering crowns to stems: {str(error)}", "error"))

                # Keep a reference to the worker
                self.workers.append(worker)
                worker.start()
                return True

        except Exception as e:
            self.showNotification.emit(f"Error in clustering crowns to stems: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False


    def _handle_crownClusterSP_result(self, success, results, pc, pcd_abg,treefilter_ind, stemoff_abg,resolution,max_gap):
        """Handle the results from the worker thread for crownClusterSP"""
        if not success or results is None:
            return

        try:
            init_segs, n_segs = results

            from modules.treeisonet.crownCluster import shortestpath3D
            pred_itc = shortestpath3D(pcd_abg, stemoff_abg, init_segs, min_res=resolution,max_isolated_distance=max_gap)
            print("Finished clustering")
            itc = np.zeros(len(pc.points()), dtype=np.int32)
            if treefilter_ind is not None:
                itc[treefilter_ind] = pred_itc
            else:
                itc = pred_itc

            # Set progress to 100%
            self.progressUpdated.emit(100)
            itc_field = pc.getScalarFieldIndexByName("itc")
            if itc_field < 0:
                itc_field = pc.addScalarField("itc")
            sfArray = pc.getScalarField(itc_field).asArray()

            sfArray[:] = itc
            pc.getScalarField(itc_field).computeMinAndMax()  # must call this before the scalar field is updated in CC
            pc.setCurrentDisplayedScalarField(itc_field)
            pc.showSF(True)
            CC.redrawAll()
            CC.updateUI()

            self.showNotification.emit(f"crownClusterSP processing completed for {pc.getName()}", "success")

            return True
        except Exception as e:
            self.showNotification.emit(f"Error in crownClusterSP processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False


    @Slot(bool, result=bool)
    def crownOff(self, use_gpu):
        """Apply component filtering to the selected point cloud using 3D deep learning"""
        print(f"Apply crownoff with use_gpu={use_gpu}")
        print(f"Currently selected model: {self.selected_model}")

        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()

            model_name = self.selected_model
            print(f"Using model: {model_name}")

            # Configure paths
            config_file = os.path.join(self.current_directory, f'modules/treeisonet/{model_name}.json')
            model_path = os.path.join(self.model_local_path, f"{model_name}.pth")

            # Check if model exists
            if not self.checkModelExistence(model_path,model_name):
                return False

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd = pc.points()
                # Get selected model
                if not self.selected_model:
                    self.showNotification.emit("No model selected", "error")
                    return False

                # Import DL filter module
                # current_script_path = os.path.dirname(os.path.realpath(__file__))
                # sys.path.append(current_script_path)
                from modules.treeisonet.crownOff import crownOff
                # Set progress to 0%
                self.progressUpdated.emit(5)

                itc_field = pc.getScalarFieldIndexByName(f"stemoff")
                if itc_field < 0:
                    self.showNotification.emit("Please apply the StemClustering SP first", "warning")
                    self.progressUpdated.emit(0)
                    return
                stem_id = np.array(pc.getScalarField(itc_field).asArray()).astype(np.int32)

                treefilter_field = pc.getScalarFieldIndexByName("treefilter")
                if treefilter_field >= 0:
                    treefilter = np.array(pc.getScalarField(treefilter_field).asArray()).astype(np.int32)
                    treefilter_ind = treefilter > 1.0
                    pcd_abg = pcd[treefilter_ind]
                    stem_id=stem_id[treefilter_ind]
                else:
                    pcd_abg = pcd
                    treefilter_ind = None

                # Create and set up the worker
                worker = Worker(crownOff,
                                config_file,
                                pcd_abg,
                                stem_id,
                                model_path,
                                use_cuda=use_gpu,
                                progress_callback=self.process_events
                                )
                worker.progressUpdated.connect(self.progressUpdated)
                worker.finished.connect(lambda success, preds: self._handle_crownoff_result(success, preds, pc,treefilter_ind))
                worker.errorOccurred.connect(lambda error: self.showNotification.emit(f"Error in crownoff processing: {error}", "error"))

                # Keep a reference to the worker
                self.workers.append(worker)
                worker.start()

                return True

        except Exception as e:
            self.showNotification.emit(f"Error in crownoff processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

    def _handle_crownoff_result(self, success, preds, pc,treefilter_ind):
        """Handle the results from the worker thread for crownOff"""
        if not success or preds is None:
            return
        self.progressUpdated.emit(100)
        try:
            # Process the results
            pred_treeitc = np.zeros(len(pc.points()), dtype=np.int32)
            if treefilter_ind is not None:
                pred_treeitc[treefilter_ind] = preds
            else:
                pred_treeitc = preds
            # Update CloudCompare scalar field
            labels_field = pc.getScalarFieldIndexByName("itc")
            if labels_field < 0:
                labels_field = pc.addScalarField("itc")

            sfArray = pc.getScalarField(labels_field).asArray()
            sfArray[:] = pred_treeitc
            pc.getScalarField(labels_field).computeMinAndMax()
            pc.setCurrentDisplayedScalarField(labels_field)
            pc.showSF(True)

            # Update UI
            CC.redrawAll()
            CC.updateUI()

            self.showNotification.emit(f"CrownOff processing completed for {pc.getName()}", "success")

        except Exception as e:
            self.showNotification.emit(f"Error updating results: {str(e)}", "error")
            self.progressUpdated.emit(0)


    @Slot(float,result=bool)
    def treeStat(self,dtm_resolution):
        """Apply component filtering to the selected point cloud using 3D deep learning"""
        print("Apply TreeStat")
        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd = pc.points()


                from modules.treeisonet.treeStat import treeStat

                # Set progress to 0%
                self.progressUpdated.emit(5)

                itc_field = pc.getScalarFieldIndexByName(f"treeoff")
                if itc_field < 0:
                    itc_field = pc.getScalarFieldIndexByName(f"itc")
                if itc_field < 0:
                    self.showNotification.emit("Please apply the TreeOff first", "warning")
                    self.progressUpdated.emit(0)
                    return
                itc_id = np.array(pc.getScalarField(itc_field).asArray()).astype(np.int32)

                treefilter_field = pc.getScalarFieldIndexByName(f"treefilter")
                if treefilter_field>=0:
                    treefilter = np.array(pc.getScalarField(treefilter_field).asArray()).astype(np.int32)
                else:
                    treefilter=None

                outpath = os.path.join(self.log_local_path, f"{pc.getName()}_treestat.csv")
                global_shift=pc.getGlobalShift()
                # print(global_shift)
                pcd_min=np.array([-global_shift.x,-global_shift.y,-global_shift.z])
                treeStat(pcd,itc_id,pcd_min=pcd_min,treefilter=treefilter,outpath=outpath,dtm_resolution=dtm_resolution,progress_callback=lambda p: self.progressUpdated.emit(p))
                self.showNotification.emit(f"TreeStat completed {pc.getName()}. Please open the output folder.", "success")
                self.progressUpdated.emit(100)
                return True
        except Exception as e:
            self.showNotification.emit(f"Error in extracting tree stats: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False



    @Slot(int, float, int, float, result=bool)
    def applyQSMInitSegmentation(self, stem_k, stem_strength, branch_k, branch_strength):
        """Apply initial segmentation for QSM"""
        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd0 = pc.points()
                pcd=pcd0[:,:3]-np.min(pcd0[:,:3],0)
                n_pts = len(pcd)

                # Check for stemcls field
                stemcls_field = pc.getScalarFieldIndexByName("stemcls")
                if stemcls_field < 0:
                    self.showNotification.emit("Please extract stem points by running stemcls first", "warning")
                    return False

                stemcls = np.array(pc.getScalarField(stemcls_field).asArray()).astype(np.float32)

                # Combine point coordinates with stem classification
                pcd_with_class = np.concatenate([pcd.astype(np.float32), stemcls[:, np.newaxis]], axis=1)

                # Check for branch classification
                branchcls_field = pc.getScalarFieldIndexByName("branchcls")
                if branchcls_field >= 0:
                    branchcls = np.array(pc.getScalarField(branchcls_field).asArray()).astype(np.float32)
                    branch_ind = branchcls > 1.0
                    pcd_with_class = pcd_with_class[branch_ind]

                # Import QSM module
                from modules.qsm import applyQSM

                # Set progress to 0%
                self.progressUpdated.emit(5)

                # Apply initial segmentation
                init_segs_labels = applyQSM.initSegmentation(
                    pcd_with_class,
                    stem_k,
                    stem_strength,
                    branch_k,
                    branch_strength,
                    progress_callback=lambda p: self.progressUpdated.emit(p)
                )

                # Prepare results for all points
                init_segs = np.zeros(n_pts, dtype=np.int32)
                if branchcls_field >= 0:
                    init_segs[branch_ind] = init_segs_labels
                else:
                    init_segs = init_segs_labels

                # Update CloudCompare scalar field
                init_segs_field = pc.getScalarFieldIndexByName("init_segs")
                if init_segs_field < 0:
                    init_segs_field = pc.addScalarField("init_segs")

                sfArray = pc.getScalarField(init_segs_field).asArray()
                sfArray[:] = init_segs
                pc.getScalarField(init_segs_field).computeMinAndMax()
                pc.setCurrentDisplayedScalarField(init_segs_field)
                pc.showSF(True)

                # Update UI
                CC.redrawAll()
                CC.updateUI()

                self.progressUpdated.emit(100)
                self.showNotification.emit(f"Initial segmentation completed for {pc.getName()}", "success")

            return True

        except Exception as e:
            self.showNotification.emit(f"Error in initial segmentation: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False



    @Slot(float, float, result=bool)
    def applyQSM(self, gap_connectivity, max_gap):
        """Apply QSM to create tree structure models"""
        if not self.checkSelection():
            return False

        try:
            # Get selected entities
            pcs = CC.getSelectedEntities()

            for pc in pcs:
                if self.checkPointCloudType(type(pc).__name__):
                    return False

                # Get point cloud data
                pcd = pc.points()
                n_pts = len(pcd)

                # Check for stemcls field
                stemcls_field = pc.getScalarFieldIndexByName("stemcls")
                if stemcls_field < 0:
                    self.showNotification.emit("Please extract stem points by running stemcls first", "warning")
                    return False

                # Check for initial segmentation
                init_segs_field = pc.getScalarFieldIndexByName("init_segs")
                if init_segs_field < 0:
                    self.showNotification.emit("Please run initial segmentation first", "warning")
                    return False

                stemcls = np.array(pc.getScalarField(stemcls_field).asArray()).astype(np.float32)
                init_segs = np.array(pc.getScalarField(init_segs_field).asArray()).astype(np.float32)

                # Normalize stem class values
                stemcls = stemcls - np.min(stemcls)

                # Combine point coordinates with stem classification and initial segmentation
                pcd_with_class = np.concatenate([
                    pcd.astype(np.float32),
                    stemcls[:, np.newaxis],
                    init_segs[:, np.newaxis]
                ], axis=1)

                # Check for branch classification
                branchcls_field = pc.getScalarFieldIndexByName("branchcls")
                if branchcls_field >= 0:
                    branchcls = np.array(pc.getScalarField(branchcls_field).asArray()).astype(np.float32)
                    branch_ind = branchcls > 1.0
                    pcd_with_class = pcd_with_class[branch_ind]

                # Import QSM module
                from modules.qsm import applyQSM

                # Set progress to 0%
                self.progressUpdated.emit(5)

                # Apply QSM
                tree, segs_centroids, segs_labels, tree_centroid_radius = applyQSM.applyQSM(
                    pcd_with_class,
                    max_connectivity_search_distance=gap_connectivity,
                    occlusion_distance_cutoff=max_gap,
                    progress_callback=lambda p: self.progressUpdated.emit(p)
                )

                # Create branch medial structure in CloudCompare
                pcd_wrapper = pycc.ccHObject(f"{pc.getName()}_branch_medial")

                for i, branch in enumerate(tree):
                    branch_medial_pcd = pycc.ccPointCloud(f"{pc.getName()}_branch_medial")

                    for node in branch:
                        branch_medial_pcd.addPoint(cccorelib.CCVector3(
                            segs_centroids[node][0],
                            segs_centroids[node][1],
                            segs_centroids[node][2]
                        ))

                    branch_polyline = pycc.ccPolyline(branch_medial_pcd)
                    branch_polyline.setClosed(False)
                    branch_polyline.addPointIndex(0, branch_medial_pcd.size())

                    if i == 0:
                        branch_polyline.setName(f"Stem")
                    else:
                        branch_polyline.setName(f"Branch_{i}")

                    pcd_wrapper.addChild(branch_polyline)
                    CC.addToDB(branch_polyline)

                CC.addToDB(pcd_wrapper)

                # Save tree structure to OBJ and XML files
                obj_path = os.path.join(self.log_local_path, f"{pc.getName()}_woodobj.obj")
                xml_path = os.path.join(self.log_local_path, f"{pc.getName()}_wood.xml")

                applyQSM.saveTreeToObj(tree_centroid_radius, obj_path)
                applyQSM.saveTreeToXML(tree, tree_centroid_radius, xml_path)

                self.progressUpdated.emit(90)

                # Load the OBJ file into CloudCompare
                params = pycc.FileIOFilter.LoadParameters()
                params.parentWidget = CC.getMainWindow()
                obj = CC.loadFile(obj_path, params)

                # Update segmentation scalar field
                segs_field = pc.getScalarFieldIndexByName("segs")
                if segs_field < 0:
                    segs_field = pc.addScalarField("segs")

                sfArray = pc.getScalarField(segs_field).asArray()

                if branchcls_field >= 0:
                    sfArray[:] = np.zeros(n_pts)
                    sfArray[branch_ind] = segs_labels
                else:
                    sfArray[:] = segs_labels

                pc.getScalarField(segs_field).computeMinAndMax()
                pc.setCurrentDisplayedScalarField(segs_field)
                pc.showSF(True)

                # Update UI
                CC.redrawAll()
                CC.updateUI()

                self.progressUpdated.emit(100)
                self.showNotification.emit(f"QSM processing completed for {pc.getName()}", "success")

            return True

        except Exception as e:
            self.showNotification.emit(f"Error in QSM processing: {str(e)}", "error")
            self.progressUpdated.emit(0)
            return False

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

    @Slot(str, result=str)
    def getSelectedModel(self, model_name):
        """Store and return the currently selected model from the UI"""
        print(f"Python received selected model: {model_name}")
        # Store the selected model name for use in other methods
        self.selected_model = model_name
        return model_name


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
    QSplitter,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap


class SelectableSvgChart(QWidget):
    """Render an SVG as a true vector chart whose TEXT is selectable.

    QSvgWidget draws everything (including text) as flat graphics, so text cannot
    be selected. Instead we put the SVG's shapes on a QGraphicsScene as the
    background, and add each <text> element as a real selectable QGraphicsTextItem
    on top. The view scales to fit while keeping aspect ratio.
    """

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

    def resizeEvent(self, event):
        self._view.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        super().resizeEvent(event)

    def showEvent(self, event):
        self._view.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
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

    Filters the backend's model list by a name prefix (and optional sensor token)
    the same way the web UI did, and wires the buttons to the backend slots.
    """

    def __init__(self, backend, prefix, on_selected, sensor_getter=None, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.prefix = prefix
        self.sensor_getter = sensor_getter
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
        """(Re)populate from backend.getModelList(), filtered by prefix + sensor."""
        try:
            data = json.loads(self.backend.getModelList())
            models = data.get("models", [])
        except Exception:
            models = []
        sensor = self.sensor_getter() if self.sensor_getter else None
        self.combo.blockSignals(True)
        self.combo.clear()
        for m in models:
            if not m.startswith(self.prefix):
                continue
            if sensor and f"_{sensor}_" not in m and not m.startswith(f"{self.prefix}_{sensor}"):
                continue
            self.combo.addItem(m)
        self.combo.blockSignals(False)
        if self.combo.count():
            self._changed(self.combo.currentText())

    def _changed(self, name):
        if name:
            self.backend.getSelectedModel(name)
            if self.on_selected:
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
        self.tabs.currentChanged.connect(self._on_tab_changed)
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

    def _on_tab_changed(self, _index):
        """Re-assert the active tab's selected model so the backend's single
        selected_model matches the visible tab (each tab has its own dropdown)."""
        for attr in ("tf_models", "tin_models", "wc_models", "uf_models"):
            sel = getattr(self, attr, None)
            if sel is not None and sel.isVisible() and sel.current():
                self.backend.getSelectedModel(sel.current())
                break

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
            sensor_getter=self._tf_sensor_token)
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
        is_als = self.tf_als.isChecked()
        # Re-assert this tab's selected model (web UI reads it at apply time).
        if self.tf_models.current():
            self.backend.getSelectedModel(self.tf_models.current())
        # Mirror the web UI: treefilter component, bottom-only when ALS, subfolder 'filter'.
        self.backend.compFilter(self.gpu_global.isChecked(), "treefilter", is_als, "filter")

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
        # Qt's SVG engine only supports SVG Tiny (no <style>/CSS), so we prefer the
        # flattened dl_visualization_qt.svg (CSS classes inlined as attributes),
        # falling back to the original if the flattened one isn't present.
        base_dir = os.path.dirname(os.path.realpath(__file__))
        svg_path = os.path.join(base_dir, "dl_visualization_qt.svg")
        if not os.path.exists(svg_path):
            svg_path = os.path.join(base_dir, "dl_visualization.svg")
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
            "Non-AI methods are also optional. You can manually edit intermediate results."))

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
        vrow = QHBoxLayout()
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
        sensor.addLayout(vrow)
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
            self.backend, "treeisonet", on_selected=lambda n: None,
            sensor_getter=self._tin_sensor_token)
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
            # mimic .disabled opacity cue
            frame.setStyleSheet("" if on else "QFrame#moduleBox { color:#aaa; }")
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
        gpu = self.gpu_global.isChecked()
        model = self.tin_models.current()
        if model:
            self.backend.getSelectedModel(model)
        if self.tin_m_stemcls.isChecked():
            self.backend.compFilter(gpu, "stemcls", False, "treeisonet")
        elif self.tin_m_treeloc.isChecked():
            if_stem = ("tls" in model) or ("uav" in model)
            vx = self.tin_vox_xy.value() if self.tin_vox_custom.isChecked() else 0.0
            vz = self.tin_vox_z.value() if self.tin_vox_custom.isChecked() else 0.0
            self.backend.treeLoc(gpu, if_stem, self.tin_cutoff.value(), self.tin_conf.value(),
                                 self.tin_minrad.value(), self.tin_maxgap.value(),
                                 self.tin_nms.value(), vx, vz)
        elif self.tin_m_treeoff.isChecked():
            vx = self.tin_vox_xy.value() if self.tin_vox_custom.isChecked() else 0.0
            vz = self.tin_vox_z.value() if self.tin_vox_custom.isChecked() else 0.0
            self.backend.treeOff(gpu, vx, vz)
        elif self.tin_m_sp.isChecked():
            self.backend.stemClusterSP(self.tin_sp_res.value(), self.tin_sp_gap.value())
        elif self.tin_m_crownoff.isChecked():
            self.backend.crownOff(gpu)
        elif self.tin_m_treeisosp.isChecked():
            self.backend.crownClusterSP(self.tin_cc_res.value(), self.tin_cc_k.value(),
                                        self.tin_cc_lambda.value(), self.tin_cc_gap.value())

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
            sensor_getter=self._wc_comp_token)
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
        comp = self._wc_comp_token()  # 'stem' -> stemcls, 'branch' -> branchcls
        if self.wc_models.current():
            self.backend.getSelectedModel(self.wc_models.current())
        self.backend.compFilter(self.gpu_global.isChecked(), f"{comp}cls", False, "filter")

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
        if self.uf_models.current():
            self.backend.getSelectedModel(self.uf_models.current())
        # Urban scene multi-class filter; mirrors the web 'urbanfilter' component.
        self.backend.compFilter(self.gpu_global.isChecked(), "urbanfilter", False, "filter")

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
        if hasattr(self.backend, "workers"):
            for w in self.backend.workers:
                if w.isRunning():
                    w.terminate()
                    w.wait(3000)
            self.backend.workers.clear()
        super().closeEvent(event)


# Keep a module-level reference so the window is not garbage-collected while
# CloudCompare's event loop owns it.
_treeaibox_window = None


def _launch():
    global _treeaibox_window
    app = QApplication.instance()
    running_inside_cc = app is not None  # CloudCompare already has a QApplication

    if app is None:
        # Standalone (run outside CloudCompare): we own the app + event loop.
        app = QApplication(sys.argv)

    _treeaibox_window = TreeAIBoxNative()
    _treeaibox_window.show()

    if not running_inside_cc:
        # Only drive our own loop when standalone. Inside CloudCompare we must
        # NOT call app.exec() (it would nest a second event loop) nor sys.exit()
        # (it would raise SystemExit and tear down CloudCompare). CloudCompare's
        # existing event loop drives the window once we return.
        sys.exit(app.exec())


if __name__ == "__main__":
    _launch()

