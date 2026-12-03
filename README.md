([Français](#plugin-treeaibox-pour-cloudcompare))

# <img src="https://github.com/NRCan/TreeAIBox/blob/b0918d50b1343d62e1b518c29cd50d38f801b359/treeaibox-header.bmp" alt="treeaibox_logo" width="60"/> TreeAIBox CloudCompare Plugin

A CloudCompare Python plugin providing a unified GUI for a suite of LiDAR processing modules targeting forest and tree analysis.

It enables forestry practitioners and researchers to interactively process 3D LiDAR data within the open-source CloudCompare software.

This aligns with the idea that agentic AI should first break down tasks into sub-questions and then fine-tune smaller, specialized vision models—an approach that can be both more effective and more cost-efficient than relying solely on large language models.

## 📖 Overview

TreeAIBox brings together five LiDAR-processing workflows in a single GUI. What changed in each version is in the [release notes](CHANGELOG.md).

- **TreeFiltering**  
  Supervised deep-learning filtering to separate understory and overstory points.
  
- **TreeisoNet**  
  End-to-end crown segmentation pipeline (StemCls → TreeLoc → TreeOff → CrownOff3D), allowing manual editing.
  
- **WoodCls**  
  3D stem & branch classification on TLS data.
  
- **QSM**  
  Plot-level skeletonization and export of tree structure to XML/OBJ.

- **UrbanFiltering**  
  Supervised deep learning–based filtering to classify urban scenes into seven categories: 1 = ground, 2 = vegetation, 3 = vehicles (cars+trucks), 4 = powerlines, 5 = fences, 6 = poles, 7 = buildings.


## 🚀 Features

- **35 pretrained AI models**  
  13 new models based on SAM 2.1 and 22 lightweight or distilled SegFormer models, fine-tuned with carefully annotated datasets; downloaded from the GitHub release when first used.
  
- **3D targeted**  
  Operates directly on raw 3D point clouds—no CHM or raster inputs—using voxel-based AI architectures for both training and inference.
  
- **Sensor, scene, and resolution options**  
  Supports TLS, ALS, and UAV LiDAR across boreal, mixedwood, reclamation, and urban forest types.
  
- **GPU acceleration toggle**  
  Runs on either GPU (CUDA) or CPU for flexibility.
  
- **Native Qt UI framework**  
  Features resizable windows and modular UI components built on PySide6.
  
- **Interactive parameter controls**  
  Allow certain result customization using adjustable parameters.
  
- **Open source**  
  Fully Python-based (except for pretrained model files); outputs include scalar fields, point clouds, and exportable files.
  
- **Command line**  
  The `treeaibox` command runs every step on LAS/LAZ files without CloudCompare, and `treeaibox test` checks every model and step on small example clouds.
  
- **Windows installer**  
  Installs the TreeAIBox package and everything it needs into its own environment; CloudCompare then lists the plugin by itself.

## 🛠️ Installation

CloudCompare ships its **own embedded Python**, so you do **not** need to install Python yourself. Pick your operating system below.

> ℹ️ **Internet access is required** — the installer downloads the AI/runtime packages (≈ 2.5 GB with CUDA).
> 🔁 **After updating CloudCompare, simply run the installer again** — when CloudCompare's Python version has changed, it builds the environment anew for it.

### 🖥️ Windows — one-click installer (recommended)

1. Install the latest **CloudCompare** from [cloudcompare.org/release](https://www.cloudcompare.org/release/).
2. Download **`TreeAIBox_Plugin_Installer.exe`** from the [releases page](https://github.com/NRCan/TreeAIBox/releases).
3. **Double-click** it and follow the prompts — **no administrator rights needed**.

The installer finds CloudCompare (or takes the folder you select), reads its Python version, and installs the packages validated for that version: CloudCompare builds with Python 3.12 and with Python 3.13 are both supported. For an NVIDIA GPU it installs the CUDA build of PyTorch that the graphics driver supports, otherwise the CPU build. It builds an isolated environment in your user folder (`%LOCALAPPDATA%\TreeAIBox`), installs the TreeAIBox package with all its dependencies and the matching PySide6 (Qt) version, and points CloudCompare at the environment automatically. Because everything lives in your user folder rather than inside CloudCompare, it is not disturbed when CloudCompare is upgraded. Restart CloudCompare when it finishes, then launch **TreeAIBox** from the **Plugins** list on the Python plugin toolbar.

### 🍎 macOS

1. Install a CloudCompare build that includes the Python plugin.
2. Download or clone this repository.
3. In Terminal, from the repository folder, run **`python3 install.py`**. It builds an isolated environment matching CloudCompare's Python and installs TreeAIBox with all its packages (CPU + Apple **Metal/MPS**; CUDA does not exist on macOS).
4. In CloudCompare: **Plugins → Python Plugin → Show Settings → "local"**, and select the environment folder it prints (`~/Library/Application Support/TreeAIBox/env`). Restart CloudCompare; TreeAIBox is then in the Python plugin's **Plugins** list.

### 🐧 Linux

1. Install a CloudCompare build that includes the Python plugin.
2. Download or clone this repository.
3. From the repository folder, run **`python3 install.py`**. It installs TreeAIBox with all its packages (CUDA for NVIDIA GPUs, otherwise CPU) into an isolated environment.
4. In CloudCompare: **Plugins → Python Plugin → Show Settings → "local"**, select the printed environment folder (`~/.local/share/TreeAIBox/env`). Restart CloudCompare; TreeAIBox is then in the Python plugin's **Plugins** list.

### 🔧 Advanced / manual (any OS)

`install.py` is the cross-platform installer. It also accepts options when run with **CloudCompare's own Python**:

```bash
"<CloudCompare-python>" install.py             # build environment + install TreeAIBox
"<CloudCompare-python>" install.py --gpu cpu   # force CPU PyTorch
"<CloudCompare-python>" install.py --recreate  # rebuild the environment from scratch
```

On Windows the script sets CloudCompare to use the environment. On macOS and Linux, point CloudCompare at the printed environment via **Plugins → Python Plugin → Show Settings → "local"**.

The Windows installer can run unattended: `TreeAIBox_Plugin_Installer.exe /S`, with `/CC=<CloudCompare folder>` when CloudCompare is not in its default place.

> **Note for maintainers:** TreeAIBox is a standard Python package: metadata in `pyproject.toml`, code in `src/treeaibox`.
>
> - **Version** — the `version` field of `pyproject.toml`; nothing else repeats it (the Windows installer reads it when it is compiled).
> - **Dependencies** — named in `pyproject.toml`. The versions the plugin is validated with are pinned in `constraints.txt`, per Python version where one release does not cover them all (PyTorch and NumPy: one set up to Python 3.12, one for 3.13).
> - **CloudCompare integration** — the package declares a `cloudcompare.plugins` entry point (`treeaibox.cc_plugin:TreeAIBox`). CloudCompare's Python plugin discovers it in its active environment, so there is no script to register.
> - **Windows installer** — the `.exe` is compiled from `CloudCompare_Python_Plugin.nsi` and bundles the package wheel. Build both from the repository root: `python -m pip wheel --no-deps -w dist .`, then `makensis CloudCompare_Python_Plugin.nsi`. The `.exe` is distributed via [Releases](https://github.com/NRCan/TreeAIBox/releases), not committed to the repository.
> - **One install routine** — `install.py` does the installing everywhere: it reads CloudCompare's Python and Qt versions, builds the environment, chooses the PyTorch build and installs the packages. Run from the repository it installs the source of this folder; the Windows `.exe` bundles it with the wheel and runs it with CloudCompare's Python.
> - **Tests** — `pytest`, run with the TreeAIBox environment's Python.
> - **Running without CloudCompare** — `python -m treeaibox.gui` opens the window on its own, for interface work.

### 🗑️ Uninstalling

Uninstalling removes the TreeAIBox environment (the plugin lives inside it) and reverts CloudCompare to its own embedded Python. Your other CloudCompare settings stay intact. **Close CloudCompare first.**

- **Windows** — uninstall it like any program: **Settings → Apps → TreeAIBox Plugin for CloudCompare → Uninstall** (or run `Uninstall.exe` in `%LOCALAPPDATA%\TreeAIBox`).
- **macOS / Linux / advanced (any OS)** — run the installer engine with `--uninstall`:
  ```bash
  "<CloudCompare-python>" install.py --uninstall
  ```

Restart CloudCompare afterwards to apply.

## ▶️ Usage

In CloudCompare, open **Plugins** on the Python plugin toolbar (next to *Script Register*) and click **TreeAIBox**.

![image](https://github.com/user-attachments/assets/f76865eb-ba91-4516-85b7-42c08d10ccb5)

Then select a point cloud, pick your module tab, choose/download a model, adjust settings, and click **Apply**.

Each model list starts with the new SAM 2.1-based models (`sam2` in the name), followed by the earlier SegFormer models. With a `sam2` model, TreeisoNet needs only **1. StemCls**, **2. TreeLoc** and **4. CrownOff3D** for TLS and UAV data, and **2. TreeLoc** and **3. TreeOff** for ALS data.

![TreeFiltering](https://github.com/user-attachments/assets/76b9dd32-a7c9-44de-9a92-f9f55806e9b7)
![TreeIsoNet](https://github.com/user-attachments/assets/1457ecb3-5fa3-4e00-b6b9-441bac9a1368)
![WoodCls](https://github.com/user-attachments/assets/7b9adfc1-76f1-4af4-9a54-e673cbf3ddc0)
![UrbanFiltering](https://github.com/user-attachments/assets/8b98f467-468d-4732-ab70-1cbaf420ebce)
![QSM](https://github.com/user-attachments/assets/d2d8b93d-4823-477e-be93-490d2c04a6a0)

When isolating ALS individual trees, set an appropriate voxel resolution (e.g., 0.8 m horizontal by 2.0 m vertical) to optimize tree detection on TreeisoNet.

## ⌨️ Command line

The `treeaibox` command runs every step of the plugin on LAS/LAZ files without CloudCompare, with the same code as the window: all the models (SAM 2.1-based and SegFormer), DTM, small-cluster removal, stem and crown clustering, tree statistics and QSM. `treeaibox test` checks every model and step on the small clouds in `examples/data`. A model's weights are downloaded the first time it is used. See [docs/cli.md](docs/cli.md) for the commands and the list of the SAM 2.1-based models with their validation scores.

## ⚙️ Configuration

- **`model_zoo.json`** lists the SegFormer model names; the SAM 2.1-based models are the settings files in `sam3d/`.  
- A model has one name: its settings file, its weight file on the [v1.0 release](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0) and its weight file on disk are all `<name>` plus an extension.  
- Model weights, logs & outputs in `C:\Users\USERNAME\AppData\Local\CloudCompare\TreeAIBox\`. Set the environment variable `TREEAIBOX_MODELS` to keep the weights in another folder.

The table below summarizes the voxel resolution and GPU memory used by the SegFormer models, categorized by sensor type, task, component, and scene. The SAM 2.1-based models are listed in [docs/cli.md](docs/cli.md#sam-21-based-models).

<table>
  <thead>
    <tr>
      <th align="center">Sensor</th>
      <th align="center">Task</th>
      <th align="center">Component</th>
      <th align="center">Scene</th>
      <th align="center">Resolution</th>
      <th align="center">VRAM</th>
    </tr>
  </thead>
  <tbody>
    <!-- ALS Classification -->
    <tr>
      <td align="center" rowspan="4"><strong>ALS (or UAV without stems)</strong></td>
      <td align="center" rowspan="4">Classification</td>
      <td align="center" rowspan="3">Vegetation layer</td>
      <td align="center">Mountainous</td>
      <td align="center">80 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">Regular</td>
      <td align="center">50 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">Wellsite</td>
      <td align="center">15 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">Urban layers</td>
      <td align="center">Urban</td>
      <td align="center">30 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <!-- UAV Classification -->
    <tr>
      <td align="center" rowspan="2"><strong>UAV (with stems)</strong></td>
      <td align="center" rowspan="2">Classification</td>
      <td align="center">Vegetation layer</td>
      <td align="center">Regular</td>
      <td align="center">12 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">Stems</td>
      <td align="center">Mixedwood</td>
      <td align="center">8 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <!-- TLS Classification -->
    <tr>
      <td align="center" rowspan="7"><strong>TLS</strong></td>
      <td align="center" rowspan="7">Classification</td>
      <td align="center">Vegetation layer</td>
      <td align="center">Regular</td>
      <td align="center">8 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center" rowspan="3">Stems</td>
      <td align="center" rowspan="3">Boreal</td>
      <td align="center">10 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">4 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">20 cm</td>
      <td align="center">8 GB</td>
    </tr>
    <tr>
      <td align="center">Stems</td>
      <td align="center">Regular</td>
      <td align="center">4 cm</td>
      <td align="center">12 GB</td>
    </tr>
    <tr>
      <td align="center" rowspan="2">Stems + branches</td>
      <td align="center" rowspan="2">Regular</td>
      <td align="center">4 cm</td>
      <td align="center">2 GB</td>
    </tr>
    <tr>
      <td align="center">2.5 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <!-- ALS Clustering -->
    <tr>
      <td align="center" rowspan="2"><strong>ALS (or UAV without stems)</strong></td>
      <td align="center" rowspan="2">Clustering</td>
      <td align="center">Tree tops</td>
      <td align="center">Wellsite</td>
      <td align="center">10 cm</td>
      <td align="center">4 GB</td>
    </tr>
    <tr>
      <td align="center">Tree segments</td>
      <td align="center">Wellsite</td>
      <td align="center">10 cm</td>
      <td align="center">4 GB</td>
    </tr>
    <!-- UAV Clustering -->
    <tr>
      <td align="center" rowspan="2"><strong>UAV (with stems)</strong></td>
      <td align="center" rowspan="2">Clustering</td>
      <td align="center">Tree bases</td>
      <td align="center">Mixedwood</td>
      <td align="center">10 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">Tree segments</td>
      <td align="center">Mixedwood</td>
      <td align="center">15 cm</td>
      <td align="center">4 GB</td>
    </tr>
    <!-- TLS Clustering -->
    <tr>
      <td align="center" rowspan="2"><strong>TLS</strong></td>
      <td align="center" rowspan="2">Clustering</td>
      <td align="center">Tree bases</td>
      <td align="center">Boreal</td>
      <td align="center">10 cm</td>
      <td align="center">3 GB</td>
    </tr>
    <tr>
      <td align="center">Tree segments</td>
      <td align="center">Boreal</td>
      <td align="center">15 cm</td>
      <td align="center">4 GB</td>
    </tr>
  </tbody>
</table>


## 🗂️ Folder structure

```
TreeAIBox-main
│   pyproject.toml                                                  # Package metadata: name, version, dependencies, CloudCompare entry point
│   constraints.txt                                                 # The dependency versions the plugin is validated with
│   install.py                                                      # Cross-platform installer (macOS/Linux/advanced)
│   CloudCompare_Python_Plugin.nsi                                  # Source of the Windows installer
│   treeaibox-header.bmp                                            # Installer image
│   treeaibox-welcome.bmp                                           # Installer image
│   treeaibox_logo.ico                                              # Installer icon
│   dl_visualization.svg                                            # The DL network structure diagram (source)
│   LICENSE.txt                                                     # License file
│   README.md                                                       # README
│   CHANGELOG.md                                                    # Release notes
│   TODO.md                                                         # To-do list
├───docs                                                            # Documentation pages
├───examples                                                        # Small example clouds for `treeaibox test`
├───tests                                                           # Package checks (pytest)
└───src
    └───treeaibox                                                   # The Python package
        │   cc_plugin.py                                            # CloudCompare entry point (adds TreeAIBox to the Plugins list)
        │   cli.py                                                  # The `treeaibox` command
        │   gui.py                                                  # Main program of TreeAIBox (native PySide6 UI)
        │   steps.py                                                # Every step as a function of arrays; the window and the command both call it
        │   storage.py                                              # Where the model weights are kept and downloaded from
        │   pointio.py                                              # LAS/LAZ reading and writing for the command
        │   model_zoo.json                                          # List of available trained DL model file names
        │   dl_visualization_qt.svg                                 # Qt-compatible diagram (CSS inlined; used by the UI)
        ├───img                                                     # Icons and images used by the plugin GUI
        ├───sam3d                                                   # SAM 2.1-based models: networks, inference, one settings file per model
        ├───filter                                                  # TreeFiltering and WoodCls modules
        │       componentFilter.py                                  # Functions of filtering tree layer, branch, and stem components
        │       createDTM.py                                        # Functions of creating DTM grid points based on the filtered tree and ground layers
        │       *.json                                              # Definition of DL model parameters
        │       vox3DESegFormer.py                                  # DL model structure (version 2)
        │       vox3DSegFormer.py                                   # DL model structure (version 1)
        │
        ├───qsm                                                     # QSM module
        │       applyQSM.py                                         # Functions of skeletonizing and reconstructing 3D tree geometries
        │
        └───treeisonet
                cleanSmallerClusters.py                             # Functions of roughly removing small clusters based on point number
                treeLoc.py                                          # Functions of extracing stem locations or tree tops
                treeOff.py                                          # Functions of clustering crown points to the extracted tree tops (for the stem-invisible scene)
                stemCluster.py                                      # Functions of clustering stem points to the stem locations based on the shortest path rule
                crownCluster.py                                     # Functions of clustering crown points to the segmented stem points based on the shortest path rule
                crownOff.py                                         # Functions of clustering crown points to the segmented stem points based on deep learning clustering
                treeStat.py                                         # Functions of extracting individual-tree and plot-level statistics
                *.json                                              # Definition of DL model parameters
                vox3DSegFormerDetection.py                          # DL model structure of tree location detection
                vox3DSegFormerRegression.py                         # DL model structure of point offset regression
```

## 🤝 How to Contribute

1. Fork → feature branch → PR.  
2. Follow existing style and add tests as needed.

See [CONTRIBUTING.md](CONTRIBUTING.md)


## 📄 License

Unless otherwise noted, the source code of this project is covered under Crown Copyright, Government of Canada, and is distributed under the [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE.txt).

The Canada wordmark and related graphics associated with this distribution are protected under trademark law and copyright law. No permission is granted to use them outside the parameters of the Government of Canada's corporate identity program. For more information, see [Federal identity requirements](https://www.canada.ca/en/treasury-board-secretariat/topics/government-communications/federal-identity-requirements.html).


Developed by Zhouxin Xi, tested by Charumitha Selvaraj

*Born from over a decade of LiDAR research with support from dedicated collaborators.*

![image](https://github.com/user-attachments/assets/2cac174d-f874-4a4a-bc4d-93c6ee9d4905)

---
<a id="plugin-treeaibox-pour-cloudcompare"></a>
# <img src="https://github.com/user-attachments/assets/2ac22555-917d-45ab-873d-120618e66e76" alt="treeaibox_logo" width="32"/> Plugin TreeAIBox pour CloudCompare

Un plugin Python pour CloudCompare offrant une interface graphique unifiée pour une suite de modules de traitement LiDAR dédiés à l’analyse forestière et arboricole.

Il permet aux praticiens et aux chercheurs forestiers de traiter de manière interactive des données LiDAR 3D au sein du logiciel open source CloudCompare.

Cela s’inscrit dans l’idée que l’IA agentielle devrait d’abord décomposer les tâches en sous-questions, puis affiner des modèles de vision plus petits et spécialisés — une approche à la fois plus efficace et plus économique que de se fier uniquement aux grands modèles de language.

## 📖 Vue d’ensemble

TreeAIBox regroupe cinq flux de travail LiDAR dans une seule interface. Les changements de chaque version figurent dans les [notes de version](CHANGELOG.md#notes-de-version).

- **TreeFiltering**  
  Filtrage supervisé par apprentissage profond pour séparer les points de sous-étage et de sur-étage.

- **TreeisoNet**  
  Pipeline de segmentation de la couronne de bout en bout (StemCls → TreeLoc → TreeOff → CrownOff3D), avec possibilité d’édition manuelle.

- **WoodCls**  
  Classification 3D des tiges et des branches sur données TLS.

- **QSM**  
  Squelettisation au niveau de la parcelle et export de la structure des arbres au format XML/OBJ.
  
- **UrbanFiltering**
  Filtrage supervisé basé sur l’apprentissage profond pour classer les scènes urbaines en sept catégories : 1 = sol, 2 = végétation, 3 = véhicules (voitures + camions), 4 = lignes électriques, 5 = clôtures, 6 = poteaux, 7 = bâtiments.

## 🚀 Fonctionnalités

- **35 modèles IA préentraînés**  
  13 nouveaux modèles basés sur SAM 2.1 et 22 modèles SegFormer légers ou distillés, ajustés sur des jeux de données annotés avec soin ; téléchargés depuis la release GitHub à la première utilisation.

- **3D ciblé**  
  Fonctionne directement sur des nuages de points 3D bruts — pas d’entrée CHM ou raster — utilisant des architectures IA basées sur les voxels pour l’entraînement et l’inférence.

- **Options de capteur, de scène et de résolution**  
  Prend en charge le LiDAR TLS, ALS et UAV pour les forêts boréales, mixtes, en restauration et urbaines.

- **Bascule d’accélération GPU**  
  Exécution sur GPU (CUDA) ou CPU pour plus de flexibilité.

- **Cadre UI Qt natif**  
  Fenêtres redimensionnables et composants UI modulaires basés sur PySide6.

- **Contrôles interactifs de paramètres**  
  Personnalisation des résultats via des paramètres ajustables.

- **Open source**  
  Entièrement basé en Python (à l’exception des fichiers de modèles préentraînés) ; sorties : champs scalaires, nuages de points et fichiers exportables.

- **Ligne de commande**  
  La commande `treeaibox` exécute chaque étape sur des fichiers LAS/LAZ sans CloudCompare, et `treeaibox test` vérifie chaque modèle et chaque étape sur de petits nuages d'exemple.
  
- **Installateur Windows**  
  Installe le paquet TreeAIBox et tout ce dont il a besoin dans son propre environnement ; CloudCompare affiche ensuite le plugin de lui-même.

## 🛠️ Installation

CloudCompare embarque **son propre Python intégré** : vous n'avez donc **pas** besoin d'installer Python vous-même. Choisissez votre système d'exploitation ci-dessous.

> ℹ️ **Un accès Internet est requis** — l'installateur télécharge les paquets IA/exécution (≈ 2,5 Go avec CUDA).
> 🔁 **Après une mise à jour de CloudCompare, relancez simplement l'installateur** — si la version de Python de CloudCompare a changé, il reconstruit l'environnement pour celle-ci.

### 🖥️ Windows — installateur en un clic (recommandé)

1. Installez la dernière version de **CloudCompare** depuis [cloudcompare.org/release](https://www.cloudcompare.org/release/).
2. Téléchargez **`TreeAIBox_Plugin_Installer.exe`** depuis la [page des releases](https://github.com/NRCan/TreeAIBox/releases).
3. **Double-cliquez** dessus et suivez les instructions — **aucun droit administrateur requis**.

L'installateur trouve CloudCompare (ou prend le dossier que vous sélectionnez), lit sa version de Python et installe les paquets validés pour cette version : les versions de CloudCompare avec Python 3.12 et avec Python 3.13 sont toutes deux prises en charge. Pour un GPU NVIDIA, il installe la version CUDA de PyTorch que le pilote graphique prend en charge, sinon la version CPU. Il crée un environnement isolé dans votre dossier utilisateur (`%LOCALAPPDATA%\TreeAIBox`), installe le paquet TreeAIBox avec toutes ses dépendances et la version de PySide6 (Qt) correspondante, et pointe CloudCompare vers cet environnement automatiquement. Comme tout réside dans votre dossier utilisateur plutôt que dans CloudCompare, une mise à jour de CloudCompare ne le perturbe pas. Redémarrez CloudCompare une fois terminé, puis lancez **TreeAIBox** depuis la liste **Plugins** de la barre d'outils du plugin Python.

### 🍎 macOS

1. Installez une version de CloudCompare incluant le plugin Python.
2. Téléchargez ou clonez ce dépôt.
3. Dans le Terminal, depuis le dossier du dépôt, exécutez **`python3 install.py`**. Il crée un environnement isolé correspondant au Python de CloudCompare et installe TreeAIBox avec tous ses paquets (CPU + Apple **Metal/MPS** ; CUDA n'existe pas sur macOS).
4. Dans CloudCompare : **Plugins → Python Plugin → Show Settings → « local »**, puis sélectionnez le dossier d'environnement affiché (`~/Library/Application Support/TreeAIBox/env`). Redémarrez CloudCompare ; TreeAIBox figure alors dans la liste **Plugins** du plugin Python.

### 🐧 Linux

1. Installez une version de CloudCompare incluant le plugin Python.
2. Téléchargez ou clonez ce dépôt.
3. Depuis le dossier du dépôt, exécutez **`python3 install.py`**. Il installe TreeAIBox avec tous ses paquets (CUDA pour les GPU NVIDIA, sinon CPU) dans un environnement isolé.
4. Dans CloudCompare : **Plugins → Python Plugin → Show Settings → « local »**, sélectionnez le dossier d'environnement affiché (`~/.local/share/TreeAIBox/env`). Redémarrez CloudCompare ; TreeAIBox figure alors dans la liste **Plugins** du plugin Python.

### 🔧 Avancé / manuel (tout système)

`install.py` est l'installateur multiplateforme. Il accepte aussi des options lorsqu'il est exécuté avec **le Python de CloudCompare** :

```bash
"<python-de-CloudCompare>" install.py             # crée l'environnement + installe TreeAIBox
"<python-de-CloudCompare>" install.py --gpu cpu   # force PyTorch CPU
"<python-de-CloudCompare>" install.py --recreate  # reconstruit l'environnement de zéro
```

Sous Windows, le script règle CloudCompare pour utiliser l'environnement. Sous macOS et Linux, pointez CloudCompare vers l'environnement affiché via **Plugins → Python Plugin → Show Settings → « local »**.

L'installateur Windows peut s'exécuter sans intervention : `TreeAIBox_Plugin_Installer.exe /S`, avec `/CC=<dossier de CloudCompare>` lorsque CloudCompare n'est pas à son emplacement par défaut.

> **Remarque pour les mainteneurs :** TreeAIBox est un paquet Python standard : métadonnées dans `pyproject.toml`, code dans `src/treeaibox`.
>
> - **Version** — le champ `version` de `pyproject.toml` ; rien d'autre ne la répète (l'installateur Windows la lit à la compilation).
> - **Dépendances** — nommées dans `pyproject.toml`. Les versions avec lesquelles le plugin est validé sont fixées dans `constraints.txt`, par version de Python lorsqu'une seule version ne les couvre pas toutes (PyTorch et NumPy : un jeu jusqu'à Python 3.12, un pour 3.13).
> - **Intégration à CloudCompare** — le paquet déclare un point d'entrée `cloudcompare.plugins` (`treeaibox.cc_plugin:TreeAIBox`). Le plugin Python de CloudCompare le découvre dans son environnement actif : il n'y a aucun script à enregistrer.
> - **Installateur Windows** — le `.exe` est compilé à partir de `CloudCompare_Python_Plugin.nsi` et embarque le wheel du paquet. Construisez les deux depuis la racine du dépôt : `python -m pip wheel --no-deps -w dist .`, puis `makensis CloudCompare_Python_Plugin.nsi`. Le `.exe` est distribué via les [Releases](https://github.com/NRCan/TreeAIBox/releases), et non versionné dans le dépôt.
> - **Une seule routine d'installation** — `install.py` fait l'installation partout : il lit les versions de Python et de Qt de CloudCompare, construit l'environnement, choisit la version de PyTorch et installe les paquets. Lancé depuis le dépôt, il installe le code source de ce dossier ; le `.exe` Windows l'embarque avec le wheel et l'exécute avec le Python de CloudCompare.
> - **Tests** — `pytest`, exécuté avec le Python de l'environnement TreeAIBox.
> - **Exécution sans CloudCompare** — `python -m treeaibox.gui` ouvre la fenêtre seule, pour le travail sur l'interface.

### 🗑️ Désinstallation

La désinstallation supprime l'environnement TreeAIBox (le plugin s'y trouve) et rétablit le Python intégré de CloudCompare. Vos autres réglages CloudCompare restent intacts. **Fermez d'abord CloudCompare.**

- **Windows** — désinstallez-le comme tout programme : **Paramètres → Applications → TreeAIBox Plugin for CloudCompare → Désinstaller** (ou exécutez `Uninstall.exe` dans `%LOCALAPPDATA%\TreeAIBox`).
- **macOS / Linux / avancé (tout système)** — exécutez le moteur d'installation avec `--uninstall` :
  ```bash
  "<python-de-CloudCompare>" install.py --uninstall
  ```

Redémarrez CloudCompare ensuite pour appliquer.

## ▶️ Utilisation

Dans CloudCompare, ouvrez **Plugins** dans la barre d'outils du plugin Python (à côté de *Script Register*) et cliquez sur **TreeAIBox**.

![capture d’écran TreeFiltering](https://github.com/user-attachments/assets/ee4f3558-6535-448b-8279-d0a4cff2158f)

Sélectionnez ensuite un nuage de points, choisissez l’onglet du module souhaité, sélectionnez/téléchargez un modèle, ajustez les paramètres, puis cliquez sur **Apply**.

Chaque liste de modèles commence par les nouveaux modèles basés sur SAM 2.1 (`sam2` dans le nom), suivis des modèles SegFormer antérieurs. Avec un modèle `sam2`, TreeisoNet ne demande que **1. StemCls**, **2. TreeLoc** et **4. CrownOff3D** pour les données TLS et UAV, et **2. TreeLoc** et **3. TreeOff** pour les données ALS.

![capture d’écran TreeIsoNet](https://github.com/user-attachments/assets/d82e3bf6-8db1-49a4-a7c2-134ce4760fec)
![capture d’écran WoodCls](https://github.com/user-attachments/assets/2cf1288e-d9e8-4cf8-8251-4e8e2dcd17ec)
![capture d’écran QSM](https://github.com/user-attachments/assets/aa1a0bc8-febe-41d1-8bdb-f952970b5017)

Lors du traitement des données ALS, définissez une résolution de voxel appropriée (par exemple, 0,8 m horizontal sur 2,0 m vertical) pour optimiser la détection des arbres.

## ⌨️ Ligne de commande

La commande `treeaibox` exécute chaque étape du plugin sur des fichiers LAS/LAZ sans CloudCompare, avec le même code que la fenêtre : tous les modèles (basés sur SAM 2.1 et SegFormer), MNT, suppression des petits amas, regroupement des tiges et des couronnes, statistiques par arbre et QSM. `treeaibox test` vérifie chaque modèle et chaque étape sur les petits nuages de `examples/data`. Les poids d'un modèle sont téléchargés à sa première utilisation. Voir [docs/cli.md](docs/cli.md) (en anglais) pour les commandes et la liste des modèles basés sur SAM 2.1 avec leurs scores de validation.

## ⚙️ Configuration

* **`model_zoo.json`** liste les noms des modèles SegFormer ; les modèles basés sur SAM 2.1 sont les fichiers de réglages de `sam3d/`.
* Un modèle a un seul nom : son fichier de réglages, son fichier de poids sur la [release v1.0](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0) et son fichier de poids sur le disque s'appellent tous `<nom>` plus une extension.
* Poids des modèles, journaux et sorties dans `C:\Users\USERNAME\AppData\Local\CloudCompare\TreeAIBox\`. Définissez la variable d'environnement `TREEAIBOX_MODELS` pour garder les poids dans un autre dossier.

Le tableau ci-dessous résume la résolution voxel et la mémoire GPU utilisée par les modèles SegFormer, classés par type de capteur, tâche, composant et scène. Les modèles basés sur SAM 2.1 sont listés dans [docs/cli.md](docs/cli.md#sam-21-based-models) (en anglais).

<table>
  <thead>
    <tr>
      <th align="center">Capteur</th>
      <th align="center">Tâche</th>
      <th align="center">Composant</th>
      <th align="center">Scène</th>
      <th align="center">Résolution</th>
      <th align="center">VRAM</th>
    </tr>
  </thead>
  <tbody>
    <!-- ALS Classification -->
    <tr>
      <td align="center" rowspan="4"><strong>ALS (ou UAV sans tiges)</strong></td>
      <td align="center" rowspan="4">Classification</td>
      <td align="center" rowspan="3">Couche de végétation</td>
      <td align="center">Montagneuse</td>
      <td align="center">80 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">Régulière</td>
      <td align="center">50 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">Site pétrolier</td>
      <td align="center">15 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">Couches urbaines</td>
      <td align="center">Urbaine</td>
      <td align="center">30 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <!-- UAV Classification -->
    <tr>
      <td align="center" rowspan="2"><strong>UAV (avec tiges)</strong></td>
      <td align="center" rowspan="2">Classification</td>
      <td align="center">Couche de végétation</td>
      <td align="center">Régulière</td>
      <td align="center">12 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">Tiges</td>
      <td align="center">Forêt mixte</td>
      <td align="center">8 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <!-- TLS Classification -->
    <tr>
      <td align="center" rowspan="7"><strong>TLS</strong></td>
      <td align="center" rowspan="7">Classification</td>
      <td align="center">Couche de végétation</td>
      <td align="center">Régulière</td>
      <td align="center">8 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center" rowspan="3">Tiges</td>
      <td align="center" rowspan="3">Boréale</td>
      <td align="center">10 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">4 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">20 cm</td>
      <td align="center">8 Go</td>
    </tr>
    <tr>
      <td align="center">Tiges</td>
      <td align="center">Régulière</td>
      <td align="center">4 cm</td>
      <td align="center">12 Go</td>
    </tr>
    <tr>
      <td align="center" rowspan="2">Tiges + branches</td>
      <td align="center" rowspan="2">Régulière</td>
      <td align="center">4 cm</td>
      <td align="center">2 Go</td>
    </tr>
    <tr>
      <td align="center">2,5 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <!-- ALS Clustering -->
    <tr>
      <td align="center" rowspan="2"><strong>ALS (ou UAV sans tiges)</strong></td>
      <td align="center" rowspan="2">Regroupement</td>
      <td align="center">Cimes des arbres</td>
      <td align="center">Site pétrolier</td>
      <td align="center">10 cm</td>
      <td align="center">4 Go</td>
    </tr>
    <tr>
      <td align="center">Segments d’arbres</td>
      <td align="center">Site pétrolier</td>
      <td align="center">10 cm</td>
      <td align="center">4 Go</td>
    </tr>
    <!-- UAV Clustering -->
    <tr>
      <td align="center" rowspan="2"><strong>UAV (avec tiges)</strong></td>
      <td align="center" rowspan="2">Regroupement</td>
      <td align="center">Bases d’arbres</td>
      <td align="center">Forêt mixte</td>
      <td align="center">10 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">Segments d’arbres</td>
      <td align="center">Forêt mixte</td>
      <td align="center">15 cm</td>
      <td align="center">4 Go</td>
    </tr>
    <!-- TLS Clustering -->
    <tr>
      <td align="center" rowspan="2"><strong>TLS</strong></td>
      <td align="center" rowspan="2">Regroupement</td>
      <td align="center">Bases d’arbres</td>
      <td align="center">Boréale</td>
      <td align="center">10 cm</td>
      <td align="center">3 Go</td>
    </tr>
    <tr>
      <td align="center">Segments d’arbres</td>
      <td align="center">Boréale</td>
      <td align="center">15 cm</td>
      <td align="center">4 Go</td>
    </tr>
  </tbody>
</table>

## 🗂️ Structure des dossiers

```
TreeAIBox-main
│   pyproject.toml                                  # Métadonnées du paquet : nom, version, dépendances, point d’entrée CloudCompare
│   constraints.txt                                 # Versions des dépendances avec lesquelles le plugin est validé
│   install.py                                      # Installateur multiplateforme (macOS/Linux/avancé)
│   CloudCompare_Python_Plugin.nsi                  # Source de l’installateur Windows
│   treeaibox-header.bmp                            # Image de l’installateur
│   treeaibox-welcome.bmp                           # Image de l’installateur
│   treeaibox_logo.ico                              # Icône de l’installateur
│   dl_visualization.svg                            # Diagramme de la structure du réseau DL (source)
│   LICENSE.txt                                     # Fichier de licence
│   README.md                                       # README
│   CHANGELOG.md                                    # Notes de version
│   TODO.md                                         # Liste de tâches
├───docs                                            # Pages de documentation
├───examples                                        # Petits nuages d’exemple pour `treeaibox test`
├───tests                                           # Vérifications du paquet (pytest)
└───src
    └───treeaibox                                   # Le paquet Python
        │   cc_plugin.py                            # Point d’entrée CloudCompare (ajoute TreeAIBox à la liste Plugins)
        │   cli.py                                  # La commande `treeaibox`
        │   gui.py                                  # Programme principal (UI native PySide6)
        │   steps.py                                # Chaque étape comme fonction de tableaux ; appelée par la fenêtre et par la commande
        │   storage.py                              # Emplacement et téléchargement des poids des modèles
        │   pointio.py                              # Lecture et écriture LAS/LAZ pour la commande
        │   model_zoo.json                          # Liste des modèles DL disponibles
        │   dl_visualization_qt.svg                 # Diagramme compatible Qt (CSS intégré ; utilisé par l’UI)
        ├───img                                     # Icônes et images de l’interface
        ├───sam3d                                   # Modèles basés sur SAM 2.1 : réseaux, inférence, un fichier de réglages par modèle
        ├───filter                                  # TreeFiltering et WoodCls
        │       componentFilter.py                  # Filtrage des couches arbres/branches/tiges
        │       createDTM.py                        # Création de DTM à partir des couches filtrées
        │       *.json                              # Paramètres des modèles DL
        │       vox3DESegFormer.py                  # Structure du modèle DL (v2)
        │       vox3DSegFormer.py                   # Structure du modèle DL (v1)
        │
        ├───qsm                                     # Module QSM
        │       applyQSM.py                         # Squelettisation et reconstruction 3D
        │
        └───treeisonet
                cleanSmallerClusters.py             # Suppression approximative des petits clusters
                treeLoc.py                          # Extraction des emplacements de tige/cime
                treeOff.py                          # Clustering de la couronne (scène sans tiges visibles)
                stemCluster.py                      # Clustering des tiges (règle du plus court chemin)
                crownCluster.py                     # Clustering couronne → tiges segmentées
                crownOff.py                         # Clustering deep learning de la couronne
                treeStat.py                         # Statistiques individuelles et par parcelle
                *.json                              # Paramètres des modèles DL
                vox3DSegFormerDetection.py          # Détection de localisation d’arbres
                vox3DSegFormerRegression.py         # Régression de décalage de points
```

## 🤝 Comment contribuer

1. Fork → branche de fonctionnalité → PR.
2. Respectez le style existant et ajoutez des tests si nécessaire.

Voir [CONTRIBUTING.md](CONTRIBUTING.md)

## 📄 Licence

Sauf indication contraire, le code source de ce projet est protégé par le droit d’auteur de la Couronne du gouvernement du Canada et est distribué sous la [Licence publique Creative Commons Attribution – Pas d’utilisation commerciale 4.0 International](LICENSE.txt).

Le mot-symbole Canada et les éléments graphiques associés à cette distribution sont protégés par la loi sur les marques de commerce et le droit d’auteur. Aucune permission n’est accordée pour les utiliser en dehors des paramètres du programme d’identité visuelle du gouvernement du Canada. Pour plus d’informations, voir [Exigences d’identité fédérale](https://www.canada.ca/en/treasury-board-secretariat/topics/government-communications/federal-identity-requirements.html).

Développé par Zhouxin Xi, testé par Charumitha Selvaraj

*Issu de plus d’une décennie de recherche LiDAR avec le soutien de collaborateurs dévoués.*

![capture d’écran finale](https://github.com/user-attachments/assets/2cac174d-f874-4a4a-bc4d-93c6ee9d4905)




