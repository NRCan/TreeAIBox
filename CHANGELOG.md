([Français](#notes-de-version))

# Release notes

## 1.1.1 (2026-12-03)

Changes since version 1.1.

### Window

- **The network diagram on the TreeisoNet page zooms**: turn the mouse wheel over it, or use the +, − and Fit buttons in its corner, so its small labels can be read. The picture above it is unchanged.

## 1.1 (2026-12-03)

Changes since version 1.0.

### New

- **13 new models based on SAM 2.1**, extended to 3-D, for tree filtering, stem and branch classification, tree location and individual-tree segmentation on TLS, UAV and ALS data. They come first in every model list; the 22 earlier SegFormer models are still there.
- **Fewer steps to individual trees with the new models**: StemCls, TreeLoc, CrownOff3D for TLS and UAV data; TreeLoc, TreeOff for ALS data.
- **Command line**: the `treeaibox` command runs every step of the plugin on LAS/LAZ files without CloudCompare: all the models, DTM, small-cluster removal, stem and crown clustering, tree statistics and QSM. See [docs/cli.md](docs/cli.md).
- **Self-test**: `treeaibox test` runs every model and every step on five small example clouds in `examples/data` and reports pass or fail.

### Window

- **Native Qt interface** in place of the embedded web page, so the window works in recent CloudCompare versions (Qt 6).
- **Processing no longer stalls** inside recent CloudCompare versions, and the window stays responsive while a step runs.
- The TreeisoNet model list shows only the models of the selected module.
- A step runs on every selected cloud, not only the first.

### Installation

- **Works with CloudCompare builds that embed Python 3.12 and Python 3.13.** The installer reads the Python version of the CloudCompare it finds, or of the folder you select, and installs the packages validated for it.
- For an NVIDIA GPU the installer takes the CUDA build of PyTorch that the graphics driver supports; otherwise the CPU build.
- The Windows installer **needs no administrator rights** and installs into your user folder. After a CloudCompare update, run it again: when CloudCompare's Python version has changed, it builds the environment anew. It detects an existing installation and offers to reinstall or uninstall, and it can run unattended (`/S`).
- TreeAIBox appears by itself under **Plugins > Python Plugin > Plugins**; there is no script to register.
- `install.py` installs on macOS and Linux; the Windows installer runs the same script.
- TreeAIBox is a standard Python package, with the versions of its dependencies pinned.

### Models and weights

- **One name per model**, the same in the window, on disk and on the release page: `..._GPU3GB` instead of `...(GPU3GB)`. Weight files downloaded with version 1.0 have to be downloaded again, or renamed.
- All 35 weight files are on the [v1.0 release page](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0). The environment variable `TREEAIBOX_MODELS` moves the weights folder.

### Fixes

- **Remove small clusters**: *Max gap (m)* is now in metres. It was counted in cells of 3 cm, so the default of 3 acted as 9 cm.
- Tree locations are read from the TreeLoc result (`<cloud>_loc`), also when a DTM was created first or TreeLoc was run twice.
- QSM: the `segs` field holds the branch ids, not 1 for every wood point.
- Selecting something that is not a point cloud stops the step with a notice.

### Known limitations

- Installation on macOS and Linux has not been tested yet.
- The window and the command can differ in about 1 % of the points, because CloudCompare stores coordinates with less precision.

---

# Notes de version

## 1.1.1 (2026-12-03)

Changements depuis la version 1.1.

### Fenêtre

- **Le schéma du réseau de la page TreeisoNet se zoome** : molette de la souris au-dessus du schéma, ou boutons +, − et Fit dans son coin, pour lire ses petites étiquettes. L’image au-dessus ne change pas.

## 1.1 (2026-12-03)

Changements depuis la version 1.0.

### Nouveautés

- **13 nouveaux modèles basés sur SAM 2.1**, étendus à la 3D, pour le filtrage des arbres, la classification des tiges et des branches, la localisation des arbres et la segmentation des arbres individuels sur des données TLS, UAV et ALS. Ils figurent en tête de chaque liste de modèles ; les 22 modèles SegFormer antérieurs restent disponibles.
- **Moins d'étapes jusqu'aux arbres individuels avec les nouveaux modèles** : StemCls, TreeLoc, CrownOff3D pour les données TLS et UAV ; TreeLoc, TreeOff pour les données ALS.
- **Ligne de commande** : la commande `treeaibox` exécute chaque étape du plugin sur des fichiers LAS/LAZ sans CloudCompare : tous les modèles, MNT, suppression des petits amas, regroupement des tiges et des couronnes, statistiques par arbre et QSM. Voir [docs/cli.md](docs/cli.md) (en anglais).
- **Auto-test** : `treeaibox test` exécute chaque modèle et chaque étape sur cinq petits nuages d'exemple de `examples/data` et indique la réussite ou l'échec.

### Fenêtre

- **Interface Qt native** à la place de la page web intégrée ; la fenêtre fonctionne ainsi dans les versions récentes de CloudCompare (Qt 6).
- **Le traitement ne se bloque plus** dans les versions récentes de CloudCompare, et la fenêtre reste réactive pendant une étape.
- La liste de modèles de TreeisoNet ne montre que les modèles du module sélectionné.
- Une étape s'exécute sur chaque nuage sélectionné, et non seulement sur le premier.

### Installation

- **Fonctionne avec les versions de CloudCompare qui intègrent Python 3.12 et Python 3.13.** L'installateur lit la version de Python du CloudCompare qu'il trouve, ou du dossier que vous sélectionnez, et installe les paquets validés pour celle-ci.
- Pour un GPU NVIDIA, l'installateur prend la version CUDA de PyTorch que le pilote graphique prend en charge ; sinon la version CPU.
- L'installateur Windows **ne demande pas de droits d'administrateur** et installe dans votre dossier utilisateur. Après une mise à jour de CloudCompare, relancez-le : si la version de Python de CloudCompare a changé, il reconstruit l'environnement. Il détecte une installation existante et propose de réinstaller ou de désinstaller, et peut s'exécuter sans intervention (`/S`).
- TreeAIBox apparaît de lui-même sous **Plugins > Python Plugin > Plugins** ; il n'y a plus de script à enregistrer.
- `install.py` installe sur macOS et Linux ; l'installateur Windows exécute le même script.
- TreeAIBox est un paquet Python standard, avec les versions de ses dépendances fixées.

### Modèles et poids

- **Un seul nom par modèle**, le même dans la fenêtre, sur le disque et sur la page de la release : `..._GPU3GB` au lieu de `...(GPU3GB)`. Les fichiers de poids téléchargés avec la version 1.0 doivent être téléchargés de nouveau, ou renommés.
- Les 35 fichiers de poids sont sur la [page de la release v1.0](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0). La variable d'environnement `TREEAIBOX_MODELS` déplace le dossier des poids.

### Corrections

- **Remove small clusters** : *Max gap (m)* est désormais en mètres. La valeur était comptée en cellules de 3 cm ; la valeur par défaut de 3 agissait donc comme 9 cm.
- Les positions des arbres sont lues dans le résultat de TreeLoc (`<nuage>_loc`), y compris lorsqu'un MNT a été créé avant ou que TreeLoc a été lancé deux fois.
- QSM : le champ `segs` contient les identifiants des branches, et non 1 pour chaque point de bois.
- La sélection d'un objet qui n'est pas un nuage de points arrête l'étape avec un message.

### Limites connues

- L'installation sur macOS et Linux n'a pas encore été testée.
- La fenêtre et la commande peuvent différer pour environ 1 % des points, car CloudCompare stocke les coordonnées avec moins de précision.
