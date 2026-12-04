([Français](#notes-de-version))

# Release notes

## Unreleased

Changes since version 1.1.1.

### QSM

- **Every piece of wood is reached.** QSM joined a segment to the tree only across links shorter than a cut-off (0.2 m, then 0.4 m) and along paths shorter than 40 m, so on real trees everything beyond a gap in the scan was left out: on three trees traced, 1 to 21 % of the segments were reached. Links are now never cut: two segments touch to a degree set by the gap between their points against the largest gap each segment already bridges inside itself, and a link costs between the touching cost and its length. On 18 trees, 96 to 100 % of the segments are on a branch.
- **The stem goes on across gaps.** The stem followed only segments whose points touch within 3 cm, and on one tropical tree it stopped 4 segments up. It now uses the same costs, and ends at the stem segment farthest along it.
- **The stem keeps its base.** Re-attaching branch heads also moved the stem's first node, the base of the tree, to another branch's head, leaving the lowest part of the stem as a separate branch (on one tree the stem started 2 m up). The stem is now left alone.
- **Faster on dense scans.** The segments come from our own solver of the same cut-pursuit energy (NumPy and SciPy, one core), run on weighted cells: points much closer together than any segment are merged into cells that keep how many points and how many neighbour links they stand for, so the same optimum is sought with far fewer unknowns. Duplicate points are counted once. It starts from the wood's connected pieces, so separate pieces never share a segment (`cut_pursuit_py` returned one segment for all of a crown's separate pieces). A 2.1-million-point tree takes 25 s instead of about 5 minutes; on the 18 trees the trees come out as with `cut_pursuit_py`. The QSM no longer calls `cut_pursuit_py`; crown clustering still does.
- **Thick trunks stay in whole rings.** With one price per neighbour link, the segmentation energy itself cut trunks thicker than about 0.35 m in radius into arcs side by side, two or more nodes in one cross-section (with `cut_pursuit_py` on all points as well). In stem wood the price is now raised exactly where a ring would otherwise split, by the cube of the local radius over that limit; the local radius is measured from the points. Thinner stems and all branch wood keep their settings unchanged.
- **One tree per standing stem.** A cloud holding more than one tree (a neighbour's trunk, a sapling beside the stem) gives one tree per stem: every piece of stem wood that stands on its own roots a tree (no other wood lies beneath its lowest point, and its top is more above its base than beside it), and every segment goes to the stem it reaches by the cheapest path. Neighbouring trunks used to hang on the tree as branches, and a sapling standing lower than the tree's own foot became the root of the whole cloud. The XML holds one level-1 branch per tree.
- **Every branch is written to the XML.** The writer kept branches by the node they leave from, so of several branches leaving one node only one was written (6 of one tree's 157 branches). Re-attaching a branch's head could also take a junction on the branch itself, which made a loop and lost the branches beyond it; heads now move only to a path listed before the branch.
- **Fewer long straight links across sparse crowns.** Every piece of touching wood is now offered a link to the nearest wood outside it, measured between points (pieces used to be joined only while the graph was disconnected, by distance between segment centres, so a piece reached by one long link was never offered its neighbour 20 cm away). And a link across a gap now costs its length squared over the ordinary link length, as touching links were already squared: a gap of an ordinary length costs about its length, while one long straight jump costs more than a chain of short links through the wood along the way. On one tree the longest bridge falls from 3.9 m to 2.3 m. Where a sparse crown has pieces 3 to 4 m from any other wood, the bridge stays that long.
- **Three fixed numbers replaced by the data's own.** A branch's junction is moved to a better-aligned nearby junction only if that one is no farther than its own (was: within 0.4 m), so a kink is straightened and the link never lengthened. Branches of a single segment are dropped when the segment holds fewer points than one neighbourhood of the segment graph (was: 5 points). Small segments get the spread of their own points across the path as their radius, and single points their branch's median radius (was: 4 cm for any segment of 4 points or fewer, thicker than most twigs).
- *Gap defining connectivity* and *Max gap cutoff* are gone from the Skeletonization step, and `--gap-connectivity` from the `qsm` command: no cut-off is left for them to set.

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

## Non publié

Changements depuis la version 1.1.1.

### QSM

- **Tout le bois est atteint.** QSM ne rattachait un segment à l'arbre que par des liens plus courts qu'un seuil (0,2 m, puis 0,4 m) et par des chemins de moins de 40 m ; sur des arbres réels, tout ce qui se trouvait au-delà d'un trou du balayage était donc omis : sur trois arbres examinés, 1 à 21 % des segments étaient atteints. Les liens ne sont plus jamais coupés : deux segments se touchent à un degré fixé par l'écart entre leurs points rapporté au plus grand écart que chaque segment franchit déjà en lui-même, et un lien coûte entre le coût d'un contact et sa longueur. Sur 18 arbres, 96 à 100 % des segments sont sur une branche.
- **La tige continue au-delà des trous.** La tige ne suivait que des segments dont les points se touchent à moins de 3 cm ; sur un arbre tropical elle s'arrêtait après 4 segments. Elle utilise maintenant les mêmes coûts et se termine au segment de tige le plus loin le long d'elle.
- **La tige garde sa base.** Le rattachement des têtes de branches déplaçait aussi le premier nœud de la tige, la base de l'arbre, vers la tête d'une autre branche ; le bas de la tige devenait alors une branche séparée (sur un arbre, la tige commençait à 2 m). La tige n'est plus touchée.
- **Plus rapide sur les balayages denses.** Les segments viennent de notre propre solveur de la même énergie de cut pursuit (NumPy et SciPy, un cœur), appliqué à des cellules pondérées : les points bien plus proches les uns des autres que n'importe quel segment sont regroupés en cellules qui gardent le nombre de points et de liens de voisinage qu'elles représentent ; le même optimum est ainsi cherché avec beaucoup moins d'inconnues. Les points en double ne comptent qu'une fois. Le solveur part des morceaux connexes du bois : deux morceaux séparés ne partagent jamais un segment (`cut_pursuit_py` renvoyait un seul segment pour tous les morceaux séparés d'une couronne). Un arbre de 2,1 millions de points prend 25 s au lieu d'environ 5 minutes ; sur les 18 arbres, les arbres obtenus sont les mêmes qu'avec `cut_pursuit_py`. Le QSM n'appelle plus `cut_pursuit_py` ; le regroupement des couronnes l'utilise toujours.
- **Les troncs épais restent en anneaux entiers.** Avec un seul prix par lien de voisinage, l'énergie de segmentation elle-même découpait les troncs de plus d'environ 0,35 m de rayon en arcs côte à côte, deux nœuds ou plus dans une même section (avec `cut_pursuit_py` sur tous les points également). Dans le bois de tige, le prix est maintenant relevé exactement là où un anneau se diviserait, selon le cube du rayon local rapporté à cette limite ; le rayon local est mesuré sur les points. Les tiges plus minces et tout le bois des branches gardent leurs réglages.
- **Un arbre par tige debout.** Un nuage qui contient plusieurs arbres (le tronc d'un voisin, un jeune arbre à côté de la tige) donne un arbre par tige : chaque morceau de bois de tige qui tient debout seul est la racine d'un arbre (aucun autre bois ne se trouve sous son point le plus bas, et son sommet est plus au-dessus de sa base qu'à côté), et chaque segment va à la tige qu'il atteint par le chemin le moins coûteux. Les troncs voisins étaient accrochés à l'arbre comme des branches, et un jeune arbre plus bas que le pied de l'arbre devenait la racine de tout le nuage. Le XML contient une branche de niveau 1 par arbre.
- **Chaque branche est écrite dans le XML.** L'écriture gardait les branches selon le nœud d'où elles partent : de plusieurs branches partant d'un même nœud, une seule était écrite (6 des 157 branches d'un arbre). Le rattachement de la tête d'une branche pouvait aussi prendre une jonction sur la branche elle-même, ce qui créait une boucle et perdait les branches au-delà ; une tête ne se déplace plus que vers un chemin listé avant la branche.
- **Moins de longs liens droits à travers les couronnes clairsemées.** Chaque morceau de bois jointif se voit maintenant proposer un lien vers le bois le plus proche hors de lui, mesuré entre les points (les morceaux n'étaient reliés que tant que le graphe restait déconnecté, selon la distance entre centres de segments : un morceau atteint par un long lien ne se voyait jamais proposer son voisin à 20 cm). Et un lien à travers un trou coûte maintenant sa longueur au carré rapportée à la longueur ordinaire d'un lien, comme les liens jointifs l'étaient déjà : un trou de longueur ordinaire coûte à peu près sa longueur, tandis qu'un long saut en ligne droite coûte plus qu'une chaîne de liens courts à travers le bois en chemin. Sur un arbre, le plus long pont passe de 3,9 m à 2,3 m. Là où une couronne clairsemée a des morceaux à 3 ou 4 m de tout autre bois, le pont reste aussi long.
- **Trois nombres fixes remplacés par ceux des données.** La jonction d'une branche n'est déplacée vers une jonction voisine mieux alignée que si celle-ci n'est pas plus loin que la sienne (auparavant : à moins de 0,4 m) : un coude est redressé, le lien jamais allongé. Les branches d'un seul segment sont supprimées quand le segment compte moins de points qu'un voisinage du graphe des segments (auparavant : 5 points). Les petits segments reçoivent comme rayon l'étalement de leurs propres points en travers du chemin, et les points isolés le rayon médian de leur branche (auparavant : 4 cm pour tout segment de 4 points ou moins, plus épais que la plupart des rameaux).
- *Gap defining connectivity* et *Max gap cutoff* ne figurent plus dans l'étape Skeletonization, ni `--gap-connectivity` dans la commande `qsm` : il ne reste plus de seuil à régler.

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
