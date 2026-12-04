# Command line

The `treeaibox` command runs the steps of TreeAIBox on LAS/LAZ files, without
CloudCompare. It runs the same code as the plugin window. Use it to check that
every model and step works on your computer, or to process files in a script.

```
treeaibox models                               # the models, and which weights are downloaded
treeaibox test                                 # run every model and step on the example clips
treeaibox pipeline plot.laz --sensor tls       # every SAM 2.1-based step for one sensor
treeaibox treefilter plot.laz --sensor tls     # one step
treeaibox <step> --help                        # a step's options
```

## Install

The command comes with the TreeAIBox package. It needs the `cli` extra, which
adds the LAS/LAZ reader:

```
pip install "treeaibox[cli]"
```

In an environment made by the TreeAIBox installer it is already there:
`%LOCALAPPDATA%\TreeAIBox\env\Scripts\treeaibox.exe` on Windows.

A CUDA GPU with about 3 GB of free memory is recommended. Without one, add
`--cpu`; expect minutes instead of seconds.

The package is validated with Python 3.12 (PyTorch 2.5.1, NumPy 1.26) and
Python 3.13 (PyTorch 2.6.0, NumPy 2.2), the versions recent CloudCompare builds
embed; both give the same results on the example clips.

## Steps

Each step reads a LAS/LAZ file and writes a copy with one more field, named as
the plugin's scalar field. A step that works on the result of another reads it
from the fields of its input, so it has to be given the output file of that
step; if something is missing, the command says which step to run.

| Step | Uses | Reads | Writes |
|---|---|---|---|
| `treefilter` | a model | | field `treefilter`: 2 = tree (vegetation), 1 = other |
| `urbanfilter` | a model | | field `urbanfilter`: ground, vegetation, car, wiring, fence, pole, building |
| `stemcls` | a model | `treefilter` (some models) | field `stemcls`: 2 = stem, 1 = other |
| `branchcls` | a model | | field `branchcls`: 2 = wood (stem and branches), 1 = other |
| `clean` | | `stemcls` | field `stemcls` without the stem points of small clusters (fewer than `--min-points` cells of a 3 cm grid, farther than `--max-gap` metres from the rest) |
| `treeloc` | a model | `treefilter`, `stemcls` | text file, one `x y z` row per tree: the tree base, or the tree top for data without visible stems |
| `stemcluster` | | `stemcls`, tree locations | field `stemoff`: tree id of each stem point |
| `crownoff` | a model | `treefilter`, `stemcls`, tree locations or `stemoff` | field `itc`: tree id, 0 = none |
| `crowncluster` | | `treefilter`, `stemoff` | field `itc`: tree id, 0 = none |
| `treeoff` | a model | `treefilter`, tree locations | field `treeoff`: tree id, 0 = none |
| `dtm` | | `treefilter` | new LAS/LAZ file of terrain points on a grid |
| `treestat` | | `treeoff` or `itc`, `treefilter` | table (`itc_id x y z height crown_area`, one row per tree; z is the tree top) |
| `qsm` | | `stemcls`, `branchcls` | fields `init_segs`, `segs`; the trees as a mesh (`.obj`) and as a branch hierarchy (`.xml`, one level-1 branch per tree) |

The tree locations are given with `--locations <file written by treeloc>`.

`stemcluster` and `crowncluster` attach points to trees by shortest path, with
no model: an alternative to `crownoff`, and what a SegFormer `crownoff` model
needs before it (`stemoff`).

The settings of a step are options with the window's defaults; for instance

```
treeaibox dtm plot_treefilter.laz --resolution 0.5
treeaibox crowncluster plot_stemcluster.laz --resolution 0.15 --k 5 --strength 1.0 --max-gap 0.4
treeaibox qsm tree_branchcls.laz --stem-k 20 --branch-k 4
```

## Models

`treeaibox models` lists the 35 models. A step that uses a model takes
`--sensor`, which picks the SAM 2.1-based model of that sensor, or
`--model <name>`, which picks any model of that step.

### SAM 2.1-based models

Thirteen models, one per step and sensor. All share one network design: the
SAM 2.1 image encoder (Hiera base+) extended to 3-D, working on blocks of
128 x 128 x 128 voxels.

| Model | Step | Sensor | Voxel (m) | Works on | Validation score |
|---|---|---|---|---|---|
| `treefiltering_als_sam2_3D_128_50cm_GPU3GB` | treefilter | `als` | 0.5 x 0.5 x 0.8 | all points | mIoU 0.983 |
| `treefiltering_tls_sam2_3D_128_8cm_GPU1GB` | treefilter | `tls` | 0.08 | all points | mIoU 0.993 |
| `treefiltering_uav_sam2_3D_128_15cm_GPU3GB` | treefilter | `uav_stem` | 0.15 | all points | mIoU 0.982 |
| `treefiltering_als_sam2_3D_128_15cm_GPU3GB` | treefilter | `uav_nonstem` | 0.15 | all points | mIoU 0.961 |
| `treeisonet_tls_boreal_stemcls_sam2_3D_128_4cm_GPU3GB` | stemcls | `tls` | 0.04 | all points | mIoU 0.909 |
| `treeisonet_uav_mixedwood_stemcls_sam2_3D_128_8cm_GPU3GB` | stemcls | `uav_stem` | 0.08 x 0.08 x 0.3 | tree points | mIoU 0.960 |
| `woodcls_branch_tls_sam2_3D_128_2.5cm_GPU3GB` | branchcls | `tls` | 0.025 | all points (one tree) | mIoU 0.951 |
| `treeisonet_tls_boreal_treeloc_sam2_3D_128_10cm_GPU3GB` | treeloc | `tls` | 0.1 | stem points | F1 93.4 |
| `treeisonet_uav_mixedwood_treeloc_sam2_3D_128_10cm_GPU3GB` | treeloc | `uav_stem` | 0.1 | stem points | F1 96.3 |
| `treeisonet_als_reclamation_treeloc_sam2_3D_128_10cm_GPU3GB` | treeloc | `uav_nonstem` | 0.1 x 0.1 x 0.2 | tree points | F1 90.3 |
| `treeisonet_tls_boreal_crownoff_sam2_3D_128_15cm_GPU3GB` | crownoff | `tls` | 0.15 x 0.15 x 0.3 | tree points | mIoU 0.966 |
| `treeisonet_uav_mixedwood_crownoff_sam2_3D_128_15cm_GPU3GB` | crownoff | `uav_stem` | 0.15 x 0.15 x 0.3 | tree points | mIoU 0.934 |
| `treeisonet_als_reclamation_treeoff_sam2_3D_128_10cm_GPU3GB` | treeoff | `uav_nonstem` | 0.1 x 0.1 x 0.2 | tree points | mIoU 0.955 |

The names follow the pattern of the plugin's earlier models, with `sam2_3D` in
place of `esegformer3D`: module, sensor, (scene, step,) network, voxels per
block side, voxel size, and the GPU memory the model needs. The three
`uav_nonstem` models carry `als` in their name, as the plugin's earlier models
for data without visible stems do; the window lists them under the ALS sensor.

Sensors: `als` airborne; `tls` terrestrial; `uav_stem` drone data in which
stems are visible; `uav_nonstem` drone (or dense airborne) data in which they
are not.

The scores are the validation scores recorded during training. For crownoff
and treeoff they were measured with reference stems and tree locations as
input; with the stems and locations predicted by the earlier steps the result
depends on those steps.

The steps of a sensor, in the order `treeaibox pipeline` runs them:

| Sensor | Steps |
|---|---|
| `als` | treefilter |
| `tls` | treefilter, stemcls, treeloc, crownoff |
| `uav_stem` | treefilter, stemcls, treeloc, crownoff |
| `uav_nonstem` | treefilter, treeloc, treeoff |

### SegFormer models

The 22 earlier models (`segformer3D` or `esegformer3D` in the name; the table
in the README gives their voxel sizes) run with `--model`:

```
treeaibox treefilter plot.laz --model treefiltering_tls_esegformer3D_128_8cm_GPU3GB
treeaibox urbanfilter city.laz
```

They differ from the SAM 2.1-based ones in three places:

- `crownoff` reads the clustered stems (`stemoff`), so `stemcluster` comes
  before it and it takes no `--locations`.
- `treeloc` for ALS data predicts a confidence and a crown radius per point
  and picks the tree tops from those: `--confidence`, `--min-radius`,
  `--max-gap`, `--nms`. For TLS and UAV data it uses the stem points below
  `--cutoff` (a ratio of the height).
- `treeloc` and `treeoff` for ALS data take `--voxel XY Z` to change the voxel
  size, for instance `--voxel 0.8 2.0` for sparse airborne data.

### Weights

Each model has a weight file `<model>.pth` on the
[v1.0 release](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0) (about
286 MB for a SAM 2.1-based model, 8 to 21 MB for a SegFormer one). The file
has the model's name everywhere: on the release, on disk, and in the code.

The command downloads a model's weights the first time the model is used, into
the folder the CloudCompare plugin uses, so a file downloaded by either is
there for both. `treeaibox models` prints that folder and says which files are
present. To keep the weights somewhere else, pass `--models-dir <folder>` to a
command, or set the environment variable `TREEAIBOX_MODELS` to the folder; the
variable also applies to the plugin window.

## Test every model and step

From the repository root:

```
treeaibox test
```

This runs every model and every step on the clips in `examples/data` and
writes the results to `examples/output`. The first run downloads the 35 weight
files (4.1 GB); after that it takes about two minutes on a GPU. Expected output:

```
file                        model or step                                                   result
als_plot.laz          PASS  treefiltering_als_sam2_3D_128_50cm_GPU3GB                       30,430 of 41,245 points in class 2
als_plot.laz          PASS  treefiltering_als_esegformer3D_128_50cm_GPU3GB                  30,855 of 41,245 points in class 2
als_plot.laz          PASS  treefiltering_als_esegformer3D_128_80cm_GPU3GB                  30,504 of 41,245 points in class 2
als_plot.laz          PASS  dtm                                                             14,388 terrain points
als_plot.laz          PASS  urbanfiltering_als_esegformer3D_112_30cm_GPU3GB                 7 classes
tls_plot.laz          PASS  treefiltering_tls_sam2_3D_128_8cm_GPU1GB                        534,246 of 1,086,161 points in class 2
tls_plot.laz          PASS  treefiltering_tls_esegformer3D_128_8cm_GPU3GB                   536,280 of 1,086,161 points in class 2
tls_plot.laz          PASS  dtm                                                             99 terrain points
tls_plot.laz          PASS  treeisonet_tls_boreal_stemcls_sam2_3D_128_4cm_GPU3GB            70,181 of 1,086,161 points in class 2
tls_plot.laz          PASS  treeisonet_tls_boreal_stemcls_esegformer3D_128_4cm_GPU3GB       67,451 of 1,086,161 points in class 2
tls_plot.laz          PASS  treeisonet_tls_boreal_stemcls_esegformer3D_128_10cm_GPU3GB      76,416 of 1,086,161 points in class 2
tls_plot.laz          PASS  clean                                                           70,058 of 1,086,161 points in class 2
tls_plot.laz          PASS  treeisonet_tls_boreal_treeloc_sam2_3D_128_10cm_GPU3GB           6 tree locations
tls_plot.laz          PASS  treeisonet_tls_boreal_treeloc_esegformer3D_128_10cm_GPU3GB      6 tree locations
tls_plot.laz          PASS  stemcluster                                                     6 trees from 6 locations, 0.0% of the points unassigned
tls_plot.laz          PASS  treeisonet_tls_boreal_crownoff_sam2_3D_128_15cm_GPU3GB          6 trees from 6 locations, 0.1% of the points unassigned
tls_plot.laz          PASS  treeisonet_tls_boreal_crownoff_esegformer3D_128_15cm_GPU4GB     6 trees from 6 locations, 0.0% of the points unassigned
tls_plot.laz          PASS  crowncluster                                                    6 trees from 6 locations, 3.8% of the points unassigned
tls_plot.laz          PASS  treestat                                                        wrote tls_plot_treestat.csv
uav_stem_plot.laz     PASS  treefiltering_uav_sam2_3D_128_15cm_GPU3GB                       614,956 of 673,956 points in class 2
uav_stem_plot.laz     PASS  treefiltering_uav_esegformer3D_128_12cm_GPU3GB                  614,786 of 673,956 points in class 2
uav_stem_plot.laz     PASS  treeisonet_uav_mixedwood_stemcls_sam2_3D_128_8cm_GPU3GB         58,861 of 673,956 points in class 2
uav_stem_plot.laz     PASS  treeisonet_uav_mixedwood_stemcls_esegformer3D_128_8cm_GPU3GB    68,767 of 673,956 points in class 2
uav_stem_plot.laz     PASS  treeisonet_uav_mixedwood_treeloc_sam2_3D_128_10cm_GPU3GB        18 tree locations
uav_stem_plot.laz     PASS  treeisonet_uav_mixedwood_treeloc_esegformer3D_128_10cm_GPU3GB   19 tree locations
uav_stem_plot.laz     PASS  stemcluster                                                     18 trees from 18 locations, 0.6% of the points unassigned
uav_stem_plot.laz     PASS  treeisonet_uav_mixedwood_crownoff_sam2_3D_128_15cm_GPU3GB       18 trees from 18 locations, 0.0% of the points unassigned
uav_stem_plot.laz     PASS  treeisonet_uav_mixedwood_crownoff_esegformer3D_128_15cm_GPU4GB  18 trees from 18 locations, 0.0% of the points unassigned
uav_stem_plot.laz     PASS  treestat                                                        wrote uav_stem_plot_treestat.csv
uav_nonstem_plot.laz  PASS  treefiltering_als_sam2_3D_128_15cm_GPU3GB                       95,974 of 187,633 points in class 2
uav_nonstem_plot.laz  PASS  treefiltering_als_esegformer3D_128_15cm_GPU3GB                  93,914 of 187,633 points in class 2
uav_nonstem_plot.laz  PASS  treeisonet_als_reclamation_treeloc_sam2_3D_128_10cm_GPU3GB      56 tree locations
uav_nonstem_plot.laz  PASS  treeisonet_als_reclamation_treeloc_esegformer3D_128_10cm_GPU4GB 58 tree locations
uav_nonstem_plot.laz  PASS  treeisonet_als_reclamation_treeoff_sam2_3D_128_10cm_GPU3GB      56 trees from 56 locations, 0.0% of the points unassigned
uav_nonstem_plot.laz  PASS  treeisonet_als_reclamation_treeoff_esegformer3D_128_10cm_GPU4GB 56 trees from 56 locations, 0.0% of the points unassigned
uav_nonstem_plot.laz  PASS  treestat                                                        wrote uav_nonstem_plot_treestat.csv
tls_tree.laz          PASS  woodcls_stem_tls_esegformer3D_128_10cm_GPU3GB                   75,550 of 322,468 points in class 2
tls_tree.laz          PASS  woodcls_stem_tls_esegformer3D_128_4cm_GPU3GB                    67,740 of 322,468 points in class 2
tls_tree.laz          PASS  woodcls_stem_tls_segformer3D_112_4cm_GPU12GB                    59,452 of 322,468 points in class 2
tls_tree.laz          PASS  woodcls_stem_tls_segformer3D_112_20cm_GPU8GB                    65,252 of 322,468 points in class 2
tls_tree.laz          PASS  treeisonet_tls_boreal_stemcls_sam2_3D_128_4cm_GPU3GB            65,197 of 322,468 points in class 2
tls_tree.laz          PASS  woodcls_branch_tls_sam2_3D_128_2.5cm_GPU3GB                     96,050 of 322,468 points in class 2
tls_tree.laz          PASS  woodcls_branch_tls_esegformer3D_128_2.5cm_GPU3GB                101,461 of 322,468 points in class 2
tls_tree.laz          PASS  woodcls_branch_tls_segformer3D_112_4cm_GPU2GBDistilled          96,957 of 322,468 points in class 2
tls_tree.laz          PASS  woodcls_branch_tls_segformer3D_112_4cm_GPU6GB                   98,015 of 322,468 points in class 2
tls_tree.laz          PASS  qsm                                                             232 segments; wrote tls_tree_qsm.obj, tls_tree_qsm.xml

46 of 46 runs passed; outputs are in examples\output
```

A run passes when it produced something usable: both classes for a
classification, at least one tree for the tree steps, a file for the others.
On each clip the steps follow one another as in the plugin; where several
models do the same step, all are run and the next step goes on from the first
one's output. The counts above are from an NVIDIA RTX 3090; small differences
on other hardware are normal. The clips hold no urban scene: the urban filter
is only shown to run.

Open the files of `examples/output` in CloudCompare and colour them by the new
field to look at the result.

TLS plot, tree filter and stem classification (red = tree / stem):

![TLS plot: treefilter and stemcls](img/cli_tls_plot_classes.jpg)

TLS plot, individual trees (circles = tree locations):

![TLS plot: crownoff](img/cli_tls_plot_trees.jpg)

TLS plot, terrain points, stems and crowns clustered by shortest path:

![TLS plot: dtm, stemcluster, crowncluster](img/cli_tls_plot_clusters.jpg)

UAV plot with visible stems, individual trees:

![UAV plot: crownoff](img/cli_uav_stem_trees.jpg)

UAV plot without visible stems, tree filter and individual trees:

![UAV plot: treefilter and treeoff](img/cli_uav_nonstem.jpg)

Single TLS tree, stem and branch classification:

![Single tree: stemcls and branchcls](img/cli_tls_tree.jpg)

Single TLS tree, QSM: initial segments, stem and branches, and the mesh:

![Single tree: qsm](img/cli_tls_tree_qsm.jpg)

## Examples

### A sensor's SAM 2.1-based steps at once

```
treeaibox pipeline examples/data/tls_plot.laz --sensor tls -o results
```

writes `tls_plot_treefilter.laz`, `tls_plot_stemcls.laz`,
`tls_plot_treeloc.txt` and `tls_plot_crownoff.laz` into `results`. The last
LAZ file carries all fields.

### One step at a time

```
treeaibox treefilter plot.laz --sensor tls                       # -> plot_treefilter.laz
treeaibox stemcls plot_treefilter.laz --sensor tls -o plot_stemcls.laz
treeaibox treeloc plot_stemcls.laz --sensor tls -o plot_treeloc.txt
treeaibox crownoff plot_stemcls.laz --sensor tls --locations plot_treeloc.txt -o plot_trees.laz
treeaibox treestat plot_trees.laz                                # -> plot_trees_treestat.csv
treeaibox dtm plot_trees.laz                                     # -> plot_trees_dtm.laz
```

### Trees by shortest path instead of a model

```
treeaibox stemcluster plot_stemcls.laz --locations plot_treeloc.txt -o plot_stems.laz
treeaibox crowncluster plot_stems.laz -o plot_trees.laz
```

### One tree scanned with TLS, down to its branches

```
treeaibox stemcls examples/data/tls_tree.laz --sensor tls -o tree_stemcls.laz
treeaibox branchcls tree_stemcls.laz -o tree_wood.laz
treeaibox qsm tree_wood.laz -o tree_qsm.laz                      # also tree_qsm.obj and tree_qsm.xml
```

Options common to every step: `-o` output file, and for the steps with a model
`--sensor`, `--model`, `--models-dir`, `--cpu`.

## Example clips

`examples/data` holds five small clips cut from the workshop demo dataset
(release `workshop-2025`; see `examples/data/README.md`).

| File | What | Points | Size |
|---|---|---|---|
| `als_plot.laz` | airborne, 120 m x 120 m of forest | 41,245 | 0.2 MB |
| `tls_plot.laz` | terrestrial, 9 m x 9 m of a boreal aspen plot | 1,086,161 | 2.9 MB |
| `tls_tree.laz` | terrestrial, one tropical tree | 322,468 | 1.1 MB |
| `uav_stem_plot.laz` | drone, 12 m x 12 m of mixedwood with visible stems | 673,956 | 2.1 MB |
| `uav_nonstem_plot.laz` | drone, 15 m x 15 m of a reclamation site | 187,633 | 1.0 MB |

## The same steps in CloudCompare

The plugin window runs these steps through the same code. Each model dropdown
lists the SAM 2.1-based models first, then the SegFormer ones. Select the
cloud, choose the model, press **Download** once, then **Apply**:

| Sensor in the window | Steps with the SAM 2.1-based models |
|---|---|
| TLS, UAV (stem explicit) | TreeFiltering tab, then TreeisoNet: 1. StemCls, 2. TreeLoc, 4. CrownOff3D |
| ALS (stem invisible) | TreeFiltering tab, then TreeisoNet: 2. TreeLoc, 3. TreeOff |
| one TLS tree | WoodCls tab, Branch |

The results are the scalar fields of the table at the top; the tree locations
are a child cloud named `<cloud>_loc`, the terrain a child cloud named
`<cloud>_dtm`.

CloudCompare holds coordinates as 32-bit numbers, the command reads them as
64-bit. A point lying exactly on a voxel boundary can therefore fall on the
other side, so the window and the command differ in a small share of the
points. On the example clips, with the SAM 2.1-based models: 0.01 % to 0.6 %
of the class labels, up to 1.4 % of the tree ids, and one of the 56 tree
locations of `uav_nonstem_plot`.
