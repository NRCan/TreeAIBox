# Command line

The `treeaibox` command runs the SAM 2.1-based models on LAS/LAZ files, without
CloudCompare. Use it to check that each model works on your computer, or to
process files in a script.

```
treeaibox models                               # what is installed
treeaibox test                                 # run every model on the example clips
treeaibox pipeline plot.laz --sensor tls       # every step for one sensor
treeaibox treefilter plot.laz --sensor tls     # one step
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

## Models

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

### Weights

Each model has a weight file `<model>.pth` (about 286 MB) on the
[v1.0 release](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0). The file
has the model's name everywhere: on the release, on disk, and in the code.

The command downloads a model's weights the first time the model is used, into
the folder the CloudCompare plugin uses, so a file downloaded by either is
there for both. `treeaibox models` prints that folder and says which files are
present. To keep the weights somewhere else, pass `--models-dir <folder>` to a
command, or set the environment variable `TREEAIBOX_MODELS` to the folder; the
variable also applies to the plugin window.

## Test every model

From the repository root:

```
treeaibox test
```

This runs every model on the clips in `examples/data` and writes the results
to `examples/output`. The first run downloads the 13 weight files (3.7 GB);
after that it takes about a minute on a GPU. Expected output:

```
file                   step              result
als_plot.laz           treefilter  PASS  30,430 of 41,245 points in class 2
tls_plot.laz           treefilter  PASS  534,246 of 1,086,161 points in class 2
tls_plot.laz           stemcls     PASS  70,181 of 1,086,161 points in class 2
tls_plot.laz           treeloc     PASS  6 tree locations
tls_plot.laz           crownoff    PASS  6 trees from 6 locations, 0.1% of the points unassigned
uav_nonstem_plot.laz   treefilter  PASS  95,974 of 187,633 points in class 2
uav_nonstem_plot.laz   treeloc     PASS  56 tree locations
uav_nonstem_plot.laz   treeoff     PASS  56 trees from 56 locations, 0.0% of the points unassigned
uav_stem_plot.laz      treefilter  PASS  614,956 of 673,956 points in class 2
uav_stem_plot.laz      stemcls     PASS  58,861 of 673,956 points in class 2
uav_stem_plot.laz      treeloc     PASS  18 tree locations
uav_stem_plot.laz      crownoff    PASS  18 trees from 18 locations, 0.0% of the points unassigned
tls_tree.laz           stemcls     PASS  65,197 of 322,468 points in class 2
tls_tree.laz           branchcls   PASS  96,050 of 322,468 points in class 2

14 of 14 steps passed; outputs are in examples\output
```

A step passes when it ran and produced something usable: both classes for a
classification, at least one tree for the tree steps. The counts above are
from an NVIDIA RTX 3090; small differences on other hardware are normal.

Open the files of `examples/output` in CloudCompare and colour them by the new
field to look at the result.

TLS plot, tree filter and stem classification (red = tree / stem):

![TLS plot: treefilter and stemcls](img/cli_tls_plot_classes.jpg)

TLS plot, individual trees (circles = tree locations):

![TLS plot: crownoff](img/cli_tls_plot_trees.jpg)

UAV plot with visible stems, individual trees:

![UAV plot: crownoff](img/cli_uav_stem_trees.jpg)

UAV plot without visible stems, tree filter and individual trees:

![UAV plot: treefilter and treeoff](img/cli_uav_nonstem.jpg)

Single TLS tree, stem and branch classification:

![Single tree: stemcls and branchcls](img/cli_tls_tree.jpg)

## Steps

Each step reads a LAS/LAZ file and writes a copy with one more field. The
field names are the scalar-field names of the CloudCompare plugin.

| Step | Writes | Meaning |
|---|---|---|
| `treefilter` | field `treefilter` | 2 = tree (vegetation), 1 = other |
| `stemcls` | field `stemcls` | 2 = stem, 1 = other |
| `branchcls` | field `branchcls` | 2 = wood (stem and branches), 1 = other |
| `treeloc` | text file, one `x y z` row per tree | tree base (`tls`, `uav_stem`) or tree top (`uav_nonstem`) |
| `crownoff` | field `itc` | tree id, 0 = not a tree point or not assigned |
| `treeoff` | field `treeoff` | tree id, 0 = not a tree point or not assigned |

The steps of a sensor, in order:

| Sensor | Steps |
|---|---|
| `als` | treefilter |
| `tls` | treefilter, stemcls, treeloc, crownoff |
| `uav_stem` | treefilter, stemcls, treeloc, crownoff |
| `uav_nonstem` | treefilter, treeloc, treeoff |

A model that works on tree points or stem points picks them with the
`treefilter` or `stemcls` field of its input (value 2). So each step has to be
given the output of the step before it; if a needed field is missing, the
command says which step to run.

### All steps at once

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
```

For a single tree scanned with TLS:

```
treeaibox branchcls examples/data/tls_tree.laz
treeaibox stemcls examples/data/tls_tree.laz --sensor tls
```

Options common to every step: `-o` output file, `--model` to name a model
instead of taking the sensor's default, `--models-dir`, `--cpu`.
`treeaibox <step> --help` lists them.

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

## The same models in CloudCompare

The plugin window lists these models first in each model dropdown, ahead of
the earlier SegFormer models, and runs them through the same code as the
command. Select the cloud, choose the model, press **Download** once, then
**Apply**:

| Sensor in the window | Steps |
|---|---|
| TLS, UAV (stem explicit) | TreeFiltering tab, then TreeisoNet: 1. StemCls, 2. TreeLoc, 4. CrownOff3D |
| ALS (stem invisible) | TreeFiltering tab, then TreeisoNet: 2. TreeLoc, 3. TreeOff |
| one TLS tree | WoodCls tab, Branch |

The results are the scalar fields of the table above; the tree locations are
a child cloud named `<cloud>_loc`. A step that needs the result of an earlier
one says which is missing.

CloudCompare holds coordinates as 32-bit numbers, the command reads them as
64-bit. A point lying exactly on a voxel boundary can therefore fall on the
other side, so the window and the command differ in a small share of the
points. On the example clips: 0.01 % to 0.6 % of the class labels, up to
1.4 % of the tree ids, and one of the 56 tree locations of `uav_nonstem_plot`.

## What is not in the command yet

- The other steps of the plugin: DTM, stem and crown clustering by shortest
  path, tree statistics, QSM, and the urban filter.
- The earlier SegFormer models; they run from the plugin window only.
