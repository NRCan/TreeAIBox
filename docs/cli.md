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
| `treefilter_als_sam3d_50cm` | treefilter | `als` | 0.5 x 0.5 x 0.8 | all points | mIoU 0.983 |
| `treefilter_tls_sam3d_8cm` | treefilter | `tls` | 0.08 | all points | mIoU 0.993 |
| `treefilter_uav_stem_sam3d_15cm` | treefilter | `uav_stem` | 0.15 | all points | mIoU 0.982 |
| `treefilter_uav_nonstem_sam3d_15cm` | treefilter | `uav_nonstem` | 0.15 | all points | mIoU 0.961 |
| `stemcls_tls_sam3d_4cm` | stemcls | `tls` | 0.04 | all points | mIoU 0.909 |
| `stemcls_uav_stem_sam3d_8cm` | stemcls | `uav_stem` | 0.08 x 0.08 x 0.3 | tree points | mIoU 0.960 |
| `branchcls_tls_sam3d_2.5cm` | branchcls | `tls` | 0.025 | all points (one tree) | mIoU 0.951 |
| `treeloc_tls_sam3d_10cm` | treeloc | `tls` | 0.1 | stem points | F1 93.4 |
| `treeloc_uav_stem_sam3d_10cm` | treeloc | `uav_stem` | 0.1 | stem points | F1 96.3 |
| `treeloc_uav_nonstem_sam3d_10cm` | treeloc | `uav_nonstem` | 0.1 x 0.1 x 0.2 | tree points | F1 90.3 |
| `crownoff_tls_sam3d_15cm` | crownoff | `tls` | 0.15 x 0.15 x 0.3 | tree points | mIoU 0.966 |
| `crownoff_uav_stem_sam3d_15cm` | crownoff | `uav_stem` | 0.15 x 0.15 x 0.3 | tree points | mIoU 0.934 |
| `treeoff_uav_nonstem_sam3d_10cm` | treeoff | `uav_nonstem` | 0.1 x 0.1 x 0.2 | tree points | mIoU 0.955 |

Sensors: `als` airborne; `tls` terrestrial; `uav_stem` drone data in which
stems are visible; `uav_nonstem` drone (or dense airborne) data in which they
are not.

The scores are the validation scores recorded during training. For crownoff
and treeoff they were measured with reference stems and tree locations as
input; with the stems and locations predicted by the earlier steps the result
depends on those steps.

### Weights

Each model needs its weight file `<model>.pth` (about 286 MB) in the weights
folder. `treeaibox models` prints that folder and says which files are present.
Another folder can be given with `--models-dir`.

## Test every model

From the repository root:

```
treeaibox test
```

This runs every model on the clips in `examples/data` and writes the results
to `examples/output`. On a GPU it takes about a minute. Expected output:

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

## What is not in the command yet

- The other steps of the plugin: DTM, stem and crown clustering by shortest
  path, tree statistics, QSM, and the urban filter.
- The earlier SegFormer models. The plugin window still uses those; the models
  on this page are not in the window yet.
