# Example clips

Small point clouds for `treeaibox test` and for trying single steps (see
`docs/cli.md`). Each is cut from a file of the workshop demo dataset published
with this repository's `workshop-2025` release: a square window around the
centre of the cloud, thinned to one point per small cube to keep the file
small. Coordinates are unchanged; only x, y, z and intensity are kept.

| File | Cut from | Window | One point per |
|---|---|---|---|
| `als_plot.laz` | `ALS_Castle_C1_20180716a.laz` | 120 m x 120 m | (not thinned) |
| `tls_plot.laz` | `TLS_boreal_Aspen_2018.laz` | 9 m x 9 m | 3 cm cube |
| `tls_tree.laz` | `GUY02_000.laz` | whole tree | (not thinned) |
| `uav_stem_plot.laz` | `UAV_mixedwood_NIBIO_plot1.laz` | 12 m x 12 m | 7 cm cube |
| `uav_nonstem_plot.laz` | `UAV_reclamation_GP262_20230809_aoi.laz` | 15 m x 15 m | 5 cm cube |

The clips are for checking that the software runs. They are too small to judge
a model's accuracy.
