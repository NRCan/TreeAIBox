"""The `treeaibox` command: run the steps of TreeAIBox on LAS/LAZ files.

    treeaibox models                                    the models, and which weights are downloaded
    treeaibox treefilter plot.laz --sensor tls          a step with the sensor's SAM 2-based model
    treeaibox treefilter plot.laz --model <name>        the same step with any model, SegFormer ones included
    treeaibox dtm plot_treefilter.laz                   a step that uses no model
    treeaibox pipeline plot.laz --sensor tls            every SAM 2-based step for a sensor, in order
    treeaibox test                                      every model and step on the example clips

The steps are those of the CloudCompare plugin and run the same code. A step
reads a LAS/LAZ file and writes a copy with one more field, named as the
plugin's scalar field: treefilter, stemcls, branchcls (1 = other, 2 = the
class), stemoff, itc and treeoff (tree id, 0 = none). TreeLoc writes a text
file with one "x y z" row per tree, dtm a file of terrain points, treestat a
table, qsm a mesh and a branch hierarchy. A step that works on the result of
another reads it from the fields of its input, so it has to be given the
output file of that step.

A model's weights are downloaded from the GitHub release the first time the
model is used, into the folder the CloudCompare plugin uses.
"""
import argparse
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch

from . import pointio, sam3d, steps, storage

# The SAM 2-based steps of a sensor in the order they feed each other (`pipeline`).
CHAIN = ("treefilter", "stemcls", "treeloc", "crownoff", "treeoff")
SENSORS = sorted({s["sensor"] for s in sam3d.SETTINGS.values()})
MODEL_STEPS = sorted({steps.describe(name)[0] for name in steps.MODELS})

# The steps that use no model: the functions behind each command, and what it writes.
PLAIN_STEPS = {"clean": (steps.clean,), "dtm": (steps.dtm,), "stemcluster": (steps.stem_cluster,),
               "crowncluster": (steps.crown_cluster,), "treestat": (steps.tree_stat,),
               "qsm": (steps.qsm_segments, steps.qsm)}
ABOUT = {"treefilter": "separate the trees from the ground and understory (field treefilter)",
         "urbanfilter": "classify an urban scene into seven classes (field urbanfilter)",
         "stemcls": "classify the stem points (field stemcls)",
         "branchcls": "classify the wood points of one tree (field branchcls)",
         "treeloc": "find the tree locations (text file, one 'x y z' row per tree)",
         "crownoff": "segment the trees of a cloud with visible stems (field itc)",
         "treeoff": "segment the trees of a cloud without visible stems (field treeoff)",
         "clean": "remove small clusters from the stem points (field stemcls)",
         "dtm": "terrain points from the tree filter's result (new point file)",
         "stemcluster": "give each stem point its tree, by shortest path to the tree locations (field stemoff)",
         "crowncluster": "attach the crown points to the clustered stems, by shortest path (field itc)",
         "treestat": "table of the trees: location, height, crown area (csv)",
         "qsm": "reconstruct the stem and branches of one tree (fields init_segs, segs; mesh and xml)"}
OUTPUT = {"treeloc": "txt", "treestat": "csv"}            # the others write a LAS/LAZ file
# Help for the settings a step takes; their defaults are those of the step's function.
SETTINGS = {"cutoff": "SegFormer TLS/UAV model: height ratio (0-1) below which stem points are used",
            "confidence": "SegFormer ALS model: lowest confidence of a tree top",
            "min_radius": "SegFormer ALS model: smallest crown radius (m)",
            "nms": "SegFormer ALS model: overlap above which the lower of two tree tops is dropped",
            "voxel": "SegFormer ALS model: horizontal and vertical voxel size (m); 0 0 for the model's own",
            "max_gap": "largest gap (m) the step bridges",
            ("clean", "max_gap"): "cells of the 3 cm grid within this many cells of each other form a cluster",
            "min_points": "a cluster of fewer cells of the 3 cm grid is removed",
            "resolution": "grid or voxel size (m)",
            "tile_size": "process the cloud in tiles of this size (m)",
            "buffer_size": "overlap of the tiles (m)",
            "k": "number of neighbours in the cut-pursuit graph",
            "strength": "cut-pursuit regularisation: higher gives larger segments",
            "dtm_resolution": "grid size (m) of the terrain the heights are measured from",
            "stem_k": "stem points: number of neighbours in the cut-pursuit graph",
            "stem_strength": "stem points: cut-pursuit regularisation",
            "branch_k": "branch points: number of neighbours in the cut-pursuit graph",
            "branch_strength": "branch points: cut-pursuit regularisation",
            "gap_connectivity": "distance (m) within which two segments are connected"}

# What `treeaibox test` runs on each example clip, in order. A tuple selects models the
# way the window's dropdown does (name prefix, then parts of the name) and every one of
# them is run; a word is a step that uses no model. Each step works on the output of the
# steps before it (of the first model, where several were run).
TEST_PLAN = {
    "als_plot.laz": [("treefiltering", "als", "50cm"), ("treefiltering", "als", "80cm"), "dtm", ("urbanfiltering",)],
    "tls_plot.laz": [("treefiltering", "tls"), "dtm", ("treeisonet", "tls", "stemcls"), "clean",
                     ("treeisonet", "tls", "treeloc"), "stemcluster", ("treeisonet", "tls", "crownoff"),
                     "crowncluster", "treestat"],
    "uav_stem_plot.laz": [("treefiltering", "uav"), ("treeisonet", "uav", "stemcls"), ("treeisonet", "uav", "treeloc"),
                          "stemcluster", ("treeisonet", "uav", "crownoff"), "treestat"],
    "uav_nonstem_plot.laz": [("treefiltering", "als", "15cm"), ("treeisonet", "als", "treeloc"),
                             ("treeisonet", "als", "treeoff"), "treestat"],
    "tls_tree.laz": [("woodcls", "stem"), ("treeisonet", "tls", "stemcls", "sam2"), ("woodcls", "branch"), "qsm"],
}


class Problem(Exception):
    """Something the user can fix; shown without a traceback."""


def _progress(label):
    def show(percent):
        print(f"\r  {label} {int(percent):3d}%", end="", file=sys.stderr, flush=True)
    return show


def _settings(functions):
    """The settings of step functions: {name: default}, from their signatures."""
    found = {}
    for function in functions:
        for name, parameter in inspect.signature(function).parameters.items():
            if name in SETTINGS:
                found[name] = parameter.default
    return found


def _download(name, folder):
    """Fetch the weights of model `name` from the release into `folder`."""
    try:
        storage.download(name, folder, _progress(f"downloading {name}.pth"))
    except (OSError, requests.RequestException) as failure:
        raise Problem(f"the weights of '{name}' are not in {folder} and could not be downloaded ({failure}); "
                      f"get {storage.RELEASE}{name}.pth and put it there")
    print(file=sys.stderr)


def _model(step, sensor, model):
    """The model a model step runs: the one named, else the SAM 2-based one of the sensor."""
    if model:
        if model not in steps.MODELS:
            raise Problem(f"unknown model '{model}'; see 'treeaibox models'")
        if steps.describe(model)[0] != step:
            raise Problem(f"model '{model}' is a {steps.describe(model)[0]} model, not {step}")
        return model
    candidates = [name for name in steps.MODELS if steps.describe(name)[0] == step]
    if sensor is None and len(candidates) == 1:
        return candidates[0]
    if sensor is None:
        raise Problem(f"{step}: give --sensor or --model; see 'treeaibox models'")
    try:
        return sam3d.find(step, sensor)
    except LookupError as missing:
        raise Problem(str(missing))


def _summary(result, las, seeds):
    """(passed, one line) for what a step returned."""
    if "locations" in result:
        return len(result["locations"]) > 0, f"{len(result['locations'])} tree locations"
    if "dtm" in result:
        return len(result["dtm"]) > 0, f"{len(result['dtm']):,} terrain points"
    if "files" in result and "fields" not in result:
        written = [Path(path) for path in result["files"]]
        return all(path.stat().st_size > 0 for path in written), "wrote " + ", ".join(path.name for path in written)
    name, values = list(result["fields"].items())[-1]
    values = np.asarray(values)
    if name in ("treefilter", "stemcls", "branchcls"):
        chosen = int((values == 2).sum())
        return 0 < chosen < len(values), f"{chosen:,} of {len(values):,} points in class 2"
    count = len(np.unique(values[values > 0]))
    if name in ("itc", "treeoff", "stemoff"):
        line = f"{count} trees" + ("" if seeds is None else f" from {len(seeds)} locations")
        marker = "stemcls" if name == "stemoff" else "treefilter"
        if pointio.has(las, marker):
            inside = np.asarray(las[marker]) == 2
            line += f", {np.mean(values[inside] == 0):.1%} of the points unassigned"
        return count > 0, line
    noun = {"urbanfilter": "classes", "connected_component": "cluster sizes"}.get(name, "segments")
    line = f"{count} {noun}" + ("" if "files" not in result else "; wrote " + ", ".join(Path(p).name for p in result["files"]))
    return count > (1 if name == "urbanfilter" else 0), line


def run_step(step, source, output, sensor=None, model=None, locations=None, models_dir=None, cpu=False, **settings):
    """Run one step on the file `source`, write `output`, return (passed, one-line result)."""
    source, output = Path(source), Path(output)
    las, xyz, origin = pointio.read(source)
    seeds = None if locations is None else np.loadtxt(locations, comments="#", ndmin=2)[:, :3] - origin
    cloud = steps.Cloud(xyz, lambda field: las[field] if pointio.has(las, field) else None, seeds)
    label = step
    started = time.time()
    try:
        if step in MODEL_STEPS:
            label = _model(step, sensor, model)
            folder = models_dir or storage.models_dir()
            device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")

            def run():
                return steps.run_model(cloud, label, folder, device, _progress(f"{step} ({label}, {device.type})"), **settings)

            try:
                result = run()
            except FileNotFoundError:        # the input is fine, only the weights are not here yet
                _download(label, folder)
                started = time.time()
                result = run()
        elif step == "treestat":
            result = steps.tree_stat(cloud, output, origin, progress=_progress(step), **settings)
        elif step == "qsm":
            first = _settings([steps.qsm_segments])
            result = steps.qsm_segments(cloud, progress=_progress("qsm segments"),
                                        **{name: value for name, value in settings.items() if name in first})
            segments = result["fields"]
            cloud.field = lambda field: segments[field] if field in segments else (las[field] if pointio.has(las, field) else None)
            skeleton = steps.qsm(cloud, output.with_suffix(".obj"), output.with_suffix(".xml"), origin,
                                 progress=_progress("qsm skeleton"),
                                 **{name: value for name, value in settings.items() if name not in first})
            result = {"fields": {**segments, **skeleton["fields"]}, "files": skeleton["files"]}
        else:
            (function,) = PLAIN_STEPS[step]
            result = function(cloud, progress=_progress(step), **settings)
    except sam3d.MissingInput as missing:
        raise Problem(f"{source}: {missing}")

    if "locations" in result:
        np.savetxt(output, result["locations"][:, :3] + origin, fmt="%.3f", header="x y z")
    elif "dtm" in result:
        pointio.write_points(output, result["dtm"][:, :3] + origin, las)
    elif "fields" in result:
        pointio.write(las, output, **result["fields"])
    passed, line = _summary(result, las, seeds)
    print(f"\r  {label}: {line}  [{time.time() - started:.1f} s]" + " " * 20, file=sys.stderr)
    return passed, line


def run_pipeline(source, sensor, out_dir, models_dir=None, cpu=False):
    """Every step that has a SAM 2-based model for `sensor`, each on the previous one's output.
    Returns [(step, passed, result)]."""
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    current, locations, done = source, None, []
    for step in CHAIN:
        if not any(s["task"] == step and s["sensor"] == sensor for s in sam3d.SETTINGS.values()):
            continue
        target = out_dir / f"{source.stem}_{step}.{OUTPUT.get(step, 'laz')}"
        passed, result = run_step(step, current, target, sensor=sensor, locations=locations,
                                  models_dir=models_dir, cpu=cpu)
        done.append((step, passed, result))
        if step == "treeloc":
            locations = target
        else:
            current = target
    return done


def run_test(data_dir, out_dir, models_dir=None, cpu=False):
    """Every model and every step on the example clips, as TEST_PLAN lays out."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if not data_dir.is_dir():
        raise Problem(f"example folder not found: {data_dir} (run from the repository root, or pass --data)")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip, plan in TEST_PLAN.items():
        print(f"{clip}:", file=sys.stderr)
        current, locations = data_dir / clip, None
        for entry in plan:
            runs = [(entry, None)] if isinstance(entry, str) else [(steps.describe(name)[0], name) for name in steps.models(*entry)]
            for position, (step, name) in enumerate(runs):
                target = out_dir / f"{Path(clip).stem}_{name or step}.{OUTPUT.get(step, 'laz')}"
                try:
                    passed, line = run_step(step, current, target, model=name, locations=locations,
                                            models_dir=models_dir, cpu=cpu)
                except Problem as problem:
                    passed, line = False, str(problem)
                rows.append((clip, name or step, "PASS" if passed else "FAIL", line))
                if position == 0 and passed:                       # the next steps go on from the first run
                    if step == "treeloc":
                        locations = target
                    elif step not in ("dtm", "treestat"):
                        current = target

    width = max(len(row[1]) for row in rows)
    print(f"\n{'file':<21} {'':<5} {'model or step':<{width}} result")
    for clip, what, verdict, line in rows:
        print(f"{clip:<21} {verdict:<5} {what:<{width}} {line}")
    failed = sum(verdict == "FAIL" for _, _, verdict, _ in rows)
    print(f"\n{len(rows) - failed} of {len(rows)} runs passed; outputs are in {out_dir}")
    return failed == 0


def list_models(models_dir):
    folder = Path(models_dir or storage.models_dir())
    width = max(map(len, steps.MODELS))
    print(f"{'model':<{width}} {'step':<11} {'sensor':<12} {'works on':<12} {'validation':<11} weights")
    for name in steps.MODELS:
        step, sensor = steps.describe(name)
        scope = score = ""
        if name in sam3d.SETTINGS:
            s = sam3d.SETTINGS[name]
            scope, score = s["input"] + " points", f"{s['validation']['metric']} {s['validation']['score']:.4g}"
        present = "present" if (folder / f"{name}.pth").is_file() else "not downloaded"
        print(f"{name:<{width}} {step:<11} {sensor:<12} {scope:<12} {score:<11} {present}")
    print(f"\nweights folder: {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="treeaibox", description=__doc__.split("\n\n")[0],
                                     epilog="Run 'treeaibox <command> --help' for a command's options.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def weights(sub):
        sub.add_argument("--models-dir", help="folder with the <model>.pth weight files (default: the plugin's model folder, "
                                              "or the one named by the environment variable TREEAIBOX_MODELS)")
        sub.add_argument("--cpu", action="store_true", help="do not use the GPU")

    def settings(sub, step, chosen):
        """Add the options for a step's settings, {name: default}."""
        for name, default in chosen.items():
            option, about = "--" + name.replace("_", "-"), SETTINGS.get((step, name), SETTINGS[name])
            if name == "voxel":
                sub.add_argument(option, type=float, nargs=2, default=default, metavar=("XY", "Z"), help=about)
            else:
                sub.add_argument(option, type=int if isinstance(default, int) else float, default=default,
                                 help=f"{about} (default: {default})")

    weights(commands.add_parser("models", help="list the models and whether their weights are downloaded"))

    for step in MODEL_STEPS:
        offered = sorted({s["sensor"] for s in sam3d.SETTINGS.values() if s["task"] == step})
        sub = commands.add_parser(step, help=ABOUT[step])
        sub.add_argument("input", help="LAS/LAZ file")
        if offered:
            sub.add_argument("--sensor", choices=offered, default=offered[0] if len(offered) == 1 else None,
                             help="use the SAM 2-based model of this sensor")
        sub.add_argument("--model", help="use this model (any model of this step; see 'treeaibox models')")
        sub.add_argument("-o", "--output", help=f"output file (default: <input>_{step}.{OUTPUT.get(step, 'laz')} next to the input)")
        if step in ("crownoff", "treeoff"):
            sub.add_argument("--locations", help="tree locations, the text file written by treeloc")
        offered = _settings([steps.run_model])       # the SegFormer TreeLoc settings; TreeOff reads the voxel size only
        settings(sub, step, offered if step == "treeloc" else {"voxel": offered["voxel"]} if step == "treeoff" else {})
        weights(sub)

    for step, functions in PLAIN_STEPS.items():
        sub = commands.add_parser(step, help=ABOUT[step])
        sub.add_argument("input", help="LAS/LAZ file")
        sub.add_argument("-o", "--output", help=f"output file (default: <input>_{step}.{OUTPUT.get(step, 'laz')} next to the input)")
        if step == "stemcluster":
            sub.add_argument("--locations", required=True, help="tree locations, the text file written by treeloc")
        settings(sub, step, _settings(functions))

    sub = commands.add_parser("pipeline", help="run every SAM 2-based step for a sensor, each on the previous one's output")
    sub.add_argument("input", help="LAS/LAZ file")
    sub.add_argument("--sensor", choices=SENSORS, required=True)
    sub.add_argument("-o", "--out", help="output folder (default: the input's folder)")
    weights(sub)

    sub = commands.add_parser("test", help="run every model and step on the example clips and report pass/fail")
    sub.add_argument("--data", default="examples/data", help="folder with the example clips (default: examples/data)")
    sub.add_argument("-o", "--out", default="examples/output", help="where to write the results (default: examples/output)")
    weights(sub)

    args = parser.parse_args(argv)
    try:
        if args.command == "models":
            list_models(args.models_dir)
        elif args.command == "test":
            return 0 if run_test(args.data, args.out, args.models_dir, args.cpu) else 1
        elif args.command == "pipeline":
            source = Path(args.input)
            run_pipeline(source, args.sensor, args.out or source.parent, args.models_dir, args.cpu)
        else:
            source = Path(args.input)
            given = vars(args)
            output = args.output or source.with_name(f"{source.stem}_{args.command}.{OUTPUT.get(args.command, 'laz')}")
            chosen = {name: given[name] for name in SETTINGS if name in given}
            run_step(args.command, source, output, sensor=given.get("sensor"), model=given.get("model"),
                     locations=given.get("locations"), models_dir=given.get("models_dir"), cpu=given.get("cpu", False),
                     **chosen)
            print(output)
    except Problem as problem:
        print(f"treeaibox: {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
