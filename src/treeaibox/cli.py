"""The `treeaibox` command: run the SAM 2.1-based models on LAS/LAZ files.

    treeaibox models                                    what is installed
    treeaibox treefilter plot.laz --sensor tls          one step
    treeaibox pipeline plot.laz --sensor tls            every step for a sensor, in order
    treeaibox test                                      every model on the example clips

Each step reads a LAS/LAZ file and writes a copy with one more field, named as
in the CloudCompare plugin: treefilter, stemcls, branchcls (1 = other, 2 = the
class), itc and treeoff (tree id, 0 = none). TreeLoc writes a text file with
one "x y z" row per tree. A step that works on tree points or stem points
selects them with the treefilter / stemcls field of its input, so it has to be
given the output of the step that made that field.

A model's weights are downloaded from the GitHub release the first time the
model is used, into the folder the CloudCompare plugin uses.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch

from . import pointio, sam3d, storage

# The order in which the steps feed each other. A sensor's pipeline is the
# steps of this list that have a model for it.
CHAIN = ("treefilter", "stemcls", "treeloc", "crownoff", "treeoff")
SENSORS = sorted({s["sensor"] for s in sam3d.SETTINGS.values()})


class Problem(Exception):
    """Something the user can fix; shown without a traceback."""


def _progress(label):
    def show(percent):
        print(f"\r  {label} {percent:3d}%", end="", file=sys.stderr, flush=True)
    return show


def _download(name, folder):
    """Fetch the weights of model `name` from the release into `folder`."""
    try:
        storage.download(name, folder, _progress(f"downloading {name}.pth"))
    except (OSError, requests.RequestException) as failure:
        raise Problem(f"the weights of '{name}' are not in {folder} and could not be downloaded ({failure}); "
                      f"get {storage.RELEASE}{name}.pth and put it there")
    print(file=sys.stderr)


def run_step(task, source, output, sensor=None, model=None, locations=None, models_dir=None, cpu=False):
    """Run one step on the file `source`, write `output`, return (passed, one-line result)."""
    name = model or sam3d.find(task, sensor)
    if name not in sam3d.SETTINGS:
        raise Problem(f"unknown model '{name}'; see 'treeaibox models'")
    if sam3d.SETTINGS[name]["task"] != task:
        raise Problem(f"model '{name}' is a {sam3d.SETTINGS[name]['task']} model, not {task}")

    folder = models_dir or storage.models_dir()
    las, xyz = pointio.read(source)
    seeds = None if locations is None else np.loadtxt(locations, comments="#", ndmin=2)[:, :3]
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")

    def run():
        return sam3d.apply(name, folder, device, xyz, lambda field: las[field] if pointio.has(las, field) else None,
                           seeds, _progress(f"{task} ({name}, {device.type})"))

    started = time.time()
    try:
        try:
            found = run()
        except FileNotFoundError:        # the input is fine, only the weights are not here yet
            _download(name, folder)
            started = time.time()
            found = run()
    except sam3d.MissingInput as missing:
        raise Problem(f"{source}: {missing}")

    if task == "treeloc":
        np.savetxt(output, found, fmt="%.3f", header="x y z")
        result = f"{len(found)} tree locations"
        passed = len(found) > 0
    else:
        pointio.write(las, output, **{sam3d.FIELD[task]: found})
        if task in ("crownoff", "treeoff"):
            tree_points = np.asarray(las[sam3d.NEEDS[sam3d.SETTINGS[name]["input"]]]) == 2
            result = (f"{len(np.unique(found[found > 0]))} trees from {len(seeds)} locations, "
                      f"{np.mean(found[tree_points] == 0):.1%} of the points unassigned")
            passed = found.max() > 0
        else:
            result = f"{int((found == 2).sum()):,} of {len(found):,} points in class 2"
            passed = 0 < (found == 2).sum() < len(found)
    print(f"\r  {task:<10} {name}: {result}  [{time.time() - started:.1f} s]" + " " * 20, file=sys.stderr)
    return passed, result


def run_pipeline(source, sensor, out_dir, models_dir=None, cpu=False):
    """Every step that has a model for `sensor`, each on the previous one's output.
    Returns [(task, passed, result)]."""
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    current, locations, done = source, None, []
    for task in CHAIN:
        if not any(s["task"] == task and s["sensor"] == sensor for s in sam3d.SETTINGS.values()):
            continue
        if task == "treeloc":
            target = out_dir / f"{source.stem}_treeloc.txt"
        else:
            target = out_dir / f"{source.stem}_{task}.laz"
        passed, result = run_step(task, current, target, sensor=sensor, locations=locations,
                                  models_dir=models_dir, cpu=cpu)
        done.append((task, passed, result))
        if task == "treeloc":
            locations = target
        else:
            current = target
    return done


def run_test(data_dir, out_dir, models_dir=None, cpu=False):
    """Every model on the example clips: `<sensor>_plot.laz` goes through that sensor's
    pipeline, `tls_tree.laz` (one tree) through the two single-tree classifications."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if not data_dir.is_dir():
        raise Problem(f"example folder not found: {data_dir} (run from the repository root, or pass --data)")
    rows = []

    def attempt(label, call):
        try:
            for task, passed, result in call():
                rows.append((label, task, "PASS" if passed else "FAIL", result))
        except Problem as problem:
            rows.append((label, "", "FAIL", str(problem)))

    for sensor in SENSORS:
        clip = data_dir / f"{sensor}_plot.laz"
        print(f"{clip.name}:", file=sys.stderr)
        attempt(clip.name, lambda: run_pipeline(clip, sensor, out_dir, models_dir, cpu))
    tree = data_dir / "tls_tree.laz"
    print(f"{tree.name}:", file=sys.stderr)
    for task in ("stemcls", "branchcls"):
        target = out_dir / f"{tree.stem}_{task}.laz"
        attempt(tree.name, lambda: [(task, *run_step(task, tree, target, sensor="tls", models_dir=models_dir, cpu=cpu))])

    print(f"\n{'file':<22} {'step':<11} {'':<5} result")
    for label, task, verdict, result in rows:
        print(f"{label:<22} {task:<11} {verdict:<5} {result}")
    failed = sum(verdict == "FAIL" for _, _, verdict, _ in rows)
    print(f"\n{len(rows) - failed} of {len(rows)} steps passed; outputs are in {out_dir}")
    return failed == 0


def list_models(models_dir):
    folder = Path(models_dir or storage.models_dir())
    width = max(map(len, sam3d.SETTINGS))
    print(f"{'model':<{width}} {'step':<10} {'sensor':<12} {'works on':<12} {'validation':<11} weights")
    for name, s in sam3d.SETTINGS.items():
        score = f"{s['validation']['metric']} {s['validation']['score']:.4g}"
        present = "present" if (folder / f"{name}.pth").is_file() else "not downloaded"
        print(f"{name:<{width}} {s['task']:<10} {s['sensor']:<12} {s['input'] + ' points':<12} {score:<11} {present}")
    print(f"\nweights folder: {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="treeaibox", description=__doc__.split("\n\n")[0],
                                     epilog="Run 'treeaibox <command> --help' for a command's options.")
    commands = parser.add_subparsers(dest="command", required=True)

    def shared(sub):
        sub.add_argument("--models-dir", help="folder with the <model>.pth weight files (default: the plugin's model folder, "
                              "or the one named by the environment variable TREEAIBOX_MODELS)")
        sub.add_argument("--cpu", action="store_true", help="do not use the GPU")

    shared(commands.add_parser("models", help="list the models and whether their weights are downloaded"))

    tasks = sorted({s["task"] for s in sam3d.SETTINGS.values()})
    for task in tasks:
        offered = sorted({s["sensor"] for s in sam3d.SETTINGS.values() if s["task"] == task})
        sub = commands.add_parser(task, help=f"run the {task} step (sensors: {', '.join(offered)})")
        sub.add_argument("input", help="LAS/LAZ file")
        sub.add_argument("--sensor", choices=offered, default=offered[0] if len(offered) == 1 else None,
                         required=len(offered) > 1)
        sub.add_argument("--model", help="use this model instead of the sensor's default")
        sub.add_argument("-o", "--output", help="output file (default: <input>_%s.%s next to the input)"
                         % (task, "txt" if task == "treeloc" else "laz"))
        if task in ("crownoff", "treeoff"):
            sub.add_argument("--locations", required=True, help="tree locations, the text file written by treeloc")
        shared(sub)

    sub = commands.add_parser("pipeline", help="run every step for a sensor, each on the previous one's output")
    sub.add_argument("input", help="LAS/LAZ file")
    sub.add_argument("--sensor", choices=SENSORS, required=True)
    sub.add_argument("-o", "--out", help="output folder (default: the input's folder)")
    shared(sub)

    sub = commands.add_parser("test", help="run every model on the example clips and report pass/fail")
    sub.add_argument("--data", default="examples/data", help="folder with the example clips (default: examples/data)")
    sub.add_argument("-o", "--out", default="examples/output", help="where to write the results (default: examples/output)")
    shared(sub)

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
            suffix = "txt" if args.command == "treeloc" else "laz"
            output = args.output or source.with_name(f"{source.stem}_{args.command}.{suffix}")
            run_step(args.command, source, output, sensor=args.sensor, model=args.model,
                     locations=getattr(args, "locations", None), models_dir=args.models_dir, cpu=args.cpu)
            print(output)
    except Problem as problem:
        print(f"treeaibox: {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
