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
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import pointio, sam3d, storage
from .sam3d import crownoff, semantic, treeloc

# The order in which the steps feed each other. A sensor's pipeline is the
# steps of this list that have a model for it.
CHAIN = ("treefilter", "stemcls", "treeloc", "crownoff", "treeoff")
FIELD = {"treefilter": "treefilter", "stemcls": "stemcls", "branchcls": "branchcls",
         "crownoff": "itc", "treeoff": "treeoff"}
NEEDS = {"tree": "treefilter", "stem": "stemcls"}      # the field that marks the points a model expects
SENSORS = sorted({s["sensor"] for s in sam3d.SETTINGS.values()})


class Problem(Exception):
    """Something the user can fix; shown without a traceback."""


def _field(las, name):
    if not pointio.has(las, name):
        raise Problem(f"the input has no '{name}' field: run the {name} step first and pass its output file")
    return np.asarray(las[name])


def _progress(label):
    def show(percent):
        print(f"\r  {label} {percent:3d}%", end="", file=sys.stderr, flush=True)
    return show


def run_step(task, source, output, sensor=None, model=None, locations=None, models_dir=None, cpu=False):
    """Run one step on the file `source`, write `output`, return a one-line result."""
    name = model or sam3d.find(task, sensor)
    if name not in sam3d.SETTINGS:
        raise Problem(f"unknown model '{name}'; see 'treeaibox models'")
    settings = sam3d.SETTINGS[name]
    if settings["task"] != task:
        raise Problem(f"model '{name}' is a {settings['task']} model, not {task}")

    las, xyz = pointio.read(source)
    scope = settings["input"]
    chosen = np.ones(len(xyz), bool) if scope == "all" else _field(las, NEEDS[scope]) == 2
    if not chosen.any():
        raise Problem(f"the input has no {scope} points ({NEEDS[scope]} == 2)")

    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    try:
        net, _ = sam3d.load(name, models_dir or storage.models_dir(), device)
    except FileNotFoundError as missing:
        raise Problem(str(missing))
    show = _progress(f"{task} ({name}, {int(chosen.sum()):,} {'' if scope == 'all' else scope + ' '}points, {device.type})")
    started = time.time()

    if settings["network"] == "semantic":
        labels = np.ones(len(xyz), np.int32)
        labels[chosen] = semantic.segment(xyz[chosen], settings, net, device, show)
        pointio.write(las, output, **{FIELD[task]: labels})
        result = f"{int((labels == 2).sum()):,} of {len(labels):,} points in class 2"
        passed = 0 < (labels == 2).sum() < len(labels)
    elif settings["network"] == "plan":
        found = treeloc.locate(xyz[chosen], settings, net, device, show)
        np.savetxt(output, found, fmt="%.3f", header="x y z")
        result = f"{len(found)} tree locations"
        passed = len(found) > 0
    else:
        if locations is None:
            raise Problem(f"{task} needs the tree locations: --locations <file written by treeloc>")
        seeds = np.loadtxt(locations, comments="#", ndmin=2)[:, :3]
        stems = _field(las, "stemcls")[chosen] == 2 if settings["stem_prior"] else np.zeros(int(chosen.sum()), bool)
        trees = np.zeros(len(xyz), np.int32)
        trees[chosen] = crownoff.segment_trees(xyz[chosen], stems, seeds, settings, net, device, show)
        pointio.write(las, output, **{FIELD[task]: trees})
        unassigned = float(np.mean(trees[chosen] == 0))
        result = f"{len(np.unique(trees[trees > 0]))} trees from {len(seeds)} locations, {unassigned:.1%} of the points unassigned"
        passed = trees.max() > 0
    print(f"\r  {task:<10} {name:<36} {result}  [{time.time() - started:.1f} s]" + " " * 20, file=sys.stderr)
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
    print(f"{'model':<36} {'step':<10} {'sensor':<12} {'works on':<12} {'validation':<14} weights")
    for name, s in sam3d.SETTINGS.items():
        score = f"{s['validation']['metric']} {s['validation']['score']:.4g}"
        present = "present" if (folder / f"{name}.pth").is_file() else "MISSING"
        print(f"{name:<36} {s['task']:<10} {s['sensor']:<12} {s['input'] + ' points':<12} {score:<14} {present}")
    print(f"\nweights folder: {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="treeaibox", description=__doc__.split("\n\n")[0],
                                     epilog="Run 'treeaibox <command> --help' for a command's options.")
    commands = parser.add_subparsers(dest="command", required=True)

    def shared(sub):
        sub.add_argument("--models-dir", help="folder with the <model>.pth weight files (default: the plugin's model folder)")
        sub.add_argument("--cpu", action="store_true", help="do not use the GPU")

    shared(commands.add_parser("models", help="list the models and whether their weights are installed"))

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
