"""The SAM 2.1-based models: their settings files and the routine that runs them;
and (when the weights are in the repository's models folder) a full run of the
command line, every model and step, on the example clips."""
from pathlib import Path

import numpy as np
import pytest
import torch

from treeaibox import cli, sam3d, steps

ROOT = Path(__file__).parents[1]
EXAMPLES = ROOT / "examples" / "data"
WEIGHTS = ROOT / "models"
STEPS = {"treefilter", "stemcls", "branchcls", "treeloc", "crownoff", "treeoff"}


def weights_present():
    return all((WEIGHTS / f"{name}.pth").is_file() for name in steps.MODELS)


def model(task, sensor):
    return sam3d.find(task, sensor)


@pytest.mark.parametrize("name", sam3d.SETTINGS)
def test_settings_are_complete(name):
    s = sam3d.SETTINGS[name]
    assert s["task"] in STEPS
    assert s["input"] in ("all", "tree", "stem")
    assert s["network"] in ("semantic", "plan", "embed")
    assert len(s["voxel_number_in_block"]) == len(s["voxel_resolution_in_meter"]) == 3
    assert sam3d.find(s["task"], s["sensor"]) == name      # one model per step and sensor
    assert s["task"] == "treeloc" or s["task"] in sam3d.FIELD


def test_each_kind_of_network_matches_its_checkpoint_layout():
    """The layer groups the trained checkpoints contain, per kind of network."""
    expected = {"semantic": {"backbone", "decoder", "sem_head"},
                "plan": {"backbone", "decoder", "head2d", "class_weights"},
                "embed": {"backbone", "decoder", "embed_head"}}
    for kind, groups in expected.items():
        name = next(n for n, s in sam3d.SETTINGS.items() if s["network"] == kind)
        net = sam3d.build(sam3d.SETTINGS[name])
        assert {key.split(".")[0] for key in net.state_dict()} == groups


def test_an_unknown_sensor_is_reported():
    with pytest.raises(LookupError):
        sam3d.find("crownoff", "als")


# ---- apply: what a model needs is checked before its weights are looked for ------
POINTS = np.zeros((4, 3))
NOWHERE = "a folder that does not exist"


def test_apply_names_the_field_a_model_needs():
    """stemcls for uav_stem works on tree points, so it needs the treefilter field."""
    with pytest.raises(sam3d.MissingInput, match="treefilter"):
        sam3d.apply(model("stemcls", "uav_stem"), NOWHERE, "cpu", POINTS, {}.get)


def test_apply_reports_a_field_without_the_points_it_marks():
    with pytest.raises(sam3d.MissingInput, match="no stem points"):
        sam3d.apply(model("treeloc", "tls"), NOWHERE, "cpu", POINTS, {"stemcls": np.ones(4)}.get)


def test_apply_asks_for_tree_locations():
    fields = {"treefilter": np.full(4, 2), "stemcls": np.full(4, 2)}
    with pytest.raises(sam3d.MissingInput, match="treeloc"):
        sam3d.apply(model("crownoff", "tls"), NOWHERE, "cpu", POINTS, fields.get)


def test_apply_reports_missing_weights_last():
    with pytest.raises(FileNotFoundError):
        sam3d.apply(model("treefilter", "tls"), NOWHERE, "cpu", POINTS, {}.get)


# ---- command line ---------------------------------------------------------------
def test_a_step_names_the_field_it_is_missing(tmp_path, capsys):
    """Reported as a one-line problem, and before any weights are fetched."""
    pytest.importorskip("laspy")
    if not (EXAMPLES / "uav_stem_plot.laz").is_file():
        pytest.skip("example clips not available")
    code = cli.main(["stemcls", str(EXAMPLES / "uav_stem_plot.laz"), "--sensor", "uav_stem",
                     "-o", str(tmp_path / "out.laz"), "--models-dir", str(tmp_path)])
    assert code == 2
    assert "treefilter" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not (weights_present() and EXAMPLES.is_dir() and torch.cuda.is_available()),
                    reason="needs the model weights in models/, the example clips and a CUDA GPU")
def test_every_model_and_step_runs_on_the_example_clips(tmp_path):
    pytest.importorskip("laspy")
    assert cli.main(["test", "--data", str(EXAMPLES), "--out", str(tmp_path), "--models-dir", str(WEIGHTS)]) == 0
