"""The steps as the window and the command call them: which model does what, what
each step asks for, and the steps that need no model on small made-up clouds."""
import numpy as np
import pytest
import torch

from treeaibox import cli, sam3d, steps

NOWHERE = "a folder that does not exist"
CPU = torch.device("cpu")
MODEL_STEPS = {"treefilter", "urbanfilter", "stemcls", "branchcls", "treeloc", "treeoff", "crownoff"}


def cloud(points, locations=None, **fields):
    return steps.Cloud(np.asarray(points, dtype=np.float64), fields.get, locations)


def first(prefix, *parts, sam2=False):
    return next(name for name in steps.models(prefix, *parts) if (name in sam3d.SETTINGS) == sam2)


# ---- models ------------------------------------------------------------------------
@pytest.mark.parametrize("name", steps.MODELS)
def test_every_model_says_what_it_is(name):
    step, sensor = steps.describe(name)
    assert step in MODEL_STEPS
    assert sensor in ("als", "tls", "uav", "uav_stem", "uav_nonstem")
    assert steps.block_extent(name).shape == (3,) and (steps.block_extent(name) > 0).all()


def test_models_are_selected_by_the_parts_of_their_name():
    offered = steps.models("treeisonet", "tls", "stemcls")
    assert offered and all(steps.describe(name) == ("stemcls", "tls") for name in offered)
    assert offered[0] in sam3d.SETTINGS                      # the SAM 2-based model comes first
    assert steps.models("treeisonet", "tls", "sp") == []     # a step that uses no model
    assert set(steps.models("")) == set(steps.MODELS)


def test_the_test_plan_runs_every_model():
    planned = {name for plan in cli.TEST_PLAN.values() for entry in plan if not isinstance(entry, str)
               for name in steps.models(*entry)}
    assert planned == set(steps.MODELS)
    words = {entry for plan in cli.TEST_PLAN.values() for entry in plan if isinstance(entry, str)}
    assert words == set(cli.PLAIN_STEPS)


def test_every_command_has_its_help_text():
    assert set(cli.ABOUT) == set(cli.MODEL_STEPS) | set(cli.PLAIN_STEPS)
    assert set(cli.MODEL_STEPS) == MODEL_STEPS


# ---- what a step needs is asked for before any work or weights ------------------------
POINTS = np.random.default_rng(0).random((50, 3))


@pytest.mark.parametrize("call, word", [
    (lambda: steps.run_model(cloud(POINTS), first("treeisonet", "tls", "treeloc"), NOWHERE, CPU), "stemcls"),
    (lambda: steps.run_model(cloud(POINTS), first("treeisonet", "als", "treeoff"), NOWHERE, CPU), "TreeLoc"),
    (lambda: steps.run_model(cloud(POINTS), first("treeisonet", "tls", "crownoff"), NOWHERE, CPU), "stemoff"),
    (lambda: steps.run_model(cloud(POINTS), first("treeisonet", "tls", "crownoff", sam2=True), NOWHERE, CPU), "treefilter"),
    (lambda: steps.dtm(cloud(POINTS)), "treefilter"),
    (lambda: steps.stem_cluster(cloud(POINTS)), "stemcls"),
    (lambda: steps.stem_cluster(cloud(POINTS, stemcls=np.full(50, 2))), "TreeLoc"),
    (lambda: steps.crown_cluster(cloud(POINTS)), "stemoff"),
    (lambda: steps.tree_stat(cloud(POINTS), "unused.csv"), "treeoff"),
    (lambda: steps.tree_tops(cloud(POINTS)), "treeloc_conf"),
    (lambda: steps.qsm_segments(cloud(POINTS)), "stemcls"),
    (lambda: steps.qsm(cloud(POINTS, stemcls=np.full(50, 2)), "unused.obj", "unused.xml"), "init_segs"),
])
def test_a_step_names_what_it_is_missing(call, word):
    with pytest.raises(steps.MissingInput, match=word):
        call()


@pytest.mark.parametrize("name", [first("treefiltering", "tls"), first("treeisonet", "als", "treeloc"),
                                  first("treefiltering", "tls", sam2=True)])
def test_missing_weights_are_reported_as_a_missing_file(name):
    with pytest.raises(FileNotFoundError):
        steps.run_model(cloud(POINTS), name, NOWHERE, CPU)


# ---- steps without a model, on made-up clouds ----------------------------------------
def test_dtm_follows_the_points_the_tree_filter_left():
    rng = np.random.default_rng(1)
    ground = np.column_stack([rng.random((2000, 2)) * 20, np.zeros(2000)])
    canopy = np.column_stack([rng.random((500, 2)) * 20, 5 + rng.random(500)])
    made = steps.dtm(cloud(np.vstack([ground, canopy]), treefilter=np.r_[np.ones(2000), np.full(500, 2)]), resolution=2.0)
    terrain = made["dtm"]
    assert len(terrain) > 50 and np.abs(terrain[:, 2]).max() < 0.5


def test_clean_drops_the_small_cluster_of_stem_points():
    """A 5 m stem (one point per centimetre) is kept; a speck of ten points is not."""
    stem = np.column_stack([np.zeros((500, 2)), np.arange(500) * 0.01])
    speck = np.column_stack([np.full((10, 2), 10.0), 1 + np.arange(10) * 0.001])
    other = np.column_stack([np.random.default_rng(2).random((100, 2)) * 12, np.zeros(100)])
    labels = np.r_[np.full(510, 2), np.ones(100)]
    cleaned = steps.clean(cloud(np.vstack([stem, speck, other]), stemcls=labels), max_gap=3.0, min_points=50)["fields"]["stemcls"]
    assert (cleaned[:500] == 2).all() and (cleaned[500:510] == 1).all() and (cleaned[510:] == 1).all()


def test_the_gap_of_clean_is_in_metres():
    """Two points half a metre apart are one cluster for a gap of 1 m and two for a gap of 0.3 m."""
    pair = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    assert steps.clean(cloud(pair), max_gap=1.0, min_points=2)["fields"]["connected_component"].tolist() == [2, 2]
    assert steps.clean(cloud(pair), max_gap=0.3, min_points=2)["fields"]["connected_component"].tolist() == [0, 0]


def test_clean_without_a_stem_field_gives_cluster_sizes():
    """A block of 6 x 6 x 6 neighbouring cells is one cluster of 216; a lone point is small."""
    centres = np.stack(np.meshgrid(*[(np.arange(6) + 0.5) * 0.03] * 3), axis=-1).reshape(-1, 3)
    points = np.vstack([[[0.0, 0.0, 0.0]], centres, [[50.0, 50.0, 50.0]]])      # the first point fixes the grid's corner
    sizes = steps.clean(cloud(points), max_gap=0.1, min_points=5)["fields"]["connected_component"]
    assert (sizes[:217] == 216).all() and sizes[217] == 0


def test_stem_cluster_gives_each_stem_the_id_of_its_location():
    rng = np.random.default_rng(4)
    stems = [np.column_stack([rng.normal(x, 0.03, (300, 2)), rng.random(300) * 4]) for x in (0.0, 3.0)]
    locations = np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 0.0]])
    ids = steps.stem_cluster(cloud(np.vstack(stems), locations, stemcls=np.full(600, 2)))["fields"]["stemoff"]
    assert len(set(ids[:300])) == 1 and len(set(ids[300:])) == 1 and ids[0] != ids[300] and ids.min() > 0


def test_tree_stat_writes_one_row_per_tree(tmp_path):
    rng = np.random.default_rng(5)
    trees = [np.column_stack([rng.normal(x, 0.5, (200, 2)), rng.random(200) * h]) for x, h in ((0.0, 8.0), (6.0, 12.0))]
    target = tmp_path / "stat.csv"
    made = steps.tree_stat(cloud(np.vstack(trees), itc=np.r_[np.ones(200), np.full(200, 2)]), target)
    rows = np.loadtxt(target, skiprows=1, ndmin=2)
    assert made["files"] == [str(target)] and rows.shape == (2, 6)
    assert rows[:, 0].tolist() == [1, 2] and rows[1, 4] > rows[0, 4] > 6       # ids; heights


# ---- command line ------------------------------------------------------------------
def test_a_command_reports_the_missing_step(tmp_path, capsys):
    pytest.importorskip("laspy")
    clip = cli.Path(__file__).parents[1] / "examples" / "data" / "als_plot.laz"
    if not clip.is_file():
        pytest.skip("example clips not available")
    assert cli.main(["dtm", str(clip), "-o", str(tmp_path / "dtm.laz")]) == 2
    assert "tree filter" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
