"""One name per model, and where its weights are kept and fetched from."""
import json
import re
from pathlib import Path

import pytest

import treeaibox
from treeaibox import sam3d, storage

PKG = Path(treeaibox.__file__).parent
NAMES = list(sam3d.SETTINGS) + json.loads((PKG / "model_zoo.json").read_text())


@pytest.mark.parametrize("name", NAMES)
def test_a_model_name_is_a_safe_file_name(name):
    """The name is also the weight file's name on disk and on the GitHub release,
    and GitHub rewrites other characters (parentheses, spaces) when a file is uploaded."""
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", name)


def test_model_names_are_unique():
    assert len(set(NAMES)) == len(NAMES)


def test_models_dir_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TREEAIBOX_MODELS", str(tmp_path / "weights"))
    assert storage.models_dir() == tmp_path / "weights"
    assert (tmp_path / "weights").is_dir()


def test_download_asks_for_the_name_and_leaves_only_the_finished_file(tmp_path, monkeypatch):
    asked = []

    class Response:
        headers = {"content-length": "6"}

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"abc"
            yield b"def"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(storage.requests, "get", lambda url, **options: asked.append(url) or Response())
    progress = []
    target = storage.download("some_model_GPU3GB", tmp_path, progress.append)
    assert asked == [storage.RELEASE + "some_model_GPU3GB.pth"]
    assert target.read_bytes() == b"abcdef"
    assert [path.name for path in tmp_path.iterdir()] == ["some_model_GPU3GB.pth"]
    assert progress == [50, 100]
