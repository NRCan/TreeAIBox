"""Where TreeAIBox keeps the model weights on this computer, and where it gets them
(shared by the window and the command line).

A model has one name. Its settings file, its weight file here and its file on the
GitHub release are all that name plus an extension.
"""
import os
from pathlib import Path

import requests

RELEASE = "https://github.com/NRCan/TreeAIBox/releases/download/v1.0/"


def models_dir():
    """The folder that holds the model weights; created if missing.

    The environment variable TREEAIBOX_MODELS replaces the default location.
    """
    chosen = os.environ.get("TREEAIBOX_MODELS")
    if chosen:
        model_dir = Path(chosen)
    else:
        if os.name == 'nt':  # Windows
            appdata_dir = Path(os.getenv('LOCALAPPDATA'))
        else:  # macOS, Linux, etc.
            appdata_dir = Path.home() / '.local' / 'share'
        model_dir = appdata_dir / 'CloudCompare' / 'TreeAIBox' / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def download(name, folder, progress=lambda percent: None):
    """Fetch the weights of model `name` from the release into `folder`; returns the file.

    The file appears under its final name only once it is complete.
    """
    target = Path(folder) / f"{name}.pth"
    partial = target.with_name(target.name + ".temp")
    with requests.get(f"{RELEASE}{name}.pth", stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        received = 0
        with open(partial, "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
                received += len(chunk)
                if total:
                    progress(int(100 * received / total))
    partial.replace(target)
    return target
