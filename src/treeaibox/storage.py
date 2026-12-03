"""Where TreeAIBox keeps files on this computer (shared by the window and the command line)."""
import os
from pathlib import Path


def models_dir():
    """The folder that holds the downloaded model weights; created if missing."""
    if os.name == 'nt':  # Windows
        appdata_dir = Path(os.getenv('LOCALAPPDATA'))
    else:  # macOS, Linux, etc.
        appdata_dir = Path.home() / '.local' / 'share'

    model_dir = appdata_dir / 'CloudCompare' / 'TreeAIBox' / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir
