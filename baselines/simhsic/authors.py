"""The SimHSIC authors' code, downloaded at a fixed commit and used as it is.

It is not copied into this repository: its README gives the license as CC BY-NC-SA.
Used from it: the network, the training batches with their augmentation, and the
contrastive score. run.py, a script, is not used; run_split.py takes its place.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

URL = "https://github.com/OrigamiSL/SimHSIC"
COMMIT = "7509c686984cb8f29cfdf32326763f441b4b56c2"
CODE = Path(tempfile.gettempdir()) / f"SimHSIC-{COMMIT[:7]}"


def prepare() -> None:
    """Install what the authors' modules import and download their code, once per machine."""
    missing = [name for name in ("einops", "loguru", "h5py") if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    if CODE.exists():
        return
    partial = Path(f"{CODE}-partial-{os.getpid()}")
    shutil.rmtree(partial, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", URL, str(partial)], check=True)
    subprocess.run(["git", "-C", str(partial), "checkout", "-q", COMMIT], check=True)
    partial.rename(CODE)


def _module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, CODE / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load() -> SimpleNamespace:
    """The authors' modules. Call prepare() first."""
    utils = _module("utils", "utils.py")  # under this name because train_dataset.py imports it
    return SimpleNamespace(utils=utils, network=_module("simhsic_network", "model/Network.py"),
                           dataset=_module("simhsic_dataset", "data/train_dataset.py"))
