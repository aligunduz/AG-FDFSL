"""The target scenes: FDFSL's split into labelled and test pixels, SimHSIC's preprocessing."""

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

REPO = Path(__file__).resolve().parents[2]
PATCH = 9
SEEDS = (1233, 1329, 1338, 1240, 1230, 1223, 1226, 1236, 1337, 1224)  # from FDFSL.py
FILES = {  # image file and its key, ground truth file and its key
    "UP": ("PaviaU/PaviaU.mat", "paviaU", "PaviaU/PaviaU_gt.mat", "paviaU_gt"),
    "IP": ("IndianPines/Indian_pines_corrected.mat", "indian_pines_corrected",
           "IndianPines/Indian_pines_gt.mat", "indian_pines_gt"),
    "SA": ("Salinas/Salinas_corrected.mat", "salinas_corrected",
           "Salinas/Salinas_gt.mat", "salinas_gt")}


def load_ground_truth(dataset: str) -> np.ndarray:
    _, _, file, key = FILES[dataset]
    return loadmat(REPO / "datasets" / file)[key].astype(np.int64)


def load_image(dataset: str) -> np.ndarray:
    file, key, _, _ = FILES[dataset]
    return loadmat(REPO / "datasets" / file)[key]


def split_pixels(ground_truth: np.ndarray, split: int, k: int):
    """Rows, columns and labels (from 0) of the labelled and of the test pixels.

    The same draws in the same order as get_train_test_loader in FDFSL.py, so both methods
    see the same labelled pixels and are tested on the same pixels. verify.py compares them.
    """
    np.random.seed(SEEDS[split])
    rows, cols = np.nonzero(ground_truth)
    labels = ground_truth[rows, cols]
    train, test = [], []
    for label in range(1, int(labels.max()) + 1):
        indices = np.flatnonzero(labels == label).tolist()
        np.random.shuffle(indices)
        train += indices[:k]
        test += indices[k:]
    np.random.shuffle(test)
    return tuple((rows[i], cols[i], labels[i] - 1) for i in (np.array(train), np.array(test)))


def prepare_image(image: np.ndarray) -> np.ndarray:
    """Every band scaled to 0..1 and the borders mirrored, as in the authors' run.py."""
    image = image.astype(np.float64)
    low, high = image.min(axis=(0, 1)), image.max(axis=(0, 1))
    border = (PATCH // 2, PATCH // 2)
    return np.pad((image - low) / (high - low), (border, border, (0, 0)), mode="symmetric")


def patches(image: torch.Tensor, rows, cols) -> torch.Tensor:
    """(pixels, bands, 81) from a prepared image shaped (bands, height, width)."""
    offset = torch.arange(PATCH, device=image.device)
    rows = torch.as_tensor(rows, device=image.device)[:, None] + offset
    cols = torch.as_tensor(cols, device=image.device)[:, None] + offset
    return image[:, rows[:, :, None], cols[:, None, :]].permute(1, 0, 2, 3).flatten(2)
