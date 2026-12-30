"""Chikusei episodes, and target scenes with Chikusei's number of bands."""

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from backbone import BANDS

SOURCE = Path(__file__).resolve().parents[2] / "datasets" / "Chikusei_imdb_128.pickle"
POOL = 100  # patches per class, as in FDFSL (utils.sanity_check)
PER_CLASS = 20  # patches per class in an episode, as in FDFSL (1 support + 19 query)


def pool_indices(labels: np.ndarray) -> list[np.ndarray]:
    """The first 100 patches of every class that has at least 100."""
    found = [np.flatnonzero(labels == label)[:POOL] for label in np.unique(labels)]
    return [indices for indices in found if len(indices) == POOL]


def load_source() -> torch.Tensor:
    """(classes, 100, bands, 81), every band scaled to 0..1 over the file's patches."""
    with open(SOURCE, "rb") as file:
        source = pickle.load(file)
    data = source["data"]  # (patches, 9, 9, bands)
    low, high = data.min(axis=(0, 1, 2)), data.max(axis=(0, 1, 2))
    pool = np.stack([data[indices] for indices in pool_indices(np.asarray(source["Labels"]))])
    pool = ((pool - low) / (high - low)).astype(np.float32)
    return torch.from_numpy(pool.transpose(0, 1, 4, 2, 3).copy()).flatten(3)


def to_source_bands(image: torch.Tensor) -> torch.Tensor:
    """(bands, height, width) -> (128, height, width), linear between neighbouring bands."""
    spectra = image.flatten(1).t()[:, None]
    spectra = F.interpolate(spectra, size=BANDS, mode="linear", align_corners=True)
    return spectra[:, 0].t().reshape(BANDS, *image.shape[1:])


class Episodes:
    """Random episodes with their own random stream, so both methods see the same ones."""

    def __init__(self, pool: torch.Tensor, classes: int, k: int, seed: int) -> None:
        if classes > len(pool):
            raise ValueError(f"The source has {len(pool)} classes, {classes} are needed")
        self.pool, self.classes, self.k = pool, classes, k
        self.random = np.random.default_rng(seed)

    def draw(self) -> tuple[np.ndarray, np.ndarray]:
        """Source classes, in the order of their labels, and the patches of each."""
        chosen = self.random.permutation(len(self.pool))[:self.classes]
        patches = np.stack([self.random.permutation(self.pool.shape[1])[:PER_CLASS] for _ in chosen])
        return chosen, patches

    def sample(self):
        """Support patches and labels, query patches and labels, both ordered by class."""
        chosen, patches = (torch.from_numpy(a).to(self.pool.device) for a in self.draw())
        x = self.pool[chosen[:, None], patches]
        labels = torch.arange(self.classes, device=x.device)[:, None].expand(-1, PER_CLASS)
        return (x[:, :self.k].flatten(0, 1), labels[:, :self.k].flatten(),
                x[:, self.k:].flatten(0, 1), labels[:, self.k:].flatten())
