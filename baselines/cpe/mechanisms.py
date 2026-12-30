"""Central Position Encoding (CPE) variants for the MICD modules of FDFSL.

FDFSL computes F = Map(x) + E_pos at the start of hor_Block.forward, with
E_pos = pos_embed * pos_encode: a trainable tensor times a fixed map that falls with the
distance from the centre pixel. There is one hor_Block for the source domain and one for
the target domain.

"original" leaves the authors' code as it is. The CPE variants are of two kinds:
- MAPS replace only the fixed map; pos_embed and the addition stay the authors' code.
- MECHANISMS replace E_pos as a whole by a module that takes Map(x), shaped
  (batch, dim, size, size), and returns F.
To add a variant, add it to one of the two, and its settings to make_config and label.

"no_micd" is an ablation of the whole hor_Block, CPE included: Mapping returns the output of
its 1x1 convolution and batch normalization, once, without the outer residual addition.
Compare it with "none" to see what the spectral interactions add.

shallow_percent is an ablation of the feature fusion and works with every variant. FDFSL's
fused feature is (shallow + deep) / 2; with a = shallow_percent / 100 it becomes
a * shallow + (1 - a) * deep. 50 is the authors' fusion. The fused feature goes wherever the
authors use it: classifiers, few-shot loss, CORAL and the 1-NN test. The distillation loss
between the two branches stays as it is. It draws no random numbers.

A mechanism with trainable layers draws random numbers when it is built, which shifts the
random stream for the rest of the run. "none" and "gaussian" draw nothing.
"no_micd" keeps the draws of the hor_Blocks that it removes, see remove_micd.
"""

import math

import torch
from torch import nn

DEFAULT_SIGMA = 1.5  # pixels


def gaussian_map(size: int, cpe_sigma: float) -> torch.Tensor:
    """exp(-d^2 / (2 sigma^2)), d = Euclidean distance to the centre pixel, where it is 1.

    The authors' map is 1 / (1 + ring), ring = Chebyshev distance: also 1 at the centre.
    """
    offset = torch.arange(size, dtype=torch.float64) - size // 2
    profile = torch.exp(-offset ** 2 / (2 * cpe_sigma ** 2))
    return torch.outer(profile, profile).float()


def no_cpe(dim: int, size: int) -> nn.Module:
    return nn.Identity()  # F = Map(x)


MAPS = {"gaussian": gaussian_map}
MECHANISMS = {"none": no_cpe}
NO_MICD = "no_micd"
SHALLOW_PERCENTS = (0, 25, 50, 75, 100)
MODES = ("original", *MECHANISMS, *MAPS, NO_MICD)


def build(mode: str, dim: int, size: int = 9) -> nn.Module:
    return MECHANISMS[mode](dim, size)


def build_map(mode: str, dim: int, size: int = 9, **settings) -> torch.Tensor:
    """Shaped (dim, size, size) like the authors' map: the same values for every channel."""
    return MAPS[mode](size, **settings).repeat(dim, 1, 1)


def remove_micd(network: nn.Module) -> None:
    """Delete both hor_Blocks from a network that has just been initialized.

    They are built and initialized first, because that draws random numbers: without those
    draws, every other layer and all later sampling would differ from the other variants.
    Deleted before the optimizer is made, they count in no parameter, memory or time figure.
    """
    del network.source_mapping.CAM
    del network.target_mapping.CAM


def make_config(mode: str, sigma: float | None = None, shallow: int | None = None) -> dict:
    """The settings of a variant, as saved in paper.json and W&B."""
    if shallow is not None:
        if shallow not in SHALLOW_PERCENTS:
            raise ValueError(f"shallow must be one of {SHALLOW_PERCENTS}")
        return dict(make_config(mode, sigma), shallow_percent=shallow)
    if mode != "gaussian":
        if sigma is not None:
            raise ValueError(f"sigma is only for gaussian, not for {mode}")
        return {"cpe": mode}
    sigma = DEFAULT_SIGMA if sigma is None else float(sigma)
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError("sigma must be a positive number")
    return {"cpe": mode, "cpe_sigma": sigma}


def label(config: dict) -> str:
    """The variant's name in folders and W&B runs: original, gaussian-s1.5, original-shallow25, ..."""
    return (config["cpe"] + (f"-s{config['cpe_sigma']}" if "cpe_sigma" in config else "")
            + (f"-shallow{config['shallow_percent']}" if "shallow_percent" in config else ""))
