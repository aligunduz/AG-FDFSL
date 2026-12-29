"""Central Position Encoding (CPE) variants for the MICD modules of FDFSL.

FDFSL computes F = Map(x) + E_pos at the start of hor_Block.forward. There is one
hor_Block for the source domain and one for the target domain.

"original" leaves the authors' code as it is. Every other mode is a module that takes
Map(x), shaped (batch, dim, size, size), and returns F. To add a mechanism, add it to
MECHANISMS; train.py and verify.py offer it automatically.

A mechanism with trainable layers draws random numbers when it is built, which shifts the
random stream for the rest of the run. "none" draws nothing.
"""

from torch import nn


def no_cpe(dim: int, size: int) -> nn.Module:
    return nn.Identity()  # F = Map(x)


MECHANISMS = {"none": no_cpe}
MODES = ("original", *MECHANISMS)


def build(mode: str, dim: int, size: int = 9) -> nn.Module:
    return MECHANISMS[mode](dim, size)
