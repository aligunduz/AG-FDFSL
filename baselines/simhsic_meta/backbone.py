"""The SimHSIC authors' network with the changes that both methods need (see README.md)."""

import torch
from torch import nn

BANDS = 128  # Chikusei
D_MODEL, OUT_DIMS, DROPOUT, PATCH = 256, 32, 0.1, 9  # as in ../simhsic


class EpisodeNorm(nn.Module):
    """Batch normalization whose mean and variance come from the support set.

    While observing it normalizes like nn.BatchNorm2d in training mode and keeps the mean and
    variance; afterwards it normalizes with them.
    """

    def __init__(self, norm: nn.BatchNorm2d) -> None:
        super().__init__()
        self.weight, self.bias, self.eps = norm.weight, norm.bias, norm.eps
        self.observing = False
        self.mean = self.variance = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.observing:
            self.mean = x.mean(dim=(0, 2, 3), keepdim=True)
            self.variance = x.var(dim=(0, 2, 3), keepdim=True, unbiased=False)
        x = (x - self.mean) / torch.sqrt(self.variance + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


def build(code, classes: int) -> nn.Module:
    """code comes from authors.load(). The network's first output is the class scores."""
    network = code.network.Network(patch=PATCH, d_model=D_MODEL, out_dims=OUT_DIMS, channel=BANDS,
                                   class_num=classes, dropout=DROPOUT)
    network.feature_encoder.mlp_head2 = nn.Identity()
    for parent in list(network.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(parent, name, EpisodeNorm(child))
    return network


def observe(network: nn.Module, support: torch.Tensor) -> torch.Tensor:
    """The first output for the support set, which also sets the normalization for later inputs."""
    norms = [module for module in network.modules() if isinstance(module, EpisodeNorm)]
    for norm in norms:
        norm.observing = True
    output = network(support)[0]
    for norm in norms:
        norm.observing = False
    return output
