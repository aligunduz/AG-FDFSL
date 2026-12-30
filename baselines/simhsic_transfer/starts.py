"""The backbone that is handed from the source stage to the target stage."""

import torch
from torch import nn

STARTS = ("scratch", "pretrain", "protonet", "fomaml")
BACKBONE = ("feature_encoder.sc.", "feature_encoder.layers_trans.")  # not the heads and the classifier


def backbone_weights(network: nn.Module) -> dict[str, torch.Tensor]:
    """The trainable weights only, so no running mean and variance of batch normalization."""
    return {name: weight.detach().cpu().clone() for name, weight in network.named_parameters()
            if name.startswith(BACKBONE)}


def load_backbone(network: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    """saved is a state of any of the networks; everything outside the backbone is ignored."""
    own = {name: weight for name, weight in network.named_parameters() if name.startswith(BACKBONE)}
    missing = own.keys() - saved.keys()
    if missing:
        raise ValueError(f"The start has no {sorted(missing)}")
    with torch.no_grad():
        for name, weight in own.items():
            if weight.shape != saved[name].shape:
                raise ValueError(f"{name}: {tuple(saved[name].shape)} instead of {tuple(weight.shape)}")
            weight.copy_(saved[name])
