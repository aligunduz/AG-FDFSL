"""The two learning strategies.

fit(support, labels, training) prepares a classifier from a labelled support set and returns a
function from patches to class scores. It is the same step in an episode and on the target scene.
step(episode) does one meta-training update. Support sets are ordered by class, K of each.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn

from backbone import observe


class ProtoNet:
    def __init__(self, network: nn.Module, classes: int, outer_lr: float) -> None:
        network.classifier = nn.Identity()  # the first output is now the 32 features
        self.network = self.fitted = network
        self.classes = classes
        self.optimizer = torch.optim.Adam(network.parameters(), lr=outer_lr)

    def fit(self, support, labels, training: bool):
        self.network.train(training)  # only dropout depends on it
        features = observe(self.network, support)
        prototypes = features.reshape(self.classes, -1, features.shape[-1]).mean(dim=1)
        return lambda x: -(self.network(x)[0][:, None] - prototypes).pow(2).sum(dim=-1)

    def step(self, support, labels, query, query_labels):
        scores = self.fit(support, labels, training=True)(query)
        loss = F.cross_entropy(scores, query_labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.detach(), scores.detach()


class FOMAML:
    def __init__(self, network: nn.Module, classes: int, outer_lr: float, inner_lr: float,
                 inner_steps: int) -> None:
        self.network = network
        self.fitted = copy.deepcopy(network)  # holds the adapted weights
        self.inner_lr, self.inner_steps = inner_lr, inner_steps
        self.optimizer = torch.optim.Adam(network.parameters(), lr=outer_lr)

    def fit(self, support, labels, training: bool):
        self.fitted.load_state_dict(self.network.state_dict())
        weights = list(self.fitted.parameters())
        self.fitted.train()
        for _ in range(self.inner_steps):
            loss = F.cross_entropy(observe(self.fitted, support), labels)
            gradients = torch.autograd.grad(loss, weights)
            with torch.no_grad():
                for weight, gradient in zip(weights, gradients):
                    weight -= self.inner_lr * gradient
        self.fitted.train(training)
        observe(self.fitted, support)  # normalization for the adapted weights
        return lambda x: self.fitted(x)[0]

    def step(self, support, labels, query, query_labels):
        scores = self.fit(support, labels, training=True)(query)
        loss = F.cross_entropy(scores, query_labels)
        gradients = torch.autograd.grad(loss, list(self.fitted.parameters()))
        for weight, gradient in zip(self.network.parameters(), gradients):
            weight.grad = gradient  # first order: taken at the adapted weights
        self.optimizer.step()
        return loss.detach(), scores.detach()
