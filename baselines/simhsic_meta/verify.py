"""Checks both meta-learning baselines. Needs the scenes and the Chikusei file, no training:

    python baselines/simhsic_meta/verify.py

1. ../simhsic/verify.py passes: labelled and test pixels are FDFSL.py's, the image preparation
   is the SimHSIC authors'.
2. The source pool is the one that FDFSL's utils.sanity_check keeps.
3. Episodes: support and query are disjoint, and the same seed gives the same episodes.
4. Bands are interpolated like numpy.interp, and 128 bands stay as they are.
5. The network is the authors', with the same initial weights and the same class scores, except for
   the second head. Queries are normalized by the support set and do not influence each other.
6. ProtoNet scores are minus the squared distances to the class means.
7. FOMAML adapts by plain gradient descent, leaves the initial weights alone, and updates them with
   the query gradient taken at the adapted weights.
"""

import ast
import copy
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "simhsic"))
import authors  # noqa: E402

from backbone import BANDS, D_MODEL, DROPOUT, OUT_DIMS, PATCH, build, observe  # noqa: E402
from episodes import PER_CLASS, POOL, SOURCE, Episodes, pool_indices, to_source_bands  # noqa: E402
from methods import FOMAML, ProtoNet  # noqa: E402

REPO = HERE.parents[1]
CLASSES, K, LR = 9, 5, 0.01


def check(ok: bool, text: str) -> None:
    print("OK    " if ok else "FAILED", text, flush=True)
    if not ok:
        raise SystemExit(1)


def close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, rtol=1e-6, atol=1e-9)


def snapshot(network: nn.Module) -> list[torch.Tensor]:
    """Copies of the weights. Biases in front of a normalization have no gradient, so none are used."""
    return [p.detach().clone() for name, p in network.named_parameters() if name.endswith("weight")]


def all_changed(before: list[torch.Tensor], network: nn.Module) -> bool:
    return all(not torch.equal(a, b) for a, b in zip(before, snapshot(network), strict=True))


def check_source() -> None:
    with open(SOURCE, "rb") as file:
        labels = np.asarray(pickle.load(file)["Labels"])
    tree = ast.parse((REPO / "utils.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sanity_check")
    names = {}
    exec(compile(ast.Module([function], []), "utils.py", "exec"), names)
    wanted = names["sanity_check"]({label: np.flatnonzero(labels == label) for label in np.unique(labels)})
    ours = pool_indices(labels)
    check(len(ours) == len(wanted) and all(np.array_equal(a, b) for a, b in zip(ours, wanted.values())),
          f"the source pool is FDFSL's: {len(ours)} classes x {POOL} patches")
    check(len(ours) >= 16, "the source has enough classes for 16-way episodes")


def check_episodes() -> None:
    pool = torch.arange(18 * POOL).reshape(18, POOL, 1, 1)  # every patch is its own number
    first, second = Episodes(pool, CLASSES, K, seed=1), Episodes(pool, CLASSES, K, seed=1)
    good = True
    for _ in range(20):
        episode = first.sample()
        good &= all(torch.equal(a, b) for a, b in zip(episode, second.sample()))
        x, y, query, query_labels = (part.flatten() for part in episode)
        source_class = x.reshape(CLASSES, K)[:, 0] // POOL
        good &= len(torch.unique(torch.cat([x, query]))) == CLASSES * PER_CLASS
        good &= len(torch.unique(source_class)) == CLASSES
        good &= torch.equal(x // POOL, source_class[y])
        good &= torch.equal(query // POOL, source_class[query_labels])
        good &= torch.equal(y, torch.arange(CLASSES).repeat_interleave(K))
    check(good, f"episodes: {CLASSES} classes, {K} support + {PER_CLASS - K} query, disjoint, repeatable")


def check_bands() -> None:
    for bands in (103, 200, 204, BANDS):
        image = torch.rand(bands, 4, 3, dtype=torch.float64)
        places = np.linspace(0, bands - 1, BANDS)
        wanted = np.apply_along_axis(lambda s: np.interp(places, np.arange(bands), s), 0, image.numpy())
        check(torch.allclose(to_source_bands(image), torch.from_numpy(wanted), rtol=0, atol=1e-3),
              f"{bands} -> {BANDS} bands is linear")


def networks(code):
    """The authors' network and ours from the same seed, in double precision, without dropout."""
    torch.manual_seed(0)
    reference = code.network.Network(patch=PATCH, d_model=D_MODEL, out_dims=OUT_DIMS, channel=BANDS,
                                     class_num=CLASSES, dropout=DROPOUT).double()
    torch.manual_seed(0)
    ours = build(code, CLASSES).double()
    for network in (reference, ours):
        for module in network.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
    return reference, ours


def data(per_class: int):
    labels = torch.arange(CLASSES).repeat_interleave(per_class)
    return torch.rand(len(labels), BANDS, PATCH ** 2, dtype=torch.float64), labels


def check_network(code) -> None:
    reference, ours = networks(code)
    weights, theirs = dict(ours.named_parameters()), dict(reference.named_parameters())
    removed = {name for name in theirs if ".mlp_head2." in name}
    check(weights.keys() == theirs.keys() - removed
          and all(torch.equal(weights[name], theirs[name]) for name in weights),
          "network: the authors' initial weights, only the second head is gone")
    support, _ = data(K)
    query, _ = data(PER_CLASS - K)
    reference.train()
    with torch.no_grad():
        check(close(observe(ours, support), reference(support)[0]), "network: the authors' class scores")
        together, alone = ours(query)[0], torch.cat([ours(x[None])[0] for x in query[:10]])
        check(close(together[:10], alone), "network: a query's scores do not depend on other queries")
        check(close(ours(support)[0], reference(support)[0]),
              "network: normalization comes from the support set")


def check_protonet(code) -> None:
    _, network = networks(code)
    (support, labels), (query, query_labels) = data(K), data(PER_CLASS - K)
    method = ProtoNet(network, CLASSES, outer_lr=1e-3)
    with torch.no_grad():
        got = method.fit(support, labels, training=False)(query)
        features = observe(network, support)
        means = torch.stack([features[labels == c].mean(dim=0) for c in range(CLASSES)])
        check(features.shape[1] == OUT_DIMS and close(got, -torch.cdist(network(query)[0], means) ** 2),
              "protonet: scores are minus the squared distances to the class means")
    before = snapshot(network)
    method.step(support, labels, query, query_labels)
    check(all_changed(before, network), "protonet: an update changes every weight")


def check_fomaml(code) -> None:
    _, network = networks(code)
    (support, labels), (query, query_labels) = data(K), data(PER_CLASS - K)
    manual = copy.deepcopy(network)
    before = snapshot(network)
    method = FOMAML(network, CLASSES, outer_lr=1e-3, inner_lr=LR, inner_steps=3)
    descent = torch.optim.SGD(manual.parameters(), lr=LR)
    for _ in range(3):
        descent.zero_grad()
        F.cross_entropy(observe(manual, support), labels).backward()
        descent.step()
    method.fit(support, labels, training=False)
    check(all(close(a, b) for a, b in zip(method.fitted.parameters(), manual.parameters())),
          "fomaml: adaptation is plain gradient descent on the support set")
    check(all(torch.equal(a, b) for a, b in zip(before, snapshot(network), strict=True)),
          "fomaml: adaptation leaves the initial weights alone")
    descent.zero_grad()
    observe(manual, support)
    F.cross_entropy(manual(query)[0], query_labels).backward()
    method.step(support, labels, query, query_labels)
    check(all(close(a.grad, b.grad) for a, b in zip(network.parameters(), manual.parameters())),
          "fomaml: the outer gradient is the query gradient at the adapted weights")
    check(all_changed(before, network), "fomaml: an update changes every weight")


def main() -> None:
    result = subprocess.run([sys.executable, str(HERE.parent / "simhsic" / "verify.py")], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        print(result.stdout[-3000:])
    check(result.returncode == 0, "../simhsic/verify.py: same pixels as FDFSL.py, the authors' preparation")
    code = authors.load()
    check_source()
    check_episodes()
    check_bands()
    check_network(code)
    check_protonet(code)
    check_fomaml(code)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
