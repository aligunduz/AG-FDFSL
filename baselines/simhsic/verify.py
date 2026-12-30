"""Checks the SimHSIC baseline. Needs the target scenes, no training:

    python baselines/simhsic/verify.py

1. The authors' code is the fixed commit, unchanged.
2. Labelled and test pixels, and their order, are those of FDFSL.py for all ten splits.
3. The prepared image and the patches are the authors'.
4. The contrastive loss has the authors' value.
"""

import ast
import contextlib
import io
import math
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

import authors
from run_split import contrastive_loss
from scenes import (FILES, PATCH, REPO, SEEDS, load_ground_truth, load_image, patches, prepare_image,
                    split_pixels)

K = 5


def check(ok: bool, text: str) -> None:
    print("OK    " if ok else "FAILED", text, flush=True)
    if not ok:
        raise SystemExit(1)


def function(file: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((REPO / file).read_text(encoding="utf-8"))
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def fdfsl_sampler():
    """get_train_test_loader of FDFSL.py up to the last shuffle, returning the chosen pixels."""
    names = {"np": np, "math": math, "TEST_LSAMPLE_NUM_PER_CLASS": K}
    exec(compile(ast.Module([function("utils.py", "flip")], []), "utils.py", "exec"), names)
    names["utils"] = SimpleNamespace(flip=names["flip"])
    sampler = function("FDFSL.py", "get_train_test_loader")
    last = [ast.unparse(node) for node in sampler.body].index("np.random.shuffle(test_indices)")
    ending = ast.parse("def f():\n    return train_indices, test_indices, Row, Column").body[0].body
    sampler.body = sampler.body[:last + 1] + ending
    exec(compile(ast.Module([sampler], []), "FDFSL.py", "exec"), names)
    return names["get_train_test_loader"]


def main() -> None:
    authors.prepare()
    code = authors.load()
    git = ["git", "-C", str(authors.CODE)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output([*git, "diff", "--name-only", "HEAD", "--", "*.py"], text=True).split()
    check(head == authors.COMMIT and not changed, f"the authors' code is {authors.COMMIT[:7]}, unchanged")

    seeds = re.search(r"^seeds = (\[.*\])", (REPO / "FDFSL.py").read_text(encoding="utf-8"), re.M)
    check(tuple(ast.literal_eval(seeds[1])) == SEEDS, "the split seeds are FDFSL.py's")

    sampler = fdfsl_sampler()
    for dataset in FILES:
        ground_truth = load_ground_truth(dataset)
        same = True
        for split, seed in enumerate(SEEDS):
            np.random.seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                train, test, rows, cols = sampler(np.zeros((*ground_truth.shape, 1)), ground_truth,
                                                  int(ground_truth.max()), K)
            for indices, pixels in zip((train, test), split_pixels(ground_truth, split, K)):
                same &= (np.array_equal(rows[indices] - PATCH // 2, pixels[0])
                         and np.array_equal(cols[indices] - PATCH // 2, pixels[1])
                         and np.array_equal(ground_truth[pixels[0], pixels[1]] - 1, pixels[2]))
        check(same, f"{dataset}: the same labelled and test pixels as FDFSL.py in all {len(SEEDS)} splits")

        raw = load_image(dataset)
        height, width, bands = raw.shape
        prepared = prepare_image(raw)
        inner = prepared[PATCH // 2:-(PATCH // 2), PATCH // 2:-(PATCH // 2)]
        mirrored = code.utils.mirror_hsi(height, width, bands, inner, patch=PATCH)
        check(np.array_equal(prepared, mirrored) and prepared.min() == 0 and prepared.max() == 1,
              f"{dataset}: bands scaled to 0..1, borders mirrored as the authors do")
        points = np.array([[0, 0], [height - 1, width - 1], [height // 2, width // 3]])
        wanted = np.stack([code.utils.gain_neighborhood_pixel(mirrored, points, i, PATCH)
                           for i in range(len(points))]).reshape(len(points), PATCH ** 2, bands)
        got = patches(torch.from_numpy(prepared).permute(2, 0, 1), points[:, 0], points[:, 1]).numpy()
        check(np.array_equal(got, wanted.transpose(0, 2, 1)), f"{dataset}: the patches are the authors'")

    torch.manual_seed(0)
    for classes, per_class in ((16, 4), (9, 12), (16, 8)):  # the batches of IP, UP and SA
        x = torch.randn(classes * per_class, 32, dtype=torch.float64)
        check(torch.allclose(contrastive_loss(x, classes, 1.0),
                             code.utils.Contrastive_Loss(x, classes, 1.0), rtol=1e-6, atol=0),
              f"contrastive loss, {classes} classes x {per_class}: the authors' value")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
