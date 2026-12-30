"""Checks the hand-over between the stages. Needs the scenes and the Chikusei file, no training:

    python baselines/simhsic_transfer/verify.py

1. ../simhsic_meta/verify.py passes, and with it ../simhsic/verify.py.
2. The target stage is run_split.py with only the network's start and the bands replaced.
3. The handed-over backbone arrives unchanged; heads, classifier, running mean and variance, and
   the random state are those of the run from scratch.
4. Pretraining and both meta-trainings start from the backbone of the run from scratch.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "simhsic"), str(HERE.parent / "simhsic_meta")]
import authors  # noqa: E402
import run_split  # noqa: E402
from backbone import BANDS, D_MODEL, DROPOUT, OUT_DIMS, PATCH, build  # noqa: E402
from scenes import FILES, load_image, prepare_image  # noqa: E402

import train  # noqa: E402
from starts import BACKBONE, STARTS, backbone_weights  # noqa: E402
from target_split import install, prepare_128  # noqa: E402


def check(ok: bool, text: str) -> None:
    print("OK    " if ok else "FAILED", text, flush=True)
    if not ok:
        raise SystemExit(1)


def make(code, classes: int):
    torch.manual_seed(0)
    network = code.network.Network(patch=PATCH, d_model=D_MODEL, out_dims=OUT_DIMS, channel=BANDS,
                                   class_num=classes, dropout=DROPOUT)
    return network, torch.get_rng_state()


def main() -> None:
    result = subprocess.run([sys.executable, str(HERE.parent / "simhsic_meta" / "verify.py")], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        print(result.stdout[-3000:])
    check(result.returncode == 0, "../simhsic_meta/verify.py passes")
    check(train.STARTS == STARTS, "train.py and starts.py name the same starts")

    plain_code = authors.load()
    scratch, scratch_state = make(plain_code, 9)
    torch.manual_seed(0)
    meta = build(plain_code, 9)
    pretrained, _ = make(plain_code, 18)  # another number of classes, as in the pretraining
    first = backbone_weights(scratch)
    for name, network in (("meta-training", meta), ("pretraining", pretrained)):
        other = backbone_weights(network)
        check(other.keys() == first.keys() and all(torch.equal(first[key], other[key]) for key in first),
              f"{name} starts from the backbone of the run from scratch")

    saved = {name: torch.randn_like(weight) for name, weight in meta.state_dict().items()}
    original_load = authors.load
    install(None)
    code = authors.load()
    network, state = make(code, 9)
    check(all(torch.equal(a, b) for a, b in zip(network.state_dict().values(), scratch.state_dict().values(),
                                                strict=True)) and torch.equal(state, scratch_state),
          "scratch: the network of run_split.py, unchanged")
    authors.load = original_load
    install(saved)
    network, state = make(authors.load(), 9)
    reference = scratch.state_dict()
    check(all(torch.equal(value, saved[name] if name in first else reference[name])
              for name, value in network.state_dict().items()) and torch.equal(state, scratch_state),
          f"hand-over: {len(first)} backbone tensors from the start, everything else and the random state "
          "as from scratch")
    outside = {name for name in reference if not name.startswith(BACKBONE)}
    check(all(name.startswith(("feature_encoder.mlp_head", "classifier.")) for name in outside),
          "hand-over: only the two heads and the classifier lie outside the backbone")

    check(run_split.prepare_image is prepare_128, "run_split.py uses the 128 band image")
    for dataset in FILES:
        raw = load_image(dataset)
        prepared, image = prepare_image(raw), prepare_128(raw)
        places = np.linspace(0, raw.shape[2] - 1, BANDS)
        wanted = np.interp(places, np.arange(raw.shape[2]), prepared[40, 50])
        check(image.shape == (*prepared.shape[:2], BANDS) and np.allclose(image[40, 50], wanted, rtol=0, atol=1e-3),
              f"{dataset}: {raw.shape[2]} -> {BANDS} bands, same pixels")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
