"""SimHSIC's training of ../simhsic/run_split.py on 128 bands from a given backbone. Started by train.py."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "simhsic"), str(HERE.parent / "simhsic_meta")]
import authors  # noqa: E402
import run_split  # noqa: E402
from backbone import D_MODEL  # noqa: E402
from episodes import to_source_bands  # noqa: E402
from scenes import prepare_image  # noqa: E402

from starts import load_backbone  # noqa: E402

CHECKPOINTS = (1, 5, 20, 50, 200)  # epochs to report, see README.md


def prepare_128(image: np.ndarray) -> np.ndarray:
    """(height, width, 128), prepared as for SimHSIC and then interpolated."""
    prepared = torch.from_numpy(prepare_image(image)).permute(2, 0, 1)
    return to_source_bands(prepared).permute(1, 2, 0).numpy()


def install(saved: dict[str, torch.Tensor] | None) -> None:
    """Make run_split.main use 128 bands and the saved backbone. None: from scratch."""
    load_code = authors.load

    def load():
        code = load_code()
        original = code.network.Network

        def network(**settings):
            new = original(**settings)
            if saved is not None:
                load_backbone(new, saved)
            return new

        # Not set in the authors' module: their class looks up its own name there when it is created.
        code.network = SimpleNamespace(Network=network)
        return code

    authors.load = load
    run_split.prepare_image = prepare_128


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--source", type=Path, help="folder of the source stage; none for scratch")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--k", required=True)
    parser.add_argument("--epochs", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    saved, source = None, {"values": {"train_s": 0.0}, "env": {}}
    if args.source is not None:
        saved = torch.load(args.source / "final_checkpoint.pt", map_location="cpu", weights_only=True)
        source = json.loads((args.source / "paper.json").read_text())
    install(saved)
    sys.argv = ["run_split.py", "--dataset", args.dataset, "--split", args.split, "--k", args.k,
                "--epochs", args.epochs, "--d-model", str(D_MODEL), "--out", str(args.out)]
    run_split.main()

    paper = json.loads((args.out / "paper.json").read_text())
    history = json.loads((args.out / "history.json").read_text())["history"]
    for record in history:
        if record["episode"] in CHECKPOINTS:
            paper["values"][f"OA_epoch_{record['episode']}"] = 100 * record["OA"]
    paper["values"]["source_train_s"] = source["values"]["train_s"]
    paper["env"].update(start=args.start, source_folder=str(args.source or ""), source=source["env"])
    (args.out / "paper.json").write_text(json.dumps(paper, indent=1))


if __name__ == "__main__":
    main()
