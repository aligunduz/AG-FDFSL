"""Conventional supervised pretraining on Chikusei. Started by train.py."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "simhsic"), str(HERE.parent / "simhsic_meta")]
import authors  # noqa: E402
from backbone import BANDS, D_MODEL, DROPOUT, OUT_DIMS, PATCH  # noqa: E402
from episodes import PER_CLASS, POOL, load_source  # noqa: E402
from run_split import Meter  # noqa: E402
from scenes import SEEDS, load_ground_truth  # noqa: E402

from starts import backbone_weights  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    code = authors.load()
    torch.manual_seed(args.split)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    pool = load_source().flatten(0, 1).cuda()  # ordered by class, POOL patches of each
    classes = len(pool) // POOL
    batch = PER_CLASS * int(load_ground_truth(args.dataset).max())  # the size of an episode
    network = code.network.Network(patch=PATCH, d_model=D_MODEL, out_dims=OUT_DIMS, channel=BANDS,
                                   class_num=classes, dropout=DROPOUT)
    network.feature_encoder.mlp_head2 = nn.Identity()  # only for SimHSIC's contrastive loss
    network.cuda().train()
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)
    random = np.random.default_rng(SEEDS[args.split])

    meter, curve, recent, count = Meter(), [], torch.zeros(2, device="cuda"), 0
    meter.switch("train")
    for update in range(1, args.updates + 1):
        chosen = torch.from_numpy(random.permutation(len(pool))[:batch]).cuda()
        labels = chosen // POOL
        output = network(pool[chosen])[0]
        loss = F.cross_entropy(output, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent += torch.stack([loss.detach(), (output.argmax(dim=1) == labels).float().mean()])
        count += 1
        if update % 10 == 0:
            mean_loss, accuracy = (recent / count).tolist()
            recent.zero_()
            count = 0
            curve.append({"update": update, "loss": mean_loss, "accuracy": accuracy})
            if update % 100 == 0:
                print(f"source update {update}: loss {mean_loss:.4f}, accuracy {accuracy:.4f}")
    meter.switch(None)

    torch.save(backbone_weights(network), args.out / "final_checkpoint.pt")
    (args.out / "paper.json").write_text(json.dumps({
        "values": meter.finish(),
        "env": dict(gpu=torch.cuda.get_device_name(0), method="pretrain", updates=args.updates,
                    batch_size=batch, learning_rate=args.lr, source_classes=classes),
        "curve": curve}, indent=1))


if __name__ == "__main__":
    main()
