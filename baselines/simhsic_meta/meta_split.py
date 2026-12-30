"""Meta-trains on Chikusei and tests on one split of a target scene. Started by train.py."""

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics

sys.path.append(str(Path(__file__).resolve().parents[1] / "simhsic"))
import authors  # noqa: E402
from run_split import TEST_BATCH, Meter, forward_cost, scores  # noqa: E402
from scenes import SEEDS, load_ground_truth, load_image, patches, prepare_image, split_pixels  # noqa: E402

from backbone import BANDS, D_MODEL, build  # noqa: E402
from episodes import PER_CLASS, Episodes, load_source, to_source_bands  # noqa: E402
from methods import FOMAML, ProtoNet  # noqa: E402

TEST_EVERY = 500  # as in FDFSL


def predict(method, support, labels, image, rows, cols) -> tuple[np.ndarray, float]:
    """Labels of the pixels, and the seconds that fitting to the support set took."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):  # testing changes no training
        classify = method.fit(support, labels, training=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    with torch.no_grad():
        predicted = [classify(patches(image, rows[i:i + TEST_BATCH], cols[i:i + TEST_BATCH])).argmax(dim=1)
                     for i in range(0, len(rows), TEST_BATCH)]
    return torch.cat(predicted).cpu().numpy(), seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("protonet", "fomaml"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--outer-lr", type=float, required=True)
    parser.add_argument("--inner-lr", type=float, required=True)
    parser.add_argument("--inner-steps", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    code = authors.load()
    torch.manual_seed(args.split)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    ground_truth = load_ground_truth(args.dataset)
    classes = int(ground_truth.max())
    (rows, cols, labels), (test_rows, test_cols, test_labels) = split_pixels(
        ground_truth, args.split, args.k)
    image = torch.from_numpy(prepare_image(load_image(args.dataset)).astype(np.float32))
    image = to_source_bands(image.permute(2, 0, 1).cuda())
    support, support_labels = patches(image, rows, cols), torch.from_numpy(labels).cuda()
    episodes = Episodes(load_source().cuda(), classes, args.k, seed=SEEDS[args.split])
    print(f"{args.dataset} split {args.split}: {len(rows)} labelled, {len(test_rows)} test pixels, "
          f"{classes} of {len(episodes.pool)} source classes per episode")

    network = build(code, classes).cuda()
    settings = {"outer_lr": args.outer_lr}
    if args.method == "protonet":
        method = ProtoNet(network, classes, **settings)
    else:
        settings.update(inner_lr=args.inner_lr, inner_steps=args.inner_steps)
        method = FOMAML(network, classes, **settings)

    meter, history = Meter(), []
    recent, recent_count = torch.zeros(2, device="cuda"), 0  # loss and accuracy since the last record
    begin = time.time()
    meter.switch("train")
    for episode in range(1, args.episodes + 1):
        x, y, query, query_labels = episodes.sample()
        loss, output = method.step(x, y, query, query_labels)
        recent += torch.stack([loss, (output.argmax(dim=1) == query_labels).float().mean()])
        recent_count += 1
        if episode % 10 == 0:
            train_loss, train_accuracy = (recent / recent_count).tolist()
            recent.zero_()
            recent_count = 0
            print("@live " + json.dumps({"episode": episode, "train/loss": train_loss,
                                         "train/accuracy": train_accuracy}))
            if episode % 100 == 0:
                print(f"episode {episode}: loss {train_loss:.4f}, source query accuracy {train_accuracy:.4f}")

        if episode == 1 or episode % TEST_EVERY == 0 or episode == args.episodes:
            meter.switch("test")
            predicted, adapt_seconds = predict(method, support, support_labels, image, test_rows, test_cols)
            meter.switch(None)
            history.append({"episode": episode, **scores(test_labels, predicted, classes),
                            "seconds": time.time() - begin})
            print("@live " + json.dumps({"episode": episode, **{
                f"test/{name}": 100 * history[-1][name] for name in ("OA", "AA", "kappa")}}))
            print(f"episode {episode}: test OA {100 * history[-1]['OA']:.2f}")
            if episode < args.episodes:
                meter.switch("train")

    values = meter.finish()
    values.update(forward_cost(method.fitted, BANDS))
    values.update(
        adapt_s=adapt_seconds,
        parameters=sum(p.numel() for p in method.network.parameters()),
        macro_F1=100 * metrics.f1_score(test_labels, predicted, average="macro"),
        peak_ram_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        **{name: 100 * history[-1][name] for name in ("OA", "AA", "kappa")})
    environment = dict(
        gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda,
        python=platform.python_version(), method=args.method, **settings, episodes=args.episodes,
        support_per_class=args.k, query_per_class=PER_CLASS - args.k, d_model=D_MODEL, bands=BANDS,
        source="Chikusei", source_classes=len(episodes.pool), authors_commit=authors.COMMIT)

    torch.save(method.network.state_dict(), args.out / "final_checkpoint.pt")  # before adaptation
    np.savez_compressed(args.out / "predictions.npz", true=test_labels, pred=predicted,
                        row=test_rows, col=test_cols)
    np.savetxt(args.out / "confusion.csv", metrics.confusion_matrix(test_labels, predicted),
               fmt="%d", delimiter=",")
    (args.out / "history.json").write_text(
        json.dumps({"split_seed": SEEDS[args.split], "history": history}, indent=1))
    (args.out / "paper.json").write_text(json.dumps({"values": values, "env": environment}, indent=1))


if __name__ == "__main__":
    main()
