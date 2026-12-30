"""Trains and tests SimHSIC on one split. Started by train.py.

The model, augmentation, losses, optimizer, schedule and scoring are those of the authors'
run.py and script/Main.sh. What differs, so that the numbers can be compared with FDFSL:
- The labelled and test pixels are FDFSL's. The authors fix numpy's seed to 2024 in every
  repetition, so all ten of theirs train on the same labelled pixels, which they choose
  from a larger labelled pool as the most diverse of 50 random draws per class.
- The result is the last epoch's. The authors' "best" result is the epoch with the highest
  test accuracy. It is kept as OA_best_on_test, and their vote over the last 9 epochs as
  OA_vote.
- All test pixels count. The authors drop the last incomplete batch.
- The contrastive loss is computed without Python loops, with the same value.
The authors' number of steps per epoch comes from the size of that labelled pool, not from
the K x classes samples used. STEPS keeps their numbers.
"""

import argparse
import json
import platform
import resource
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics
from torch import nn

import authors
from scenes import PATCH, SEEDS, load_ground_truth, load_image, patches, prepare_image, split_pixels

STEPS = {"IP": 695 // 16, "UP": 3921 // 36, "SA": 5403 // 32}  # labelled pool // batch size
SETTINGS = {  # script/Main.sh
    "IP": dict(batch_size=16, aug_num=3, learning_rate=1e-3, decay_num=5),
    "UP": dict(batch_size=36, aug_num=2, learning_rate=1e-4, decay_num=10),
    "SA": dict(batch_size=32, aug_num=3, learning_rate=1e-3, decay_num=5)}
CONTRASTIVE_WEIGHT, TEMPERATURE, GAMMA, DROPOUT, OUT_DIMS = 0.01, 1.0, 0.5, 0.1, 32
VOTE_EPOCHS = 9
TEST_BATCH = 1000


def contrastive_loss(x: torch.Tensor, classes: int, temperature: float) -> torch.Tensor:
    """The authors' Contrastive_Loss. The batch is ordered by class, equally many of each."""
    x = x / x.pow(2).sum(dim=-1, keepdim=True).sqrt()
    similarity = torch.exp(x @ x.t() / temperature)
    similarity = similarity * (1 - torch.eye(len(x), device=x.device))
    label = torch.arange(classes, device=x.device).repeat_interleave(len(x) // classes)
    positive = (similarity * (label[:, None] == label)).sum(dim=1)
    return -torch.log(positive / similarity.sum(dim=1)).mean()


def make_train_set(code, data: np.ndarray, labels: np.ndarray, classes: int, k: int, settings: dict):
    """The authors' augmented batches from the K labelled pixels of each class.

    Their class first picks K of a larger pool by spectral distance. Here the pool is the K
    pixels themselves, so the distance is replaced by a constant.
    """
    code.dataset.Pure_JM_distance = lambda group: 1.0
    batch_size = classes * min(settings["batch_size"] // classes, k)
    return code.dataset.Dataset_train(
        train_data=data, num_train=[k] * classes, train_label=labels, patch=PATCH, small_patch=PATCH,
        sample_num=k, batch_size=batch_size, aug_num=settings["aug_num"])


@torch.no_grad()
def predict(code, network, support, image, rows, cols, classes: int):
    """Predictions with the authors' score, and with the classifier alone as in the paper's text."""
    network.eval()
    _, support1, support2 = network(support)
    combined, classifier = [], []
    for start in range(0, len(rows), TEST_BATCH):
        part = slice(start, start + TEST_BATCH)
        output, repr1, repr2 = network(patches(image, rows[part], cols[part]))
        score = torch.softmax(output, dim=-1)
        for x, reference in ((repr1, support1), (repr2, support2)):
            score = score * code.utils.Contrastive_Score(x, reference, classes, TEMPERATURE)
        combined.append(score.argmax(dim=1))
        classifier.append(output.argmax(dim=1))
    network.train()
    return torch.cat(combined).cpu().numpy(), torch.cat(classifier).cpu().numpy()


def scores(true: np.ndarray, predicted: np.ndarray, classes: int) -> dict:
    matrix = metrics.confusion_matrix(true, predicted, labels=np.arange(classes))
    accuracy = np.diag(matrix) / matrix.sum(axis=1)
    return {"OA": float(np.diag(matrix).sum() / matrix.sum()), "AA": float(accuracy.mean()),
            "kappa": float(metrics.cohen_kappa_score(true, predicted)),
            "class_accuracy": accuracy.tolist()}


class Meter:
    """Time, GPU memory, use and power of the train and test phases, as in the FDFSL runs."""

    def __init__(self) -> None:
        self.values = dict(train_s=0.0, test_s=0.0, last_test_s=0.0, train_mb=0.0, test_mb=0.0)
        self.phase, self.start, self.gpu = None, 0.0, []
        threading.Thread(target=self._watch, daemon=True).start()

    def switch(self, phase: str | None) -> None:
        torch.cuda.synchronize()
        if self.phase:
            seconds = time.perf_counter() - self.start
            self.values[self.phase + "_s"] += seconds
            self.values[self.phase + "_mb"] = max(self.values[self.phase + "_mb"],
                                                  torch.cuda.max_memory_allocated() / 2**20)
            if self.phase == "test":
                self.values["last_test_s"] = seconds
        torch.cuda.reset_peak_memory_stats()
        self.phase, self.start = phase, time.perf_counter()

    def _watch(self) -> None:
        while True:
            time.sleep(1)
            if self.phase == "train":
                try:
                    line = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                         "--format=csv,noheader,nounits", "-i", "0"], text=True)
                    self.gpu.append([float(value) for value in line.split(",")])
                except Exception:
                    pass

    def finish(self) -> dict:
        if self.gpu:
            use, watt = np.mean(self.gpu, axis=0).tolist()
            self.values.update(gpu_util=use, gpu_watt=watt,
                               train_energy_wh=watt * self.values["train_s"] / 3600)
        return self.values


def forward_cost(network, bands: int) -> dict:
    x = torch.zeros(100, bands, PATCH ** 2).cuda()
    cost = {}
    network.eval()
    with torch.no_grad():
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as counter:
                network(x)
            cost["MFLOPs_per_pixel"] = counter.get_total_flops() / 100 / 1e6
        except Exception as error:
            print("FLOPs could not be counted:", error)
        for _ in range(10):
            network(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(50):
            network(x)
        torch.cuda.synchronize()
        cost["forward_us_per_pixel"] = (time.perf_counter() - start) / 5000 * 1e6
    return cost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=SETTINGS, required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--d-model", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings, steps = SETTINGS[args.dataset], STEPS[args.dataset]

    code = authors.load()
    torch.manual_seed(args.split)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    ground_truth = load_ground_truth(args.dataset)
    classes = int(ground_truth.max())
    (rows, cols, labels), (test_rows, test_cols, test_labels) = split_pixels(
        ground_truth, args.split, args.k)
    image = torch.from_numpy(prepare_image(load_image(args.dataset)).astype(np.float32))
    image = image.permute(2, 0, 1).contiguous().cuda()
    bands = image.shape[0]
    train_set = make_train_set(code, patches(image, rows, cols).cpu().numpy(), labels, classes,
                               args.k, settings)
    support = torch.from_numpy(train_set.get_support_set()[0]).cuda()
    print(f"{args.dataset} split {args.split}: {len(rows)} labelled, {len(test_rows)} test pixels, "
          f"{steps} steps per epoch")

    network = code.network.Network(patch=PATCH, d_model=args.d_model, out_dims=OUT_DIMS, channel=bands,
                                   class_num=classes, dropout=DROPOUT).cuda()
    network.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, args.epochs // settings["decay_num"]), gamma=GAMMA)

    meter, history, last_predictions = Meter(), [], []
    begin = time.time()
    for epoch in range(1, args.epochs + 1):
        meter.switch("train")
        sums = torch.zeros(4, device="cuda")  # loss, cross entropy, contrastive, accuracy
        for _ in range(steps):
            x, y = (torch.from_numpy(array).cuda() for array in train_set[0])  # a new random batch
            optimizer.zero_grad()
            output, repr1, repr2 = network(x)
            cross_entropy = criterion(output, y)
            contrastive = (contrastive_loss(repr1, classes, TEMPERATURE)
                           + contrastive_loss(repr2, classes, TEMPERATURE))
            loss = cross_entropy + CONTRASTIVE_WEIGHT * contrastive
            loss.backward()
            optimizer.step()
            sums += torch.stack([loss.detach(), cross_entropy.detach(), contrastive.detach(),
                                 (output.argmax(dim=1) == y).float().mean()])
        scheduler.step()
        means = (sums / steps).tolist()
        meter.switch("test")
        predicted, classifier_only = predict(code, network, support, image, test_rows, test_cols, classes)
        meter.switch(None)

        last_predictions = [*last_predictions, predicted][-VOTE_EPOCHS:]
        history.append({"episode": epoch, **scores(test_labels, predicted, classes),
                        "seconds": time.time() - begin})
        print("@live " + json.dumps(dict(zip(
            ("episode", "train/loss", "train/ce_loss", "train/contrastive_loss", "train/accuracy"),
            (epoch, *means)))))
        print("@live " + json.dumps({"episode": epoch, **{
            f"test/{name}": 100 * history[-1][name] for name in ("OA", "AA", "kappa")}}))
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch}: loss {means[0]:.4f}, train accuracy {means[3]:.4f}, "
                  f"test OA {100 * history[-1]['OA']:.2f}")

    vote = np.array([Counter(votes).most_common(1)[0][0]
                     for votes in np.stack(last_predictions, axis=1).tolist()])
    values = meter.finish()
    values.update(forward_cost(network, bands))
    values.update(
        parameters=sum(p.numel() for p in network.parameters()),
        macro_F1=100 * metrics.f1_score(test_labels, predicted, average="macro"),
        peak_ram_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        OA_vote=100 * scores(test_labels, vote, classes)["OA"],
        OA_classifier_only=100 * scores(test_labels, classifier_only, classes)["OA"],
        OA_best_on_test=100 * max(record["OA"] for record in history),
        **{name: 100 * history[-1][name] for name in ("OA", "AA", "kappa")})
    environment = dict(
        gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda,
        python=platform.python_version(), d_model=args.d_model, epochs=args.epochs,
        steps_per_epoch=steps, authors_commit=authors.COMMIT, **settings)

    torch.save(network.state_dict(), args.out / "final_checkpoint.pt")
    np.savez_compressed(args.out / "predictions.npz", true=test_labels, pred=predicted,
                        row=test_rows, col=test_cols)
    np.savetxt(args.out / "confusion.csv", metrics.confusion_matrix(test_labels, predicted),
               fmt="%d", delimiter=",")
    (args.out / "history.json").write_text(
        json.dumps({"split_seed": SEEDS[args.split], "history": history}, indent=1))
    (args.out / "paper.json").write_text(json.dumps({"values": values, "env": environment}, indent=1))


if __name__ == "__main__":
    main()
