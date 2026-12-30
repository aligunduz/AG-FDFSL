"""Tests finished FOMAML checkpoints with other numbers of adaptation steps. No meta-training.

    python baselines/simhsic_meta/adapt_steps.py --mode dev

For every finished split it adapts to the K labelled target pixels per class with each number of
steps, and tests on the same pixels as before, from two starts:
    trained    final_checkpoint.pt, the weights after meta-training, before adaptation
    untrained  the random weights that the meta-training of this split started from
Everything else is that of the finished run, inner learning rate included. Dropout is on during
adaptation and its random state was not saved, so 5 steps come close to the saved result, not exactly.

The run folders are only read. Results go to RUNS_DIR/fomaml_steps_<variant>_k<k>_<mode>/.
All step counts are reported: picking the best one by test accuracy would be model selection on
the test pixels.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[1] / "simhsic"))
import authors  # noqa: E402
from run_split import scores  # noqa: E402
from scenes import load_ground_truth, load_image, patches, prepare_image, split_pixels  # noqa: E402

from backbone import build  # noqa: E402
from episodes import to_source_bands  # noqa: E402
from meta_split import predict  # noqa: E402
from methods import FOMAML  # noqa: E402


def find_run(runs_dir: Path, variant: str, dataset: str, k: int, mode: str) -> Path | None:
    """A run started alone lies in RUNS_DIR, one from a queue two folders deeper."""
    name = f"simhsic-fomaml_{variant}_{dataset.lower()}_k{k}_{mode}_ep*_log"
    found = [run for depth in ("", "*/*/") for run in sorted(runs_dir.glob(depth + name))
             if any(run.glob("split_*/DONE"))]
    if len(found) > 1:
        print(f"{dataset}: several runs found, using the last of", *found, sep="\n    ")
    return found[-1] if found else None


def test_split(code, dataset: str, out: Path, k: int, steps: list[int], ground_truth, image) -> list[dict]:
    split, paper = int(out.name[-2:]), json.loads((out / "paper.json").read_text())
    classes = int(ground_truth.max())
    (rows, cols, labels), (test_rows, test_cols, test_labels) = split_pixels(ground_truth, split, k)
    support, support_labels = patches(image, rows, cols), torch.from_numpy(labels).cuda()

    torch.manual_seed(split)  # as in meta_split.py, so these are that run's first weights
    untrained = build(code, classes).cuda()
    trained = build(code, classes).cuda()
    trained.load_state_dict(torch.load(out / "final_checkpoint.pt", map_location="cuda", weights_only=True))

    records = []
    for start, network in (("trained", trained), ("untrained", untrained)):
        for count in steps:
            method = FOMAML(network, classes, outer_lr=paper["env"]["outer_lr"],
                            inner_lr=paper["env"]["inner_lr"], inner_steps=count)
            torch.manual_seed(split)  # the same dropout for both starts; more steps continue fewer
            predicted, seconds = predict(method, support, support_labels, image, test_rows, test_cols)
            with torch.no_grad():
                output = method.fitted(support)[0]
            result = scores(test_labels, predicted, classes)
            records.append({
                "dataset": dataset, "start": start, "split": split, "steps": count,
                **{name: 100 * result[name] for name in ("OA", "AA", "kappa")},
                "support_loss": F.cross_entropy(output, support_labels).item(),
                "support_accuracy": 100 * (output.argmax(dim=1) == support_labels).float().mean().item(),
                "adapt_s": seconds, "inner_lr": paper["env"]["inner_lr"],
                "saved_steps": paper["env"]["inner_steps"], "saved_OA": paper["values"]["OA"],
                "gpu": torch.cuda.get_device_name(0)})
            print(f"{dataset} split {split} {start:9} {count:4} steps: OA {records[-1]['OA']:.2f}, "
                  f"support loss {records[-1]['support_loss']:.4f}", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("quick", "dev", "final"), required=True)
    parser.add_argument("--k", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--steps", type=int, nargs="+", default=[5, 20, 50, 100, 200])
    parser.add_argument("--variant", default="olr0.001_ilr0.01x5", help="settings in the run's folder name")
    parser.add_argument("--runs-dir", type=Path,
                        default=Path("/content/drive/MyDrive/Ag-Meta-HSI/FDFSL_baselines"))
    args = parser.parse_args()

    authors.prepare()
    code = authors.load()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    records = []
    for dataset in ("UP", "IP", "SA"):
        run = find_run(args.runs_dir, args.variant, dataset, args.k, args.mode)
        if run is None:
            print(f"{dataset}: no finished FOMAML {args.mode} run, skipped")
            continue
        print(f"{dataset}: {run}")
        image = torch.from_numpy(prepare_image(load_image(dataset)).astype(np.float32))
        image = to_source_bands(image.permute(2, 0, 1).cuda())
        for done in sorted(run.glob("split_*/DONE")):
            records += test_split(code, dataset, done.parent, args.k, args.steps,
                                  load_ground_truth(dataset), image)
    if not records:
        raise SystemExit(f"No finished FOMAML {args.mode} run in {args.runs_dir}")

    table = pd.DataFrame(records)
    out = args.runs_dir / f"fomaml_steps_{args.variant}_k{args.k}_{args.mode}"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "runs.csv", index=False)
    groups = table.groupby(["dataset", "start", "steps"], sort=False)
    summary = groups[["OA", "AA", "kappa", "support_loss", "support_accuracy", "adapt_s"]].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(out / "summary.csv")

    for name, digits in (("OA", 2), ("AA", 2), ("support_loss", 4)):
        text = [f"{mean:.{digits}f} ± {std:.{digits}f}"
                for mean, std in zip(summary[f"{name}_mean"], summary[f"{name}_std"])]
        print(f"\n##### {name} by number of adaptation steps ({table['split'].nunique()} splits)")
        print(pd.Series(text, index=summary.index).unstack("steps").to_string())
    saved = table.drop_duplicates(["dataset", "split"]).groupby("dataset", sort=False)["saved_OA"].mean()
    print(f"\nSaved OA of the finished runs ({table['saved_steps'].iloc[0]} steps):",
          ", ".join(f"{dataset} {value:.2f}" for dataset, value in saved.items()))
    print("Saved in", out)


if __name__ == "__main__":
    main()
