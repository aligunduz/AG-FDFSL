"""Train SimHSIC (Shen et al., IEEE TGRS 2025), which uses no source domain. Run on Colab:

    python baselines/simhsic/train.py --dataset IP --mode dev

--mode  quick: 1 split x 2 epochs, dev: 3 x 200, final: 10 x 200 (200 is the authors' number).
Results go to RUNS_DIR/simhsic_d<width>_<dataset>_k<k>_<mode>_ep<epochs>_log, in the same format
as the FDFSL runs, for the same labelled and test pixels. See run_split.py for what differs from
the authors' run.py. Finished splits are skipped, so the same command continues a stopped run.
With --wandb, dev and final experiments get one W&B run each (see ../cpe/tracking.py).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

import authors

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE.parent / "cpe"))  # after this folder, which also has a train.py
from tracking import LIVE, ExperimentRun  # noqa: E402

DATASETS = ("UP", "IP", "SA")
MODES = {"quick": (1, 2), "dev": (3, 200), "final": (10, 200)}  # splits, epochs


def run_split(args, dataset: str, split: int, epochs: int, out: Path, tracker: ExperimentRun) -> None:
    command = [sys.executable, "-u", str(HERE / "run_split.py"), "--dataset", dataset,
               "--split", str(split), "--k", str(args.k), "--epochs", str(epochs),
               "--d-model", str(args.d_model), "--out", str(out)]
    tracker.split_started()
    with (open(out / "log.txt", "w", encoding="utf-8") as log,
          open(out / "live.jsonl", "w", encoding="utf-8") as live):
        process = subprocess.Popen(command, text=True, encoding="utf-8",
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in process.stdout:
                if line.startswith(LIVE):
                    try:
                        record = json.loads(line[len(LIVE):])
                    except ValueError:  # mixed with another message; keep it in log.txt
                        pass
                    else:
                        live.write(line[len(LIVE):])
                        tracker.live(split, record)
                        continue
                log.write(line)
                if line.startswith(("epoch", dataset)):
                    print(line.rstrip(), flush=True)
        except BaseException:
            process.kill()
            raise
    if process.wait() != 0:
        print((out / "log.txt").read_text(encoding="utf-8")[-3000:])
        raise SystemExit(f"{dataset} split {split} failed; full log: {out / 'log.txt'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("ALL", *DATASETS), required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--k", type=int, choices=range(2, 6), default=5,
                        help="labelled samples per class; the augmentation mixes two, so 1 is not possible")
    parser.add_argument("--d-model", type=int, choices=(128, 256), default=256,
                        help="hidden width: 256 in the authors' script (default), 128 in the paper")
    parser.add_argument("--runs-dir", type=Path,
                        default=Path("/content/drive/MyDrive/Ag-Meta-HSI/FDFSL_baselines"))
    parser.add_argument("--wandb", default="", metavar="PROJECT",
                        help="W&B project; empty: no W&B. quick runs are never sent")
    args = parser.parse_args()
    args.runs_dir = args.runs_dir.resolve()
    if not args.runs_dir.parent.is_dir():
        parser.error(f"{args.runs_dir.parent} does not exist. Is Drive mounted?")

    authors.prepare()
    runs, epochs = MODES[args.mode]
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    name = f"simhsic_d{args.d_model}"
    overview = {}
    for dataset in DATASETS if args.dataset == "ALL" else [args.dataset]:
        folder = args.runs_dir / f"{name}_{dataset.lower()}_k{args.k}_{args.mode}_ep{epochs}_log"
        folder.mkdir(parents=True, exist_ok=True)
        outs = [folder / f"split_{split:02d}" for split in range(runs)]
        tracker = ExperimentRun(
            "" if args.mode == "quick" else args.wandb, folder, f"SimHSIC-{dataset}",
            dict(method="SimHSIC", d_model=args.d_model, dataset=dataset, mode=args.mode, k=args.k,
                 runs=runs, episodes=epochs, commit=commit, authors_commit=authors.COMMIT))
        try:
            for split, out in enumerate(outs):
                if (out / "DONE").exists():
                    print("skipped, already finished:", out)
                    tracker.split_skipped(split, out)
                    continue
                out.mkdir(exist_ok=True)
                print(f"\n===== {name} {dataset} {args.mode} split {split}", flush=True)
                run_split(args, dataset, split, epochs, out, tracker)
                (out / "DONE").write_text(commit)
                tracker.split_finished(split)

            table = pd.DataFrame([json.loads((out / "paper.json").read_text())["values"]
                                  for out in outs])
            table.to_csv(folder / "runs.csv", index=False)
            result = pd.DataFrame({"mean": table.mean(), "std": table.std()})
            result.to_csv(folder / "summary.csv")
            print(f"\n##### {name} {dataset} {args.mode}")
            print(result.round(2).to_string())
            overview[dataset] = {
                m: f"{result.loc[m, 'mean']:.2f} ± {result.loc[m, 'std']:.2f}"
                for m in ("OA", "AA", "kappa", "train_s", "last_test_s")}
            tracker.complete(outs, table, result)
        finally:
            tracker.close()  # also after an error or when the cell is stopped

    overview = pd.DataFrame(overview).T
    overview.to_csv(args.runs_dir / f"{name}_{args.mode}_k{args.k}_{args.dataset}.csv")
    print("\n##### SUMMARY")
    print(overview.to_string())


if __name__ == "__main__":
    main()
