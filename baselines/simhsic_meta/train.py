"""Train SimHSIC-ProtoNet or SimHSIC-FOMAML. Run on Colab, after the notebook's data cells:

    python baselines/simhsic_meta/train.py --method protonet --dataset IP --mode dev
    python baselines/simhsic_meta/train.py --method fomaml --dataset IP --mode dev

--mode  quick: 1 split x 20 episodes, dev: 3 x 1000, final: 10 x 5000, as in the FDFSL runs.
Results go to RUNS_DIR/simhsic-<method>_<settings>_<dataset>_k<k>_<mode>_ep<episodes>_log, in the
same format as the other baselines. Finished splits are skipped, so the same command continues a
stopped run. With --wandb, dev and final experiments get one W&B run each (see ../cpe/tracking.py).
README.md describes the design.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path += [str(HERE.parent / "simhsic"), str(HERE.parent / "cpe")]  # after this folder's own files
import authors  # noqa: E402
from tracking import LIVE, ExperimentRun  # noqa: E402

DATASETS = ("UP", "IP", "SA")
MODES = {"quick": (1, 20), "dev": (3, 1000), "final": (10, 5000)}  # splits, episodes


def positive(kind):
    def parse(text: str):
        value = kind(text)
        if not 0 < value < float("inf"):
            raise ValueError(text)
        return value
    return parse


def run_split(args, dataset: str, split: int, episodes: int, out: Path, tracker: ExperimentRun) -> None:
    command = [sys.executable, "-u", str(HERE / "meta_split.py"), "--method", args.method,
               "--dataset", dataset, "--split", str(split), "--k", str(args.k),
               "--episodes", str(episodes), "--outer-lr", str(args.outer_lr),
               "--inner-lr", str(args.inner_lr), "--inner-steps", str(args.inner_steps),
               "--out", str(out)]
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
                if line.startswith(("episode", dataset)):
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
    parser.add_argument("--method", choices=("protonet", "fomaml"), required=True)
    parser.add_argument("--dataset", choices=("ALL", *DATASETS), required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--k", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--outer-lr", type=positive(float), default=1e-3,
                        help="Adam learning rate of the meta-training updates, for both methods")
    parser.add_argument("--inner-lr", type=positive(float), default=0.01, help="fomaml only")
    parser.add_argument("--inner-steps", type=positive(int), default=5,
                        help="fomaml only: adaptation steps, in the episodes and on the target scene")
    parser.add_argument("--runs-dir", type=Path,
                        default=Path("/content/drive/MyDrive/Ag-Meta-HSI/FDFSL_baselines"))
    parser.add_argument("--wandb", default="", metavar="PROJECT",
                        help="W&B project; empty: no W&B. quick runs are never sent")
    args = parser.parse_args()
    args.runs_dir = args.runs_dir.resolve()
    if not args.runs_dir.parent.is_dir():
        parser.error(f"{args.runs_dir.parent} does not exist. Is Drive mounted?")

    authors.prepare()
    runs, episodes = MODES[args.mode]
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    name, settings = f"simhsic-{args.method}_olr{args.outer_lr:g}", {"outer_lr": args.outer_lr}
    if args.method == "fomaml":
        name += f"_ilr{args.inner_lr:g}x{args.inner_steps}"
        settings.update(inner_lr=args.inner_lr, inner_steps=args.inner_steps)
    title = {"protonet": "SimHSIC-ProtoNet", "fomaml": "SimHSIC-FOMAML"}[args.method]
    overview = {}
    for dataset in DATASETS if args.dataset == "ALL" else [args.dataset]:
        folder = args.runs_dir / f"{name}_{dataset.lower()}_k{args.k}_{args.mode}_ep{episodes}_log"
        folder.mkdir(parents=True, exist_ok=True)
        outs = [folder / f"split_{split:02d}" for split in range(runs)]
        tracker = ExperimentRun(
            "" if args.mode == "quick" else args.wandb, folder, f"SimHSIC-{dataset}",
            dict(method=title, **settings, dataset=dataset, mode=args.mode, k=args.k, runs=runs,
                 episodes=episodes, commit=commit, authors_commit=authors.COMMIT))
        try:
            for split, out in enumerate(outs):
                if (out / "DONE").exists():
                    print("skipped, already finished:", out)
                    tracker.split_skipped(split, out)
                    continue
                out.mkdir(exist_ok=True)
                print(f"\n===== {name} {dataset} {args.mode} split {split}", flush=True)
                run_split(args, dataset, split, episodes, out, tracker)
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
