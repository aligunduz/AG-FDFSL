"""Train FDFSL with a chosen CPE mode. Run on Colab, after the notebook's data cells:

    python baselines/cpe/train.py --cpe none --dataset IP --mode dev

--mode  quick: 1 split x 20 episodes, dev: 3 x 1000, final: 10 x 5000 (as in the notebook).
Results go to RUNS_DIR/fdfsl_cpe-<cpe>_<dataset>_k<k>_<mode>_ep<episodes>_log, in the same
format as the original FDFSL runs. Finished splits are skipped, so an interrupted run can
be started again with the same command.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from mechanisms import MODES
from source import REPO, build_source

HERE = Path(__file__).resolve().parent
TARGETS = {"UP": "PaviaU", "IP": "IndianPines", "SA": "Salinas"}
SETTINGS = {"quick": (1, 20), "dev": (3, 1000), "final": (10, 5000)}  # splits, episodes


def run_split(source: str, args, dataset: str, split: int, episodes: int, out: Path) -> None:
    env = dict(os.environ, FDFSL_SPLIT=str(split), FDFSL_EPISODES=str(episodes),
               FDFSL_OUT=str(out), FDFSL_CPE=args.cpe, FDFSL_WANDB=args.wandb, MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(REPO), str(HERE), os.environ.get("PYTHONPATH", "")]))
    # FDFSL also writes to checkpoints/, classificationMap/, Results/ and *.npy in its working
    # folder. A temporary one keeps those writes away from the original's files.
    with tempfile.TemporaryDirectory(prefix="fdfsl_cpe_") as work:
        work = Path(work)
        (work / "Results").mkdir()
        (work / "datasets").symlink_to(REPO / "datasets", target_is_directory=True)
        (work / "FDFSL_cpe.py").write_text(source, encoding="utf-8")
        command = [sys.executable, "-u", "FDFSL_cpe.py", "-da", TARGETS[dataset], "-z", str(args.k)]
        with open(out / "log.txt", "w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=work, env=env, text=True, encoding="utf-8",
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                for line in process.stdout:
                    log.write(line)
                    if line.startswith("episode") or "Accuracy:" in line:
                        print(line.rstrip(), flush=True)
            except BaseException:
                process.kill()
                raise
        if process.wait() != 0:
            print((out / "log.txt").read_text(encoding="utf-8")[-3000:])
            raise SystemExit(f"{dataset} split {split} failed; full log: {out / 'log.txt'}")


def send_summary(args, dataset: str, folder: Path, runs: int, episodes: int, commit: str,
                 table: pd.DataFrame, result: pd.DataFrame) -> None:
    sent = folder / f"WANDB_{runs}"  # do not send the same result twice
    if not args.wandb or args.mode == "quick" or sent.exists():
        return
    try:
        import wandb
        with wandb.init(project=args.wandb, name=folder.name, group=f"FDFSL-{dataset}",
                        config=dict(dataset=dataset, mode=args.mode, k=args.k, runs=runs,
                                    episodes=episodes, commit=commit, cpe=args.cpe)) as run:
            run.log({"splits": wandb.Table(dataframe=table)})
            for name, row in result.iterrows():
                run.summary[f"{name}_mean"] = float(row["mean"])
                run.summary[f"{name}_std"] = float(row["std"])
        sent.touch()
    except Exception as error:
        print("Could not send to W&B; the results are in", folder, "|", error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpe", choices=MODES, required=True)
    parser.add_argument("--dataset", choices=("ALL", *TARGETS), required=True)
    parser.add_argument("--mode", choices=SETTINGS, required=True)
    parser.add_argument("--k", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--runs-dir", type=Path,
                        default=Path("/content/drive/MyDrive/Ag-Meta-HSI/FDFSL_baselines"))
    parser.add_argument("--wandb", default="", metavar="PROJECT", help="empty: no W&B")
    args = parser.parse_args()
    args.runs_dir = args.runs_dir.resolve()  # the runs work in another folder
    if not args.runs_dir.parent.is_dir():
        parser.error(f"{args.runs_dir.parent} does not exist. Is Drive mounted?")

    runs, episodes = SETTINGS[args.mode]
    source = build_source(args.cpe)
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    overview = {}
    for dataset in TARGETS if args.dataset == "ALL" else [args.dataset]:
        folder = args.runs_dir / (f"fdfsl_cpe-{args.cpe}_{dataset.lower()}_k{args.k}"
                                  f"_{args.mode}_ep{episodes}_log")
        for split in range(runs):
            out = folder / f"split_{split:02d}"
            if (out / "DONE").exists():
                print("skipped, already finished:", out)
                continue
            out.mkdir(parents=True, exist_ok=True)
            print(f"\n===== cpe={args.cpe} {dataset} {args.mode} split {split}", flush=True)
            run_split(source, args, dataset, split, episodes, out)
            (out / "DONE").write_text(commit)

        table = pd.DataFrame([
            json.loads((folder / f"split_{i:02d}" / "paper.json").read_text())["values"]
            for i in range(runs)])
        table.to_csv(folder / "runs.csv", index=False)
        result = pd.DataFrame({"mean": table.mean(), "std": table.std()})
        result.to_csv(folder / "summary.csv")
        print(f"\n##### cpe={args.cpe} {dataset} {args.mode}")
        print(result.round(2).to_string())
        overview[dataset] = {
            m: f"{result.loc[m, 'mean']:.2f} ± {result.loc[m, 'std']:.2f}"
            for m in ("OA", "AA", "kappa", "train_s", "last_test_s")}
        send_summary(args, dataset, folder, runs, episodes, commit, table, result)

    overview = pd.DataFrame(overview).T
    overview.to_csv(args.runs_dir / f"fdfsl_cpe-{args.cpe}_{args.mode}_k{args.k}_{args.dataset}.csv")
    print("\n##### SUMMARY")
    print(overview.to_string())


if __name__ == "__main__":
    main()
