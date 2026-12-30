"""Train FDFSL with a chosen CPE variant. Run on Colab, after the notebook's data cells:

    python baselines/cpe/train.py --cpe none --dataset IP --mode dev
    python baselines/cpe/train.py --cpe gaussian --sigma 1.5 --dataset IP --mode dev
    python baselines/cpe/train.py --cpe no_micd --dataset IP --mode dev
    python baselines/cpe/train.py --cpe original --shallow 25 --dataset IP --mode dev

--mode  quick: 1 split x 20 episodes, dev: 3 x 1000, final: 10 x 5000 (as in the notebook).
Results go to RUNS_DIR/fdfsl_cpe-<variant>_<dataset>_k<k>_<mode>_ep<episodes>_log, in the
same format as the original FDFSL runs. <variant> is original, none,
gaussian-s<sigma> or no_micd, followed by -shallow<percent> when --shallow is given.
Finished splits are skipped, so an interrupted run can be started again with the same command.
With --wandb, dev and final experiments get one W&B run each, for all splits together (see
tracking.py).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from mechanisms import DEFAULT_SIGMA, MODES, SHALLOW_PERCENTS, label, make_config
from source import REPO, build_source
from tracking import LIVE, ExperimentRun

HERE = Path(__file__).resolve().parent
TARGETS = {"UP": "PaviaU", "IP": "IndianPines", "SA": "Salinas"}
SETTINGS = {"quick": (1, 20), "dev": (3, 1000), "final": (10, 5000)}  # splits, episodes


def experiment_name(config: dict, dataset: str, k: int, mode: str) -> str:
    return f"fdfsl_cpe-{label(config)}_{dataset.lower()}_k{k}_{mode}_ep{SETTINGS[mode][1]}_log"


def run_split(source: str, config: dict, args, dataset: str, split: int, episodes: int, out: Path,
              tracker: ExperimentRun) -> None:
    env = dict(os.environ, FDFSL_SPLIT=str(split), FDFSL_EPISODES=str(episodes),
               FDFSL_OUT=str(out), FDFSL_CPE=json.dumps(config), MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(REPO), str(HERE), os.environ.get("PYTHONPATH", "")]))
    # FDFSL also writes to checkpoints/, classificationMap/, Results/ and *.npy in its working
    # folder. A temporary one keeps those writes away from the original's files.
    with tempfile.TemporaryDirectory(prefix="fdfsl_cpe_") as work:
        work = Path(work)
        (work / "Results").mkdir()
        (work / "datasets").symlink_to(REPO / "datasets", target_is_directory=True)
        (work / "FDFSL_cpe.py").write_text(source, encoding="utf-8")
        command = [sys.executable, "-u", "FDFSL_cpe.py", "-da", TARGETS[dataset], "-z", str(args.k)]
        tracker.split_started()
        with (open(out / "log.txt", "w", encoding="utf-8") as log,
              open(out / "live.jsonl", "w", encoding="utf-8") as live):
            process = subprocess.Popen(command, cwd=work, env=env, text=True, encoding="utf-8",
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
                    if line.startswith("episode") or "Accuracy:" in line:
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
    parser.add_argument("--cpe", choices=MODES, required=True)
    parser.add_argument("--sigma", type=float,
                        help=f"width of the gaussian in pixels (default {DEFAULT_SIGMA})")
    parser.add_argument("--shallow", type=int, choices=SHALLOW_PERCENTS,
                        help="percent of the shallow feature in the fusion, the rest is deep "
                             "(default: the authors' line, which is 50)")
    parser.add_argument("--dataset", choices=("ALL", *TARGETS), required=True)
    parser.add_argument("--mode", choices=SETTINGS, required=True)
    parser.add_argument("--k", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--runs-dir", type=Path,
                        default=Path("/content/drive/MyDrive/Ag-Meta-HSI/FDFSL_baselines"))
    parser.add_argument("--wandb", default="", metavar="PROJECT",
                        help="W&B project; empty: no W&B. quick runs are never sent")
    args = parser.parse_args()
    try:
        config = make_config(args.cpe, args.sigma, args.shallow)
    except ValueError as error:
        parser.error(str(error))
    name = label(config)
    args.runs_dir = args.runs_dir.resolve()  # the runs work in another folder
    if not args.runs_dir.parent.is_dir():
        parser.error(f"{args.runs_dir.parent} does not exist. Is Drive mounted?")

    runs, episodes = SETTINGS[args.mode]
    source = build_source(config)
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    overview = {}
    for dataset in TARGETS if args.dataset == "ALL" else [args.dataset]:
        folder = args.runs_dir / experiment_name(config, dataset, args.k, args.mode)
        folder.mkdir(parents=True, exist_ok=True)
        outs = [folder / f"split_{split:02d}" for split in range(runs)]
        tracker = ExperimentRun(
            "" if args.mode == "quick" else args.wandb, folder, f"FDFSL-{dataset}",
            dict(method="FDFSL", **config, dataset=dataset, mode=args.mode, k=args.k,
                 runs=runs, episodes=episodes, commit=commit))
        try:
            for split, out in enumerate(outs):
                if (out / "DONE").exists():
                    print("skipped, already finished:", out)
                    tracker.split_skipped(split, out)
                    continue
                out.mkdir(exist_ok=True)
                print(f"\n===== cpe={name} {dataset} {args.mode} split {split}", flush=True)
                run_split(source, config, args, dataset, split, episodes, out, tracker)
                (out / "DONE").write_text(commit)
                tracker.split_finished(split)

            table = pd.DataFrame([json.loads((out / "paper.json").read_text())["values"]
                                  for out in outs])
            table.to_csv(folder / "runs.csv", index=False)
            result = pd.DataFrame({"mean": table.mean(), "std": table.std()})
            result.to_csv(folder / "summary.csv")
            print(f"\n##### cpe={name} {dataset} {args.mode}")
            print(result.round(2).to_string())
            overview[dataset] = {
                m: f"{result.loc[m, 'mean']:.2f} ± {result.loc[m, 'std']:.2f}"
                for m in ("OA", "AA", "kappa", "train_s", "last_test_s")}
            tracker.complete(outs, table, result)
        finally:
            tracker.close()  # also after an error or when the cell is stopped

    overview = pd.DataFrame(overview).T
    overview.to_csv(args.runs_dir / f"fdfsl_cpe-{name}_{args.mode}_k{args.k}_{args.dataset}.csv")
    print("\n##### SUMMARY")
    print(overview.to_string())


if __name__ == "__main__":
    main()
