"""SimHSIC's target training from one of four starting points. Run on Colab, after the data cells:

    python baselines/simhsic_transfer/train.py --start pretrain --dataset IP --mode dev

--mode  quick: 1 split, 20 source updates, 2 target epochs; dev: 3, 1000, 200; final: 10, 5000, 200.
Results go to RUNS_DIR/simhsic128-<start>_<settings>_<dataset>_k<k>_<mode>_ep<epochs>_log, in the same
format as the other baselines. Finished splits are skipped, so the same command continues a stopped
run. With --wandb, dev and final experiments get one W&B run each (see ../cpe/tracking.py).
README.md describes the design; compare.py compares the starts.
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

STARTS = ("scratch", "pretrain", "protonet", "fomaml")  # as in starts.py, which needs torch
DATASETS = ("UP", "IP", "SA")
MODES = {"quick": (1, 20, 2), "dev": (3, 1000, 200), "final": (10, 5000, 200)}  # splits, updates, epochs
DRIVE = Path("/content/drive/MyDrive/Ag-Meta-HSI/FDFSL_baselines")
META_CODE = [f"baselines/simhsic_meta/{name}.py" for name in ("backbone", "episodes", "meta_split", "methods")]
META_CODE += [f"baselines/simhsic/{name}.py" for name in ("authors", "run_split", "scenes")]


def run(command: list[str], out: Path, shown: tuple[str, ...], on_live=None) -> None:
    """Run a stage: log.txt gets its output, live.jsonl its live values."""
    with (open(out / "log.txt", "w", encoding="utf-8") as log,
          open(out / "live.jsonl", "w", encoding="utf-8") as live):
        process = subprocess.Popen([sys.executable, "-u", *command], text=True, encoding="utf-8",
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
                        if on_live:
                            on_live(record)
                        continue
                log.write(line)
                if line.startswith(shown):
                    print(line.rstrip(), flush=True)
        except BaseException:
            process.kill()
            raise
    if process.wait() != 0:
        print((out / "log.txt").read_text(encoding="utf-8")[-3000:])
        raise SystemExit(f"{command[0]} failed; full log: {out / 'log.txt'}")


def finished_meta_run(args, dataset: str, split: int, updates: int) -> Path | None:
    """This split's folder of a ../simhsic_meta run with the same settings and unchanged code."""
    settings = f"olr{args.outer_lr:g}"
    if args.start == "fomaml":
        settings += f"_ilr{args.inner_lr:g}x{args.inner_steps}"
    name = f"simhsic-{args.start}_{settings}_{dataset.lower()}_k{args.k}_{args.mode}_ep{updates}_log"
    for depth in ("", "*/*/"):  # a run started alone, or one from a queue
        for done in sorted(args.meta_dir.glob(f"{depth}{name}/split_{split:02d}/DONE")):
            unchanged = subprocess.run(
                ["git", "-C", str(REPO), "diff", "--quiet", done.read_text().strip(), "HEAD", "--", *META_CODE],
                stderr=subprocess.DEVNULL).returncode == 0
            if unchanged and all((done.parent / file).exists() for file in ("final_checkpoint.pt", "paper.json")):
                return done.parent
    return None


def source_stage(args, dataset: str, split: int, updates: int, out: Path) -> Path | None:
    """The folder with the start's final_checkpoint.pt and paper.json. None for scratch."""
    if args.start == "scratch":
        return None
    if args.start != "pretrain" and (found := finished_meta_run(args, dataset, split, updates)):
        print("start reused from", found, flush=True)
        return found
    source = out / "source"
    if (source / "DONE").exists():
        return source
    source.mkdir(exist_ok=True)
    common = ["--dataset", dataset, "--split", str(split), "--out", str(source)]
    if args.start == "pretrain":
        run([str(HERE / "pretrain.py"), *common, "--updates", str(updates), "--lr", str(args.outer_lr)],
            source, ("source",))
    else:
        run([str(HERE.parent / "simhsic_meta" / "meta_split.py"), *common, "--method", args.start,
             "--k", str(args.k), "--episodes", str(updates), "--outer-lr", str(args.outer_lr),
             "--inner-lr", str(args.inner_lr), "--inner-steps", str(args.inner_steps)],
            source, ("episode",))
    (source / "DONE").touch()
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", choices=STARTS, required=True)
    parser.add_argument("--dataset", choices=("ALL", *DATASETS), required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--k", type=int, choices=range(2, 6), default=5,
                        help="labelled samples per class; the augmentation mixes two, so 1 is not possible")
    parser.add_argument("--outer-lr", type=float, default=1e-3,
                        help="Adam learning rate of the source stage (all starts but scratch)")
    parser.add_argument("--inner-lr", type=float, default=0.01, help="fomaml only")
    parser.add_argument("--inner-steps", type=int, default=5, help="fomaml only")
    parser.add_argument("--runs-dir", type=Path, default=DRIVE)
    parser.add_argument("--meta-dir", type=Path, default=DRIVE,
                        help="where to look for finished ../simhsic_meta runs")
    parser.add_argument("--wandb", default="", metavar="PROJECT",
                        help="W&B project; empty: no W&B. quick runs are never sent")
    args = parser.parse_args()
    args.runs_dir = args.runs_dir.resolve()
    if not args.runs_dir.parent.is_dir():
        parser.error(f"{args.runs_dir.parent} does not exist. Is Drive mounted?")

    authors.prepare()
    runs, updates, epochs = MODES[args.mode]
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    name, settings = f"simhsic128-{args.start}", {"start": args.start}
    if args.start != "scratch":
        name += f"_olr{args.outer_lr:g}"
        settings.update(outer_lr=args.outer_lr, source_updates=updates)
    if args.start == "fomaml":
        name += f"_ilr{args.inner_lr:g}x{args.inner_steps}"
        settings.update(inner_lr=args.inner_lr, inner_steps=args.inner_steps)
    overview = {}
    for dataset in DATASETS if args.dataset == "ALL" else [args.dataset]:
        folder = args.runs_dir / f"{name}_{dataset.lower()}_k{args.k}_{args.mode}_ep{epochs}_log"
        folder.mkdir(parents=True, exist_ok=True)
        outs = [folder / f"split_{split:02d}" for split in range(runs)]
        tracker = ExperimentRun(
            "" if args.mode == "quick" else args.wandb, folder, f"SimHSIC-{dataset}",
            dict(method="SimHSIC-128", **settings, dataset=dataset, mode=args.mode, k=args.k, runs=runs,
                 episodes=epochs, commit=commit, authors_commit=authors.COMMIT))
        try:
            for split, out in enumerate(outs):
                if (out / "DONE").exists():
                    print("skipped, already finished:", out)
                    tracker.split_skipped(split, out)
                    continue
                out.mkdir(exist_ok=True)
                print(f"\n===== {name} {dataset} {args.mode} split {split}", flush=True)
                source = source_stage(args, dataset, split, updates, out)
                command = [str(HERE / "target_split.py"), "--start", args.start, "--dataset", dataset,
                           "--split", str(split), "--k", str(args.k), "--epochs", str(epochs), "--out", str(out)]
                if source is not None:
                    command += ["--source", str(source)]
                tracker.split_started()
                run(command, out, ("epoch", dataset), lambda record: tracker.live(split, record))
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
                for m in ("OA", "AA", "kappa", "source_train_s", "train_s", "last_test_s")}
            tracker.complete(outs, table, result)
        finally:
            tracker.close()  # also after an error or when the cell is stopped

    overview = pd.DataFrame(overview).T
    overview.to_csv(args.runs_dir / f"{name}_{args.mode}_k{args.k}_{args.dataset}.csv")
    print("\n##### SUMMARY")
    print(overview.to_string())


if __name__ == "__main__":
    main()
