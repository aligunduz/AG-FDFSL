"""Compares the starting points at fixed epochs, split by split. Reads results, trains nothing:

    python baselines/simhsic_transfer/compare.py --runs-dir RUNS_DIR --mode final

RUNS_DIR is the folder of the queue, or the one given to train.py. Writes starts_<mode>_k<k>.csv
(OA of every split and epoch) and starts_<mode>_k<k>_differences.csv there.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

DRIVE = Path("/content/drive/MyDrive/Ag-Meta-HSI/FDFSL_baselines")
EPOCHS = (1, 5, 20, 50, 200)
STARTS = ("scratch", "pretrain", "protonet", "fomaml")
REFERENCE = "original SimHSIC"
PAIRS = [("pretrain", "scratch"), ("protonet", "scratch"), ("fomaml", "scratch"),
         ("protonet", "pretrain"), ("fomaml", "pretrain")]


def read(base: Path, name: str) -> dict[int, dict[int, float]]:
    """split -> epoch -> OA, of the finished splits of one experiment."""
    folders = [folder for depth in ("", "*/", "*/*/") for folder in sorted(base.glob(depth + name))]
    folders = [folder for folder in folders if any(folder.glob("split_*/DONE"))]
    if len(folders) > 1:
        print("Several runs found, using the first of", *folders, sep="\n    ")
    curves = {}
    for done in sorted(folders[0].glob("split_*/DONE")) if folders else []:
        history = json.loads((done.parent / "history.json").read_text())["history"]
        curves[int(done.parent.name[-2:])] = {record["episode"]: 100 * record["OA"] for record in history}
    return curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=DRIVE)
    parser.add_argument("--reference-dir", type=Path, default=DRIVE, help="where to look for original SimHSIC")
    parser.add_argument("--mode", choices=("quick", "dev", "final"), required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    rows = []
    for dataset in ("UP", "IP", "SA"):
        ending = f"{dataset.lower()}_k{args.k}_{args.mode}_ep*_log"
        found = {REFERENCE: read(args.reference_dir, f"simhsic_d256_{ending}")}
        found.update({start: read(args.runs_dir, f"simhsic128-{start}_*{ending}") for start in STARTS})
        rows += [{"dataset": dataset, "start": start, "split": split, "epoch": epoch, "OA": curve[epoch]}
                 for start, curves in found.items() for split, curve in curves.items()
                 for epoch in EPOCHS if epoch in curve]
    if not rows:
        raise SystemExit(f"No finished {args.mode} split in {args.runs_dir}")
    table = pd.DataFrame(rows)
    table.to_csv(args.runs_dir / f"starts_{args.mode}_k{args.k}.csv", index=False)

    lines = []
    for (dataset, start), part in table.groupby(["dataset", "start"], sort=False):
        line = {"dataset": dataset, "start": start, "splits": part["split"].nunique()}
        for epoch, values in part.groupby("epoch")["OA"]:
            line[f"epoch {epoch}"] = f"{values.mean():.2f}" + (f" ± {values.std():.2f}" if len(values) > 1 else "")
        lines.append(line)
    print("##### Test OA by target epoch, mean ± std over splits")
    print(pd.DataFrame(lines).fillna("").to_string(index=False))

    differences = []
    wide = table.pivot_table(index=["dataset", "split"], columns=["start", "epoch"], values="OA")
    for dataset in table["dataset"].unique():
        for first, second in PAIRS:
            for epoch in EPOCHS:
                if (first, epoch) not in wide.columns or (second, epoch) not in wide.columns:
                    continue
                gap = (wide.loc[dataset][(first, epoch)] - wide.loc[dataset][(second, epoch)]).dropna()
                if gap.empty:
                    continue
                # With fewer than 6 splits the test cannot reach p < 0.05.
                p = wilcoxon(gap).pvalue if len(gap) >= 6 and (gap != 0).any() else float("nan")
                differences.append({"dataset": dataset, "comparison": f"{first} - {second}", "epoch": epoch,
                                    "mean": gap.mean(), "min": gap.min(), "max": gap.max(),
                                    "better": f"{(gap > 0).sum()}/{len(gap)}", "wilcoxon_p": p})
    if differences:
        differences = pd.DataFrame(differences)
        differences.to_csv(args.runs_dir / f"starts_{args.mode}_k{args.k}_differences.csv", index=False)
        print("\n##### OA difference on the same split (positive: the first is better)")
        print(differences.round(3).to_string(index=False, na_rep="-"))
    if args.mode != "final":
        print("\nUse the final splits for conclusions, not these.")


if __name__ == "__main__":
    main()
