"""One W&B run per experiment (CPE mode + dataset + quick/dev/final), covering all its splits.

    train/*, test/*   live values; train/iteration keeps counting from one split to the next
    average/*         the same curves averaged over the splits, against average/episode
    splits, *_mean, *_std   the results table and its summary, as in runs.csv and summary.csv

wandb.json in the experiment folder keeps the run's id, so an interrupted experiment goes on
in the same run. A W&B problem never stops training: it is reported and W&B is switched off.
"""

import functools
import json
import re
import time
import uuid
from pathlib import Path

LIVE = "@live "  # the split process prints its live values on lines that start with this
OLD_LINE = re.compile(r"episode\s*(\d+):\s+domain loss:\s*(\S+), fsl loss:\s*(\S+), "
                      r"acc\s*(\S+), loss:\s*(\S+)")


def load_curve(out: Path) -> list[dict]:
    """The live values of a finished split."""
    if (out / "live.jsonl").exists():
        return [json.loads(line) for line in (out / "live.jsonl").read_text().splitlines()]
    # Splits finished before live.jsonl existed: every 100 episodes from log.txt.
    records, previous = [], 0.0
    for match in OLD_LINE.finditer((out / "log.txt").read_text(encoding="utf-8")):
        episode = int(match[1])
        domain, fsl, accuracy, loss = map(float, match.groups()[1:])
        hits = accuracy * episode  # the log has the accuracy since episode 1
        records.append({"episode": episode, "train/loss": loss, "train/fsl_loss": fsl,
                        "train/domain_loss": domain, "train/accuracy": (hits - previous) / 100})
        previous = hits
    for test in json.loads((out / "history.json").read_text())["history"]:
        records.append({"episode": test["episode"],
                        **{f"test/{m}": 100 * test[m] for m in ("OA", "AA", "kappa")}})
    return sorted(records, key=lambda record: record["episode"])


def average_curves(curves: list[list[dict]]) -> list[dict]:
    """Mean over splits, at the episodes that every split has."""
    splits = []
    for curve in curves:
        episodes = {}
        for record in curve:
            episodes.setdefault(record["episode"], {}).update(record)
        splits.append(episodes)
    rows = []
    for episode in sorted(set.intersection(*(set(split) for split in splits))):
        points = [split[episode] for split in splits]
        names = [n for n in points[0] if n != "episode" and all(n in p for p in points)]
        rows.append({"average/episode": episode,
                     **{"average/" + n.replace("/", "_"): sum(p[n] for p in points) / len(points)
                        for n in names}})
    return rows


def _safe(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if self.run is None:
            return
        try:
            method(self, *args, **kwargs)
        except Exception as error:
            print("W&B is off for the rest of this experiment, training goes on:", error, flush=True)
            self.close()
    return wrapper


class ExperimentRun:
    def __init__(self, project: str, folder: Path, group: str, config: dict) -> None:
        """An empty project means no W&B."""
        self.run = None
        self.file = folder / "wandb.json"
        self.runs, self.episodes = config["runs"], config["episodes"]
        self.start = None
        if not project:
            return
        self.state = {"id": uuid.uuid4().hex[:8], "logged_splits": [], "complete": False}
        try:
            if self.file.exists():
                self.state = json.loads(self.file.read_text())
            if self.state["complete"]:
                print("Already in W&B:", folder.name)
                return
            import wandb
            self.wandb = wandb
            self.run = wandb.init(project=project, id=self.state["id"], resume="allow",
                                  name=folder.name, group=group)
            self.run.config.update(config, allow_val_change=True)
            for prefix, step in (("train", "train/iteration"), ("test", "train/iteration"),
                                 ("average", "average/episode")):
                self.run.define_metric(step)
                self.run.define_metric(f"{prefix}/*", step_metric=step)
            self._save()
        except Exception as error:
            print("W&B could not start, training goes on without it:", error, flush=True)
            self.close()

    def _save(self) -> None:
        self.file.write_text(json.dumps(self.state))

    def _log(self, split: int, record: dict, **extra) -> None:
        values = {name: value for name, value in record.items() if name != "episode"}
        iteration = split * self.episodes + record["episode"]
        self.run.log({"train/iteration": iteration, "train/split": split, **values, **extra})

    def split_started(self) -> None:
        self.start = None

    @_safe
    def live(self, split: int, record: dict) -> None:
        if "train/loss" not in record:
            self._log(split, record)
            return
        total = self.runs * self.episodes
        done, now = split * self.episodes + record["episode"], time.time()
        extra = {"train/progress_percent": 100 * done / total}
        if self.start is None:
            self.start = (done, now)
        else:
            seconds = (now - self.start[1]) / (done - self.start[0])
            extra["train/eta_minutes"] = seconds * (total - done) / 60  # all remaining splits
        self._log(split, record, **extra)

    @_safe
    def split_finished(self, split: int) -> None:
        self.state["logged_splits"].append(split)
        self._save()

    @_safe
    def split_skipped(self, split: int, out: Path) -> None:
        """A split finished earlier: send its saved curve, unless this run already has it."""
        if split in self.state["logged_splits"]:
            return
        for record in load_curve(out):
            self._log(split, record)
        self.split_finished(split)

    @_safe
    def complete(self, outs: list[Path], table, result) -> None:
        for row in average_curves([load_curve(out) for out in outs]):
            self.run.log(row)
        self.run.log({"splits": self.wandb.Table(dataframe=table)})
        for name, row in result.iterrows():
            self.run.summary[f"{name}_mean"] = float(row["mean"])
            self.run.summary[f"{name}_std"] = float(row["std"])
        self.run.finish()
        self.run = None
        self.state["complete"] = True
        self._save()

    def close(self) -> None:
        """Close a run that did not complete. Does nothing after complete()."""
        run, self.run = self.run, None
        if run is not None:
            try:
                run.finish(exit_code=1)
            except Exception as error:
                print("W&B run could not be closed:", error, flush=True)
