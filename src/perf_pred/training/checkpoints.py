"""Retain the first finite validation minimum per criterion within a fit phase."""

import csv
import math
from pathlib import Path

import torch


class ValidationCheckpoints:
    def __init__(self, directory: Path):
        self.directory = directory
        self.best: dict[str, tuple[float, int]] = {}

    def path(self, metric: str) -> Path:
        return self.directory / f"epoch-{self.best[metric][1]}.pt"

    def update(self, epoch: int, scores: dict[str, float], model, aux) -> list[str]:
        improved = [
            key
            for key, value in scores.items()
            if math.isfinite(value)
            and (key not in self.best or value < self.best[key][0])
        ]
        if not improved:
            return []
        self.directory.mkdir(parents=True, exist_ok=True)
        previous = {self.path(key) for key in self.best}
        checkpoint = self.directory / f"epoch-{epoch}.pt"
        pending = checkpoint.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "aux": aux.state_dict() if aux is not None else None,
                "epoch_1based": epoch,
            },
            pending,
        )
        pending.replace(checkpoint)
        self.best.update({key: (scores[key], epoch) for key in improved})
        manifest = self.directory / "minima.csv"
        pending = manifest.with_suffix(".tmp")
        with pending.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("metric", "value", "epoch_1based", "checkpoint"))
            for key, (value, best_epoch) in self.best.items():
                writer.writerow((key, value, best_epoch, self.path(key).name))
        pending.replace(manifest)
        for obsolete in previous - {self.path(key) for key in self.best}:
            obsolete.unlink()
        return improved


def restore(path: Path, model, aux) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if aux is not None:
        aux.load_state_dict(state["aux"])
