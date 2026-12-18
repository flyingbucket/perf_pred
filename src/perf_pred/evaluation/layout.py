"""Locate stage-specific CSVs, including the original flat run layout."""

from filecmp import cmp
from pathlib import Path


def log_files(source: Path, kind: str) -> list[Path]:
    if source.is_file():
        return [source]
    nested = source / ("training" if kind == "history" else "evaluation") / kind
    for directory in (nested, source):
        shards = sorted(directory.glob(f"{kind}.*.csv"))
        if shards:
            return shards
        single = directory / f"{kind}.csv"
        if single.is_file():
            return [single]
    return []


def organize_run(run: Path) -> None:
    """Move only known legacy CSVs. An interrupted move can be resumed."""
    moves = []
    for name, directory in (
        ("history", "training/history"),
        ("metrics", "evaluation/metrics"),
    ):
        for path in [run / f"{name}.csv", *sorted(run.glob(f"{name}.*.csv"))]:
            if path.is_file():
                moves.append((path, run / directory / path.name))
    for name in ("metrics_summary.csv", "metrics_overview.csv"):
        if (run / name).is_file():
            moves.append((run / name, run / "evaluation" / name))
    for source, target in moves:
        if target.exists() and not cmp(source, target, shallow=False):
            raise FileExistsError(target)
    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            source.unlink()  # Already present and verified byte-for-byte.
        else:
            source.rename(target)
