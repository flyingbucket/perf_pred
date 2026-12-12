"""Decode a PerfCount CSV into an equal-instruction ``ProgressSeries``.

A PerfCount CSV has one row per 10M-instruction block plus one short final row.
Rows are atomic: a bin boundary inside a row moves to the next row boundary, so
the short tail always joins the last bin.  ``rates`` is events per retired
instruction, never per second.

This is the only module that interprets CSV numerics.  ``decode`` reads the
requested columns and delegates to ``decode_frame``, which Task 11 also reuses
on in-memory frames from the raw noise-floor runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.data.channels import INSTRUCTIONS_COLUMN
from perf_pred.data.schemas import ProgressSeries


class ShortSeries(Exception):
    """The series cannot fill ``T`` instruction bins.

    Raised when the total instruction count is below ``T`` or when any bin ends
    up with zero instructions, so no rate can be divided by it.
    """


def bin_edges(instructions: np.ndarray, T: int) -> np.ndarray:
    """Return the ``T + 1`` row indices that cut ``instructions`` into T bins.

    ``edges[0]`` is 0 and ``edges[T]`` is the number of rows.  Cuts are made on
    the cumulative instruction count with ``side="right"``: a cut exactly on a
    row total keeps that row in the earlier bin, so an exact multiple never
    produces an empty bin.
    """
    cumulative = np.cumsum(np.asarray(instructions, dtype=np.float64))
    n = cumulative.size
    total = float(cumulative[-1]) if n else 0.0
    cuts = np.arange(1, T, dtype=np.float64) * total / T
    edges = np.empty(T + 1, dtype=np.intp)
    edges[0] = 0
    edges[T] = n
    edges[1:T] = np.searchsorted(cumulative, cuts, side="right")
    return edges


def bin_rates(
    counts: np.ndarray, instructions: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Return ``(C, T)`` float32 rates: summed counts over summed instructions.

    Every bin must contain at least one instruction; an empty bin means the
    series is too short and raises ``ShortSeries``.
    """
    counts = np.asarray(counts, dtype=np.float64)
    instructions = np.asarray(instructions, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.intp)

    cumulative_counts = np.concatenate(
        [np.zeros(counts.shape[:-1] + (1,)), np.cumsum(counts, axis=-1)], axis=-1
    )
    cumulative_instructions = np.concatenate([[0.0], np.cumsum(instructions)])
    instructions_per_bin = (
        cumulative_instructions[edges[1:]] - cumulative_instructions[edges[:-1]]
    )

    empty = np.flatnonzero(instructions_per_bin <= 0)
    if empty.size:
        raise ShortSeries(
            f"{empty.size} bin(s) have no instructions (first: {int(empty[0])})"
        )

    counts_per_bin = (
        cumulative_counts[..., edges[1:]] - cumulative_counts[..., edges[:-1]]
    )
    return (counts_per_bin / instructions_per_bin).astype(np.float32)


def _missing_columns(columns: Sequence[str], headers: dict[str, str]) -> list[str]:
    """Canonical names whose CSV header, or ``instructions``, is absent."""
    present = set(columns)
    missing = [event for event, header in headers.items() if header not in present]
    if INSTRUCTIONS_COLUMN not in present:
        missing.append(INSTRUCTIONS_COLUMN)
    return missing


def _require_columns(
    columns: Sequence[str], headers: dict[str, str], source: str
) -> None:
    missing = _missing_columns(columns, headers)
    if missing:
        raise KeyError(
            f"{source}: missing column(s) for {missing}; "
            f"present columns: {sorted(columns)}"
        )


def decode(path: Path, headers: dict[str, str], T: int) -> ProgressSeries:
    """Decode one PerfCount CSV into a ``(len(headers), T)`` series.

    ``headers`` maps canonical event names to this machine's CSV headers; its
    order becomes the channel row order.  Only the requested columns are read.
    """
    needed = list(dict.fromkeys([INSTRUCTIONS_COLUMN, *headers.values()]))
    try:
        df = pl.read_csv(path, columns=needed)
    except pl.exceptions.ColumnNotFoundError:
        present = pl.read_csv(path, n_rows=0).columns
        _require_columns(present, headers, source=str(path))
        raise

    try:
        return decode_frame(df, headers, T)
    except ShortSeries as exc:
        raise ShortSeries(f"{path}: {exc}") from None


def decode_frame(
    df: pl.DataFrame, headers: dict[str, str], T: int
) -> ProgressSeries:
    """Decode an in-memory wide frame with the same binning as ``decode``."""
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    _require_columns(df.columns, headers, source="frame")

    instructions = df[INSTRUCTIONS_COLUMN].to_numpy().astype(np.float64)
    edges = bin_edges(instructions, T)
    if headers:
        counts = np.vstack(
            [df[header].to_numpy() for header in headers.values()]
        )
    else:
        counts = np.empty((0, instructions.size))

    try:
        rates = bin_rates(counts, instructions, edges)
    except ShortSeries as exc:
        raise ShortSeries(f"{exc} (T={T})") from None
    return ProgressSeries(rates=rates)
