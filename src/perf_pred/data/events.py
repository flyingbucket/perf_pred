"""Event-name normalization shared by prep and progress reparameterization."""

from __future__ import annotations

import re

import polars as pl


def norm_event(e: str) -> str:
    """Normalize vendor PMU prefixes so both machines share event names."""
    e = re.sub(r"^cpu_core/", "", e)
    return re.sub(r"/u$", ":u", e)


def norm_expr() -> pl.Expr:
    return (
        pl.col("event")
        .str.replace(r"^cpu_core/", "", literal=False)
        .str.replace(r"/u$", ":u", literal=False)
    )
