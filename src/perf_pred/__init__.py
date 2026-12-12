"""perf_pred.

Import-time side effect, and the only one in the package: cap the Polars thread
pool before Polars is imported anywhere.  Parsing the wide PerfCount CSV is the
one large CPU job in the data path; on a 64-core host Polars would otherwise
claim every core for it.  Set ``POLARS_MAX_THREADS`` in the environment to
override the default.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")


def main() -> None:
    print("Hello from perf-pred!")
