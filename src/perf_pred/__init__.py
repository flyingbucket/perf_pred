"""perf_pred.

Import-time side effects, done before heavy libraries are imported:

* Cap BLAS/OpenMP pools.  ``import torch`` alone spawns one pool thread per
  core (64 on this host) before any code gets a chance to call
  ``torch.set_num_threads``; setting the environment first keeps the pool small
  from the start.  ``torch.set_num_threads`` in the run still wins for the
  configuration that asks for more.
* Cap the Polars thread pool: parsing the wide PerfCount CSV is the one large
  CPU job in the data path, and a few threads is enough for it.

Both are ``setdefault``, so an environment override still applies.
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("POLARS_MAX_THREADS", "4")
# Deterministic cuBLAS needs a workspace size fixed before the CUDA context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main() -> None:
    print("Hello from perf-pred!")
