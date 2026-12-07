"""perf_pred data DAG.

Every stage is a one-directional edge.  Schema objects live in ``schemas`` and
contain no IO; conversion modules depend only on schemas and their upstream
stage.  See ``docs/data_flow.jpg`` for the rendered graph.

Big-program branch::

    processed/<machine>/<bench>_<size>.parquet
        --prep.build_manifest--> Manifest
        --dataset.pairs_from_manifest(progress.progress_from_parquet)--> list[Pair]
        --dataset.split_by_benchmark--> train/val/test Pair
        --dataset.model_input / pair_mask / cond_stats--> numpy tensors

Micro / probe branch::

    processed/<machine>/<family>_cfgNNN_r_micro.parquet
        --micro_adapter.build_micro_npz(progress.progress_from_parquet)--> npz
    raw/<machine>/hybrid_microbench/**/composition.json
        --micro_adapter.extract_compositions--> data/demo/hybrid_composition
    processed/<machine>/hybrid_cfgNNN_r_micro.parquet + composition
        --micro_adapter.build_hybrid_npz--> npz
    npz --corpus.load_corpus--> dict[bench, ProgressSeries]
        --corpus.load_pairs_corpus--> list[SeriesPair]
        --corpus.load_probe_bank--> ProbeBank

Static / signature branch::

    data/machines/<machine>/static.toml
        --features.vector--> (20,)
        --features.cond_vector--> (40,)
    ProgressSeries --features.signature--> (16,)
    probe_library.build_library--> data/demo/probe_library.json
"""

from __future__ import annotations

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.data.layout import DEFAULT_LAYOUT, DataLayout
from perf_pred.data.schemas import (
    Manifest,
    ManifestEntry,
    Pair,
    ProbeBank,
    ProbeLibraryDoc,
    ProbeSpec,
    ProgressSeries,
    SeriesPair,
    SignatureStats,
)

__all__ = [
    "CHANNELS",
    "TARGET_CHANNELS",
    "DEFAULT_LAYOUT",
    "DataLayout",
    "Manifest",
    "ManifestEntry",
    "Pair",
    "ProbeBank",
    "ProbeLibraryDoc",
    "ProbeSpec",
    "ProgressSeries",
    "SeriesPair",
    "SignatureStats",
]
