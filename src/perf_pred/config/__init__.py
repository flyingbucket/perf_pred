"""Run configuration, experiment layout and auto-detected run state.

The package split keeps each concern small:

``config.data``     ``[data]`` block for ``perf_pred.data.load_data``
``config.loader``   TOML run config parsing and dataclass building
``config.session``  git state, run directories and snapshots

Importing from ``perf_pred.config`` stays the public surface; the submodules
exist so a pipeline can depend on one block without the rest.
"""

from perf_pred.config.data import (
    DEFAULT_BINS,
    DEFAULT_CHANNELS,
    DATA_KEYS,
    DataCfg,
    load_data_cfg,
    parse_data_cfg,
)
from perf_pred.config.loader import (
    META_KEYS,
    LoadedConfig,
    build_cfg,
    load_experiment,
    load_run_config,
    validate_run_meta,
)
from perf_pred.config.pairing import (
    PAIRING_KEYS,
    load_pairing_cfg,
    parse_pairing_cfg,
)
from perf_pred.config.report import HISTORY_FIELDS, METRIC_FIELDS, Reporter
from perf_pred.config.run_cfg import RunCfg
from perf_pred.pairing.spec import PairingCfg
from perf_pred.config.session import (
    default_stamp,
    file_sha256,
    git_state,
    main,
    run_dir,
    write_config_snapshot,
    write_run_meta,
)

__all__ = [
    "DEFAULT_BINS",
    "DEFAULT_CHANNELS",
    "DATA_KEYS",
    "META_KEYS",
    "PAIRING_KEYS",
    "DataCfg",
    "HISTORY_FIELDS",
    "LoadedConfig",
    "METRIC_FIELDS",
    "PairingCfg",
    "Reporter",
    "RunCfg",
    "build_cfg",
    "default_stamp",
    "file_sha256",
    "git_state",
    "load_data_cfg",
    "load_experiment",
    "load_pairing_cfg",
    "load_run_config",
    "main",
    "parse_data_cfg",
    "parse_pairing_cfg",
    "run_dir",
    "validate_run_meta",
    "write_config_snapshot",
    "write_run_meta",
]
