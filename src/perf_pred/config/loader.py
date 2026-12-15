"""TOML run config: reserved metadata keys, parsing and dataclass building."""

from __future__ import annotations

import re
import tomllib
import types
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from perf_pred.config.data import DataCfg, parse_data_cfg
from perf_pred.config.pairing import parse_pairing_cfg
from perf_pred.pairing.spec import PairingCfg

META_KEYS = ("model", "pipeline", "slug", "description")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _check_name(kind: str, value: str) -> None:
    if not _NAME_RE.match(value):
        raise ValueError(f"{kind} must match {_NAME_RE.pattern!r}, got {value!r}")


def validate_run_meta(meta: dict[str, Any]) -> str:
    """Reject an unknown model/pipeline pair and resolve the default pipeline.

    Returns the concrete pipeline name and writes it back to ``meta`` so a
    loaded config always states both choices.  Imports are local: the config
    module stays importable without torch for pure path utilities.
    """
    from perf_pred.models.registry import get_model
    from perf_pred.training.pipelines import get_pipeline

    model = str(meta["model"])
    spec = get_model(model)
    pipeline = str(meta.get("pipeline") or spec.default_pipeline)
    get_pipeline(pipeline)
    if pipeline not in spec.allowed_pipelines:
        raise ValueError(
            f"model {model!r} does not support pipeline {pipeline!r}; "
            f"allowed: {sorted(spec.allowed_pipelines)}"
        )
    meta["pipeline"] = pipeline
    return pipeline


def load_run_config(
    path: Path | str, *, validate: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse a TOML run config into ``(meta, params)``.

    With ``validate`` (the default) the model and pipeline names are checked
    against the registries here, before any data is loaded.  A ``[data]``
    table is validated too, but is not returned: the pipeline phase switches
    to ``LoadedConfig`` carrying it separately.
    """
    path = Path(path)
    doc = tomllib.loads(path.read_text())
    meta = {k: doc.pop(k) for k in META_KEYS if k in doc}
    missing = [k for k in ("model", "slug") if not meta.get(k)]
    if missing:
        raise ValueError(f"{path}: missing required key(s) {missing}")
    _check_name("model", str(meta["model"]))
    _check_name("slug", str(meta["slug"]))
    parse_data_cfg(doc.pop("data", None))
    parse_pairing_cfg(doc.pop("pairing", None))
    doc.pop("pipelines", None)
    if set(doc) == {"params"}:
        doc = doc["params"]
    if validate:
        validate_run_meta(meta)
    return meta, doc


@dataclass
class LoadedConfig:
    """Everything one run config declares, already validated."""

    meta: dict[str, Any]
    params: dict[str, Any]
    data: DataCfg
    pairing: PairingCfg
    pipeline: Any
    path: Path | None = None


def load_experiment(path: Path | str, *, validate: bool = True) -> LoadedConfig:
    """Parse meta, ``[params]``, ``[data]``, ``[pairing]`` and the pipeline table."""
    path = Path(path)
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    meta = {k: doc.pop(k) for k in META_KEYS if k in doc}
    missing = [k for k in ("model", "slug") if not meta.get(k)]
    if missing:
        raise ValueError(f"{path}: missing required key(s) {missing}")
    _check_name("model", str(meta["model"]))
    _check_name("slug", str(meta["slug"]))
    data = parse_data_cfg(doc.pop("data", None))
    pairing = parse_pairing_cfg(doc.pop("pairing", None))
    pipelines = doc.pop("pipelines", {})
    params = doc.pop("params", {})
    if doc:
        raise ValueError(f"{path}: unknown top-level key(s) {sorted(doc)}")
    if validate:
        validate_run_meta(meta)
    name = str(meta.get("pipeline") or "")
    if not name:
        from perf_pred.models.registry import get_model

        name = get_model(str(meta["model"])).default_pipeline
        meta["pipeline"] = name
    if not isinstance(pipelines, dict):
        raise ValueError(f"{path}: [pipelines] must be a table, got {pipelines!r}")
    unknown = sorted(set(pipelines) - {name})
    if unknown:
        raise ValueError(
            f"{path}: [pipelines] has table(s) {unknown} but pipeline={name!r}"
        )
    block = pipelines.get(name, {})
    if not isinstance(block, dict):
        raise ValueError(f"{path}: [pipelines.{name}] must be a table")
    from perf_pred.training.pipelines import get_pipeline

    if name == "cross_machine":
        from perf_pred.training.pipelines import cross_machine

        pipeline = cross_machine.parse(block, pairing)
        pairing = replace(pairing, pairs=pipeline.pairs)
        unknown_machines = {
            machine for pair in pairing.pairs for machine in (pair.src, pair.dst)
        } - set(data.machines)
        if unknown_machines:
            raise ValueError(
                f"{path}: cross_machine pairs use machines absent from [data]: {sorted(unknown_machines)}"
            )
    else:
        pipeline = get_pipeline(name).parse(block)
    return LoadedConfig(
        meta=meta,
        params=params,
        data=data,
        pairing=pairing,
        pipeline=pipeline,
        path=path,
    )


def _coerce(value: Any, hint: Any) -> Any:
    if hint is None:
        return value
    origin = get_origin(hint)
    if origin in (types.UnionType, Union):
        options = [a for a in get_args(hint) if a is not type(None)]
        return _coerce(value, options[0]) if len(options) == 1 else value
    if hint is Path and isinstance(value, str):
        return Path(value)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    return value


def build_cfg(cls: type, params: dict[str, Any]) -> Any:
    """Instantiate a run-config dataclass, converting paths and tuples.

    Unknown keys are rejected: a typo in a TOML file must fail before training
    starts, not silently leave the default value in place.
    """
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(params) - known)
    if unknown:
        raise ValueError(
            f"{cls.__name__}: unknown config key(s) {unknown}; known keys: {sorted(known)}"
        )
    return cls(**{k: _coerce(v, hints.get(k)) for k, v in params.items()})
