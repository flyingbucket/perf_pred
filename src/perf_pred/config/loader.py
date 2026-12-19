"""TOML run config: reserved metadata keys, parsing and dataclass building."""

from __future__ import annotations

import re
import tomllib
import types
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from perf_pred.config.data import DataCfg, parse_data_cfg
from perf_pred.config.pairing import parse_pairing_cfg
from perf_pred.config.run_cfg import ModelVariantCfg, RunCfg
from perf_pred.pairing.spec import PairingCfg

META_KEYS = ("model", "pipeline", "slug", "description")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_TRAINING_KEYS = {
    "device",
    "num_workers",
    "threads",
    "mode_workers",
    "deterministic",
    "batch_size",
    "lr",
    "weight_decay",
    "lam",
    "seed",
    "modes",
    "warmup_epochs",
    "checkpoint_metric",
    "stamp",
    "run_root",
}
_BACKBONE_KEYS = {
    "tokens",
    "patch",
    "d_model",
    "n_heads",
    "n_layers",
    "dropout",
    "window",
    "stem_channels",
    "probe_hidden",
}
_AUX_KEYS = {
    "aux_loss": "ranker_aux_loss",
    "cosine_margin": "ranker_cosine_margin",
    "aux_coef": "aux_coef",
}
_RANKER_KEYS = {"input_mode": "ranker_input_mode"}
_MODEL_KEYS = _BACKBONE_KEYS | _AUX_KEYS.keys() | {"name", "shape_fraction", "skip_prior"}


def _table(value: Any, name: str, keys: AbstractSet[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"[{name}] must be a table")
    if unknown := sorted(value.keys() - keys):
        raise ValueError(f"unknown [{name}] key(s) {unknown}")
    return dict(value)


def _model_params(
    name: str, backbone: dict, ranker_value: Any, prefix: str
) -> dict[str, Any]:
    resnet = name in {"resnet-film", "resnet_sep", "gaussian_cvae"}
    backbone_keys = _BACKBONE_KEYS | (_AUX_KEYS.keys() if resnet else set())
    if name == "resnet_sep":
        backbone_keys |= {"skip_prior"}
    if name == "gaussian_cvae":
        backbone_keys |= {"shape_fraction"}
    backbone = _table(backbone, f"{prefix}.backbone", backbone_keys)
    # Accept the earlier grouped layout as well as the new backbone settings.
    legacy_aux = _AUX_KEYS if resnet else {"aux_coef": "aux_coef"}
    ranker_keys = (_RANKER_KEYS if resnet else {}) | legacy_aux
    ranker = _table(ranker_value, f"{prefix}.ranker", ranker_keys.keys())
    if duplicate := backbone.keys() & ranker.keys():
        raise ValueError(f"[{prefix}] repeats parameters {sorted(duplicate)}")
    return {
        **{_AUX_KEYS.get(key, key): value for key, value in backbone.items()},
        **{ranker_keys[key]: value for key, value in ranker.items()},
    }


def _model_variants(
    entries: Any, model: str, base_params: dict[str, Any]
) -> dict[str, ModelVariantCfg]:
    if not isinstance(entries, list):
        raise TypeError("[[model.variants]] must be an array of tables")
    variants = {}
    for entry in entries:
        entry = _table(entry, "model.variants", {"name", "mode", "backbone", "ranker"})
        name = entry.get("name")
        mode = entry.get("mode")
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError("model variant name must be lowercase and filename-safe")
        if name in variants:
            raise ValueError(f"duplicate model variant {name!r}")
        if not isinstance(mode, str) or not mode:
            raise ValueError(f"model variant {name!r} requires a base mode")
        params = _model_params(
            model,
            entry.get("backbone", {}),
            entry.get("ranker", {}),
            f"model.variants ({name})",
        )
        build_cfg(RunCfg, base_params | params)
        variants[name] = ModelVariantCfg(mode, params)
    return variants


def _model_array(entries: list) -> tuple[str, dict[str, ModelVariantCfg]]:
    family = None
    variants = {}
    for entry in entries:
        entry = _table(entry, "model", {"variant_name", "backbone", "ranker"})
        variant_name = entry.get("variant_name")
        if not isinstance(variant_name, str) or not _NAME_RE.fullmatch(variant_name):
            raise ValueError("model variant_name must be lowercase and filename-safe")
        if variant_name in variants:
            raise ValueError(f"duplicate model variant {variant_name!r}")

        prefix = f"model ({variant_name})"
        backbone = _table(entry.get("backbone"), f"{prefix}.backbone", _MODEL_KEYS)
        name = backbone.pop("name", None)
        if not isinstance(name, str) or not name:
            raise ValueError(f"[{prefix}.backbone] requires a model name")
        if family is not None and family != name:
            raise ValueError(
                "[[model]] entries in one run must use the same backbone family"
            )
        family = name

        ranker = _table(
            entry.get("ranker", {}),
            f"{prefix}.ranker",
            _RANKER_KEYS.keys() | _AUX_KEYS.keys() | {"mode"},
        )
        mode = ranker.pop("mode", variant_name)
        if not isinstance(mode, str) or not mode:
            raise ValueError(f"[{prefix}.ranker] requires a non-empty mode")
        params = _model_params(name, backbone, ranker, prefix)
        build_cfg(RunCfg, params)
        variants[variant_name] = ModelVariantCfg(mode, params)
    if family is None:
        raise ValueError("[[model]] must declare at least one variant")
    return family, variants


def _read_config(path: Path) -> dict[str, Any]:
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc.get("model"), (dict, list)) and "training" not in doc:
        return doc
    if mixed := sorted(doc.keys() & {"params", "pipeline", "pipelines"}):
        raise ValueError(f"{path}: grouped config cannot also declare {mixed}")

    training = doc.pop("training", None)
    if not isinstance(training, dict):
        raise TypeError(f"{path}: [training] must be a table")
    pipeline = training.pop("pipeline", None)
    if not isinstance(pipeline, str) or not pipeline:
        raise ValueError(f"{path}: [training] requires a pipeline name")
    stage_cfg = training.pop(pipeline, {})
    if not isinstance(stage_cfg, dict):
        raise TypeError(f"{path}: [training.{pipeline}] must be a table")
    training = _table(training, "training", _TRAINING_KEYS)
    model = doc.pop("model", None)
    if isinstance(model, list):
        name, variants = _model_array(model)
        params = {
            **training,
            "model_variants": variants,
            "explicit_model_variants": True,
        }
    else:
        model = _table(model, "model", {"backbone", "ranker", "variants"})
        backbone = _table(model.get("backbone"), "model.backbone", _MODEL_KEYS)
        name = backbone.pop("name", None)
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}: [model.backbone] requires a model name")
        params = {
            **training,
            **_model_params(name, backbone, model.get("ranker", {}), "model"),
        }
        if "variants" in model:
            params["model_variants"] = _model_variants(model["variants"], name, params)
    build_cfg(RunCfg, params)
    return {
        **doc,
        "model": name,
        "pipeline": pipeline,
        "params": params,
        "pipelines": {pipeline: stage_cfg},
    }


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
    doc = _read_config(path)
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
    doc = _read_config(path)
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
        raise TypeError(f"{path}: [pipelines] must be a table, got {pipelines!r}")
    unknown = sorted(set(pipelines) - {name})
    if unknown:
        raise ValueError(
            f"{path}: [pipelines] has table(s) {unknown} but pipeline={name!r}"
        )
    block = pipelines.get(name, {})
    if not isinstance(block, dict):
        raise TypeError(f"{path}: [pipelines.{name}] must be a table")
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
