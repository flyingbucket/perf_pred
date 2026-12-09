"""Shared loader: pipelines pass their own size/gate policy through unchanged."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from perf_pred.training import data as mod


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(
        npz=Path("data/demo/micro_npz"),
        library=Path("data/demo/probe_library.json"),
        processed=Path("data/processed"),
        bins={"hybrid": 128, "probe": 32, "ref": 128, "train": 128, "test": 128},
        min_rows_per_bin=2.0,
    )


def _patch(monkeypatch, calls: dict):
    monkeypatch.setattr(mod, "load_library", lambda path: {"n": 1})
    monkeypatch.setattr(mod, "build_library", lambda path: {"n": 1})
    monkeypatch.setattr(mod, "load_probe_bank", lambda *a, **k: (object(), []))
    monkeypatch.setattr(mod, "load_pairs_corpus", lambda *a, **k: [object()])
    monkeypatch.setattr(mod, "check_plans", lambda pairs: None)
    monkeypatch.setattr(
        mod,
        "build_manifest",
        lambda processed, sizes, bins, min_rows_per_bin: calls.update(
            sizes=sizes, gate_bins=bins
        ),
    )
    monkeypatch.setattr(
        mod,
        "load_pairs",
        lambda manifest, processed, bins, **k: calls.update(width_bins=bins) or [],
    )


def test_cnn_policy_keeps_fixed_gate_and_bins_width(monkeypatch):
    calls: dict = {}
    _patch(monkeypatch, calls)
    mod.load_data(_cfg(), sizes=("ref", "test"), gate_bins=None)
    assert calls == {
        "sizes": ("ref", "test"),
        "gate_bins": None,
        "width_bins": {
            "hybrid": 128,
            "probe": 32,
            "ref": 128,
            "train": 128,
            "test": 128,
        },
    }


def test_transformer_policy_gates_on_bins(monkeypatch):
    calls: dict = {}
    _patch(monkeypatch, calls)
    cfg = _cfg()
    mod.load_data(
        cfg,
        sizes=("ref", "train", "test"),
        gate_bins=cfg.bins,
        width_bins=cfg.bins,
    )
    assert calls["sizes"] == ("ref", "train", "test")
    assert calls["gate_bins"] == cfg.bins
    assert calls["width_bins"] == cfg.bins
