"""Noise-floor helper: config + bins in, metric dict out."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from perf_pred.training import noise as mod


def _cfg(tmp_path: Path, width: int = 64) -> SimpleNamespace:
    return SimpleNamespace(
        noise_benchmarks=("505.mcf_r",),
        raw_desktop=tmp_path / "raw" / "magi_desktop",
        bins={"ref": width},
    )


def _make_runs(tmp_path: Path) -> SimpleNamespace:
    base = tmp_path / "raw" / "magi_desktop" / "505.mcf_r" / "ref"
    for rep in ("r01", "r02"):
        d = base / f"run_rate_single_{rep}"
        d.mkdir(parents=True)
        (d / "stat.csv").write_text("x\n1\n")
    return SimpleNamespace(
        raw_desktop=tmp_path / "raw" / "magi_desktop",
        noise_benchmarks=("505.mcf_r",),
        bins={"ref": 64},
    )


def test_missing_raw_dirs_returns_none(tmp_path):
    assert mod.noise_floor(_cfg(tmp_path)) is None


def test_uses_the_configured_ref_bins(tmp_path, monkeypatch):
    cfg = _make_runs(tmp_path)
    seen = []
    fake_pl = SimpleNamespace(concat=lambda docs: docs, read_csv=lambda path: path)
    monkeypatch.setattr(mod, "pl", fake_pl)
    monkeypatch.setattr(
        mod,
        "to_progress",
        lambda df, channels, width: seen.append(width) or SimpleNamespace(),
    )
    monkeypatch.setattr(mod, "_pred_from_series", lambda series: series)
    monkeypatch.setattr(mod, "pair_mask", lambda series: None)
    monkeypatch.setattr(
        mod,
        "metrics",
        lambda pred, gt, mask: {
            "log1p_rmse": 0.5,
            "shape_kl": 0.1,
        },
    )
    got = mod.noise_floor(cfg)
    assert seen == [64, 64]
    assert got == {"log1p_rmse": 0.5, "shape_kl": 0.1}
