"""Task 7 tests: training loop produces report with baselines and ablation."""

from pathlib import Path

from perf_pred.training.train import RunCfg, run


def tiny_cfg(tmp_path: Path) -> RunCfg:
    return RunCfg(
        model="cnn-film-demo",
        slug="tiny",
        stamp="20260101T000000Z",
        epochs=2,
        lams=(0.0, 0.1, 1.0),
        run_root=tmp_path / "experiments",
        report_path=tmp_path / "report.md",
        batch_size=8,
        patience=2,
    )


def test_report_contains_baselines_and_ablation(tmp_path):
    rep = run(tiny_cfg(tmp_path))
    md = Path(rep.path).read_text()
    for key in ["identity", "affine", "cnn", "lam=0", "lam=0.1", "lam=1"]:
        assert key in md


def test_metrics_only_on_heldout(tmp_path):
    rep = run(tiny_cfg(tmp_path))
    assert rep.eval_benchmarks.isdisjoint(rep.train_benchmarks)
    assert len(rep.eval_benchmarks) == 6


def test_early_stop_validation_subset_of_train(tmp_path):
    rep = run(tiny_cfg(tmp_path))
    assert rep.val_benchmarks
    assert rep.val_benchmarks <= rep.train_benchmarks
    assert rep.val_benchmarks.isdisjoint(rep.eval_benchmarks)


def test_pilot_rows_and_direction(tmp_path):
    cfg = tiny_cfg(tmp_path)
    cfg.pilot_benchmarks = (
        "505.mcf_r",
        "519.lbm_r",
        "520.omnetpp_r",
        "531.deepsjeng_r",
    )
    cfg.bidirectional = False
    rep = run(cfg)
    md = Path(rep.path).read_text()
    assert "cnn-noaux" in md and "cnn-aux" in md
    assert "primary direction: magi_tp -> magi_desktop (single direction)" in md
    assert len(rep.eval_benchmarks) == 2


def test_run_dir_has_tensorboard_and_config(tmp_path):
    run(tiny_cfg(tmp_path))
    d = tmp_path / "experiments" / "cnn-film-demo" / "20260101T000000Z-tiny"
    assert (d / "config.json").exists()
    assert (d / "run.json").exists()
    assert any((d / "tb").glob("events.out.tfevents.*"))
