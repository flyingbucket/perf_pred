"""Four pipelines on synthetic machines: splits, arms and CSV output."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import perf_pred.training.run as training_run

from perf_pred.config import build_cfg, load_experiment
from perf_pred.data.schemas import MachineData, ProbeLibrary, ProgressSeries
from perf_pred.models.registry import get_model
from perf_pred.models.static import fit_static_stats
from perf_pred.pairing import MachinePair, PairingCfg, pair_all
from perf_pred.training import runner
from perf_pred.training.datasets import loader
from perf_pred.training.pipelines import (
    cross_machine,
    mixed_pretrain,
    single_loop,
    staged_cv,
)
from perf_pred.training.run import Reporter, RunCfg, RunContext, RunData

C, T, TP = 6, 16, 8
CHANNELS = tuple(f"c{i}" for i in range(C))
BENCHES = tuple(f"b{i}" for i in range(6))


def _series(seed: int, width: int) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(rates=rng.uniform(0.2, 4.0, (C, width)).astype(np.float32))


def _machine(name: str, seed: int) -> MachineData:
    data = {
        bench: {"3.0GHz": {0: _series(seed + i, T)}} for i, bench in enumerate(BENCHES)
    }
    library = {f"p{i}": {"3.0GHz": {0: _series(seed + 100 + i, TP)}} for i in range(2)}
    return MachineData(
        machine=name,
        data=data,
        static=np.arange(20, dtype=np.float64) + seed,
        probe_library=ProbeLibrary(library),
    )


def _run_data() -> RunData:
    machines = {"m_a": _machine("m_a", 1), "m_b": _machine("m_b", 2)}
    pairing = PairingCfg(
        mode="directed",
        pairs=(MachinePair("m_a", "m_b"), MachinePair("m_b", "m_a")),
    )
    return RunData(machines=machines, pairs=pair_all(machines, pairing))


def _cfg(model: str = "transformer", modes=("scratch",)) -> RunCfg:
    return RunCfg(
        model=model,
        pipeline="staged_cv",
        device="cpu",
        num_workers=0,
        batch_size=2,
        lr=1e-3,
        weight_decay=0.0,
        seed=0,
        modes=modes,
        warmup_epochs=0,
        tokens=8,
        patch=4,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dropout=0.0,
        stem_channels=4,
        probe_hidden=4,
        window=0,
        aux_coef=0.1,
    )


def _context(tmp_path, model: str = "transformer", modes=("scratch",)) -> RunContext:
    (tmp_path / "checkpoints").mkdir(exist_ok=True)
    data = _run_data()
    return RunContext(
        cfg=_cfg(model, modes),
        data_cfg=SimpleNamespace(channels=CHANNELS, bins={"probe": TP}),
        data=data,
        spec=get_model(model),
        pipeline_cfg=None,
        stats=fit_static_stats(data.machines),
        device=torch.device("cpu"),
        run_dir=tmp_path,
        reporter=Reporter(tmp_path),
    )


def _rows(path, name: str = "metrics.csv") -> list[dict]:
    directory = (
        "training/history" if name.startswith("history") else "evaluation/metrics"
    )
    if name.startswith("metrics_"):
        directory = "evaluation"
    with open(path / directory / name, newline="") as fh:
        return list(csv.DictReader(fh))


def test_staged_cv_writes_metric_and_history_rows(tmp_path):
    ctx = _context(tmp_path)
    ctx.pipeline_cfg = staged_cv.Cfg(folds=2, epochs=1)
    staged_cv.run(ctx)
    ctx.reporter.close()
    rows = _rows(tmp_path)
    assert rows and {
        "log1p_rmse",
        "log1p_rmse_per_ch",
        "total_rate_logratio",
        "shape_kl",
    } <= {r["metric"] for r in rows}
    assert {r["split"] for r in rows} == {"test"}
    assert _rows(tmp_path, "history.csv")


def test_staged_cv_ranker_trains_aux_path(tmp_path):
    ctx = _context(tmp_path, model="cnn-film", modes=("ranker",))
    ctx.pipeline_cfg = staged_cv.Cfg(folds=2, epochs=1)
    staged_cv.run(ctx)
    ctx.reporter.close()
    assert _rows(tmp_path)


def test_single_loop_writes_test_rows(tmp_path):
    ctx = _context(tmp_path)
    ctx.pipeline_cfg = single_loop.Cfg(
        epochs=1, patience=1, val_frac=0.2, test_frac=0.2
    )
    single_loop.run(ctx)
    ctx.reporter.close()
    rows = _rows(tmp_path)
    assert rows and {r["split"] for r in rows} == {"test"}
    history = _rows(tmp_path, "history.csv")
    assert history and any(h["val_loss"] for h in history)


@pytest.mark.parametrize(
    "stage,pair_key", [("pretrain", "pretrain_pairs"), ("train", "train_pairs")]
)
def test_cross_machine_runs_one_stage(tmp_path, stage, pair_key):
    ctx = _context(tmp_path)
    ctx.data = replace(
        ctx.data, pairs=[replace(p, src_phase=-2, dst_phase=1) for p in ctx.data.pairs]
    )
    ctx.pipeline_cfg = cross_machine.Cfg(
        test_pairs=(MachinePair("m_a", "m_b"),),
        epochs=1,
        **{pair_key: (MachinePair("m_b", "m_a"),)},
    )
    cross_machine.run(ctx)
    ctx.reporter.close()
    rows = _rows(tmp_path)
    assert rows
    assert {r["dst_machine"] for r in rows} == {"m_b"}
    assert {r["mode"] for r in rows} >= {"scratch", "identity", "affine"}
    assert {(r["src_phase"], r["dst_phase"]) for r in rows} == {("-2", "1")}
    assert [r["stage"] for r in _rows(tmp_path, "history.csv")] == [stage]


def test_cross_machine_rejects_a_test_direction_in_training():
    direction = {"src": "magi_tp", "dst": "magi_desktop"}
    with pytest.raises(ValueError, match="training and test pairs overlap"):
        cross_machine.parse({"pretrain_pairs": [direction], "test_pairs": [direction]})


@pytest.mark.parametrize("duplicate", ["train_pairs", "test_pairs"])
def test_cross_machine_rejects_validation_overlap(duplicate):
    cfg = {
        "train_pairs": [{"src": "x86_server", "dst": "magi_tp"}],
        "test_pairs": [{"src": "magi_tp", "dst": "magi_desktop"}],
    }
    with pytest.raises(ValueError, match="validation pairs overlap"):
        cross_machine.parse({**cfg, "val_pairs": cfg[duplicate]})


def test_cross_machine_two_targets_uses_validation(tmp_path):
    path = (
        Path(__file__).resolve().parents[2]
        / "configs/resnet-film/cross_machine_x86_magi_two_targets.toml"
    )
    loaded = load_experiment(path)
    machines = {
        name: _machine(name, seed) for seed, name in enumerate(loaded.data.machines)
    }
    ctx = _context(tmp_path, model="resnet-film")
    ctx.data = RunData(machines, pair_all(machines, loaded.pairing))
    ctx.cfg.pipeline = "cross_machine"
    ctx.cfg.checkpoint_metric = "val_macro_nrmse"
    ctx.pipeline_cfg = replace(loaded.pipeline, epochs=1)
    assert len(ctx.pipeline_cfg.train_pairs) == 4
    assert {(pair.src_machine, pair.dst_machine) for pair in ctx.data.pairs} >= {
        ("magi_desktop", "magi_tp")
    }

    cross_machine.run(ctx)
    ctx.reporter.close()

    history = _rows(tmp_path, "history.csv")
    assert len(history) == 1 and float(history[0]["val_loss"]) >= 0
    # Re-evaluate the restored state on validation using the ordinary test scorer.
    from perf_pred.evaluation.summary import summarize_metrics
    from perf_pred.evaluation.report import validation_ranking
    from perf_pred.evaluation.plots import loss_plot, validation_metric_plots
    from perf_pred.evaluation import METRICS

    (variant,) = ctx.variants()
    model, aux = ctx.build(variant)
    checkpoint = torch.load(tmp_path / "checkpoints/cross_machine_scratch.pt")
    model.load_state_dict(checkpoint["model"])
    validation = cross_machine._select(
        ctx.data.pairs, loaded.pipeline.val_pairs, "validation"
    )
    scored = runner.evaluate(
        ctx.env(variant), ctx.spec, model, aux, variant, validation, split="val"
    )
    tmp = tmp_path / "validation-check"
    tmp.mkdir()
    writer = Reporter(tmp)
    writer.metrics(scored)
    writer.close()
    summary = summarize_metrics(tmp)
    with summary.open(newline="") as stream:
        expected = {
            r["metric"]: r["mean"]
            for r in csv.DictReader(stream)
            if r["scope"] == "overall" and r["metric"] in METRICS
        }
    assert expected.keys() == set(METRICS)
    for metric, value in expected.items():
        assert float(history[0][f"val_{metric}"]) == pytest.approx(
            float(value or "nan"), nan_ok=True
        )
    assert float(history[0]["train_macro_nrmse"]) >= 0
    loss_plot(tmp_path, metric="macro_nrmse")
    validation_ranking(tmp_path)
    validation_metric_plots(tmp_path)
    assert (tmp_path / "training/figures/validation/scratch.png").is_file()
    assert (tmp_path / "training/figures/macro_nrmse.png").is_file()
    with (tmp_path / "training/validation_selection.csv").open() as stream:
        (selection,) = csv.DictReader(stream)
    assert selection["mode"] == "scratch" and int(selection["epoch_1based"]) == 1
    rows = _rows(tmp_path)
    assert {(r["split"], r["src_machine"], r["dst_machine"]) for r in rows} == {
        ("test", "magi_tp", "magi_desktop")
    }
    assert {"scratch", "identity", "affine"} <= {r["mode"] for r in rows}


def test_cross_machine_x86_uses_explicit_stages(tmp_path, monkeypatch):
    path = (
        Path(__file__).resolve().parents[2]
        / "configs/resnet-film/cross_machine_x86.toml"
    )
    loaded = load_experiment(path)
    machines = {
        name: _machine(name, seed) for seed, name in enumerate(loaded.data.machines)
    }
    ctx = _context(tmp_path, model="resnet-film")
    ctx.data = RunData(machines, pair_all(machines, loaded.pairing))
    ctx.pipeline_cfg = loaded.pipeline
    trained, evaluated = [], []

    def fit(env, spec, model, aux, variant, pairs, epochs, **kwargs):
        trained.append(
            (kwargs["stage"], {(pair.src_machine, pair.dst_machine) for pair in pairs})
        )

    def evaluate(env, spec, model, aux, variant, pairs, **kwargs):
        evaluated.append({(pair.src_machine, pair.dst_machine) for pair in pairs})
        return []

    monkeypatch.setattr(cross_machine.runner, "fit", fit)
    monkeypatch.setattr(cross_machine.runner, "evaluate", evaluate)
    cross_machine.run(ctx)
    ctx.reporter.close()

    desktop = "x86_desktop_heterogeneous_cpu0"
    server = "x86_server"
    assert trained == [
        ("pretrain", {(desktop, server), (server, desktop)}),
        (
            "finetune",
            {
                (desktop, "magi_desktop"),
                (server, "magi_desktop"),
                ("magi_tp", "magi_desktop"),
            },
        ),
    ]
    assert evaluated == [
        {(desktop, "magi_tp"), (server, "magi_tp"), ("magi_desktop", "magi_tp")}
    ]


def test_cross_machine_runs_named_models_with_shared_baselines(tmp_path, monkeypatch):
    path = (
        Path(__file__).resolve().parents[2]
        / "configs/resnet-film/cross_machine_x86.toml"
    )
    loaded = load_experiment(path)
    ctx = _context(tmp_path, model="resnet-film")
    configured = build_cfg(RunCfg, loaded.params)
    ctx.cfg.modes = (*configured.modes, "uniform")
    ctx.cfg.model_variants = configured.model_variants
    ctx.cfg.explicit_model_variants = configured.explicit_model_variants
    ctx.cfg.pipeline = "cross_machine"
    ctx.pipeline_cfg = cross_machine.Cfg(
        pretrain_pairs=(MachinePair("m_a", "m_b"),),
        test_pairs=(MachinePair("m_b", "m_a"),),
        epochs=1,
    )
    trained = []

    def fit(env, spec, model, aux, variant, pairs, epochs, **kwargs):
        trained.append(
            (
                variant.name,
                variant.probes,
                aux.input_mode if aux else None,
                env.cfg.ranker_aux_loss,
            )
        )

    monkeypatch.setattr(cross_machine.runner, "fit", fit)
    cross_machine.run(ctx)
    ctx.reporter.close()

    assert trained == [
        ("scratch", "off", None, False),
        ("uniform", "uniform", "raw", False),
        ("ranker-raw", "ranker", "raw", False),
        ("ranker-concat", "ranker", "concat", False),
        ("ranker-concat-cosine", "ranker", "concat", True),
    ]
    names = {name for name, *_ in trained}
    assert {f"cross_machine_{name}.pt" for name in names} == {
        file.name for file in (tmp_path / "checkpoints").iterdir()
    }
    assert names <= {row["mode"] for row in _rows(tmp_path)}


def test_resnet_cross_machine_excludes_test_only_machine_from_stats(
    tmp_path, monkeypatch
):
    machines = {
        name: _machine(name, seed)
        for name, seed in (("m_a", 1), ("m_b", 2), ("m_holdout", 100))
    }
    pairing = PairingCfg(
        mode="directed",
        pairs=(
            MachinePair("m_a", "m_b"),
            MachinePair("m_a", "m_holdout"),
            MachinePair("m_holdout", "m_b"),
        ),
    )
    data = RunData(machines, pair_all(machines, pairing))
    monkeypatch.setattr(training_run, "load_run_data", lambda *_: data)
    cfg = _cfg("resnet-film", ("ranker",))
    cfg.pipeline, cfg.run_root = "cross_machine", tmp_path
    loaded = SimpleNamespace(
        data=SimpleNamespace(channels=CHANNELS, bins={"probe": TP}),
        pairing=pairing,
        pipeline=cross_machine.Cfg(
            pretrain_pairs=(MachinePair("m_a", "m_b"),),
            test_pairs=(MachinePair("m_a", "m_holdout"),),
            epochs=1,
        ),
    )
    run_dir = training_run.run(cfg, loaded)
    assert {row["dst_machine"] for row in _rows(run_dir, "metrics.ranker.csv")} == {
        "m_holdout"
    }
    assert [row["stage"] for row in _rows(run_dir, "history.ranker.csv")] == [
        "pretrain"
    ]
    summary = _rows(run_dir, "metrics_summary.csv")
    assert any(row["mode"] == "ranker" and row["scope"] == "overall" for row in summary)
    state = torch.load(run_dir / "checkpoints" / "cross_machine_ranker.pt")
    assert state["aux"]
    torch.testing.assert_close(
        state["model"]["static_norm.mean"], torch.arange(20, dtype=torch.float32) + 1.5
    )


def test_resnet_ranker_learns_only_from_destination_probe_recordings(tmp_path):
    ctx = _context(tmp_path, model="resnet-film", modes=("ranker",))
    ctx.cfg.threads = 1
    ctx.cfg.ranker_input_mode = "concat"
    ctx.cfg.ranker_aux_loss = True
    machines = ctx.data.machines
    machines["m_a"] = replace(machines["m_a"], probe_library=ProbeLibrary())
    machines["m_b"] = replace(
        machines["m_b"],
        probe_library=ProbeLibrary(
            {
                "p0": {"2.0GHz": {0: _series(30, TP)}, "4.0GHz": {0: _series(31, TP)}},
                "p1": {"4.0GHz": {0: _series(32, TP)}},
            }
        ),
    )
    fit_pairs = [p for p in ctx.data.pairs if p.dst_machine == "m_a"]
    probe_pairs = [p for p in ctx.data.pairs if p.dst_machine == "m_b"]
    (variant,) = ctx.variants()
    model, aux = ctx.build(variant)
    initial = {key: value.clone() for key, value in aux.state_dict().items()}

    runner.fit(ctx.env(), ctx.spec, model, aux, variant, fit_pairs, 1)
    for key, value in aux.state_dict().items():
        torch.testing.assert_close(value, initial[key], atol=0, rtol=0)

    batch = next(
        iter(loader(runner._dataset(ctx.env(), [fit_pairs[0], probe_pairs[0]]), 2))
    )
    assert batch.src_probe.numel() == batch.dst_probe.numel() == 0
    assert batch.dst_libraries == (
        machines["m_a"].probe_library,
        machines["m_b"].probe_library,
    )
    prediction, weights = ctx.spec.forward(model, aux, batch, "ranker")
    assert weights.shape == (2, T, 3)
    assert not weights[0].any()
    torch.testing.assert_close(weights[1].sum(dim=-1), torch.ones(T))
    uniform_prediction, _ = ctx.spec.forward(model, aux, batch, "uniform")
    torch.testing.assert_close(prediction[0], uniform_prediction[0])

    _, signal = ctx.spec.training_forward(model, aux, batch, "ranker")
    extra = ctx.spec.aux_loss(aux, batch, signal, "ranker")
    assert extra is not None and extra.requires_grad
    total = runner._loss(ctx.env(), ctx.spec, model, aux, variant, batch)
    main = runner.demo_loss(prediction, batch.gr, ctx.cfg.lam)[0]
    torch.testing.assert_close(total, main + ctx.cfg.aux_coef * extra)
    aux.use_aux_loss = False
    torch.testing.assert_close(
        runner._loss(ctx.env(), ctx.spec, model, aux, variant, batch), main
    )
    aux.use_aux_loss = True

    runner.fit(ctx.env(), ctx.spec, model, aux, variant, probe_pairs, 1)
    assert not torch.equal(aux.query_freq.weight, initial["query_freq.weight"])
    assert not torch.equal(
        aux.probe_proj.weight[:, -1], initial["probe_proj.weight"][:, -1]
    )
    ctx.reporter.close()


def test_mixed_pretrain_reports_both_arms(tmp_path):
    ctx = _context(tmp_path)
    ctx.pipeline_cfg = mixed_pretrain.Cfg(
        target_src="m_a",
        target_dst="m_b",
        folds=2,
        pretrain_epochs=1,
        finetune_epochs=1,
    )
    mixed_pretrain.run(ctx)
    ctx.reporter.close()
    rows = _rows(tmp_path)
    assert {r["arm"] for r in rows if r["mode"] == "scratch"} == {
        "pretrain",
        "no_pretrain",
    }
    assert {r["dst_machine"] for r in rows if r["arm"]} == {"m_b"}


def test_variants_reject_unknown_or_baseline_names(tmp_path):
    ctx = _context(tmp_path, modes=("identity",))
    try:
        ctx.variants()
    except ValueError as exc:
        assert "identity" in str(exc)
    else:
        raise AssertionError("baseline must not be trained as a variant")


def test_parallel_modes_match_serial_run(tmp_path, monkeypatch):
    data = _run_data()
    monkeypatch.setattr(training_run, "load_run_data", lambda *_: data)
    cfg = _cfg(modes=("scratch", "uniform", "scratch"))
    cfg.run_root = tmp_path
    loaded = SimpleNamespace(
        data=SimpleNamespace(channels=CHANNELS, bins={"probe": TP}),
        pairing=None,
        pipeline=staged_cv.Cfg(folds=2, epochs=1),
    )
    parallel = training_run.run(replace(cfg, stamp="parallel"), loaded)
    serial = training_run.run(replace(cfg, stamp="serial", mode_workers=1), loaded)
    modes = {"scratch", "uniform"}
    expected = modes | set(get_model(cfg.model).baselines)
    assert {
        p.name for p in (parallel / "evaluation/metrics").glob("metrics.*.csv")
    } == {f"metrics.{mode}.csv" for mode in expected}
    assert {p.name for p in (parallel / "training/history").glob("history*.csv")} == {
        f"history.{mode}.csv" for mode in modes
    }
    for mode in expected:
        rows = _rows(parallel, f"metrics.{mode}.csv")
        assert {r["mode"] for r in rows} == {mode}
        assert {r["fold"] for r in rows} == {"0", "1"}
        assert len(rows) == len(data.pairs) * len(
            {(r["metric"], r["channel"]) for r in rows}
        )
    assert not list(parallel.glob("*.csv"))
    for path in parallel.rglob("*.csv"):
        assert path.read_bytes() == (serial / path.relative_to(parallel)).read_bytes()
    assert {p.name for p in (parallel / "evaluation/figures").glob("*.png")} == {
        "paired_deltas.png",
        "benchmark_deltas.png",
        "channel_nrmse.png",
    }
    assert (parallel / "training/figures/loss.png").is_file()
    assert {r["mode"] for r in _rows(parallel, "metrics_summary.csv")} == expected
