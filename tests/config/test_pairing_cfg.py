"""``[pairing]`` parsing: rule selection, pair array and overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from perf_pred.config import load_pairing_cfg, load_run_config, parse_pairing_cfg


def test_defaults_select_directed_with_no_pairs():
    cfg = parse_pairing_cfg({})
    assert cfg.mode == "directed"
    assert cfg.pairs == ()
    assert cfg.phase_match == "all"
    assert cfg.length_tol == 0.1


def test_pairs_keep_order_and_apply_global_defaults():
    cfg = parse_pairing_cfg(
        {
            "phase_match": "length",
            "length_tol": 0.2,
            "pairs": [
                {"src": "magi_tp", "dst": "magi_desktop"},
                {
                    "src": "arm_server",
                    "dst": "arm_desktop",
                    "phase_match": "all",
                    "length_tol": 0.05,
                },
            ],
        }
    )
    assert [(p.src, p.dst) for p in cfg.pairs] == [
        ("magi_tp", "magi_desktop"),
        ("arm_server", "arm_desktop"),
    ]
    assert cfg.pairs[0].phase_match == "length"
    assert cfg.pairs[0].length_tol == 0.2
    assert cfg.pairs[1].phase_match == "all"
    assert cfg.pairs[1].length_tol == 0.05


def test_inline_array_style_is_read_from_a_toml_file(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        "[pairing]\n"
        'mode = "directed"\n'
        "pairs = [\n"
        '  { src = "magi_tp", dst = "magi_desktop" },\n'
        '  { src = "magi_desktop", dst = "magi_tp" },\n'
        "]\n",
        encoding="utf-8",
    )
    cfg = load_pairing_cfg(path)
    assert [(p.src, p.dst) for p in cfg.pairs] == [
        ("magi_tp", "magi_desktop"),
        ("magi_desktop", "magi_tp"),
    ]


def test_duplicate_directed_pair_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        parse_pairing_cfg(
            {
                "pairs": [
                    {"src": "magi_tp", "dst": "magi_desktop"},
                    {"src": "magi_tp", "dst": "magi_desktop"},
                ]
            }
        )


def test_self_pair_is_rejected():
    with pytest.raises(ValueError, match="itself"):
        parse_pairing_cfg({"pairs": [{"src": "magi_tp", "dst": "magi_tp"}]})


def test_unknown_machine_names_the_field():
    with pytest.raises(ValueError, match="unknown machine"):
        parse_pairing_cfg({"pairs": [{"src": "magi_tp", "dst": "nope"}]})


def test_unknown_mode_lists_registered_rules():
    with pytest.raises(ValueError, match="unknown pairing mode"):
        parse_pairing_cfg({"mode": "nope"})
    with pytest.raises(ValueError, match="directed"):
        parse_pairing_cfg({"mode": "nope"})


def test_phase_mode_and_tolerance_are_validated():
    with pytest.raises(ValueError, match="phase_match"):
        parse_pairing_cfg({"phase_match": "closest"})
    with pytest.raises(ValueError, match="length_tol"):
        parse_pairing_cfg({"length_tol": -0.1})
    with pytest.raises(ValueError, match="length_tol"):
        parse_pairing_cfg({"length_tol": "wide"})


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown"):
        parse_pairing_cfg({"pairs": [], "strategy": "directed"})
    with pytest.raises(ValueError, match="unknown"):
        parse_pairing_cfg(
            {"pairs": [{"src": "magi_tp", "dst": "magi_desktop", "tol": 1}]}
        )


def test_pairs_must_be_an_array_of_tables():
    with pytest.raises(ValueError, match="array"):
        parse_pairing_cfg({"pairs": {"src": "magi_tp"}})
    with pytest.raises(ValueError, match="tables"):
        parse_pairing_cfg({"pairs": ["magi_tp"]})


def test_load_run_config_validates_and_strips_pairing(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        'model = "transformer"\n'
        'slug = "x"\n'
        "[params]\n"
        "lr = 0.1\n"
        "[pairing]\n"
        'pairs = [{ src = "magi_tp", dst = "magi_desktop" }]\n',
        encoding="utf-8",
    )
    _meta, params = load_run_config(path, validate=False)
    assert params == {"lr": 0.1}


def test_load_run_config_rejects_a_bad_pairing_block(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        'model = "transformer"\nslug = "x"\n[pairing]\nmode = "nope"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown pairing mode"):
        load_run_config(path, validate=False)
