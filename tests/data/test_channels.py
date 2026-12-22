"""Machine/event metadata table: forward and reverse lookup."""

from pathlib import Path

import pytest

from perf_pred.data.channels import (
    EVENT_COLUMNS,
    INSTRUCTIONS_COLUMN,
    MACHINES,
    UNIFIED_EVENTS,
    load_event_map,
    order,
    raw_name,
    resolve,
    unified_name,
    validate,
)

PRIMARY = (
    "cycles",
    "branches",
    "branch_misses",
    "l1_dcache_loads",
    "l1_dcache_load_misses",
    "dtlb_load_misses",
)


def _write_map(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "event_map.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_metadata_has_all_machines_and_a_large_union():
    assert len(MACHINES) == 8
    assert raw_name("wankui_desktop", "cycles") == "cpu_cycles"
    assert set(PRIMARY) <= set(UNIFIED_EVENTS)
    assert len(UNIFIED_EVENTS) > 100


def test_table_is_dense_machine_by_event():
    for machine in MACHINES:
        assert tuple(EVENT_COLUMNS[machine]) == UNIFIED_EVENTS


def test_primary_events_come_first():
    assert UNIFIED_EVENTS[: len(PRIMARY)] == PRIMARY


def test_instructions_is_not_a_channel():
    assert INSTRUCTIONS_COLUMN == "instructions"
    assert INSTRUCTIONS_COLUMN not in UNIFIED_EVENTS
    assert "sample_index" not in UNIFIED_EVENTS


def test_arm_server_hyphen_header_maps_to_unified_name():
    assert raw_name("arm_server", "l1_dcache_loads") == "l1-dcache-loads"
    assert raw_name("arm_server", "l1_dcache_load_misses") == "l1-dcache-load-misses"


def test_underscore_header_maps_to_same_unified_name():
    assert raw_name("magi_tp", "l1_dcache_loads") == "l1_dcache_loads"


def test_unsupported_event_is_none():
    assert raw_name("magi_tp", "fp_ops_retired_by_type_scalar_all") is None


def test_reverse_lookup_from_machine_header():
    assert unified_name("arm_server", "l1-dcache-loads") == "l1_dcache_loads"
    assert unified_name("magi_tp", "l1_dcache_loads") == "l1_dcache_loads"


def test_reverse_lookup_of_unknown_raw_name_is_none():
    assert unified_name("magi_tp", "l1-dcache-loads") is None


def test_unknown_event_and_machine_are_rejected():
    with pytest.raises(ValueError, match="nope"):
        raw_name("magi_tp", "nope")
    with pytest.raises(ValueError, match="nope"):
        raw_name("nope", "cycles")


def test_order_follows_metadata_not_alphabet():
    assert order(["branches", "cycles"]) == ("cycles", "branches")


def test_order_deduplicates_and_rejects_unknown():
    assert order(["cycles", "cycles"]) == ("cycles",)
    with pytest.raises(ValueError, match="nope"):
        order(["cycles", "nope"])


def test_validate_rejects_unknown_machine_event_and_missing_cell():
    with pytest.raises(ValueError, match="nope"):
        validate("nope", ["cycles"])
    with pytest.raises(ValueError, match="nope"):
        validate("magi_tp", ["nope"])
    with pytest.raises(ValueError, match="fp_ops_retired_by_type_scalar_all"):
        validate("magi_tp", ["fp_ops_retired_by_type_scalar_all"])


def test_resolve_maps_unified_names_to_headers():
    assert resolve("arm_server", ["l1_dcache_loads"]) == {
        "l1_dcache_loads": "l1-dcache-loads"
    }


def test_loader_accepts_a_new_column_without_code_change(tmp_path):
    path = _write_map(
        tmp_path,
        "machine,cycles,new_event\nm1,cpu_cycles,new_col\nm2,cpu_cycles,\n",
    )
    event_map = load_event_map(path)
    assert event_map.events == ("cycles", "new_event")
    assert event_map.raw("m1", "new_event") == "new_col"
    assert event_map.raw("m2", "new_event") is None
    assert event_map.unified("m1", "new_col") == "new_event"


def test_loader_rejects_two_columns_with_the_same_header(tmp_path):
    path = _write_map(
        tmp_path,
        "machine,cycles,branches\nm1,cpu_cycles,cpu_cycles\n",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_event_map(path)


def test_loader_treats_omitted_trailing_cells_as_none(tmp_path):
    path = _write_map(
        tmp_path,
        "machine,cycles,branches\nm1,cpu_cycles\n",
    )
    event_map = load_event_map(path)
    assert event_map.raw("m1", "branches") is None
