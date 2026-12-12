"""Channel table: canonical events and their per-machine CSV headers."""

import pytest

from perf_pred.data.channels import (
    CANONICAL,
    EVENT_COLUMNS,
    INSTRUCTIONS_COLUMN,
    MACHINES,
    order,
    resolve,
    validate,
)


def test_order_follows_table_not_alphabet():
    assert order(["branches:u", "cycles:u"]) == ("cycles:u", "branches:u")


def test_arm_server_uses_hyphen_headers():
    assert resolve("arm_server", ["l1-dcache-loads:u"]) == {
        "l1-dcache-loads:u": "l1-dcache-loads"
    }


def test_magi_uses_underscore_headers():
    headers = resolve("magi_tp", ["l1-dcache-loads:u"])
    assert headers["l1-dcache-loads:u"] == "l1_dcache_loads"


def test_unknown_event_is_rejected():
    with pytest.raises(ValueError):
        validate("magi_tp", ["nope:u"])


def test_every_machine_has_every_canonical_row():
    for machine in MACHINES:
        assert set(EVENT_COLUMNS) == set(CANONICAL)
        assert set(EVENT_COLUMNS["cycles:u"]) == set(MACHINES)


def test_missing_event_cell_is_a_hard_error(monkeypatch):
    monkeypatch.setitem(EVENT_COLUMNS["cycles:u"], "magi_tp", None)
    with pytest.raises(ValueError, match="magi_tp"):
        validate("magi_tp", ["cycles:u"])


def test_missing_cell_error_names_machine_event_and_available(monkeypatch):
    monkeypatch.setitem(EVENT_COLUMNS["cycles:u"], "magi_tp", None)
    with pytest.raises(ValueError) as excinfo:
        validate("magi_tp", ["cycles:u"])
    message = str(excinfo.value)
    assert "magi_tp" in message
    assert "cycles:u" in message
    assert "branches:u" in message


def test_absent_table_cell_is_a_value_error(monkeypatch):
    monkeypatch.delitem(EVENT_COLUMNS["cycles:u"], "magi_tp")
    with pytest.raises(ValueError) as excinfo:
        validate("magi_tp", ["cycles:u"])
    message = str(excinfo.value)
    assert "magi_tp" in message
    assert "cycles:u" in message


def test_unknown_machine_is_rejected():
    with pytest.raises(ValueError, match="nope"):
        validate("nope", ["cycles:u"])


def test_order_rejects_unknown_event():
    with pytest.raises(ValueError, match="nope:u"):
        order(["cycles:u", "nope:u"])


def test_instructions_column_is_not_a_channel():
    assert INSTRUCTIONS_COLUMN == "instructions"
    assert INSTRUCTIONS_COLUMN not in CANONICAL
