"""Legacy probe specs must point at collected probe runs, not the old grid."""
from perf_pred.data.probe_library import PROBE_SPECS


def test_fallback_specs_use_probe_benches():
    assert len(PROBE_SPECS) == 20
    assert len({p["function"] for p in PROBE_SPECS}) == 20
    for probe in PROBE_SPECS:
        assert probe["bench"].startswith("probe_")
        assert probe["bench"].endswith("_r")
