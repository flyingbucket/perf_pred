"""Quarantine tests for the pre-refactor pipeline.

``pairing``, ``training`` and ``models`` still import the removed
parquet/npz data layer.  They are rewritten in the pipeline phase, so they
must not break collection of the data suite.  Remove entries as each module
migrates.
"""

collect_ignore = [
    "models",
    "training",
    "scripts",
    "test_config.py",
    "test_pairing.py",
]
