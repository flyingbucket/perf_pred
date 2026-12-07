"""Compatibility wrapper for the historical ``static_feats`` module.

New code should import ``vector`` and ``FEATURE_ORDER`` from
``perf_pred.data.features``.
"""

from __future__ import annotations

from perf_pred.data.features import FEATURE_ORDER, cond_vector, vector

__all__ = ["FEATURE_ORDER", "cond_vector", "vector"]
