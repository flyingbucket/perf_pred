"""Compatibility entry point for the experiment summary CLI and API."""

from perf_pred.evaluation.summary import (
    GROUP_FIELDS,
    OVERVIEW_FILENAME,
    STAT_FIELDS,
    SUMMARY_FILENAME,
    main,
    summarize_metrics,
)

__all__ = [
    "GROUP_FIELDS",
    "OVERVIEW_FILENAME",
    "STAT_FIELDS",
    "SUMMARY_FILENAME",
    "main",
    "summarize_metrics",
]

if __name__ == "__main__":
    main()
