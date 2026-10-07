from __future__ import annotations

from enum import Enum


class QueryIntent(str, Enum):
    """Analytical intent selected before a tool is executed."""

    DATA_PROFILE = "data_profile"
    DATA_QUALITY = "data_quality"
    AGGREGATE_METRIC = "aggregate_metric"
    GROUPED_ANALYSIS = "grouped_analysis"
    CORRELATION_ANALYSIS = "correlation_analysis"
    INFERENTIAL_ANALYSIS = "inferential_analysis"
    TIME_SERIES_ANALYSIS = "time_series_analysis"