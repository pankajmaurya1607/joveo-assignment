"""Market analysis extraction and deterministic aggregation."""

from talent_scout.analysis.aggregator import (
    canonicalize_skill,
    compute_market_metrics,
    deduplicate_postings,
)
from talent_scout.analysis.extractor import analyze_posting_batch

__all__ = [
    "analyze_posting_batch",
    "canonicalize_skill",
    "compute_market_metrics",
    "deduplicate_postings",
]
