"""Retrieval module — find historical events similar to generated tokens."""

from .index import RetrievalIndex, build_retrieval_index
from .models import RetrievalConfig
from .retrieve import retrieve_similar_events
from .select import select_best_match
from .tail import (
    TailConfig, TailPool, build_tail_pool, estimate_decluster_hours, extremal_index_intervals,
    is_tail, select_tail_analog, tail_distances,
)
from .token import SOURCE_ID_COLUMN, build_token, token_source_id

__all__ = [
    "build_retrieval_index",
    "retrieve_similar_events",
    "select_best_match",
    "RetrievalConfig",
    "RetrievalIndex",
    "TailConfig",
    "TailPool",
    "build_tail_pool",
    "estimate_decluster_hours",
    "extremal_index_intervals",
    "is_tail",
    "select_tail_analog",
    "tail_distances",
    "build_token",
    "token_source_id",
    "SOURCE_ID_COLUMN",
]
