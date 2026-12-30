"""Two-stage event retrieval: filter then rank, with cascading fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .index import RetrievalIndex


def _circular_month_distance(a: int, b: int) -> int:
    """Circular distance between two months (1-12)."""
    d = abs(a - b)
    return min(d, 12 - d)


def _filter_candidates(
    token: pd.Series,
    index: RetrievalIndex,
    match_event_type: bool = True,
    month_window: int | None = None,
    duration_window: float | None = None,
) -> np.ndarray:
    """Stage 1: return boolean mask of candidates passing discrete filters."""
    cfg = index.config
    cat = index.catalog
    mask = np.ones(len(cat), dtype=bool)

    if match_event_type and cfg.event_type_column in token.index:
        mask &= (cat[cfg.event_type_column] == token[cfg.event_type_column]).values

    if month_window is not None and cfg.month_column in token.index:
        tok_month = int(token[cfg.month_column])
        dists = cat[cfg.month_column].apply(
            lambda m: _circular_month_distance(int(m), tok_month)
        ).values
        mask &= dists <= month_window

    if duration_window is not None and cfg.duration_column in token.index:
        tok_dur = float(token[cfg.duration_column])
        mask &= np.abs(cat[cfg.duration_column].values - tok_dur) <= duration_window

    return mask


def _compute_distances(
    token: pd.Series,
    index: RetrievalIndex,
    candidate_mask: np.ndarray,
) -> np.ndarray:
    """Stage 2: weighted standardized Euclidean distance for candidates."""
    cfg = index.config

    tok_vals = np.array([
        float(token[f]) if f in token.index else 0.0
        for f in cfg.features
    ])
    tok_std = (tok_vals - index.means) / index.stds

    X_cand = index.feature_matrix[candidate_mask]

    diff = X_cand - tok_std
    dists = np.sqrt(np.sum(index.weights * diff ** 2, axis=1))
    return dists


def _rank_and_select(
    index: RetrievalIndex,
    token: pd.Series,
    candidate_mask: np.ndarray,
    top_k: int,
) -> pd.DataFrame:
    """Compute distances and return top-k sorted results."""
    result_cols = list(index.catalog.columns) + ["_distance"]
    n_cand = int(candidate_mask.sum())

    if n_cand == 0:
        return pd.DataFrame(columns=result_cols)

    dists = _compute_distances(token, index, candidate_mask)

    cand_indices = np.where(candidate_mask)[0]
    k = min(top_k, len(dists))
    top_idx = np.argpartition(dists, k - 1)[:k]
    top_idx = top_idx[np.argsort(dists[top_idx])]

    result = index.catalog.iloc[cand_indices[top_idx]].copy()
    result["_distance"] = dists[top_idx]
    return result.reset_index(drop=True)


def retrieve_similar_events(
    token: pd.Series,
    index: RetrievalIndex,
    top_k: int = 10,
    fallback: bool = True,
) -> pd.DataFrame:
    """Retrieve the most similar historical events for a generated token.

    Uses a **cascading fallback** strategy when strict filtering yields no
    candidates:

    1. Apply all configured filters (event_type + month + duration).
    2. If empty and ``fallback=True``: relax month window to ±3.
    3. If still empty: drop event_type constraint, keep month ±3.
    4. If still empty: drop all filters, rank the full catalog.

    Parameters
    ----------
    token : pd.Series
        Generated event token with at least the feature columns and
        optionally ``event_type``, ``month``, ``duration_hours``.
    index : RetrievalIndex
        Pre-built retrieval index.
    top_k : int
        Maximum number of candidates to return.
    fallback : bool
        If True (default), progressively relax filters when strict
        matching yields no candidates. If False, return empty.

    Returns
    -------
    pd.DataFrame
        Subset of the catalog with an added ``_distance`` column, sorted
        by distance ascending. A ``_fallback_level`` column indicates
        which stage produced the result (0 = strict, 1–3 = relaxed).

    Example
    -------
    >>> candidates = retrieve_similar_events(token, index, top_k=5)
    >>> print(candidates[["event_id", "_distance", "_fallback_level"]])
    """
    cfg = index.config

    # Level 0: strict — all configured filters
    mask = _filter_candidates(
        token, index,
        match_event_type=cfg.match_event_type,
        month_window=cfg.month_window,
        duration_window=cfg.duration_window,
    )
    if mask.sum() > 0:
        result = _rank_and_select(index, token, mask, top_k)
        result["_fallback_level"] = 0
        return result

    if not fallback:
        cols = list(index.catalog.columns) + ["_distance", "_fallback_level"]
        return pd.DataFrame(columns=cols)

    # Level 1: widen month window to ±3, keep event_type
    mask = _filter_candidates(
        token, index,
        match_event_type=cfg.match_event_type,
        month_window=3,
        duration_window=None,
    )
    if mask.sum() > 0:
        result = _rank_and_select(index, token, mask, top_k)
        result["_fallback_level"] = 1
        return result

    # Level 2: drop event_type, keep month ±3
    mask = _filter_candidates(
        token, index,
        match_event_type=False,
        month_window=3,
        duration_window=None,
    )
    if mask.sum() > 0:
        result = _rank_and_select(index, token, mask, top_k)
        result["_fallback_level"] = 2
        return result

    # Level 3: no filters, rank entire catalog by distance
    mask = np.ones(len(index.catalog), dtype=bool)
    result = _rank_and_select(index, token, mask, top_k)
    result["_fallback_level"] = 3
    return result
