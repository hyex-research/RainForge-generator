"""Select the best match from a ranked candidate set."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..exceptions import ValidationError


def _weighted_random(pool: pd.DataFrame, seed: int | None) -> pd.Series:
    """Sample one row with probability inversely proportional to ``_distance``."""
    dists = pool["_distance"].values.astype(float)
    inv = 1.0 / (dists + 1e-6)
    probs = inv / inv.sum()
    idx = np.random.default_rng(seed).choice(len(pool), p=probs)
    return pool.iloc[idx]


def select_best_match(
    candidates: pd.DataFrame,
    strategy: str = "nearest",
    seed: int | None = None,
    target_duration: float | None = None,
    dur_tol: float = 0.25,
) -> pd.Series:
    """Pick a single best-match event from ranked candidates.

    Parameters
    ----------
    candidates : pd.DataFrame
        Output of ``retrieve_similar_events`` (must have ``_distance``,
        sorted by distance ascending; rank 0 is the closest match).
    strategy : str
        ``"nearest"`` — always pick rank 1 (highest fidelity). Under joint
        attribute resampling the closest match reproduces the sampled
        attributes exactly, so the retrieved field is reused verbatim
        (the re-time / intensity transform reduces to the identity).

        ``"weighted_random"`` — inverse-distance weighted sample over all
        candidates. NOTE: when an exact (distance≈0) self-match is present it
        dominates the weights, so this collapses to ``"nearest"`` in practice.

        ``"diverse"`` — exclude the rank-0 self-match, then inverse-distance
        weighted sample among the remaining neighbours. Forces a *different*
        real event, so the bounded re-time + intensity transform actually
        fires, adding within-event novelty (at some cost to space-time
        continuity / the diurnal cycle).

        ``"diverse_durmatch"`` — like ``"diverse"`` but the pool is first
        restricted to neighbours whose duration is within ``dur_tol`` of
        ``target_duration``, keeping the re-timing small so continuity and
        the diurnal cycle are largely preserved. Recommended when extra
        randomness is wanted.
    seed : int, optional
        Random seed (used by the stochastic strategies).
    target_duration : float, optional
        Sampled target duration (hours); used by ``"diverse_durmatch"`` to
        keep the retrieved event's duration close to the target.
    dur_tol : float
        Relative duration tolerance for ``"diverse_durmatch"`` (default 0.25).

    Returns
    -------
    pd.Series
        The selected row from *candidates*.

    Raises
    ------
    ValidationError
        If *candidates* is empty or *strategy* is unknown.
    """
    if len(candidates) == 0:
        raise ValidationError("No candidates to select from")

    if strategy == "nearest":
        return candidates.iloc[0]

    if strategy == "weighted_random":
        return _weighted_random(candidates, seed)

    if strategy in ("diverse", "diverse_durmatch"):
        # Exclude the rank-0 self-match to force a genuinely different field.
        pool = candidates.iloc[1:] if len(candidates) > 1 else candidates
        if (strategy == "diverse_durmatch" and target_duration
                and "duration_hours" in pool.columns):
            ratio = pool["duration_hours"].values.astype(float) / float(target_duration)
            near = pool[np.abs(ratio - 1.0) <= dur_tol]
            if not near.empty:
                pool = near
        return _weighted_random(pool, seed)

    raise ValidationError(
        f"Unknown selection strategy: {strategy!r}. Use 'nearest', "
        "'weighted_random', 'diverse', or 'diverse_durmatch'."
    )
