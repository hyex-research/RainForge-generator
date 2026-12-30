"""Upper-tail analog selection: a declustered pool of large storms and a weighted pick.

Why a separate rule for large events
------------------------------------
Under the default rule a token carries a real co-sampled attribute vector, so
its nearest analog is the event those attributes came from and the field is
reused verbatim. For ordinary storms that is the intended, highest-fidelity
behaviour. For the largest storms it means every synthetic extreme is one of
a handful of observed fields, and in a sparse arid library often the same one.

The tail rule keeps the macro layer untouched and changes only *which* real
field instantiates a large token:

1. The magnitude ``M`` (peak 24-hour areal accumulation, the same quantity
   the peaks-over-threshold extrapolation uses) decides whether a token is
   large: ``M > u`` with ``u`` the POT threshold quantile. No new parameter.
2. The candidate pool is the *declustered tail set* of the catalog, events
   with ``M > u`` reduced to one representative per cluster. Magnitude is a
   membership criterion, not a distance term, so a large token is never
   instantiated from a small storm scaled up.
3. Within the pool, similarity is *structural*: log duration, mean and
   maximum wet area, a soft month term and a soft type term. The source
   event of the token's attributes is excluded.
4. One analog is drawn among the ``k`` nearest within a maximum distance,
   with Gaussian distance weights, so the pick is stochastic but still close.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd

from ..events.features import PEAK_AREAL_COLUMN
from ..exceptions import ValidationError

DEFAULT_DECLUSTER_HOURS = 168.0
"""Fallback dry-gap separation (hours) when the run length cannot be estimated."""


@dataclass
class TailConfig:
    """Parameters of the upper-tail analog rule."""

    magnitude_column: str = PEAK_AREAL_COLUMN
    """Catalog/token column holding the magnitude ``M``."""

    threshold_quantile: float = 0.95
    """``u`` is this quantile of ``M`` over the catalog (the POT threshold)."""

    threshold: Optional[float] = None
    """Explicit ``u``; overrides ``threshold_quantile`` when given."""

    decluster: bool = True
    """Reduce the tail set to one representative (the largest) per cluster."""

    decluster_hours: Optional[float] = None
    """Dry gap (end-to-start, hours) separating independent clusters. ``None``
    estimates it from the exceedances with the intervals estimator of the
    extremal index (Ferro and Segers, 2003); see :func:`estimate_decluster_hours`."""

    k: int = 10
    """Maximum number of candidates drawn from."""

    max_distance: float = 2.0
    """Candidates farther than this (structural distance) are not used unless
    fewer than ``min_pool`` lie within it."""

    min_pool: int = 3
    """Below this many candidates within ``max_distance`` the ``k`` nearest are
    used regardless of distance (recorded as a fallback)."""

    structural_features: list[str] = field(default_factory=lambda: [
        "duration_hours", "wet_area_mean", "wet_area_max"])
    log_features: list[str] = field(default_factory=lambda: ["duration_hours"])
    feature_weights: Optional[dict[str, float]] = None
    """Weights of the structural features (normalized to sum to one)."""

    month_weight: float = 1.0
    """Soft month term: ``month_weight * (circular month distance / 3)^2``."""

    type_weight: float = 0.5
    """Soft type term added when the candidate's type differs from the token's."""

    hour_weight: float = 0.0
    """Soft onset-hour term: ``hour_weight * (circular hour distance / 6)^2``,
    which keeps the analog's diurnal phase close to the token's (0 = off)."""

    start_hour_column: str = "start_hour"

    kernel_bandwidth: Optional[float] = None
    """Bandwidth ``h`` of the weights ``exp(-d^2 / 2h^2)``; ``None`` uses the
    median candidate distance."""

    alpha_bounds: tuple[float, float] = (0.5, 2.0)
    """Bounds of the coherent intensity factor applied to a tail analog."""

    duration_mode: Literal["native", "token", "token_daily"] = "native"
    """How a tail analog's length is set. ``native`` (default since v1.0, 2026-12-20):
    the analog keeps its own duration, with its first ``(h_tok - h_src) mod 24``
    hours dropped for clock alignment when at least 24 h remain. The token's
    sampled duration is overridden, so the analog can end before or after the
    token would have; a longer analog shortens the next dry gap and, past it,
    is overwritten by the next event where they overlap (stitch_events).
    No frame is repeated. ``token_daily``: day-wise nearest-neighbour
    resampling to the token's duration that keeps the peak day and the hour of
    day; stretching repeats whole source days (doubles multi-day totals),
    kept for sensitivity runs only. ``token``: hourly nearest-neighbour
    resampling, as for ordinary tokens; stretching repeats hourly frames and
    distorts the 24-hour cycle of long storms, kept for sensitivity runs only."""

    max_duration_ratio: Optional[float] = 2.0
    """Candidates whose duration differs from the token's by more than this
    factor are excluded before the nearest ones are taken (``None`` = no
    window). If fewer than ``min_pool`` remain, the token falls back to the
    ordinary rule (``window_fallback="ordinary"``) or the window is dropped
    (``"relax"``); either way the run records it."""

    window_fallback: Literal["ordinary", "relax"] = "ordinary"

    magnitude_weight: float = 0.5
    """Soft magnitude term ``magnitude_weight * z(log M)^2`` (pool-standardized),
    half the weight of the structural block, so that the analog's magnitude is
    close to the token's and the coherent factor stays near one (without it,
    23% of the arid domain's tail tokens hit the bound of 2 and 46% a bound of
    1.5; with it, 9%); 0 keeps magnitude out of the distance entirely."""

    rescale_on: Literal["peak24_areal", "mean_intensity"] = "peak24_areal"
    """Which target the tail analog is rescaled to: the token's magnitude
    (default, so the tail magnitude distribution is preserved) or its mean
    intensity as for ordinary tokens."""

    draw: Literal["cycle", "independent"] = "cycle"
    """How successive large tokens of one member share the pool. ``cycle``
    (default, least-used first): a candidate is drawn only if no other
    candidate of the token's neighbourhood (its ``k`` nearest) has been used
    fewer times for large tokens of the same member; among those the Gaussian
    distance weights apply, so the pick is still close. For one fixed
    neighbourhood this cycles through it; across overlapping neighbourhoods
    a storm used twice is not drawn while any alternative has been used once.
    There is no parameter and the draw never runs dry. ``independent``: every
    token draws on its own (the earlier behaviour). The first large token of a
    member draws identically under both rules."""

    event_type_column: str = "event_type"
    month_column: str = "month"
    event_id_column: str = "event_id"
    start_time_column: str = "start_time"
    end_time_column: str = "end_time"


@dataclass
class TailPool:
    """Declustered tail set with its standardized structural features."""

    config: TailConfig
    threshold: float
    members: pd.DataFrame
    n_exceedances: int
    n_clusters: int
    decluster_hours: float
    extremal_index: Optional[float]
    feature_matrix: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    weights: np.ndarray

    @property
    def size(self) -> int:
        return len(self.members)

    def summary(self) -> dict:
        return {
            "threshold": float(self.threshold),
            "threshold_quantile": self.config.threshold_quantile,
            "n_exceedances": int(self.n_exceedances),
            "n_clusters": int(self.n_clusters),
            "pool_size": int(self.size),
            "decluster_hours": float(self.decluster_hours),
            "extremal_index": (None if self.extremal_index is None
                               else float(self.extremal_index)),
            "k": self.config.k, "max_distance": self.config.max_distance,
            "structural_features": list(self.config.structural_features),
            "month_weight": self.config.month_weight, "type_weight": self.config.type_weight,
            "hour_weight": self.config.hour_weight,
            "alpha_bounds": list(self.config.alpha_bounds),
            "duration_mode": self.config.duration_mode,
            "max_duration_ratio": self.config.max_duration_ratio,
            "magnitude_weight": self.config.magnitude_weight,
            "window_fallback": self.config.window_fallback,
            "draw": self.config.draw,
        }


def _circular_month_distance(a: int, b: int) -> int:
    d = abs(int(a) - int(b))
    return min(d, 12 - d)


def extremal_index_intervals(inter_exceedance_times) -> Optional[float]:
    """Intervals estimator of the extremal index (Ferro and Segers, 2003).

    ``inter_exceedance_times`` are the ``N-1`` times (hours) between consecutive
    exceedances. Returns ``None`` when fewer than two intervals exist or the
    estimate is not finite.
    """
    T = np.asarray(inter_exceedance_times, dtype=float)
    T = T[np.isfinite(T)]
    if T.size < 2:
        return None
    n1 = T.size
    if T.max() <= 2:
        den = n1 * float((T ** 2).sum())
        num = 2.0 * float(T.sum()) ** 2
    else:
        den = n1 * float(((T - 1.0) * (T - 2.0)).sum())
        num = 2.0 * float((T - 1.0).sum()) ** 2
    if den <= 0 or not np.isfinite(num / den):
        return None
    return float(min(1.0, num / den))


def _sorted_tail(tail: pd.DataFrame, cfg: TailConfig) -> pd.DataFrame:
    t = tail.sort_values(cfg.start_time_column).reset_index(drop=True)
    return t


def _dry_gaps_hours(tail_sorted: pd.DataFrame, cfg: TailConfig) -> np.ndarray:
    """End-to-start gap (hours) between consecutive tail events."""
    s = pd.to_datetime(tail_sorted[cfg.start_time_column]).to_numpy()
    e = pd.to_datetime(tail_sorted[cfg.end_time_column]).to_numpy()
    if len(s) < 2:
        return np.zeros(0)
    return (s[1:] - e[:-1]) / np.timedelta64(1, "h")


def estimate_decluster_hours(tail_sorted: pd.DataFrame, cfg: TailConfig) -> tuple[float, Optional[float], int]:
    """Data-driven run length for declustering the tail set.

    The extremal index ``theta`` of the exceedance sequence is estimated from
    the start-to-start inter-exceedance times, giving an expected number of
    independent clusters ``C = round(theta * N)``. The run length is then the
    ``C``-th largest end-to-start dry gap, so that separating clusters at gaps
    longer than it yields exactly ``C`` clusters. Returns
    ``(run_hours, theta, C)``; with ``theta`` undefined, ``run_hours`` falls
    back to :data:`DEFAULT_DECLUSTER_HOURS`.
    """
    n = len(tail_sorted)
    if n < 2:
        return 0.0, None, n
    s = pd.to_datetime(tail_sorted[cfg.start_time_column]).to_numpy()
    inter = (s[1:] - s[:-1]) / np.timedelta64(1, "h")
    theta = extremal_index_intervals(inter)
    gaps = _dry_gaps_hours(tail_sorted, cfg)
    if theta is None:
        run = DEFAULT_DECLUSTER_HOURS
        return run, None, int(1 + (gaps > run).sum())
    n_clusters = int(max(1, round(theta * n)))
    if n_clusters >= n:
        return 0.0, theta, n           # no merging: every exceedance is its own cluster
    gaps_desc = np.sort(gaps)[::-1]
    run = float(gaps_desc[n_clusters - 1])  # gaps strictly longer than this separate
    return run, theta, n_clusters


def decluster_runs(tail_sorted: pd.DataFrame, run_hours: float, cfg: TailConfig) -> pd.DataFrame:
    """Label clusters: a new cluster starts whenever the dry gap exceeds ``run_hours``."""
    gaps = _dry_gaps_hours(tail_sorted, cfg)
    cluster = np.zeros(len(tail_sorted), dtype=int)
    cid = 0
    for i, g in enumerate(gaps, start=1):
        if g > run_hours:
            cid += 1
        cluster[i] = cid
    out = tail_sorted.copy()
    out["_cluster_id"] = cluster
    out["_cluster_size"] = out.groupby("_cluster_id")["_cluster_id"].transform("size")
    return out


DERIVED_FEATURES = {
    # peakedness: how far the most intense cell-hour sits above the event mean;
    # a shape descriptor, dimensionless, so magnitude stays out of the distance
    "log_peakedness": ("peak_intensity", "mean_intensity"),
}


def _feature_values(src, f: str, cfg: TailConfig):
    """Value(s) of structural feature ``f`` from a catalog frame or a token row."""
    if f in DERIVED_FEATURES:
        a, b = DERIVED_FEATURES[f]
        num = np.asarray(src[a], dtype=float)
        den = np.asarray(src[b], dtype=float)
        return np.log(np.clip(num, 1e-6, None) / np.clip(den, 1e-6, None))
    v = np.asarray(src[f], dtype=float)
    if f in cfg.log_features:
        v = np.log(np.clip(v, 1e-6, None))
    return v


def _structural_matrix(df: pd.DataFrame, cfg: TailConfig) -> np.ndarray:
    cols = [_feature_values(df, f, cfg) for f in cfg.structural_features]
    return np.column_stack(cols) if cols else np.zeros((len(df), 0))


def build_tail_pool(catalog: pd.DataFrame, config: TailConfig | None = None) -> TailPool:
    """Build the declustered tail pool of a typed catalog."""
    cfg = config or TailConfig()
    need = {cfg.magnitude_column, cfg.event_id_column, cfg.start_time_column,
            cfg.end_time_column}
    for f in cfg.structural_features:
        need |= set(DERIVED_FEATURES.get(f, (f,)))
    missing = need - set(catalog.columns)
    if missing:
        raise ValidationError(
            f"Catalog lacks columns needed for the tail rule: {sorted(missing)}. "
            "Rebuild the project or run add_tail_features on the catalog.")
    M = catalog[cfg.magnitude_column].to_numpy(dtype=float)
    if not np.isfinite(M).any():
        raise ValidationError(f"Column {cfg.magnitude_column!r} has no finite values")
    u = float(cfg.threshold) if cfg.threshold is not None else float(
        np.nanquantile(M, cfg.threshold_quantile))
    tail = _sorted_tail(catalog[np.isfinite(M) & (M > u)], cfg)
    n_exc = len(tail)
    theta = None
    run_hours = 0.0
    if cfg.decluster and n_exc > 1:
        if cfg.decluster_hours is not None:
            run_hours = float(cfg.decluster_hours)
        else:
            run_hours, theta, _ = estimate_decluster_hours(tail, cfg)
        tail = decluster_runs(tail, run_hours, cfg)
        # one representative per cluster: the largest magnitude
        idx = tail.groupby("_cluster_id")[cfg.magnitude_column].idxmax()
        members = tail.loc[sorted(idx)].reset_index(drop=True)
    else:
        members = tail.copy()
        members["_cluster_id"] = np.arange(len(members))
        members["_cluster_size"] = 1
    n_clusters = int(members["_cluster_id"].nunique())

    X = _structural_matrix(members, cfg)
    means = X.mean(axis=0) if len(X) else np.zeros(X.shape[1])
    stds = X.std(axis=0) if len(X) else np.ones(X.shape[1])
    stds = np.where(stds > 0, stds, 1.0)
    w = np.array([(cfg.feature_weights or {}).get(f, 1.0) for f in cfg.structural_features],
                 dtype=float)
    w = w / w.sum() if w.size and w.sum() > 0 else w
    Z = (X - means) / stds if len(X) else X
    return TailPool(config=cfg, threshold=u, members=members, n_exceedances=n_exc,
                    n_clusters=n_clusters, decluster_hours=float(run_hours),
                    extremal_index=theta, feature_matrix=Z, means=means, stds=stds,
                    weights=w)


def is_tail(token: pd.Series, pool: TailPool) -> bool:
    """Whether a token's magnitude exceeds the pool threshold."""
    col = pool.config.magnitude_column
    if col not in token.index:
        return False
    m = token[col]
    try:
        m = float(m)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(m) and m > pool.threshold)


def tail_distances(token: pd.Series, pool: TailPool) -> np.ndarray:
    """Structural distance from the token to every pool member."""
    cfg = pool.config
    vals = []
    for f in cfg.structural_features:
        needed = DERIVED_FEATURES.get(f, (f,))
        if all(c in token.index and pd.notna(token[c]) for c in needed):
            vals.append(float(_feature_values(token, f, cfg)))
        else:
            vals.append(float("nan"))
    z_tok = (np.asarray(vals, float) - pool.means) / pool.stds
    z_tok = np.where(np.isfinite(z_tok), z_tok, 0.0)   # missing feature -> no penalty
    d2 = np.sum(pool.weights * (pool.feature_matrix - z_tok) ** 2, axis=1)
    if cfg.month_weight > 0 and cfg.month_column in token.index and pd.notna(token[cfg.month_column]):
        tm = int(token[cfg.month_column])
        md = np.array([_circular_month_distance(int(m), tm)
                       for m in pool.members[cfg.month_column]], dtype=float)
        d2 = d2 + cfg.month_weight * (md / 3.0) ** 2
    if cfg.type_weight > 0 and cfg.event_type_column in token.index \
            and cfg.event_type_column in pool.members.columns:
        mism = (pool.members[cfg.event_type_column].to_numpy() != token[cfg.event_type_column])
        d2 = d2 + cfg.type_weight * mism.astype(float)
    if cfg.magnitude_weight > 0 and cfg.magnitude_column in token.index \
            and pd.notna(token[cfg.magnitude_column]):
        lm = np.log(np.clip(pool.members[cfg.magnitude_column].to_numpy(dtype=float), 1e-6, None))
        mu, sd = float(lm.mean()), float(lm.std()) if lm.std() > 0 else 1.0
        zt = (np.log(max(float(token[cfg.magnitude_column]), 1e-6)) - mu) / sd
        d2 = d2 + cfg.magnitude_weight * ((lm - mu) / sd - zt) ** 2
    if cfg.hour_weight > 0 and cfg.start_hour_column in token.index \
            and pd.notna(token[cfg.start_hour_column]) \
            and cfg.start_hour_column in pool.members.columns:
        th = float(token[cfg.start_hour_column]) % 24
        hh = pool.members[cfg.start_hour_column].to_numpy(dtype=float) % 24
        dh = np.abs(hh - th)
        dh = np.minimum(dh, 24 - dh)
        d2 = d2 + cfg.hour_weight * (dh / 6.0) ** 2
    return np.sqrt(d2)


def select_tail_analog(
    token: pd.Series,
    pool: TailPool,
    rng: np.random.Generator,
    exclude_event_id: int | None = None,
    used: Optional[dict] = None,
) -> tuple[Optional[pd.Series], dict]:
    """Draw one tail analog for a large token.

    Returns ``(row, info)``; ``row`` is ``None`` (and ``info["reason"]`` says
    why) when the pool has no usable candidate, in which case the caller falls
    back to the ordinary retrieval.

    ``used`` maps pool event ids to how many large tokens of the member this
    token belongs to they have already instantiated (``TailConfig.draw ==
    "cycle"``). Only the candidates with the smallest count are drawn from
    (least-used first); the pick's count is incremented. With ``used=None``
    every token draws independently.
    """
    cfg = pool.config
    n = pool.size
    info: dict = {"tail_pool_size": int(n), "tail_excluded_event_id": exclude_event_id}
    if n == 0:
        info["reason"] = "empty_pool"
        return None, info
    d = tail_distances(token, pool)
    keep = np.ones(n, dtype=bool)
    if exclude_event_id is not None:
        keep &= pool.members[cfg.event_id_column].to_numpy() != int(exclude_event_id)
    idx = np.where(keep)[0]
    if idx.size == 0:
        info["reason"] = "only_self_in_pool"
        return None, info
    # Duration window: an analog far longer or shorter than the token would be
    # heavily resampled (mode token) or overrun its slot (mode native).
    info["tail_duration_window_dropped"] = 0
    dur_col = "duration_hours"
    if cfg.max_duration_ratio is not None and dur_col in token.index and pd.notna(token[dur_col]) \
            and dur_col in pool.members.columns:
        ratio = pool.members[dur_col].to_numpy(dtype=float) / max(float(token[dur_col]), 1.0)
        inwin = (ratio <= cfg.max_duration_ratio) & (ratio >= 1.0 / cfg.max_duration_ratio)
        idx_w = idx[inwin[idx]]
        if idx_w.size >= cfg.min_pool:
            idx = idx_w
        elif cfg.window_fallback == "ordinary":
            info["reason"] = "too_few_in_duration_window"
            info["tail_duration_window_dropped"] = 1
            return None, info
        else:
            info["tail_duration_window_dropped"] = 1
    order = idx[np.argsort(d[idx], kind="stable")]
    within = order[d[order] <= cfg.max_distance]
    fallback = 0
    if within.size >= cfg.min_pool:
        cand = within[:cfg.k]
    else:
        cand = order[:cfg.k]
        fallback = 1
    dc = d[cand]
    h = cfg.kernel_bandwidth if cfg.kernel_bandwidth is not None else float(np.median(dc))
    if not np.isfinite(h) or h <= 0:
        w = np.ones(cand.size)
    else:
        w = np.exp(-dc ** 2 / (2.0 * h ** 2))
    # Least-used first: only the candidates this member has used least often
    # are drawn from. The bandwidth stays that of the full neighbourhood, so
    # the weights of those candidates are the same numbers as in an
    # independent draw, merely renormalized.
    ids = pool.members[cfg.event_id_column].to_numpy()[cand].astype(int)
    counts = np.zeros(cand.size, dtype=int)
    if used is not None:
        counts = np.array([int(used.get(int(i), 0)) for i in ids], dtype=int)
    fresh = counts == counts.min()
    sel = np.where(fresh)[0]
    p_sel = w[sel] / w[sel].sum()
    j = int(sel[int(rng.choice(sel.size, p=p_sel))])
    p = w / w.sum()
    row = pool.members.iloc[cand[j]]
    if used is not None:
        used[int(ids[j])] = int(counts[j]) + 1
    info.update({
        "tail_selected_event_id": int(row[cfg.event_id_column]),
        "tail_distance": float(dc[j]),
        "tail_n_candidates": int(cand.size),
        "tail_fallback": fallback,
        "tail_bandwidth": float(h) if np.isfinite(h) else None,
        "tail_weight": float(p[j]),
        "tail_nearest_distance": float(dc[0]),
        "tail_n_fresh": int(sel.size),
        "tail_use_count": int(counts[j]),
    })
    return row, info
