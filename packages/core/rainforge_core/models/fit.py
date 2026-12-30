"""Fit a semi-Markov model from an event catalog."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..exceptions import ValidationError
from .config import ModelConfig
from .types import EmpiricalDistribution, SemiMarkovModel, period_of


def _period_series(df: pd.DataFrame, mode: str | None) -> pd.Series:
    """Per-event conditioning-period label, derived from the month column."""
    return df["month"].astype(int).map(lambda m: period_of(m, mode))


def _empirical(vals) -> EmpiricalDistribution | None:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return EmpiricalDistribution(samples=v) if len(v) > 0 else None


def _label_regimes(gaps: np.ndarray, fallback_quantile: float) -> np.ndarray:
    """Label each gap as regime 0 (active/short) or 1 (quiescent/long).

    Uses a 2-cluster KMeans on log-gaps to find the natural short/long split.
    Falls back to a fixed quantile threshold if clustering degenerates.
    """
    from sklearn.cluster import KMeans

    logg = np.log1p(gaps).reshape(-1, 1)
    try:
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(logg)
        centers = km.cluster_centers_.ravel()
        if len(np.unique(km.labels_)) == 2:
            active = int(np.argmin(centers))            # smaller gap center = active
            return (km.labels_ != active).astype(int)   # 0 active, 1 quiescent
    except Exception:
        pass
    thr = float(np.quantile(gaps, fallback_quantile))
    return (gaps > thr).astype(int)


def _compute_gaps(df: pd.DataFrame, config: ModelConfig) -> pd.Series:
    """Compute the gap (hours) before each event (first event excluded).

    ``end_time`` is the last wet hour. ``gap_convention="legacy"`` returns
    start[i] - end[i-1] (= dry hours + 1); ``"dry_hours"`` returns the number of
    dry hours, start[i] - end[i-1] - 1 h, which is what the sampler places
    between the end of one event (start + duration) and the next onset.
    """
    starts = pd.to_datetime(df[config.start_time_column])
    ends = pd.to_datetime(df[config.end_time_column])
    # gap_before[i] = start[i] - end[i-1]
    gaps = (starts.iloc[1:].values - ends.iloc[:-1].values) / np.timedelta64(1, "h")
    if config.gap_convention == "dry_hours":
        gaps = gaps - 1.0
    return pd.Series(gaps.astype(float), index=df.index[1:])


def _adjacent_pair_index(df: pd.DataFrame, config: ModelConfig) -> np.ndarray:
    """Indices k of the truly adjacent pairs (event k, event k+1).

    A pair is dropped when it spans a hole in the training record: the gap
    before event k+1 exceeds ``max_fit_gap_hours``, or an optional
    ``segment_id`` column changes between the two events.
    """
    n = len(df)
    if n < 2:
        return np.zeros(0, dtype=int)
    ok = np.ones(n - 1, dtype=bool)
    if config.max_fit_gap_hours is not None:
        ok &= _compute_gaps(df, config).to_numpy() <= config.max_fit_gap_hours
    if "segment_id" in df.columns:
        seg = df["segment_id"].to_numpy()
        ok &= seg[1:] == seg[:-1]
    return np.flatnonzero(ok)


def _pair_counts(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    counts = np.zeros((n, n), dtype=float)
    if len(src):
        np.add.at(counts, (src, dst), 1.0)
    return counts


def _rows_from_counts(counts: np.ndarray, marginal: np.ndarray | None) -> np.ndarray:
    """Row-normalise; rows without counts stay zero (uniform at sampling time) or
    take ``marginal`` when one is given."""
    row_sums = counts.sum(axis=1, keepdims=True)
    mat = counts / np.where(row_sums == 0, 1.0, row_sums)
    if marginal is not None:
        mat[row_sums[:, 0] == 0] = marginal
    return mat


def _build_transition_matrix(
    types: pd.Series,
    states: list[str],
) -> np.ndarray:
    """Count transitions and normalize rows to probabilities."""
    n = len(states)
    idx = {s: i for i, s in enumerate(states)}
    counts = np.zeros((n, n), dtype=float)
    vals = types.values
    for k in range(len(vals) - 1):
        i = idx.get(vals[k])
        j = idx.get(vals[k + 1])
        if i is not None and j is not None:
            counts[i, j] += 1
    # Normalize rows; if a row sums to 0, use uniform
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return counts / row_sums


def _fit_daily_regime(df: pd.DataFrame, mode: str | None,
                      start_col: str, end_col: str, dry_offset_h: float = 0.0):
    """Fit the daily active/quiescent regime from the event catalog.

    A calendar day is *active* if any event overlaps it. Returns three
    period-keyed dicts: wet-day-run lengths (days), dry-day-run lengths (days),
    and within-spell inter-event gaps (hours; gaps that do not straddle a dry
    day). Run periods are keyed by the run's first day; gaps by the later event.
    """
    from collections import defaultdict

    starts = pd.to_datetime(df[start_col]).reset_index(drop=True)
    ends = pd.to_datetime(df[end_col]).reset_index(drop=True)
    day0 = starts.min().normalize()
    n_days = int((ends.max().normalize() - day0).days) + 1
    active = np.zeros(n_days, dtype=bool)
    for s, e in zip(starts, ends):
        i0 = int((s.normalize() - day0).days)
        i1 = int((e.normalize() - day0).days)
        active[i0:i1 + 1] = True
    day_month = [(day0 + pd.Timedelta(days=i)).month for i in range(n_days)]

    wet_runs: dict[str, list] = defaultdict(list)
    dry_runs: dict[str, list] = defaultdict(list)
    i = 0
    while i < n_days:
        j = i
        while j < n_days and active[j] == active[i]:
            j += 1
        per = period_of(int(day_month[i]), mode)
        (wet_runs if active[i] else dry_runs)[per].append(j - i)
        i = j

    active_gaps: dict[str, list] = defaultdict(list)
    sv, ev = starts.values, ends.values
    for k in range(1, len(df)):
        gap_h = max(float((sv[k] - ev[k - 1]) / np.timedelta64(1, "h")) - dry_offset_h, 0.0)
        dp = int((pd.Timestamp(ev[k - 1]).normalize() - day0).days)
        dc = int((pd.Timestamp(sv[k]).normalize() - day0).days)
        between = active[dp + 1:dc] if dc > dp + 1 else np.array([], dtype=bool)
        if between.size == 0 or between.all():          # no dry day straddled
            per = period_of(int(pd.Timestamp(sv[k]).month), mode)
            active_gaps[per].append(gap_h)

    def _build(d: dict[str, list]) -> dict:
        out, allv = {}, []
        for per, vals in d.items():
            if vals:
                out[per] = EmpiricalDistribution(samples=np.array(vals, dtype=float))
                allv.extend(vals)
        if allv:
            out["__global__"] = EmpiricalDistribution(samples=np.array(allv, dtype=float))
        return out

    return _build(wet_runs), _build(dry_runs), _build(active_gaps)


def fit_semi_markov(
    event_seq: pd.DataFrame,
    config: ModelConfig | None = None,
) -> SemiMarkovModel:
    """Fit a semi-Markov model from a typed event catalog.

    Parameters
    ----------
    event_seq : pd.DataFrame
        Must contain columns for event_type, start_time, end_time,
        duration_hours (and ``month`` if ``condition_on="month"``).
        Must be sorted chronologically.
    config : ModelConfig, optional

    Returns
    -------
    SemiMarkovModel

    Raises
    ------
    ValidationError
        If required columns are missing or too few events.
    """
    if config is None:
        config = ModelConfig()

    required = {
        config.event_type_column,
        config.start_time_column,
        config.end_time_column,
        config.duration_column,
    }
    if config.condition_on in ("month", "season"):
        required.add("month")
    missing = required - set(event_seq.columns)
    if missing:
        raise ValidationError(
            f"Event sequence missing required columns: {sorted(missing)}"
        )

    if len(event_seq) < config.min_events:
        raise ValidationError(
            f"Need at least {config.min_events} events, got {len(event_seq)}"
        )

    df = event_seq.sort_values(config.start_time_column).reset_index(drop=True)
    types = df[config.event_type_column]
    states = sorted(types.unique().tolist())
    n = len(states)

    mode = config.condition_on
    periods: list[str] = []
    period_ser: pd.Series | None = None
    if mode:
        period_ser = _period_series(df, mode)
        periods = sorted(period_ser.unique().tolist())

    # ── Transition matrices (per period when conditioned) ────────────────
    idx_of = {s: i for i, s in enumerate(states)}
    tcodes = types.map(idx_of).to_numpy()
    marginal_fill = config.empty_row == "month_marginal"
    uniform = np.ones(n) / n

    def _marg(c: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        tot = c.sum()
        return c.sum(axis=0) / tot if tot > 0 else fallback

    transition_counts: dict[str, np.ndarray] = {}
    type_marginals: dict[str, np.ndarray] = {}
    if config.transition_pairs == "adjacent":
        k = _adjacent_pair_index(df, config)
        src, dst = tcodes[k], tcodes[k + 1]
        all_counts = _pair_counts(src, dst, n)
        all_marg = _marg(all_counts, uniform)
        transition_counts["all"] = all_counts
        type_marginals["all"] = all_marg
        transition_matrices: dict[str, np.ndarray] = {
            "all": _rows_from_counts(all_counts, all_marg if marginal_fill else None)}
        if mode:
            pv = period_ser.to_numpy()
            pair_period = pv[k] if config.transition_month == "origin" else pv[k + 1]
            for p in periods:
                sel = pair_period == p
                c = _pair_counts(src[sel], dst[sel], n)
                marg = _marg(c, all_marg)
                transition_counts[p] = c
                type_marginals[p] = marg
                transition_matrices[p] = _rows_from_counts(c, marg if marginal_fill else None)
    else:
        # v5 construction: filter the period's events first, then pair consecutive
        # rows of that subsequence. Kept verbatim for reproducibility.
        transition_matrices = {"all": _build_transition_matrix(types, states)}
        all_counts = _pair_counts(tcodes[:-1], tcodes[1:], n)
        transition_counts["all"] = all_counts
        type_marginals["all"] = _marg(all_counts, uniform)
        if mode:
            for p in periods:
                sub = types[period_ser == p]
                sc = tcodes[(period_ser == p).to_numpy()]
                c = _pair_counts(sc[:-1], sc[1:], n)
                transition_counts[p] = c
                type_marginals[p] = _marg(c, type_marginals["all"])
                if len(sub) >= 2 and marginal_fill:
                    transition_matrices[p] = _rows_from_counts(c, type_marginals[p])
                elif len(sub) >= 2:
                    transition_matrices[p] = _build_transition_matrix(sub, states)
                else:
                    transition_matrices[p] = np.ones((n, n)) / n

    period_type_counts: dict[str, np.ndarray] = {
        "all": np.bincount(tcodes, minlength=n).astype(float)}
    if mode:
        for p in periods:
            period_type_counts[p] = np.bincount(
                tcodes[(period_ser == p).to_numpy()], minlength=n).astype(float)

    # ── Initial state probabilities (global + per period) ────────────────
    def _freq(type_subset: pd.Series) -> np.ndarray:
        c = type_subset.value_counts()
        v = np.array([c.get(s, 0) for s in states], dtype=float)
        return v / v.sum() if v.sum() > 0 else np.ones(n) / n

    initial_probs = _freq(types)
    initial_probs_by_period: dict[str, np.ndarray] = {}
    if mode:
        for p in periods:
            initial_probs_by_period[p] = _freq(types[period_ser == p])

    # ── Duration & intensity distributions (per type, + per period|type) ──
    has_intensity = config.intensity_column in df.columns
    duration_dists: dict[str, EmpiricalDistribution] = {}
    intensity_dists: dict[str, EmpiricalDistribution] = {}

    def _fit_per_type(column: str, target: dict) -> None:
        for s in states:
            d = _empirical(df.loc[types == s, column].values)
            if d is not None:
                target[s] = d                       # pooled fallback
        if mode:
            for p in periods:
                pm = period_ser == p
                for s in states:
                    d = _empirical(df.loc[pm & (types == s), column].values)
                    if d is not None:
                        target[f"{p}|{s}"] = d        # period-specific

    _fit_per_type(config.duration_column, duration_dists)
    if has_intensity:
        _fit_per_type(config.intensity_column, intensity_dists)

    # ── Gap (arrival) distributions ──────────────────────────────────────
    # Clip negative gaps to 0 (overlapping events from bridging).
    gaps = _compute_gaps(df, config).clip(lower=0)
    # Period that keys each gap. legacy: start period of the *preceding* event;
    # first_dry_hour: period of the first dry hour after it (= the sampler's
    # cursor, end_time + 1 h).
    if not mode:
        gap_period = np.array(["all"] * max(len(gaps), 0))
    elif config.gap_month == "first_dry_hour":
        first_dry = pd.to_datetime(df[config.end_time_column]).iloc[:-1] + pd.Timedelta(hours=1)
        gap_period = np.array([period_of(int(mo), mode) for mo in first_dry.dt.month])
    else:
        gap_period = period_ser.iloc[:-1].values
    preceding_types = types.iloc[:-1].values
    # Hour of the first dry hour before each gap (end_time is the last wet
    # hour), used by timing="phase" to condition the gap on the end hour.
    gap_end_hour = ((pd.to_datetime(df[config.end_time_column]).iloc[:-1]
                     + pd.Timedelta(hours=1)).dt.hour.to_numpy(dtype=float))
    if config.max_fit_gap_hours is not None:
        # Gaps that straddle a hole in the training record are split artefacts.
        keep = (gaps.values <= config.max_fit_gap_hours)
        gaps = gaps[keep]
        gap_period = gap_period[keep]
        preceding_types = preceding_types[keep]
        gap_end_hour = gap_end_hour[keep]
    gap_dists: dict[str, EmpiricalDistribution] = {
        "__global__": EmpiricalDistribution(samples=gaps.values)
    }

    regime_transition = np.zeros((0, 0))
    regime_initial = np.zeros(0)

    if config.regime_switching and len(gaps) >= 2:
        # Hidden 2-state arrival regime: regime 0 = active (short gap, clustered),
        # 1 = quiescent (long gap). Labels come from a 2-means split on log-gaps
        # (robust to the short/long mix ratio); falls back to a fixed quantile if
        # the split degenerates.
        labels = _label_regimes(gaps.values, config.regime_threshold_quantile)
        # Regime transition matrix + initial (captures multi-day persistence).
        regime_transition = _build_transition_matrix(
            pd.Series([str(r) for r in labels]), ["0", "1"])
        rc = np.bincount(labels, minlength=2).astype(float)
        regime_initial = rc / rc.sum()
        # Gap distributions keyed by period|regime, with pooled-regime fallback.
        for r in (0, 1):
            d = _empirical(gaps.values[labels == r])
            if d is not None:
                gap_dists[f"R{r}"] = d
            for p in (periods or ["all"]):
                dd = _empirical(gaps.values[(labels == r) & (gap_period == p)])
                if dd is not None:
                    gap_dists[f"{p}|R{r}"] = dd
        # Keep period-only gaps too (fallback when a period|regime cell is empty).
        if mode:
            for p in periods:
                d = _empirical(gaps.values[gap_period == p])
                if d is not None:
                    gap_dists[p] = d
    elif mode:
        # Arrival rate is dominated by season; key gaps by the preceding period.
        for p in periods:
            d = _empirical(gaps.values[gap_period == p])
            if d is not None:
                gap_dists[p] = d

    # Gap pools with the end hour of the preceding event (timing="phase").
    gap_phase: dict[str, np.ndarray] = {}
    if config.timing == "phase":
        both = np.column_stack([gaps.values.astype(float), gap_end_hour])
        if len(both):
            gap_phase["__global__"] = both
        for p in (periods if mode else []):
            sel = both[gap_period == p]
            if len(sel):
                gap_phase[p] = sel
    elif config.gap_mode == "per_type":
        for s in states:
            d = _empirical(gaps.values[preceding_types == s])
            gap_dists[s] = d if d is not None else gap_dists["__global__"]

    # ── Start-hour distributions (per type) for diurnal conditioning ─────
    start_hour_dists: dict[str, EmpiricalDistribution] = {}
    if config.condition_start_hour and config.start_hour_column in df.columns:
        for s in states:
            d = _empirical(df.loc[types == s, config.start_hour_column].values)
            if d is not None:
                start_hour_dists[s] = d
        allh = _empirical(df[config.start_hour_column].values)
        if allh is not None:
            start_hour_dists["__global__"] = allh

    # ── Daily active/quiescent regime (multi-day clustering) ─────────────
    wet_run_dists: dict = {}
    dry_run_dists: dict = {}
    active_gap_dists: dict = {}
    if config.daily_regime:
        wet_run_dists, dry_run_dists, active_gap_dists = _fit_daily_regime(
            df, mode, config.start_time_column, config.end_time_column,
            dry_offset_h=1.0 if config.gap_convention == "dry_hours" else 0.0)

    # ── Joint event-attribute tables (coupled resampling) ────────────────
    # Resampling (start_hour, duration, intensity) jointly per (period, type)
    # preserves their correlation (afternoon = short = intense), which is what
    # sharpens the diurnal occupancy cycle.
    event_attr_samples: dict[str, np.ndarray] = {}
    event_attr_columns: list[str] = []
    if config.couple_event_attrs and config.start_hour_column in df.columns \
            and config.duration_column in df.columns:
        cols = [config.start_hour_column, config.duration_column]
        if has_intensity:
            cols.append(config.intensity_column)
        # Also couple the spatial-extent retrieval features so the generation
        # token carries real co-sampled values (not type medians) — medians
        # under-represent the right-skewed wet-area tail and cause a dry bias.
        for extra in ("total_volume", "peak_intensity", "wet_area_mean", "wet_area_max",
                      "peak24_areal"):
            if extra in df.columns and extra not in cols:
                cols.append(extra)
        mat = df[cols].to_numpy(dtype=float)
        finite_rows = np.isfinite(mat).all(axis=1)
        # The id of the catalog event each tuple comes from rides along (it is
        # never a sampled attribute): the tail rule uses it to exclude the
        # token's own source from the analog pool, and diagnostics count how
        # many distinct sources an ensemble drew on.
        if "event_id" in df.columns:
            cols = cols + ["source_event_id"]
            mat = np.column_stack([mat, df["event_id"].to_numpy(dtype=float)])
        event_attr_columns = cols

        def _store_attrs(key: str, mask: np.ndarray) -> None:
            rows = mat[mask & finite_rows]
            if len(rows) > 0:
                event_attr_samples[key] = rows

        type_vals = types.values
        _store_attrs("__global__", np.ones(len(df), dtype=bool))
        for s in states:
            _store_attrs(s, type_vals == s)
        if mode:
            pv = period_ser.values
            for p in periods:
                for s in states:
                    _store_attrs(f"{p}|{s}", (pv == p) & (type_vals == s))

    return SemiMarkovModel(
        states=states,
        transition_matrices=transition_matrices,
        duration_distributions=duration_dists,
        gap_distributions=gap_dists,
        config=config,
        initial_probs=initial_probs,
        intensity_distributions=intensity_dists,
        start_hour_distributions=start_hour_dists,
        initial_probs_by_period=initial_probs_by_period,
        regime_transition=regime_transition,
        regime_initial=regime_initial,
        event_attr_samples=event_attr_samples,
        event_attr_columns=event_attr_columns,
        wet_run_distributions=wet_run_dists,
        dry_run_distributions=dry_run_dists,
        active_gap_distributions=active_gap_dists,
        transition_counts=transition_counts,
        type_marginals_by_period=type_marginals,
        period_type_counts=period_type_counts,
        gap_phase_samples=gap_phase,
    )
