"""Configuration for semi-Markov model fitting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class ModelConfig:
    """Parameters for fitting a semi-Markov event sequence model."""

    event_type_column: str = "event_type"
    """Column containing the event type label."""

    start_time_column: str = "start_time"
    end_time_column: str = "end_time"
    duration_column: str = "duration_hours"

    condition_on: Optional[Literal["month", "season"]] = None
    """Period conditioning for a *cyclostationary* semi-Markov model. When set,
    the transition matrices, initial-state distribution, dry-gap (arrival),
    duration, and intensity distributions are all fitted **per period** so the
    generator reproduces the seasonal cycle:

    - ``"season"``: four periods DJF / MAM / JJA / SON (robust, recommended).
    - ``"month"``:  twelve calendar-month periods (sharper, needs more data).

    Requires a ``month`` column (``"season"`` also uses a ``season`` column if
    present). ``None`` = stationary across the year."""

    gap_mode: Literal["per_type", "global"] = "per_type"
    """``"per_type"``: fit gap distributions per preceding event type.
    ``"global"``: fit a single gap distribution for all events."""

    intensity_column: str = "mean_intensity"
    """Column with each event's domain-mean intensity. Used to fit per-type
    empirical intensity distributions so that generated events can be rescaled
    to a sampled intensity (controls the volume distribution instead of letting
    it drift with temporal stretching). Ignored if the column is absent."""

    condition_start_hour: bool = True
    """If True, fit per-type empirical distributions of the event start hour and
    condition synthetic onset times on them during sampling (reproduces the
    diurnal cycle). Automatically a no-op when no ``start_hour`` column exists."""

    start_hour_column: str = "start_hour"
    """Column holding the hour-of-day (0-23) of each event's start."""

    couple_event_attrs: bool = False
    """Couple each event's (start_hour, duration, mean_intensity) by resampling
    them jointly per (period, type) from real events, instead of from independent
    marginals. Preserves the empirical onset-duration-intensity correlation
    (e.g. afternoon storms are short and intense), which is what sharpens the
    diurnal occupancy cycle — the final occupancy width is set by the *sampled*
    duration, so the coupling must happen here, not only in retrieval."""

    daily_regime: bool = False
    """Enable a *daily-scale* active/quiescent regime that clusters event arrivals
    into multi-day wet/dry spells (the renewal gap alone gives near-Poisson,
    under-clustered arrivals). Fitted as an alternating renewal of observed
    wet-day-run and dry-day-run lengths plus a within-spell gap distribution; at
    generation the cursor jumps over quiescent (dry-day) runs. Operates on the
    *day* clock (unlike ``regime_switching`` which mis-fired on the event clock)
    and composes with ``condition_on``. Only the arrival/gap step changes — the
    event sequence, retrieval, instantiation and stitching are untouched."""

    regime_switching: bool = False
    """Enable a hidden 2-state arrival regime (active/quiescent) that persists
    across events and modulates the dry-gap distribution. A renewal-gap
    semi-Markov produces near-Poisson, under-clustered arrivals; the regime adds
    the multi-day persistence and storm clustering observed in real records
    (it composes with ``condition_on``). Fitted by hard-thresholding gaps.
    NOTE: superseded by ``daily_regime`` (correct timescale); kept for ablation."""

    regime_threshold_quantile: float = 0.6
    """Gap quantile splitting the *active* (short-gap) from the *quiescent*
    (long-gap) regime when labelling the historical sequence for fitting."""

    max_fit_gap_hours: Optional[float] = None
    """Drop dry gaps longer than this from the fitted gap distributions. Needed
    when the training record has a hole (e.g. held-out years in a blocked
    cross-validation): the gap between the last event before the hole and the
    first after it is an artefact of the split, not a dry spell. ``None`` keeps
    every gap."""

    min_events: int = 3
    """Minimum number of events required to fit a model."""

    # ── Sequencing options added in the v5 revision (2026-12). The defaults are
    # the RainForge v1.0 configuration (run R3 of the revision); the v5
    # behaviour is ``ModelConfig(**LEGACY_SEQUENCING)`` and is reproduced bit for
    # bit. See docs of each option. ───────────────────────────────────────────

    gap_convention: Literal["legacy", "dry_hours"] = "dry_hours"
    """How the fitted gap is measured. The catalogue ``end_time`` is the last wet
    hour, while the sampler places the next onset ``gap`` hours after the end of
    the last wet hour (``start + duration``). ``"legacy"`` fits next start minus
    ``end_time`` (= dry hours + 1), so every synthetic dry spell is one hour too
    long; ``"dry_hours"`` fits the number of dry hours, consistent with the
    sampler."""

    gap_month: Literal["legacy", "first_dry_hour"] = "first_dry_hour"
    """Calendar period that keys the gap distribution. ``"legacy"``: the fit uses
    the start month of the preceding event while the sampler uses the month of
    the cursor (the first dry hour). ``"first_dry_hour"``: both use the month of
    the first dry hour after the preceding event."""

    transition_pairs: Literal["legacy_filtered", "adjacent"] = "adjacent"
    """Which event pairs the period transition matrices count. ``"legacy_filtered"``:
    the events of one period are filtered first and consecutive rows of that
    subsequence are paired (the last event of a month in one year is paired with
    the first event of the same month in the next year; truly adjacent pairs that
    straddle a month are counted nowhere). ``"adjacent"``: only truly adjacent
    events of one continuous record segment are paired, then grouped by
    ``transition_month``. A segment ends where the gap exceeds
    ``max_fit_gap_hours`` (a hole in the training record) or where an optional
    ``segment_id`` column changes."""

    transition_month: Literal["origin", "destination"] = "destination"
    """Period of an adjacent pair: start month of the earlier (origin) or of the
    later (destination) event. ``"destination"`` goes with
    ``sequence_order="destination"``."""

    empty_row: Literal["uniform", "month_marginal"] = "month_marginal"
    """What a transition row without any observed pair becomes. ``"uniform"``: the
    sampler draws the next type uniformly from all types. ``"month_marginal"``: the
    row is the period's type frequency among the destinations of its pairs."""

    sequence_order: Literal["legacy", "destination"] = "destination"
    """Order of the draws for each event. ``"legacy"``: the event's type is drawn at
    the end of the previous event (keyed by the previous event's start period),
    then the gap, then the attributes (keyed by the period of the gap start).
    ``"destination"``: the gap first, then the type and the attributes, both keyed
    by the period of the tentative onset (before onset alignment). This is a
    different parameterisation of the conditional distributions, not an
    equivalent reordering of the legacy one."""

    type_sampling: Literal["markov", "month_marginal"] = "markov"
    """``"markov"``: the next type depends on the previous type and the period.
    ``"month_marginal"``: the next type is drawn from the period's type frequency
    only (no dependence on the previous type)."""

    snap_rule: Literal["nearest", "min_dry", "redraw"] = "nearest"
    """How onset alignment treats the dry gap to the previous event.
    ``"nearest"`` (v5): move to the nearest occurrence of the target hour, which
    can shorten the gap below the event definition's bridging limit, so that
    re-extraction merges the two events. ``"min_dry"`` (X1b): take the backward
    candidate only if it leaves at least ``snap_min_dry_hours`` dry hours,
    otherwise move forward. ``"redraw"`` (X1c): keep the attribute row and the
    target hour; when the nearest candidate leaves fewer than
    ``snap_min_dry_hours`` dry hours, redraw the gap (same distribution) up to
    ``snap_redraw_max`` times, accepting a redraw only if its tentative onset
    stays in the attribute period and its nearest candidate is long enough;
    if every redraw fails, move the original onset forward. The first event of a
    sequence has no previous event and always uses ``"nearest"``."""

    snap_min_dry_hours: float = 13.0
    """Shortest dry gap the alignment may leave (the bridging limit + 1 h)."""

    snap_redraw_max: int = 10
    """``snap_rule="redraw"``: maximum number of gap redraws (K)."""

    timing: Literal["align", "phase"] = "align"
    """How the onset of each event after the first is placed.
    ``"align"`` (v5): draw the gap, then move the onset to the start hour of the
    attribute row (``snap_rule``). ``"phase"`` (R7): draw the gap from observed
    gaps whose previous event ended at a similar hour of the same month, place
    the onset at cursor + gap without alignment, and draw the attribute row of
    (destination month, type) whose start hour is close to the actual onset
    hour. Needs ``sequence_order="destination"`` and coupled attributes; the
    first event of a sequence is still aligned."""

    phase_windows_h: tuple[int, ...] = (0, 1, 2, 3, 4, 6)
    """``timing="phase"``: circular hour distances tried in turn, for the end
    hour of the gap pool and for the start hour of the attribute rows."""

    phase_min_pool: int = 10
    """``timing="phase"``: a window level is used only when it holds at least
    this many gaps (rows); otherwise the next level, and after the last one the
    whole month pool (as in ``timing="align"``)."""


LEGACY_SEQUENCING: dict = {
    "gap_convention": "legacy",
    "gap_month": "legacy",
    "transition_pairs": "legacy_filtered",
    "transition_month": "origin",
    "empty_row": "uniform",
    "sequence_order": "legacy",
}
"""Sequencing options of the v5 sampler (before the v1.0 freeze). With the same
other settings, ``ModelConfig(**LEGACY_SEQUENCING, ...)`` reproduces v5 runs bit
for bit; type_sampling, snap_rule and timing already default to v5 values."""
