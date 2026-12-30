"""Data structures for the semi-Markov model and validation results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .config import ModelConfig

# Calendar-month -> meteorological season (DJF/MAM/JJA/SON).
_SEASON_OF_MONTH = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}


def period_of(month: int, mode: Optional[str]) -> str:
    """Map a calendar month to its conditioning period key.

    ``"season"`` -> DJF/MAM/JJA/SON, ``"month"`` -> ``"1"``..``"12"``,
    anything else (incl. ``None``) -> ``"all"`` (the stationary key).
    """
    if mode == "season":
        return _SEASON_OF_MONTH[int(month)]
    if mode == "month":
        return str(int(month))
    return "all"


@dataclass
class EmpiricalDistribution:
    """Stores raw samples for empirical resampling."""

    samples: np.ndarray  # 1-D array of observed values

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        """Draw *size* values with replacement."""
        return rng.choice(self.samples, size=size, replace=True)

    def mean(self) -> float:
        return float(np.mean(self.samples))

    def median(self) -> float:
        return float(np.median(self.samples))

    def to_dict(self) -> dict:
        """Summary statistics (no raw samples)."""
        return {
            "count": len(self.samples),
            "mean": round(self.mean(), 2),
            "median": round(self.median(), 2),
            "min": round(float(np.min(self.samples)), 2),
            "max": round(float(np.max(self.samples)), 2),
        }

    def to_serializable(self) -> dict:
        """Full serialization including raw samples."""
        return {"samples": self.samples.tolist()}

    @classmethod
    def from_serializable(cls, data: dict) -> EmpiricalDistribution:
        return cls(samples=np.array(data["samples"], dtype=float))


@dataclass
class SemiMarkovModel:
    """Fitted semi-Markov event sequence model.

    Attributes
    ----------
    states : list[str]
        Ordered list of event type labels (defines matrix row/col order).
    transition_matrices : dict[str, np.ndarray]
        Key ``"all"`` for unconditional, or ``"1"``..``"12"`` for monthly.
        Each matrix is ``(n_states, n_states)`` with rows summing to 1.
    duration_distributions : dict[str, EmpiricalDistribution]
        One per event type.
    gap_distributions : dict[str, EmpiricalDistribution]
        One per event type (``gap_mode="per_type"``) or single key
        ``"__global__"`` (``gap_mode="global"``).
    config : ModelConfig
        Config used during fitting.
    initial_probs : np.ndarray
        Starting state probabilities (relative frequency of first events).
    """

    states: list[str]
    transition_matrices: dict[str, np.ndarray]
    duration_distributions: dict[str, EmpiricalDistribution]
    gap_distributions: dict[str, EmpiricalDistribution]
    config: ModelConfig
    initial_probs: np.ndarray
    intensity_distributions: dict[str, EmpiricalDistribution] = field(default_factory=dict)
    """Per-type empirical distribution of event mean intensity. Empty when the
    catalog had no intensity column."""
    start_hour_distributions: dict[str, EmpiricalDistribution] = field(default_factory=dict)
    """Per-type empirical distribution of event start hour (0-23). Empty when
    the catalog had no start-hour column or diurnal conditioning was disabled."""
    initial_probs_by_period: dict[str, np.ndarray] = field(default_factory=dict)
    """Per-period initial-state distribution (seasonal conditioning). Empty when
    ``condition_on`` is None. Keys are period labels (e.g. ``"JJA"`` / ``"7"``)."""
    regime_transition: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    """(n_regimes x n_regimes) transition matrix of the hidden arrival regime.
    Empty when ``regime_switching`` is off. Regime-specific gap distributions are
    stored in ``gap_distributions`` under keys ``"<period>|R<r>"`` / ``"R<r>"``."""
    regime_initial: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Initial-regime distribution (empty when regime switching is off)."""
    event_attr_samples: dict[str, np.ndarray] = field(default_factory=dict)
    """Joint event-attribute tables (N x C arrays) for coupled resampling, keyed
    by ``"<period>|<type>"`` / ``<type>`` / ``"__global__"``. Columns are given by
    ``event_attr_columns``. Empty when ``couple_event_attrs`` is off."""
    event_attr_columns: list[str] = field(default_factory=list)
    """Column order of ``event_attr_samples`` rows (e.g. start_hour, duration,
    mean_intensity)."""
    wet_run_distributions: dict[str, EmpiricalDistribution] = field(default_factory=dict)
    """Daily-regime: empirical lengths (in days) of consecutive active (wet) day
    runs, keyed by period / ``"__global__"``. Empty when ``daily_regime`` off."""
    dry_run_distributions: dict[str, EmpiricalDistribution] = field(default_factory=dict)
    """Daily-regime: empirical lengths (in days) of consecutive quiescent (dry)
    day runs."""
    active_gap_distributions: dict[str, EmpiricalDistribution] = field(default_factory=dict)
    """Daily-regime: within-spell inter-event gaps (hours) — events that do not
    straddle a dry day."""
    transition_counts: dict[str, np.ndarray] = field(default_factory=dict)
    """Pair counts behind ``transition_matrices`` (same keys). A row with zero
    count is a row without observed support, whatever it was filled with."""
    type_marginals_by_period: dict[str, np.ndarray] = field(default_factory=dict)
    """Per-period type frequency among the destinations of the counted pairs
    (key ``"all"`` pools every pair). Used by ``empty_row="month_marginal"`` and
    ``type_sampling="month_marginal"``."""
    period_type_counts: dict[str, np.ndarray] = field(default_factory=dict)
    """Number of catalogue events of each type starting in each period (key
    ``"all"`` for the whole record). Tells which types a period ever had."""
    gap_phase_samples: dict[str, np.ndarray] = field(default_factory=dict)
    """``timing="phase"``: the gaps of ``gap_distributions`` with the hour of
    the first dry hour before each (N x 2 array: gap, hour), keyed like the
    period gap pools (``"<period>"`` and ``"__global__"``)."""

    @property
    def n_states(self) -> int:
        return len(self.states)

    def state_index(self, state: str) -> int:
        return self.states.index(state)

    def period_of(self, month: int) -> str:
        """Conditioning-period label for a calendar month (``"all"`` if off)."""
        return period_of(month, self.config.condition_on)

    @staticmethod
    def resolve_dist(
        dists: dict[str, EmpiricalDistribution], period: str, state: str
    ) -> Optional[EmpiricalDistribution]:
        """Look up a per-period-per-type distribution with graceful fallback.

        Tries ``"<period>|<state>"`` (period-specific), then ``state`` (pooled
        over periods), then ``"__global__"``, then any available entry.
        """
        for key in (f"{period}|{state}", state, "__global__"):
            if key in dists:
                return dists[key]
        return next(iter(dists.values())) if dists else None

    @staticmethod
    def resolve_gap(
        dists: dict[str, EmpiricalDistribution], period: str, regime: int
    ) -> Optional[EmpiricalDistribution]:
        """Resolve a gap distribution by (period, regime) with fallback.

        Tries ``"<period>|R<regime>"`` -> ``"R<regime>"`` -> ``"<period>"`` ->
        ``"__global__"`` -> any entry.
        """
        for key in (f"{period}|R{regime}", f"R{regime}", period, "__global__"):
            if key in dists:
                return dists[key]
        return next(iter(dists.values())) if dists else None

    @staticmethod
    def resolve_run(
        dists: dict[str, EmpiricalDistribution], period: str
    ) -> Optional[EmpiricalDistribution]:
        """Resolve a per-period daily-regime distribution with global fallback."""
        for key in (period, "__global__"):
            if key in dists:
                return dists[key]
        return next(iter(dists.values())) if dists else None

    def resolve_attrs(self, period: str, state: str) -> Optional[np.ndarray]:
        """Joint event-attribute table for (period, state) with fallback.

        Tries ``"<period>|<state>"`` -> ``<state>`` -> ``"__global__"``.
        """
        for key in (f"{period}|{state}", state, "__global__"):
            arr = self.event_attr_samples.get(key)
            if arr is not None and len(arr) > 0:
                return arr
        return None

    def summary(self) -> dict:
        """Return a JSON-serializable summary of the model (no raw data)."""
        tm_summary = {}
        for key, mat in self.transition_matrices.items():
            tm_summary[key] = {
                "shape": list(mat.shape),
                "nonzero_entries": int(np.count_nonzero(mat)),
            }

        return {
            "n_states": self.n_states,
            "states": self.states,
            "condition_on": self.config.condition_on,
            "gap_mode": self.config.gap_mode,
            "initial_probs": {
                s: round(float(p), 4)
                for s, p in zip(self.states, self.initial_probs)
            },
            "transition_matrices": tm_summary,
            "duration_distributions": {
                s: d.to_dict() for s, d in self.duration_distributions.items()
            },
            "gap_distributions": {
                s: d.to_dict() for s, d in self.gap_distributions.items()
            },
            "intensity_distributions": {
                s: d.to_dict() for s, d in self.intensity_distributions.items()
            },
            "diurnal_conditioned": bool(self.start_hour_distributions)
            and self.config.condition_start_hour,
        }

    def save_summary(self, path: str) -> None:
        """Save a human-readable summary (no raw samples)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.summary(), indent=2) + "\n")

    # ------------------------------------------------------------------
    # Full save / load (includes all raw data for exact reconstruction)
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Serialize the full model to a JSON file.

        Includes transition matrices, raw distribution samples, config,
        and initial probabilities — everything needed to reconstruct the
        model and resume sampling without re-fitting.

        Parameters
        ----------
        path : str
            Output file path (typically ``model.json``).
        """
        data = {
            "states": self.states,
            "initial_probs": self.initial_probs.tolist(),
            "initial_probs_by_period": {
                k: v.tolist() for k, v in self.initial_probs_by_period.items()
            },
            "regime_transition": self.regime_transition.tolist(),
            "regime_initial": self.regime_initial.tolist(),
            "event_attr_columns": self.event_attr_columns,
            "event_attr_samples": {
                k: v.tolist() for k, v in self.event_attr_samples.items()
            },
            "wet_run_distributions": {
                k: v.to_serializable() for k, v in self.wet_run_distributions.items()
            },
            "dry_run_distributions": {
                k: v.to_serializable() for k, v in self.dry_run_distributions.items()
            },
            "active_gap_distributions": {
                k: v.to_serializable() for k, v in self.active_gap_distributions.items()
            },
            "transition_matrices": {
                k: v.tolist() for k, v in self.transition_matrices.items()
            },
            "transition_counts": {
                k: v.tolist() for k, v in self.transition_counts.items()
            },
            "type_marginals_by_period": {
                k: v.tolist() for k, v in self.type_marginals_by_period.items()
            },
            "period_type_counts": {
                k: v.tolist() for k, v in self.period_type_counts.items()
            },
            "gap_phase_samples": {
                k: v.tolist() for k, v in self.gap_phase_samples.items()
            },
            "duration_distributions": {
                k: v.to_serializable()
                for k, v in self.duration_distributions.items()
            },
            "gap_distributions": {
                k: v.to_serializable()
                for k, v in self.gap_distributions.items()
            },
            "intensity_distributions": {
                k: v.to_serializable()
                for k, v in self.intensity_distributions.items()
            },
            "start_hour_distributions": {
                k: v.to_serializable()
                for k, v in self.start_hour_distributions.items()
            },
            "config": {
                "event_type_column": self.config.event_type_column,
                "start_time_column": self.config.start_time_column,
                "end_time_column": self.config.end_time_column,
                "duration_column": self.config.duration_column,
                "condition_on": self.config.condition_on,
                "gap_mode": self.config.gap_mode,
                "intensity_column": self.config.intensity_column,
                "condition_start_hour": self.config.condition_start_hour,
                "start_hour_column": self.config.start_hour_column,
                "couple_event_attrs": self.config.couple_event_attrs,
                "daily_regime": self.config.daily_regime,
                "regime_switching": self.config.regime_switching,
                "regime_threshold_quantile": self.config.regime_threshold_quantile,
                "max_fit_gap_hours": self.config.max_fit_gap_hours,
                "min_events": self.config.min_events,
                "gap_convention": self.config.gap_convention,
                "gap_month": self.config.gap_month,
                "transition_pairs": self.config.transition_pairs,
                "transition_month": self.config.transition_month,
                "empty_row": self.config.empty_row,
                "sequence_order": self.config.sequence_order,
                "type_sampling": self.config.type_sampling,
                "snap_rule": self.config.snap_rule,
                "snap_min_dry_hours": self.config.snap_min_dry_hours,
                "snap_redraw_max": self.config.snap_redraw_max,
                "timing": self.config.timing,
                "phase_windows_h": list(self.config.phase_windows_h),
                "phase_min_pool": self.config.phase_min_pool,
            },
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: str) -> SemiMarkovModel:
        """Load a model from a JSON file written by :meth:`save`.

        Parameters
        ----------
        path : str
            Path to the saved model JSON.

        Returns
        -------
        SemiMarkovModel
            Fully reconstructed model ready for sampling.

        Example
        -------
        >>> model = SemiMarkovModel.load("output/model.json")
        >>> synth = sample_event_sequence(model, "2025-01-01", "2025-12-31")
        """
        raw = json.loads(Path(path).read_text())

        cfg_raw = raw["config"]
        config = ModelConfig(
            event_type_column=cfg_raw["event_type_column"],
            start_time_column=cfg_raw["start_time_column"],
            end_time_column=cfg_raw["end_time_column"],
            duration_column=cfg_raw["duration_column"],
            condition_on=cfg_raw["condition_on"],
            gap_mode=cfg_raw["gap_mode"],
            intensity_column=cfg_raw.get("intensity_column", "mean_intensity"),
            condition_start_hour=cfg_raw.get("condition_start_hour", True),
            start_hour_column=cfg_raw.get("start_hour_column", "start_hour"),
            couple_event_attrs=cfg_raw.get("couple_event_attrs", False),
            daily_regime=cfg_raw.get("daily_regime", False),
            regime_switching=cfg_raw.get("regime_switching", False),
            regime_threshold_quantile=cfg_raw.get("regime_threshold_quantile", 0.6),
            max_fit_gap_hours=cfg_raw.get("max_fit_gap_hours"),
            min_events=cfg_raw["min_events"],
            gap_convention=cfg_raw.get("gap_convention", "legacy"),
            gap_month=cfg_raw.get("gap_month", "legacy"),
            transition_pairs=cfg_raw.get("transition_pairs", "legacy_filtered"),
            transition_month=cfg_raw.get("transition_month", "origin"),
            empty_row=cfg_raw.get("empty_row", "uniform"),
            sequence_order=cfg_raw.get("sequence_order", "legacy"),
            type_sampling=cfg_raw.get("type_sampling", "markov"),
            snap_rule=cfg_raw.get("snap_rule", "nearest"),
            snap_min_dry_hours=cfg_raw.get("snap_min_dry_hours", 13.0),
            snap_redraw_max=cfg_raw.get("snap_redraw_max", 10),
            timing=cfg_raw.get("timing", "align"),
            phase_windows_h=tuple(cfg_raw.get("phase_windows_h", (0, 1, 2, 3, 4, 6))),
            phase_min_pool=cfg_raw.get("phase_min_pool", 10),
        )

        return cls(
            states=raw["states"],
            initial_probs=np.array(raw["initial_probs"], dtype=float),
            initial_probs_by_period={
                k: np.array(v, dtype=float)
                for k, v in raw.get("initial_probs_by_period", {}).items()
            },
            regime_transition=np.array(raw.get("regime_transition", []), dtype=float),
            regime_initial=np.array(raw.get("regime_initial", []), dtype=float),
            event_attr_columns=raw.get("event_attr_columns", []),
            event_attr_samples={
                k: np.array(v, dtype=float)
                for k, v in raw.get("event_attr_samples", {}).items()
            },
            wet_run_distributions={
                k: EmpiricalDistribution.from_serializable(v)
                for k, v in raw.get("wet_run_distributions", {}).items()
            },
            dry_run_distributions={
                k: EmpiricalDistribution.from_serializable(v)
                for k, v in raw.get("dry_run_distributions", {}).items()
            },
            active_gap_distributions={
                k: EmpiricalDistribution.from_serializable(v)
                for k, v in raw.get("active_gap_distributions", {}).items()
            },
            transition_matrices={
                k: np.array(v, dtype=float)
                for k, v in raw["transition_matrices"].items()
            },
            transition_counts={
                k: np.array(v, dtype=float)
                for k, v in raw.get("transition_counts", {}).items()
            },
            type_marginals_by_period={
                k: np.array(v, dtype=float)
                for k, v in raw.get("type_marginals_by_period", {}).items()
            },
            period_type_counts={
                k: np.array(v, dtype=float)
                for k, v in raw.get("period_type_counts", {}).items()
            },
            gap_phase_samples={
                k: np.array(v, dtype=float).reshape(-1, 2)
                for k, v in raw.get("gap_phase_samples", {}).items()
            },
            duration_distributions={
                k: EmpiricalDistribution.from_serializable(v)
                for k, v in raw["duration_distributions"].items()
            },
            gap_distributions={
                k: EmpiricalDistribution.from_serializable(v)
                for k, v in raw["gap_distributions"].items()
            },
            intensity_distributions={
                k: EmpiricalDistribution.from_serializable(v)
                for k, v in raw.get("intensity_distributions", {}).items()
            },
            start_hour_distributions={
                k: EmpiricalDistribution.from_serializable(v)
                for k, v in raw.get("start_hour_distributions", {}).items()
            },
            config=config,
        )


@dataclass
class ValidationReport:
    """Comparison metrics between observed and simulated event sequences."""

    n_observed: int
    n_simulated: int
    type_frequency_observed: dict[str, float]
    type_frequency_simulated: dict[str, float]
    duration_mean_observed: dict[str, float]
    duration_mean_simulated: dict[str, float]
    gap_mean_observed: float
    gap_mean_simulated: float
    transition_rmse: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "n_observed": self.n_observed,
            "n_simulated": self.n_simulated,
            "type_frequency_observed": self.type_frequency_observed,
            "type_frequency_simulated": self.type_frequency_simulated,
            "duration_mean_observed": self.duration_mean_observed,
            "duration_mean_simulated": self.duration_mean_simulated,
            "gap_mean_observed": round(self.gap_mean_observed, 2),
            "gap_mean_simulated": round(self.gap_mean_simulated, 2),
            "transition_rmse": (
                round(self.transition_rmse, 4)
                if self.transition_rmse is not None
                else None
            ),
        }
