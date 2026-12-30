"""Evaluation module — compare observed and simulated precipitation."""

from .distribution import compute_distribution_metrics
from .ensemble import compute_ensemble_metrics
from .event_metrics import compute_event_metrics
from .extremes import (
    annual_maxima, empirical_return_levels, fit_gev, gev_return_levels, gumbel_return_levels)
from .fields import (
    centroid_displacement,
    decorrelation_length,
    duration_maxima,
    intensity_quantiles,
    radial_power_spectrum,
    temporal_increment,
    variogram,
    wet_patch_sizes,
)
from .models import EvaluationReport
from .pot import bootstrap_ci, fit_pot, per_event_peaks, rl_from_pot, threshold_sweep
from .report import build_evaluation_report
from .scores import (
    compute_skill_scores,
    curve_rmse,
    distribution_distance,
    pbias,
)
from .spatial import compute_spatial_metrics

__all__ = [
    "compute_distribution_metrics",
    "compute_event_metrics",
    "compute_spatial_metrics",
    "compute_skill_scores",
    "compute_ensemble_metrics",
    "distribution_distance",
    "curve_rmse",
    "pbias",
    "radial_power_spectrum",
    "variogram",
    "wet_patch_sizes",
    "decorrelation_length",
    "centroid_displacement",
    "temporal_increment",
    "intensity_quantiles",
    "duration_maxima",
    "annual_maxima",
    "fit_gev",
    "gev_return_levels",
    "gumbel_return_levels",
    "empirical_return_levels",
    "per_event_peaks",
    "fit_pot",
    "rl_from_pot",
    "bootstrap_ci",
    "threshold_sweep",
    "build_evaluation_report",
    "EvaluationReport",
]
