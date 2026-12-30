"""Rule-based event type assignment via interpretable binning."""

from __future__ import annotations

import pandas as pd

from ..exceptions import ValidationError
from .models import BinSpec, RuleTypeConfig


def _bin_values(series: pd.Series, spec: BinSpec, prefix: str) -> pd.Series:
    """Assign each value in *series* to a 1-indexed bin and return labels."""
    edges = sorted(spec.edges)
    # pd.cut with (-inf, e1], (e1, e2], ..., (eN, inf)
    bins = [float("-inf")] + edges + [float("inf")]
    labels = [f"{prefix}{i}" for i in range(1, len(bins))]
    return pd.cut(series, bins=bins, labels=labels).astype(str)


def assign_event_types_rule_based(
    catalog: pd.DataFrame,
    config: RuleTypeConfig | None = None,
) -> pd.DataFrame:
    """Assign interpretable ``event_type`` labels via rule-based binning.

    The label is built by concatenating:
    ``<season>_int<bin>_dur<bin>[_area<bin>]``

    Parameters
    ----------
    catalog : pd.DataFrame
        Event catalog as produced by ``EventCatalog.to_dataframe()``.
    config : RuleTypeConfig, optional
        Binning parameters. Defaults produce sensible bins.

    Returns
    -------
    pd.DataFrame
        Copy of *catalog* with an ``event_type`` column appended.
    """
    if config is None:
        config = RuleTypeConfig()

    required = {config.season_column, config.intensity_column, config.duration_column}
    if config.area_bins is not None:
        required.add(config.area_column)
    missing = required - set(catalog.columns)
    if missing:
        raise ValidationError(
            f"Catalog is missing required columns: {sorted(missing)}"
        )

    df = catalog.copy()

    season_part = df[config.season_column].astype(str)
    int_part = _bin_values(df[config.intensity_column], config.intensity_bins, "int")
    dur_part = _bin_values(df[config.duration_column], config.duration_bins, "dur")

    label = season_part + "_" + int_part + "_" + dur_part

    if config.area_bins is not None:
        area_part = _bin_values(df[config.area_column], config.area_bins, "area")
        label = label + "_" + area_part

    df["event_type"] = label
    return df
