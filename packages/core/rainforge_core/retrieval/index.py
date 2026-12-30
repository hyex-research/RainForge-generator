"""Build a retrieval index from a historical event catalog."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..exceptions import ValidationError
from .models import RetrievalConfig


@dataclass
class RetrievalIndex:
    """Pre-computed index for fast event retrieval.

    Stores the standardization parameters and the feature matrix so that
    distance computation at query time is cheap.
    """

    catalog: pd.DataFrame
    config: RetrievalConfig
    feature_matrix: np.ndarray  # (N, F) z-score standardized
    means: np.ndarray           # (F,)
    stds: np.ndarray            # (F,)
    weights: np.ndarray         # (F,)

    @property
    def n_events(self) -> int:
        return len(self.catalog)


def build_retrieval_index(
    catalog: pd.DataFrame,
    config: RetrievalConfig | None = None,
) -> RetrievalIndex:
    """Pre-compute feature matrix and standardization from a typed catalog.

    Parameters
    ----------
    catalog : pd.DataFrame
        Historical event catalog with at least the columns listed in
        ``config.features``.
    config : RetrievalConfig, optional

    Returns
    -------
    RetrievalIndex
    """
    if config is None:
        config = RetrievalConfig()

    missing = set(config.features) - set(catalog.columns)
    if missing:
        raise ValidationError(
            f"Catalog missing required feature columns: {sorted(missing)}"
        )

    X = catalog[config.features].values.astype(float)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    # Avoid division by zero for constant features
    stds[stds == 0] = 1.0
    X_std = (X - means) / stds

    # Weights
    if config.feature_weights is not None:
        w = np.array([
            config.feature_weights.get(f, 1.0) for f in config.features
        ])
    else:
        w = np.ones(len(config.features))
    w = w / w.sum()  # normalize

    return RetrievalIndex(
        catalog=catalog.reset_index(drop=True),
        config=config,
        feature_matrix=X_std,
        means=means,
        stds=stds,
        weights=w,
    )
