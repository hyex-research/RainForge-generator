"""KMeans-based event type assignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ..exceptions import ValidationError
from .models import ClusterTypeConfig


def assign_event_types_cluster(
    catalog: pd.DataFrame,
    config: ClusterTypeConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Assign ``event_type`` labels via KMeans clustering.

    Features are z-score standardized before clustering.

    Parameters
    ----------
    catalog : pd.DataFrame
        Event catalog as produced by ``EventCatalog.to_dataframe()``.
    config : ClusterTypeConfig, optional
        Clustering parameters.

    Returns
    -------
    df : pd.DataFrame
        Copy of *catalog* with an ``event_type`` column (int, 0-indexed).
    summary : dict
        Cluster summary containing centers (original scale), counts, and
        feature names. Suitable for saving to JSON.
    """
    if config is None:
        config = ClusterTypeConfig()

    missing = set(config.features) - set(catalog.columns)
    if missing:
        raise ValidationError(
            f"Catalog is missing required feature columns: {sorted(missing)}"
        )

    X = catalog[config.features].values.astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(
        n_clusters=config.n_clusters,
        random_state=config.random_state,
        n_init=10,
    )
    labels = km.fit_predict(X_scaled)

    # Inverse-transform centers back to original scale
    centers_original = scaler.inverse_transform(km.cluster_centers_)

    df = catalog.copy()
    df["event_type"] = labels

    # Build summary
    unique, counts = np.unique(labels, return_counts=True)
    summary = {
        "n_clusters": config.n_clusters,
        "features": config.features,
        "clusters": [],
    }
    for cid in range(config.n_clusters):
        center_dict = {
            feat: round(float(centers_original[cid, i]), 4)
            for i, feat in enumerate(config.features)
        }
        count = int(counts[unique == cid][0]) if cid in unique else 0
        summary["clusters"].append({
            "cluster_id": cid,
            "count": count,
            "center": center_dict,
        })

    return df, summary
