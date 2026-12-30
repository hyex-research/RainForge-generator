"""Basic validation of a semi-Markov model against a holdout sequence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ModelConfig
from .fit import _build_transition_matrix, _compute_gaps
from .types import SemiMarkovModel, ValidationReport


def validate_model(
    model: SemiMarkovModel,
    holdout_seq: pd.DataFrame,
) -> ValidationReport:
    """Compare model statistics against a holdout event sequence.

    Parameters
    ----------
    model : SemiMarkovModel
        Fitted model.
    holdout_seq : pd.DataFrame
        Holdout event catalog (same schema as training input).

    Returns
    -------
    ValidationReport
    """
    cfg = model.config
    types_col = cfg.event_type_column
    dur_col = cfg.duration_column

    df = holdout_seq.sort_values(cfg.start_time_column).reset_index(drop=True)

    # Type frequencies
    obs_freq = df[types_col].value_counts(normalize=True).to_dict()
    obs_freq = {k: round(v, 4) for k, v in obs_freq.items()}

    sim_freq = {
        s: round(float(p), 4) for s, p in zip(model.states, model.initial_probs)
    }

    # Duration means
    obs_dur: dict[str, float] = {}
    sim_dur: dict[str, float] = {}
    for s in model.states:
        obs_vals = df.loc[df[types_col] == s, dur_col].values
        obs_dur[s] = round(float(np.mean(obs_vals)), 2) if len(obs_vals) > 0 else 0.0
        sim_dur[s] = round(model.duration_distributions[s].mean(), 2)

    # Gap means
    obs_gaps = _compute_gaps(df, cfg)
    obs_gap_mean = float(obs_gaps.clip(lower=0).mean()) if len(obs_gaps) > 0 else 0.0
    all_train_gaps = []
    for d in model.gap_distributions.values():
        all_train_gaps.extend(d.samples.tolist())
    sim_gap_mean = float(np.mean(all_train_gaps)) if all_train_gaps else 0.0

    # Transition matrix RMSE
    tm_rmse = None
    if len(df) >= 2:
        obs_tm = _build_transition_matrix(df[types_col], model.states)
        train_tm = model.transition_matrices.get("all")
        if train_tm is not None:
            tm_rmse = float(np.sqrt(np.mean((obs_tm - train_tm) ** 2)))

    return ValidationReport(
        n_observed=len(df),
        n_simulated=0,  # caller can fill this after sampling
        type_frequency_observed=obs_freq,
        type_frequency_simulated=sim_freq,
        duration_mean_observed=obs_dur,
        duration_mean_simulated=sim_dur,
        gap_mean_observed=obs_gap_mean,
        gap_mean_simulated=sim_gap_mean,
        transition_rmse=tm_rmse,
    )
