"""Post-processing for the generated precipitation cube."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .models import PostprocessConfig


def postprocess_generated_cube(
    cube: xr.DataArray,
    config: PostprocessConfig | None = None,
) -> xr.DataArray:
    """Apply final corrections to the generated cube.

    Steps:
    1. Clip to ``[clip_min, clip_max]``.
    2. Zero out near-zero values below ``small_value_threshold``.

    Parameters
    ----------
    cube : xr.DataArray
        Raw stitched cube with dims ``(time, y, x)``.
    config : PostprocessConfig, optional

    Returns
    -------
    xr.DataArray
        Cleaned cube.
    """
    if config is None:
        config = PostprocessConfig()

    out = cube.clip(min=config.clip_min, max=config.clip_max)
    out = out.where(out >= config.small_value_threshold, 0.0)
    return out
