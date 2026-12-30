"""Data structures for the generation module."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PostprocessConfig:
    """Post-processing options for the generated cube."""

    clip_min: float = 0.0
    """Clip values below this threshold (ensures non-negativity)."""

    clip_max: float | None = None
    """Optional upper clip (e.g. physical max intensity). *None* = no cap."""

    small_value_threshold: float = 1e-4
    """Values below this are zeroed out (removes near-zero noise from scaling)."""
