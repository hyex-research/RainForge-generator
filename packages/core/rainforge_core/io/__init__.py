"""I/O module — read, normalize, profile, and save precipitation data."""

from .loader import load_dataset
from .models import DatasetProfile, DimMapping, MonthlyStats, NormalizeConfig
from ..exceptions import ValidationError
from .normalize import normalize_dataset
from .profile import profile_dataset, save_profile_json
from .writer import save_project_dataset

__all__ = [
    "load_dataset",
    "normalize_dataset",
    "profile_dataset",
    "save_project_dataset",
    "save_profile_json",
    "DatasetProfile",
    "DimMapping",
    "MonthlyStats",
    "NormalizeConfig",
    "ValidationError",
]
