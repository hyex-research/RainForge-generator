"""Generation module — instantiate and stitch precipitation fields."""

from .augment import (
    SYMMETRIES, AugmentationConfig, admissible_symmetries, apply_symmetry, draw_symmetry,
    pool_geometry, sample_warp, storm_geometry, summarize_augmentation, symmetry_ratios, warp_field,
)
from .design import (
    DesignStormConfig, eligible_templates, order_by_dissimilarity, synthesize_design_storms,
)
from .diagnostics import effective_number, summarize_instantiation
from .instantiate import (
    instantiate_event,
    instantiate_event_with_transform,
    summarize_transforms,
)
from .instantiator import TokenInstantiator
from .models import PostprocessConfig
from .postprocess import postprocess_generated_cube
from .stitch import stitch_events
from .transpose import (
    ClimatologyMask,
    TranspositionConfig,
    build_climatology_mask_from_events,
    build_climatology_mask_from_record,
    candidate_shifts,
    domain_diagonal_km,
    footprint_radius_km,
    grid_cell_km,
    shift_radius_km,
    sample_shift,
    shift_2d,
    shift_field,
)

__all__ = [
    "SYMMETRIES",
    "AugmentationConfig",
    "admissible_symmetries",
    "apply_symmetry",
    "draw_symmetry",
    "symmetry_ratios",
    "pool_geometry",
    "sample_warp",
    "storm_geometry",
    "summarize_augmentation",
    "warp_field",
    "instantiate_event",
    "instantiate_event_with_transform",
    "summarize_transforms",
    "summarize_instantiation",
    "effective_number",
    "stitch_events",
    "postprocess_generated_cube",
    "PostprocessConfig",
    "TokenInstantiator",
    "TranspositionConfig",
    "ClimatologyMask",
    "build_climatology_mask_from_record",
    "build_climatology_mask_from_events",
    "candidate_shifts",
    "footprint_radius_km",
    "grid_cell_km",
    "shift_radius_km",
    "sample_shift",
    "shift_field",
    "shift_2d",
    "domain_diagonal_km",
    "DesignStormConfig",
    "eligible_templates",
    "order_by_dissimilarity",
    "synthesize_design_storms",
]
