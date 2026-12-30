"""Integration test: full io → events → states → models → retrieval → generation → evaluation pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.evaluation import (
    build_evaluation_report,
    compute_distribution_metrics,
)
from rainforge_core.events import (
    EventExtractionConfig,
    build_event_store,
    extract_events,
    label_event_series,
)
from rainforge_core.generation import (
    PostprocessConfig,
    instantiate_event,
    postprocess_generated_cube,
    stitch_events,
)
from rainforge_core.io import NormalizeConfig, load_dataset, normalize_dataset
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence
from rainforge_core.retrieval import (
    RetrievalConfig,
    build_retrieval_index,
    retrieve_similar_events,
    select_best_match,
)
from rainforge_core.states import RuleTypeConfig, assign_event_types_rule_based
from rainforge_core.states.models import BinSpec


def _make_synthetic_nc(path: Path) -> str:
    """Write a synthetic netCDF with a known event structure.

    200 hours, 4×4 grid:
      hours  0–9:   dry
      hours 10–30:  event A  (21h)
      hours 31–50:  dry
      hours 51–70:  event B  (20h)
      hours 71–80:  dry
      hours 81–95:  event C  (15h)
      hours 96–199: dry
    """
    rng = np.random.default_rng(77)
    nt, ny, nx = 200, 4, 4
    times = np.arange(nt, dtype="timedelta64[1h]") + np.datetime64("2020-07-01")
    data = np.zeros((nt, ny, nx), dtype="float32")
    data[10:31] = rng.uniform(1.0, 8.0, size=(21, ny, nx)).astype("float32")
    data[51:71] = rng.uniform(2.0, 12.0, size=(20, ny, nx)).astype("float32")
    data[81:96] = rng.uniform(0.5, 4.0, size=(15, ny, nx)).astype("float32")

    ds = xr.Dataset({
        "rain": xr.DataArray(
            data, dims=["time", "y", "x"],
            coords={
                "time": times,
                "y": np.arange(ny, dtype=float),
                "x": np.arange(nx, dtype=float),
            },
        )
    })
    nc_path = str(path / "synth.nc")
    ds.to_netcdf(nc_path)
    return nc_path


class TestFullPipeline:
    """End-to-end: every module in sequence, all artifacts validated."""

    def test_full_chain(self, tmp_path):
        out = tmp_path / "output"
        nc_path = _make_synthetic_nc(tmp_path)

        # ── 1. IO ────────────────────────────────────────────────────
        da_raw = load_dataset(nc_path, variable="rain")
        da = normalize_dataset(da_raw, NormalizeConfig(unit="mm/h"))
        assert da.name == "precip"
        assert set(da.dims) == {"time", "y", "x"}
        assert da.sizes["time"] == 200

        # ── 2. Events ────────────────────────────────────────────────
        catalog = extract_events(da, EventExtractionConfig(
            threshold=0.1, min_duration_hours=3, max_gap_hours=2,
        ))
        assert len(catalog) == 3

        df_cat = catalog.to_dataframe()
        labels = label_event_series(da, catalog)
        assert len(labels) == 200

        store = build_event_store(da, catalog, str(out / "slices"))
        assert len(store.event_paths) == 3

        # ── 3. States ────────────────────────────────────────────────
        df_typed = assign_event_types_rule_based(df_cat, RuleTypeConfig(
            intensity_bins=BinSpec(edges=[2.0]),
            duration_bins=BinSpec(edges=[18]),
        ))
        assert "event_type" in df_typed.columns

        # ── 4. Models ────────────────────────────────────────────────
        model = fit_semi_markov(df_typed, ModelConfig(gap_mode="global"))
        assert model.n_states > 0

        synth = sample_event_sequence(
            model, "2025-07-01", "2025-07-10", seed=0,
        )
        assert len(synth) > 0
        assert "event_type" in synth.columns

        # ── 5. Retrieval ─────────────────────────────────────────────
        ret_cfg = RetrievalConfig(
            match_event_type=False, month_window=None,
            features=["duration_hours"],
        )
        index = build_retrieval_index(df_typed, ret_cfg)

        matched_ids = []
        for _, row in synth.iterrows():
            token = pd.Series({
                "duration_hours": row["duration_hours"],
            })
            cands = retrieve_similar_events(token, index, top_k=3)
            assert len(cands) > 0
            best = select_best_match(cands)
            matched_ids.append(int(best["event_id"]))

        # ── 6. Generation ────────────────────────────────────────────
        inst = []
        for i, (_, row) in enumerate(synth.iterrows()):
            ev = instantiate_event(
                matched_ids[i], store.event_paths,
                target_duration=max(1, int(row["duration_hours"])),
            )
            inst.append(ev)

        cube = stitch_events(synth, inst, "2025-07-01", "2025-07-09T23:00")
        cube = postprocess_generated_cube(cube)

        assert set(cube.dims) == {"time", "y", "x"}
        expected_hours = 9 * 24  # Jul 1 00:00 → Jul 9 23:00
        assert cube.sizes["time"] == expected_hours
        assert float(cube.min()) >= 0

        # Verify time axis is hourly and continuous
        diffs = np.diff(cube["time"].values.astype("int64"))
        assert np.all(diffs == diffs[0])

        # Verify dry gaps exist (not all hours are wet)
        hourly_mean = cube.mean(dim=["y", "x"]).values
        assert (hourly_mean == 0).any()
        assert (hourly_mean > 0).any()

        # ── 7. Evaluation ────────────────────────────────────────────
        obs_sub = da  # use full obs for comparison
        dist = compute_distribution_metrics(obs_sub, cube, acf_max_lag=12)

        assert "wet_fraction" in dist
        assert 0 <= dist["wet_fraction"]["obs"] <= 1
        assert 0 <= dist["wet_fraction"]["sim"] <= 1

        report = build_evaluation_report(distribution=dist)
        files = report.save(str(out / "eval"))
        assert len(files) > 0
        for f in files:
            assert Path(f).exists()
