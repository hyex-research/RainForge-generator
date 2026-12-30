"""scripts/baselines.py: options for withheld-period evaluation (X4) and member output.

The new options must leave the default naive baseline unchanged: the gap cap
only removes gaps longer than the cap, recording the members does not move the
random draws, and the member store has the layout ensemble_eval.py writes, so
IDF and D1 read the naive and RainForge ensembles alike.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


@pytest.fixture(scope="module")
def B():
    sys.path.insert(0, str(SCRIPTS))
    mod = importlib.import_module("baselines")
    from rainforge_core.events import EventExtractionConfig
    mod.EXTRACT_CFG = EventExtractionConfig(threshold=0.1, wet_fraction_threshold=0.0,
                                            min_duration_hours=1, max_gap_hours=12)
    return mod


def _catalog(starts_h, ends_h):
    t0 = pd.Timestamp("2010-01-01")
    return pd.DataFrame({"event_id": range(len(starts_h)),
                         "start_time": [t0 + pd.Timedelta(hours=h) for h in starts_h],
                         "end_time": [t0 + pd.Timedelta(hours=h) for h in ends_h]})


def test_gap_pool_cap_drops_only_longer_gaps(B):
    # end_time is the last wet hour: gaps (legacy) 3, 20, 9000 h
    cat = _catalog([0, 8, 30, 9032], [5, 10, 32, 9040])
    assert B._gap_pool(cat).tolist() == [3.0, 20.0, 9000.0]
    assert B._gap_pool(cat, max_gap=None).tolist() == B._gap_pool(cat).tolist()
    assert B._gap_pool(cat, max_gap=8760).tolist() == [3.0, 20.0]
    # the cap applies to the gap after the convention: dry hours are one less
    assert B._gap_pool(cat, "dry_hours").tolist() == [2.0, 19.0, 8999.0]
    assert B._gap_pool(cat, "dry_hours", max_gap=19).tolist() == [2.0, 19.0]
    # unsorted input gives the same pool
    assert B._gap_pool(cat.iloc[::-1], max_gap=8760).tolist() == [3.0, 20.0]


def test_recording_members_does_not_change_the_draws(B, mini_project):
    cat, paths = mini_project["catalog"], mini_project["event_paths"]
    gaps = B._gap_pool(cat)
    start, end = "2010-01-01", "2010-03-31T23:00"
    cube0, ev0 = B.gen_resample_member(cat, paths, gaps, start, end, seed=4)
    keep = {}
    cube1, ev1 = B.gen_resample_member(cat, paths, gaps, start, end, seed=4, keep=keep)
    np.testing.assert_array_equal(cube0.values, cube1.values)
    pd.testing.assert_frame_equal(ev0, ev1)
    placed = keep["placed"]
    assert len(placed) == len(keep["sources"]) > 0
    assert set(placed["source_event_id"]) <= set(cat["event_id"])
    # each placed event has its source's duration and follows the previous one
    src_dur = cat.set_index("event_id")["duration_hours"]
    assert (placed["duration_hours"].to_numpy()
            == src_dur.loc[placed["source_event_id"]].to_numpy()).all()
    assert (placed["start_time"].iloc[1:].to_numpy() >= placed["end_time"].iloc[:-1].to_numpy()).all()


def test_naive_member_store_has_the_ensemble_layout(B, mini_project, tmp_path):
    E = B.E
    cat, paths = mini_project["catalog"], mini_project["event_paths"]
    gaps = B._gap_pool(cat)
    start, end = "2010-01-01", "2010-03-31T23:00"
    kept, cubes = [], []
    for m in range(2):
        keep = {}
        cube, sim_cat = B.gen_resample_member(cat, paths, gaps, start, end, seed=m, keep=keep)
        kept.append(B._naive_member_store(m, keep, cube, sim_cat, start, tau=0.1, phi=0.0))
        cubes.append(cube)
    out = tmp_path / "members"
    E._write_members(out, kept)
    for f in ("tokens.parquet", "events.parquet", "hourly.npz", "annual_maxima.npz",
              "cell_dry_spells.npz", "member_stats.json"):
        assert (out / f).exists(), f
    z = np.load(out / "hourly.npz")
    assert z["members"].tolist() == [0, 1]
    for m, cube in enumerate(cubes):
        np.testing.assert_array_equal(z["dm"][m], cube.values.astype(np.float64).mean(axis=(1, 2)))
        np.testing.assert_array_equal(z["n_wet"][m], (cube.values > 0.1).sum(axis=(1, 2)))
    am = np.load(out / "annual_maxima.npz")
    assert sorted(k for k in am.files if k.startswith("sim_")) == sorted(
        f"sim_{d}" for d in E.IDF_DURATIONS)
    tok = pd.read_parquet(out / "tokens.parquet")
    for c in ("member", "start_idx", "hours_written", "hours_above_phi", "wet_cell_hours",
              "areal_depth_mm", "duration_hours", "source_event_id"):
        assert c in tok.columns, c
    # all of every placed event lands inside the window except possibly the last
    assert (tok["hours_written"] <= tok["duration_hours"]).all()
    stats = json.loads((out / "member_stats.json").read_text())
    assert set(stats) == {"0", "1"}
    assert stats["0"]["n_tokens"] == int((tok["member"] == 0).sum())


def test_load_reference_obs_normalizes_and_selects_years(tmp_path):
    sys.path.insert(0, str(SCRIPTS))
    E = importlib.import_module("ensemble_eval")
    t = pd.date_range("2009-12-31T22:00", "2011-01-01T01:00", freq="h")
    rng = np.random.default_rng(0)
    da = xr.DataArray(rng.gamma(0.3, 1.0, (len(t), 3, 4)).astype("float32"),
                      dims=["time", "lat", "lon"],
                      coords={"time": t, "lat": [1.0, 1.1, 1.2], "lon": [5.0, 5.1, 5.2, 5.3]},
                      name="precipitation", attrs={"units": "mm/hr"})
    f = tmp_path / "rec.nc"
    da.to_dataset().to_netcdf(f)
    full = E.load_reference_obs(f)
    assert full.dims == ("time", "y", "x") and full.sizes["time"] == len(t)
    sub = E.load_reference_obs(f, "2010-2010")
    years = np.unique(sub["time"].dt.year.values)
    assert years.tolist() == [2010] and sub.sizes["time"] == 365 * 24
    np.testing.assert_allclose(sub.values, da.sel(time=slice("2010-01-01", "2010-12-31T23:00")).values)
