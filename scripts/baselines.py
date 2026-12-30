#!/usr/bin/env python
"""Baseline generators for ablation/comparison against the full RainForge model.

Both reuse the analog field library and the SAME ensemble evaluation, so their
skill scores are directly comparable to ``ensemble_eval.py`` output.

Methods
-------
resample : Naive event resampling (no model). Random observed events placed with
           i.i.d. empirical gaps, real fields, no typing / sequencing /
           conditioning / retrieval. The lower bound that isolates the value of
           the whole semi-Markov + conditioning + retrieval machinery.

markov   : Classical occurrence-chain. A per-month first-order wet/dry hourly
           Markov chain decides wet hours; each wet hour pastes a random observed
           wet field of that month (preserves spatial structure + seasonality).
           No events, durations, or intensity-duration coupling.

Usage:
  python scripts/baselines.py --project projects/baysh_main --method resample \
      --members 30 --year 2020 --out-name baseline_resample

Withheld-period evaluation (blocked cross-validation, naive resampling only): fit on a
project built with --mask-years and evaluate against the held-out years, as
ensemble_eval.py does:
  python scripts/baselines.py --project projects/amazon_cv1 --method resample \
      --obs data/processed/amazon_hourly.nc --obs-years 2001-2006 --max-fit-gap 8760 \
      --members 100 --save-members --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as E  # noqa: E402  reuse _load_obs/_find_typed_catalog/_build_event_paths
import ensemble_report  # noqa: E402
from rainforge_core.evaluation import compute_ensemble_metrics  # noqa: E402
from rainforge_core.events import EventExtractionConfig, extract_events  # noqa: E402

# Synthetic events must be re-extracted with the parameters the observed catalog
# was built with (project.json), or event-level scores are not like for like.
# Until 2026-10-10 this script used the library defaults (max_gap 2 h, phi 0),
# while the observed catalogs use max_gap 12 h and the regional phi.
EXTRACT_CFG: EventExtractionConfig | None = None


def _extract(cube):
    return extract_events(cube, config=EXTRACT_CFG).to_dataframe()
from rainforge_core.generation import (  # noqa: E402
    instantiate_event, postprocess_generated_cube, stitch_events,
)

THRESHOLD = 0.1

# NSRP cell parameters (fixed; storm rate & cell intensity estimated from data).
NSRP_MU_C = 4.0     # mean rain cells per storm
NSRP_ETA = 0.5      # cell-duration rate (1/eta = 2 h mean cell duration)
NSRP_BETA = 0.2     # cell-offset rate (1/beta = 5 h mean displacement from origin)


# ─────────────────────────────────────────────────────────────────────────
# Baseline A: naive event resampling
# ─────────────────────────────────────────────────────────────────────────

def _gap_pool(catalog: pd.DataFrame, convention: str = "legacy",
              max_gap: float | None = None) -> np.ndarray:
    """Observed gaps for the naive resampler. ``end_time`` is the last wet hour and
    the resampler places the next onset ``gap`` hours after ``start + duration``,
    so ``"dry_hours"`` (start - end_time - 1 h) gives the observed dry spells and
    ``"legacy"`` (start - end_time, the v5 runs) makes each one an hour longer,
    exactly as ``ModelConfig.gap_convention`` for the RainForge sampler.
    ``max_gap`` drops longer gaps, as ``ModelConfig.max_fit_gap_hours``: the gap
    that spans a held-out block of a cross-validation fold is not a dry spell."""
    df = catalog.sort_values("start_time")
    starts = pd.to_datetime(df["start_time"]).values
    ends = pd.to_datetime(df["end_time"]).values
    gaps = (starts[1:] - ends[:-1]) / np.timedelta64(1, "h")
    if convention == "dry_hours":
        gaps = gaps - 1.0
    elif convention != "legacy":
        raise ValueError(f"unknown gap convention {convention!r}")
    if max_gap is not None:
        gaps = gaps[gaps <= max_gap]
    return np.clip(gaps.astype(float), 0, None)


def gen_resample_member(catalog, event_paths, gaps, start, end, seed, keep=None):
    """One naive member. When ``keep`` is a dict it receives the placed events
    (start, end, duration and the source event of each); the draws are unchanged."""
    rng = np.random.default_rng(seed)
    t0 = np.datetime64(start, "ns")
    t1 = np.datetime64(end, "ns")
    eids = catalog["event_id"].to_numpy()
    cursor = t0
    rows, inst = [], []
    eid = 0
    while cursor < t1:
        if rows:
            cursor = cursor + np.timedelta64(int(round(float(rng.choice(gaps)) * 3600)), "s")
        if cursor >= t1:
            break
        chosen = int(rng.choice(eids))
        da = instantiate_event(chosen, event_paths)        # real field, no transform
        dur = da.sizes["time"]
        ev_start = cursor
        ev_end = ev_start + np.timedelta64(dur, "h")
        rows.append({"event_id": eid, "start_time": ev_start, "end_time": ev_end,
                     "duration_hours": dur, "gap_before_hours": 0})
        if keep is not None:
            keep.setdefault("sources", []).append(chosen)
        inst.append(da)
        cursor = ev_end
        eid += 1
    if not rows:
        return None, None
    if keep is not None:
        keep["placed"] = pd.DataFrame(rows).assign(source_event_id=keep.get("sources", []))
    cube = postprocess_generated_cube(stitch_events(pd.DataFrame(rows), inst, start, end))
    return cube, _extract(cube)


def _naive_member_store(m, keep, cube, sim_cat, start, tau, phi) -> dict:
    """Per-member record in the layout of ensemble_eval's member store (tokens =
    the placed events; events, hourly series, annual maxima, cell dry spells and
    statistics computed by the same functions), so IDF and D1 read both alike."""
    from rainforge_core.evaluation import annual_maxima
    from rainforge_core.evaluation.fields import duration_maxima
    from rainforge_core.evaluation.helpers import monthly_mean, wet_fraction
    from rainforge_core.evaluation.scores import _diurnal_occurrence
    vals = cube.values
    n_wet = (vals > tau).sum(axis=(1, 2)).astype(np.int16)
    dm = vals.astype(np.float64).mean(axis=(1, 2))
    n_cells = vals.shape[1] * vals.shape[2]
    T = vals.shape[0]
    tok = keep["placed"].copy().reset_index(drop=True)
    tok.insert(0, "member", m)
    s_idx = ((tok["start_time"].values.astype("datetime64[ns]") - np.datetime64(start, "ns"))
             / np.timedelta64(1, "h")).astype(int)
    written, above, wetc, depth = [], [], [], []
    for s0, d in zip(s_idx, tok["duration_hours"]):
        a, b = max(s0, 0), min(s0 + int(d), T)
        written.append(max(b - a, 0))
        above.append(int((n_wet[a:b] / n_cells > phi).sum()))
        wetc.append(int(n_wet[a:b].sum()))
        depth.append(float(dm[a:b].sum()))
    tok["start_idx"] = s_idx
    tok["hours_written"] = written
    tok["hours_above_phi"] = above
    tok["wet_cell_hours"] = wetc
    tok["areal_depth_mm"] = depth
    ev = sim_cat.copy()
    ev.insert(0, "member", m)
    am = annual_maxima(cube, E.IDF_DURATIONS, areal=False)
    stats = {"wet_fraction": wet_fraction(cube, tau),
             "monthly_climatology": monthly_mean(cube)["values"],
             "diurnal_occurrence": _diurnal_occurrence(cube, tau),
             "duration_maxima": duration_maxima(cube)["max"],
             "n_events": int(len(sim_cat)), "n_tokens": int(len(tok))}
    return {"member": m, "tokens": tok, "events": ev, "n_wet": n_wet, "dm": dm, "stats": stats,
            "annual_max": {dd: np.asarray(am[dd], dtype=np.float32) for dd in E.IDF_DURATIONS},
            "dry_spell_hist": E.cell_dry_spell_hist(vals > tau)}


# ─────────────────────────────────────────────────────────────────────────
# Baseline B: monthly wet/dry Markov + field bootstrap
# ─────────────────────────────────────────────────────────────────────────

def _fit_markov(obs: xr.DataArray):
    vals = obs.values
    times = pd.to_datetime(obs["time"].values)
    dm = np.nanmean(vals, axis=(1, 2))
    w = (dm > THRESHOLD).astype(int)
    months = times.month.to_numpy()
    # All-months transition matrix: the fallback for any (month, state) the record
    # never visited. In an arid climate some months have no wet hour at all, so
    # their wet row has no counts; a chain that arrives wet from the previous
    # month then had an all-zero probability row and the sampler raised. That
    # took more than 24 members to happen, which is why it went unnoticed.
    c_all = np.zeros((2, 2))
    np.add.at(c_all, (w[:-1], w[1:]), 1)
    P_all = c_all / np.maximum(c_all.sum(axis=1, keepdims=True), 1)
    P, wetpool = {}, {}
    for m in range(1, 13):
        idx = np.where(months == m)[0]
        if idx.size < 2:
            continue
        wm = w[idx]
        # 2x2 transition within the month sub-sequence
        c = np.zeros((2, 2))
        np.add.at(c, (wm[:-1], wm[1:]), 1)
        rs = c.sum(axis=1, keepdims=True)
        P[m] = np.where(rs > 0, c / np.where(rs == 0, 1, rs), P_all)
        wetpool[m] = idx[wm == 1]
    wetpool_all = np.where(w == 1)[0]
    return vals, P, wetpool, wetpool_all


def gen_markov_member(vals, y_coords, x_coords, P, wetpool, wetpool_all, start, end, seed):
    rng = np.random.default_rng(seed)
    t0 = np.datetime64(start, "ns")
    t1 = np.datetime64(end, "ns")
    n = int((t1 - t0) / np.timedelta64(1, "h")) + 1
    axis = t0 + np.arange(n, dtype="timedelta64[1h]")
    months = pd.to_datetime(axis).month.to_numpy()
    ny, nx = vals.shape[1], vals.shape[2]
    cube = np.zeros((n, ny, nx), dtype="float32")
    state = 0
    for ti in range(n):
        m = int(months[ti])
        if state == 1:
            pool = wetpool.get(m, wetpool_all)
            if pool.size:
                cube[ti] = vals[int(rng.choice(pool))]
        Pm = P.get(m)
        state = int(rng.random() < 0.1) if Pm is None else int(rng.choice(2, p=Pm[state]))
    da = postprocess_generated_cube(xr.DataArray(
        cube, dims=["time", "y", "x"],
        coords={"time": axis, "y": y_coords, "x": x_coords}, name="precip"))
    return da, _extract(da)


# ─────────────────────────────────────────────────────────────────────────
# Baseline C: Neyman-Scott Rectangular Pulses (NSRP) + spatial field-shape
# ─────────────────────────────────────────────────────────────────────────

def simulate_nsrp(lam, mu_c, beta, eta, mu_x, n_hours, rng):
    """Simulate an hourly NSRP areal-rainfall depth series of length n_hours.

    Storm origins ~ Poisson(lam); each storm spawns Poisson(mu_c) cells offset by
    Exp(beta); each cell has Exp(eta) duration and Exp(mu_x) intensity. Hourly
    depth is the time-overlap-weighted sum of active cell intensities.
    """
    inten = np.zeros(n_hours)
    n_storms = rng.poisson(lam * n_hours)
    if n_storms == 0:
        return inten
    origins = rng.uniform(0, n_hours, n_storms)
    for o in origins:
        c = rng.poisson(mu_c)
        for _ in range(c):
            cs = o + rng.exponential(1.0 / beta)
            ce = cs + rng.exponential(1.0 / eta)
            x = rng.exponential(mu_x)
            a, b = int(np.floor(cs)), int(np.ceil(ce))
            for h in range(max(a, 0), min(b, n_hours)):
                inten[h] += x * max(0.0, min(h + 1, ce) - max(h, cs))
    return inten


def _fit_nsrp(obs: xr.DataArray, catalog: pd.DataFrame):
    vals = obs.values
    times = pd.to_datetime(obs["time"].values)
    dm = np.nan_to_num(np.nanmean(vals, axis=(1, 2)))
    months = times.month.to_numpy()
    ev_month = pd.to_datetime(catalog["start_time"]).dt.month.to_numpy()
    rng = np.random.default_rng(0)
    params, pools = {}, {}
    for m in range(1, 13):
        hidx = np.where(months == m)[0]
        if hidx.size < 10:
            continue
        lam = float((ev_month == m).sum()) / hidx.size        # storms per hour
        target_mean = float(dm[hidx].mean())
        cal = simulate_nsrp(lam, NSRP_MU_C, NSRP_BETA, NSRP_ETA, 1.0,
                            max(hidx.size * 5, 4000), rng)
        m1 = float(cal.mean())
        mu_x = target_mean / m1 if m1 > 0 else 1.0              # calibrate to monthly mean
        params[m] = (lam, mu_x)
        pools[m] = hidx[dm[hidx] > THRESHOLD]
    pool_all = np.where(dm > THRESHOLD)[0]
    return vals, params, pools, pool_all


def gen_nsrp_member(vals, y, x, params, pools, pool_all, start, end, seed):
    rng = np.random.default_rng(seed)
    t0, t1 = np.datetime64(start, "ns"), np.datetime64(end, "ns")
    n = int((t1 - t0) / np.timedelta64(1, "h")) + 1
    axis = t0 + np.arange(n, dtype="timedelta64[1h]")
    months = pd.to_datetime(axis).month.to_numpy()
    ny, nx = vals.shape[1], vals.shape[2]
    inten = np.zeros(n)
    for m in range(1, 13):
        sel = np.where(months == m)[0]
        if sel.size == 0 or m not in params:
            continue
        lam, mu_x = params[m]
        inten[sel] = simulate_nsrp(lam, NSRP_MU_C, NSRP_BETA, NSRP_ETA, mu_x, sel.size, rng)
    cube = np.zeros((n, ny, nx), dtype="float32")
    for ti in np.where(inten > 0)[0]:
        pool = pools.get(int(months[ti]), pool_all)
        if pool.size == 0:
            continue
        f = vals[int(rng.choice(pool))]
        mu = float(f.mean())
        if mu > 0:
            cube[ti] = (f / mu * inten[ti]).astype("float32")
    da = postprocess_generated_cube(xr.DataArray(
        cube, dims=["time", "y", "x"],
        coords={"time": axis, "y": y, "x": x}, name="precip"))
    return da, _extract(da)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--method", required=True, choices=["resample", "markov", "nsrp"])
    ap.add_argument("--members", type=int, default=30)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write the outputs here instead of <project>/evaluation/<out-name>")
    ap.add_argument("--save-members", action="store_true",
                    help="write per-member data (as ensemble_eval --save-members) and "
                         "run_provenance.json to <out>/members")
    ap.add_argument("--obs", type=Path, default=None,
                    help="resample only: raw .nc/.zarr record to evaluate against instead of "
                         "the project's own (blocked cross-validation; see ensemble_eval)")
    ap.add_argument("--obs-years", default=None, metavar="Y1-Y2",
                    help="restrict --obs to these calendar years (the held-out block)")
    ap.add_argument("--max-fit-gap", type=float, default=None,
                    help="resample only: drop observed gaps longer than this (hours) from the "
                         "gap pool; needed when the training record has a hole")
    ap.add_argument("--gap-convention", choices=["legacy", "dry_hours"], default="dry_hours",
                    help="naive resampler gaps: 'dry_hours' (the observed dry spells; v1.0) or "
                         "v5 'legacy' (start - end_time, one hour too long); see ModelConfig")
    ap.add_argument("--scores", choices=["full", "core"], default="full",
                    help='"full" (default): every diagnostic. "core": skip the spatial-structure '
                         'and continuity diagnostics (power spectrum, variogram, wet-patch size, '
                         'decorrelation length, centroid displacement, temporal increment); all '
                         'other metrics are computed by the same code and equal a "full" run')
    args = ap.parse_args()
    if args.method != "resample" and (args.obs is not None or args.max_fit_gap is not None
                                      or args.save_members):
        sys.exit("--obs, --max-fit-gap and --save-members are implemented for --method resample")
    global EXTRACT_CFG
    _pj = args.project.resolve() / "project.json"
    _ex = json.loads(_pj.read_text()).get("extraction", {}) if _pj.exists() else {}
    if not _ex:
        sys.exit(f"{_pj} has no extraction block; cannot re-extract synthetic events like for like")
    EXTRACT_CFG = EventExtractionConfig(
        threshold=_ex.get("threshold", 0.1),
        wet_fraction_threshold=_ex.get("wet_fraction_threshold", 0.0),
        min_duration_hours=_ex.get("min_duration_hours", 1),
        max_gap_hours=_ex.get("max_gap_hours", 2),
        min_total_volume=_ex.get("min_total_volume", 0.0))
    print(f"[extract] synthetic events: max_gap={EXTRACT_CFG.max_gap_hours}h "
          f"wet_fraction={EXTRACT_CFG.wet_fraction_threshold} (matches project)")

    project = args.project.resolve()
    t_start = time.time()
    catalog = E._find_typed_catalog(project)
    event_paths = E._build_event_paths(project)
    if args.obs is not None:
        # evaluate against the held-out record; its events are extracted exactly as the
        # training events were (as in ensemble_eval)
        obs = E.load_reference_obs(args.obs, args.obs_years)
        obs_catalog = extract_events(obs, config=EXTRACT_CFG).to_dataframe()
        print(f"[obs] independent reference {args.obs.name} years={args.obs_years}: "
              f"{len(obs_catalog)} events re-extracted")
    else:
        obs = E._load_obs(project)
        obs_catalog = catalog
    start, end = f"{args.year}-01-01", f"{args.year}-12-31T23:00"
    print(f"[baseline:{args.method}] obs={obs.sizes['time']}h  events={len(catalog)}")

    sims, sim_cats, kept = [], [], []
    t0 = time.time()
    if args.method == "resample":
        gaps = _gap_pool(catalog, args.gap_convention, args.max_fit_gap)
        if args.max_fit_gap is not None:
            print(f"[gaps] {len(gaps)} observed gaps <= {args.max_fit_gap:g} h kept")
        phi = float(EXTRACT_CFG.wet_fraction_threshold)
        for m in range(args.members):
            keep = {} if args.save_members else None
            cube, cat = gen_resample_member(catalog, event_paths, gaps, start, end, seed=m, keep=keep)
            if cube is None:
                continue
            sims.append(cube); sim_cats.append(cat)
            if keep is not None:
                kept.append(_naive_member_store(m, keep, cube, cat, start, tau=THRESHOLD, phi=phi))
            print(f"  member {m:>2}: events={len(cat)}  ({time.time()-t0:.0f}s)", flush=True)
    elif args.method == "markov":
        y_coords, x_coords = obs["y"].values, obs["x"].values
        vals, P, wetpool, wetpool_all = _fit_markov(obs)
        for m in range(args.members):
            cube, cat = gen_markov_member(vals, y_coords, x_coords, P, wetpool,
                                          wetpool_all, start, end, seed=m)
            sims.append(cube); sim_cats.append(cat)
            print(f"  member {m:>2}: events={len(cat)}  ({time.time()-t0:.0f}s)", flush=True)
    else:  # nsrp
        y_coords, x_coords = obs["y"].values, obs["x"].values
        vals, params, pools, pool_all = _fit_nsrp(obs, catalog)
        for m in range(args.members):
            cube, cat = gen_nsrp_member(vals, y_coords, x_coords, params, pools,
                                        pool_all, start, end, seed=m)
            sims.append(cube); sim_cats.append(cat)
            print(f"  member {m:>2}: events={len(cat)}  ({time.time()-t0:.0f}s)", flush=True)

    if not sims:
        sys.exit("No members generated.")

    out_name = args.out_name or f"baseline_{args.method}"
    out_dir = args.out_dir.resolve() if args.out_dir is not None else project / "evaluation" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if kept:
        E._write_members(out_dir / "members", kept)
        print(f"[saved] per-member data in {out_dir / 'members'}", flush=True)

    print("[eval] computing ensemble metrics ...")
    report = compute_ensemble_metrics(obs, sims, threshold=THRESHOLD,
                                      obs_catalog=obs_catalog, sim_catalogs=sim_cats,
                                      spatial=(args.scores == "full"))
    if args.scores != "full":
        report["scores_scope"] = "core: no spatial-structure or continuity diagnostics"
    if args.obs is not None:
        report["independent_reference"] = {
            "obs": str(args.obs), "obs_years": args.obs_years,
            "n_obs_hours": int(obs.sizes["time"]), "n_obs_events": int(len(obs_catalog)),
            "max_fit_gap_hours": args.max_fit_gap,
        }
    prov = _provenance(project, args, t_start)
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out_dir / "ensemble_metrics.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    written = ensemble_report.write_report(report, out_dir)
    print(f"[saved] {out_dir}/ensemble_metrics.json + {written['markdown']}")

    # ── Multi-day persistence + clustering (NSRP's headline strength) ─────
    from diag_persistence import _acf, _daily_series, _cv
    dm_obs = obs.mean(dim=["y", "x"]).to_series().fillna(0.0)
    obs_daily_acf = _acf(dm_obs.resample("D").mean().values, 14)
    sim_acf = np.nanmean([_acf(_daily_series(c), 14) for c in sims], axis=0)
    obs_cnt = pd.to_datetime(obs_catalog["start_time"]).dt.year.value_counts()
    obs_D = float(obs_cnt.var() / obs_cnt.mean())
    sim_counts = [len(c) for c in sim_cats]
    sim_D = float(np.var(sim_counts) / np.mean(sim_counts)) if np.mean(sim_counts) else float("nan")
    print("\n── multi-day persistence / clustering ──")
    print(f"  daily ACF  lag1/3/7:  obs={obs_daily_acf[1]:.3f}/{obs_daily_acf[3]:.3f}/{obs_daily_acf[7]:.3f}"
          f"   sim={sim_acf[1]:.3f}/{sim_acf[3]:.3f}/{sim_acf[7]:.3f}")
    print(f"  daily ACF integral 1-10d:  obs={sum(obs_daily_acf[1:11]):.2f}  "
          f"sim={float(np.sum(sim_acf[1:11])):.2f}  ratio={float(np.sum(sim_acf[1:11]))/sum(obs_daily_acf[1:11]):.2f}")
    print(f"  event-count dispersion D:  obs={obs_D:.2f}  sim={sim_D:.2f}  (obs clustered, Poisson=1)")


def _provenance(project: Path, args, t0: float) -> dict:
    """Code, inputs and settings of a baseline run (as ensemble_eval's provenance)."""
    import datetime as _dt
    import platform
    import scipy
    root = Path(__file__).resolve().parents[1]
    cat = E._typed_catalog_path(project)
    stores = sorted((project / "events" / "stores").glob("*/"))
    inputs = {"typed_catalog": {"path": str(cat), "sha256": E._sha256(cat)},
              "event_store": E._tree_fingerprint(stores[-1] if stores else project / "events" / "stores")}
    pj = project / "project.json"
    if pj.exists():
        inputs["project_json"] = {"path": str(pj), "sha256": E._sha256(pj)}
    if args.obs is not None:
        inputs["obs"] = {"path": str(args.obs), "sha256": E._sha256(args.obs), "years": args.obs_years}
    else:
        inputs["obs"] = E._tree_fingerprint(project / "normalized" / "normalized.zarr")
    return {
        "command": [sys.executable] + sys.argv,
        "cwd": str(Path.cwd()),
        "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(time.time() - t0, 1),
        "git": E._git_state(root),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "xarray": xr.__version__, "scipy": scipy.__version__},
        "inputs": inputs,
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "seeds": "member m uses seed m",
        "method": args.method,
    }


if __name__ == "__main__":
    main()
