#!/usr/bin/env python
"""X7 cost: time every scoring block of compute_ensemble_metrics on one domain.

Observations only (no generation): each block is timed on the full 24-year record (the
observed side) and on one calendar year of it (stand-in for one synthetic member of the same
size). From these, the evaluation time of a 100-member run is modelled as

  T_fixed  = shared bins and axes on the record + observed reference curves + 24 yearly curves
  T_member = member curves + compute_skill_scores(obs, member)
  T_eval   = T_fixed + N * T_member                                   (current code)
  T_cached = T_fixed + T_obs_side_once + N * (T_member - T_obs_side)  (observed side cached)

where T_obs_side is the part of compute_skill_scores spent on the record. Peak RSS is reported.
Usage: x7_profile_scoring.py <project> ; output audit/revision/x7_cost/profile_<project>.json
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402
from rainforge_core.evaluation import ensemble as ENS  # noqa: E402
from rainforge_core.evaluation.helpers import acf_domain_mean, domain_spell_lengths, wet_fraction  # noqa: E402
from rainforge_core.evaluation.fields import (  # noqa: E402
    centroid_displacement, decorrelation_length, duration_maxima, intensity_quantiles,
    radial_power_spectrum, temporal_increment, variogram, wet_patch_sizes)
from rainforge_core.evaluation.scores import _diurnal_occurrence, compute_skill_scores, distribution_distance  # noqa: E402

proj = sys.argv[1]
OUT = ROOT / "audit/revision/x7_cost"; OUT.mkdir(parents=True, exist_ok=True)
TAU, LAG = 0.1, 72


def tm(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k); return r, time.perf_counter() - t


t0 = time.perf_counter()
obs, t_load = tm(lambda: EE._load_obs(ROOT / "projects" / proj).load())
year = obs.sel(time=obs["time"].dt.year == 2020).load()
info = {"project": proj, "obs_shape": list(obs.shape), "obs_gb": obs.nbytes / 1e9, "load_s": t_load}

blocks = {
    "wet_values": lambda d: d.values[d.values > TAU],
    "wet_fraction": lambda d: wet_fraction(d, TAU),
    "spell_lengths": lambda d: domain_spell_lengths(d, TAU),
    "acf_intensity": lambda d: acf_domain_mean(d, max_lag=LAG),
    "acf_occurrence": lambda d: acf_domain_mean((d > TAU).astype(float), max_lag=LAG),
    "diurnal": lambda d: _diurnal_occurrence(d, TAU),
    "power_spectrum": lambda d: radial_power_spectrum(d, TAU),
    "variogram": lambda d: variogram(d),
    "wet_patch": lambda d: wet_patch_sizes(d, TAU),
    "decorrelation": lambda d: decorrelation_length(d),
    "centroid_disp": lambda d: centroid_displacement(d, TAU),
    "temporal_incr": lambda d: temporal_increment(d),
    "intensity_q": lambda d: intensity_quantiles(d, threshold=TAU),
    "duration_max": lambda d: duration_maxima(d),
}
res = {"obs": {}, "year": {}}
for name, f in blocks.items():
    for lab, d in (("year", year), ("obs", obs)):
        _, dt = tm(f, d); res[lab][name] = dt
        print(f"  {name:15s} {lab:4s} {dt:8.2f} s", flush=True)
# comparisons inside compute_skill_scores on the largest samples (KS / Wasserstein of wet values)
ow, yw = blocks["wet_values"](obs), blocks["wet_values"](year)
_, res["ks_wet_values_s"] = tm(distribution_distance, ow, yw)
# whole functions on a member-size cube
bins = {"intensity": np.linspace(0, float(np.percentile(ow, 99.5)), 60), "spell": np.arange(0, 80, 2),
        "patch": np.arange(0, 100), "centroid": np.linspace(0, 10, 30), "increment": np.linspace(0, 10, 30)}
_, res["member_curves_year_s"] = tm(ENS._member_curves, year, bins, TAU, LAG)
_, res["member_curves_obs_s"] = tm(ENS._member_curves, obs, bins, TAU, LAG)
_, res["skill_scores_obs_vs_year_s"] = tm(compute_skill_scores, obs, year, threshold=TAU, acf_max_lag=LAG)

obs_side = sum(res["obs"][k] for k in blocks)                # every block once on the record
axes = sum(res["obs"][k] for k in ("wet_values", "wet_patch", "centroid_disp", "temporal_incr",
                                    "power_spectrum", "variogram", "intensity_q", "duration_max"))
T_fixed = axes + res["member_curves_obs_s"] + 24 * res["member_curves_year_s"]
T_member = res["member_curves_year_s"] + res["skill_scores_obs_vs_year_s"]
T_obs_side_in_skill = min(obs_side, res["skill_scores_obs_vs_year_s"])
model = {"T_fixed_s": T_fixed, "T_member_s": T_member, "T_obs_side_in_skill_s": T_obs_side_in_skill,
         "T_eval_100_h": (T_fixed + 100 * T_member) / 3600,
         "T_eval_100_cached_h": (T_fixed + T_obs_side_in_skill + 100 * (T_member - T_obs_side_in_skill)) / 3600,
         "obs_side_share_of_member_cost": T_obs_side_in_skill / T_member}
info.update(res=res, model=model, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
            wall_s=time.perf_counter() - t0)
(OUT / f"profile_{proj}.json").write_text(json.dumps(info, indent=2))
print(json.dumps(model, indent=2)); print("peak RSS GB", info["peak_rss_gb"])
