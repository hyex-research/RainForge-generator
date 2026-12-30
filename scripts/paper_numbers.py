#!/usr/bin/env python
"""Every headline number quoted in the paper, recomputed from the saved outputs.

The manuscript quotes about forty numbers. They used to be copied by hand from
console output, which is how a figure and its caption can drift apart. This
prints all of them from the JSON the evaluation scripts write, for the ensemble
size in use and, next to it, for the earlier 24-member runs, so the effect of
ensemble size is visible as well.

Usage:  python scripts/paper_numbers.py            # table
        python scripts/paper_numbers.py --json out.json
        python scripts/paper_numbers.py --tex          # rows of Supplement Table S4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REGIONS = {"Amazon": "amazon_gap12", "Saudi Arabia": "saudi_v3", "Europe": "europe_v3"}
# evaluation directory and fixed-path suffix for each ensemble size
RUNS = {
    100: dict(ens={"amazon_gap12": "ensemble_n100", "saudi_v3": "ensemble_n100",
                   "europe_v3": "ensemble_n100"}, base="baseline_{m}_n100", suffix=""),
    # first 24 members of the reported 100-member runs (scripts/rerun_n24.sh)
    24: dict(ens={"amazon_gap12": "ensemble_n24", "saudi_v3": "ensemble_n24",
                  "europe_v3": "ensemble_n24"}, base="baseline_{m}_n24", suffix="_n24"),
}


def _v(x):
    if isinstance(x, dict):
        x = x.get("mean", x.get("value"))
    return float(x)


def _load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def region_numbers(proj: str, n: int) -> dict:
    run = RUNS[n]
    ev = ROOT / "projects" / proj / "evaluation"
    rf = _load(ev / run["ens"][proj] / "ensemble_metrics.json")
    if rf is None:
        return {}
    meth = {"rf": rf}
    for m in ("resample", "markov", "nsrp"):
        meth[m] = _load(ev / run["base"].format(m=m) / "ensemble_metrics.json")
    out: dict = {"n_members": rf.get("n_members")}

    # the 15 scores: all but the three Wasserstein duplicates, compared in magnitude
    keys = [k for k in rf["scores"] if "wasserstein" not in k]
    if all(meth[m] for m in meth):
        a = {m: np.array([abs(_v(meth[m]["scores"][k])) for k in keys]) for m in meth}
        out["n_scores"] = len(keys)
        out["rf_best_or_tied_vs_resample"] = int((a["rf"] <= a["resample"]).sum())
        best = np.argmin(np.vstack([a[m] for m in ("rf", "resample", "markov", "nsrp")]), axis=0)
        out["wins_rf_res_markov_nsrp"] = [int((best == i).sum()) for i in range(4)]
        for m in meth:
            out[f"wetfrac_pbias_{m}"] = _v(meth[m]["scores"]["wet_fraction_pbias_pct"])
            out[f"diurnal_rmse_{m}"] = _v(meth[m]["scores"]["diurnal_occurrence_rmse"])
    out["intensity_ks"] = _v(rf["scores"]["hourly_intensity_ks"])

    def in_band(block, ref="obs"):
        o = np.asarray(block[ref] if ref == "obs" else block[ref]["mean"], float)
        lo, hi = np.asarray(block["sim_band"]["lo"], float), np.asarray(block["sim_band"]["hi"], float)
        return float(np.mean((o >= lo) & (o <= hi)))

    out["monthly_in_band"] = in_band(rf["distribution"]["monthly_climatology"])
    out["intensity_quantiles_in_band"] = in_band(rf["extremes"]["intensity_quantiles"])

    # areal annual maximum, like for like: synthetic mean against the observed
    # band of single-year maxima, for durations up to 24 h
    dm = rf["extremes"]["duration_maxima"]
    d = np.asarray(dm["durations"]); keep = d <= 24
    sm = np.asarray(dm["sim_band"]["mean"], float)[keep]
    oy = dm["obs_year_band"]
    lo, hi, om = (np.asarray(oy[k], float)[keep] for k in ("lo", "hi", "mean"))
    out["areal_sim_mean_in_obs_band"] = [int(((sm >= lo) & (sm <= hi)).sum()), int(keep.sum())]
    out["areal_ratio_24h"] = float(sm[-1] / om[-1])
    out["areal_obs_record_24h"] = float(np.asarray(dm["obs"], float)[keep][-1])

    s = run["suffix"]
    idf = _load(ROOT / "projects" / proj / "idf" / f"idf_data{s}.json")
    # the 24-member runs predate the like-for-like comparison; it is recomputed
    # from the first 24 saved members (diag_idf.py --from-saved --use-members 24)
    refit = _load(ROOT / "projects" / proj / "idf" / f"idf_data{s}_refit.json")
    if idf and refit:
        idf = {**refit, "in_band_frac": idf["in_band_frac"],
               "median_pct_err": idf["median_pct_err"]}
    if idf:
        out["idf_in_band"] = idf["in_band_frac"]
        out["idf_median_err_pct"] = idf["median_pct_err"]
        out["idf_sim_mean_in_obs_ci"] = idf.get("sim_mean_in_obs_ci_frac")
        # like for like: synthetic records of the observed length
        for k in ("in_band_frac_24yr", "intervals_overlap_frac_24yr",
                  "median_abs_err_pct_24yr", "median_signed_err_pct_24yr"):
            out[f"idf_{k}"] = idf.get(k)
        if "sim24" in idf:
            o, c = idf["obs"]["24"]["50"], idf["obs_ci"]["24"]["50"]
            out["idf_24h_50yr_obs_lo_hi"] = [o, c[0], c[1]]
            out["idf_24h_50yr_sim24_mean_lo_hi"] = list(idf["sim24"]["24"]["50"])
    nov = _load(ROOT / "projects" / proj / "novelty" / f"novelty_compare{s}.json")
    if nov:
        for who in ("rainforge", "resample"):
            for k in ("full", "wet"):
                out[f"memorization_{who}_{k}_pct"] = 100 * nov[who][k]["memorization_rate"]
    des = _load(ROOT / "projects" / proj / "designstorm" / f"design_pointwise{s}.json")
    if des:
        out["design_agree_pct"] = des["agree_pct_median"]
        out["design_ci_shrink"] = des["ci_shrink_median"]
        if "gev" in des:
            g, T = des["gev"], ("2", "5", "10", "25", "50", "100")
            gum_o = np.array([des["obs"][t][0] for t in T]); gev_o = np.array([g["obs"][t][0] for t in T])
            gum_s = np.array([des["sim"][t][0] for t in T]); gev_s = np.array([g["sim"][t][0] for t in T])
            out["design_gev_shape_obs_sim"] = [g["shape"]["obs"], g["shape"]["sim"]]
            out["design_gev_vs_gumbel_maxdiff_pct_obs"] = float(np.max(np.abs(gev_o - gum_o) / gum_o) * 100)
            out["design_gev_vs_gumbel_maxdiff_pct_sim"] = float(np.max(np.abs(gev_s - gum_s) / gum_s) * 100)
            ok = [t for t in T if int(t) <= des["n_obs"]]
            out["design_agree_pct_gev"] = float(np.median(
                [abs(g["sim"][t][0] - g["obs"][t][0]) / g["obs"][t][0] * 100 for t in ok]))
            w = lambda blk, t: blk[t][2] - blk[t][1]
            out["design_ci_shrink_gev"] = float(np.median([w(g["obs"], t) / w(g["sim"], t) for t in T]))
            out["design_obs_ci_width_100yr_gumbel_gev"] = [w(des["obs"], "100"), w(g["obs"], "100")]
    return out


# Supplement Table S4: quantity, key, format, scale
TEX_ROWS = [
    ("Scores best or tied against naive resampling (of 15)", "rf_best_or_tied_vs_resample", "{:.0f}", 1),
    ("Wet-fraction bias (\\%)", "wetfrac_pbias_rf", "${:+.1f}$", 1),
    ("Hourly intensity, KS", "intensity_ks", "{:.3f}", 1),
    ("Diurnal cycle, RMSE", "diurnal_rmse_rf", "{:.3f}", 1),
    ("Months inside the synthetic band (of 12)", "monthly_in_band", "{:.0f}", 12),
    ("Areal 24-hour maximum, synthetic over observed", "areal_ratio_24h", "{:.2f}", 1),
    ("IDF: observed inside the synthetic band (\\%)", "idf_in_band_frac_24yr", "{:.0f}", 100),
    ("IDF: median absolute difference (\\%)", "idf_median_abs_err_pct_24yr", "{:.1f}", 1),
    ("Memorization rate, wet windows (\\%)", "memorization_rainforge_wet_pct", "{:.1f}", 1),
    ("Intensity factor within 1\\% of unity (\\%)", "transform_alpha_within_1pct", "{:.0f}", 100),
]


def tex_rows(res) -> str:
    out = []
    for label, key, fmt, scale in TEX_ROWS:
        cells = []
        for r in REGIONS:
            for n in (24, 100):
                v = res[n][r].get(key)
                cells.append("--" if v is None else fmt.format(v * scale))
        out.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tex", action="store_true",
                    help="print the rows of the ensemble-size table of the Supplement")
    args = ap.parse_args()
    res = {n: {r: region_numbers(p, n) for r, p in REGIONS.items()} for n in RUNS}
    ts = {100: _load(ROOT / "projects/diag_transform_stats.json"),
          24: _load(ROOT / "projects/diag_transform_stats_n24.json")}
    tkey = {"Amazon": "amazon", "Saudi Arabia": "saudi", "Europe": "europe"}
    # The realized transform of the reported ensembles themselves: ensemble_eval
    # writes it into ensemble_metrics.json ("instantiation"). The older
    # diag_transform_stats.json replays different seeds (1000 + m), so it is only
    # a fallback for runs that predate that block.
    for n in RUNS:
        for r in REGIONS:
            em = _load(ROOT / "projects" / REGIONS[r] / "evaluation" / RUNS[n]["ens"][REGIONS[r]]
                       / "ensemble_metrics.json")
            if em and "instantiation" in em:
                if not ts.get(n):
                    ts[n] = {}
                ts[n][tkey[r]] = em["instantiation"]["transform"]
                res[n][r]["transform_source"] = "ensemble_metrics.json:instantiation"
    for n in RUNS:
        if ts[n]:
            for r in REGIONS:
                t = ts[n][tkey[r]]
                res[n][r].update(transform_n_tokens=t["n_tokens"],
                                 transform_dur_unity=t["duration_frac_unity"],
                                 transform_alpha_within_1pct=t["alpha_frac_within_1pct"],
                                 transform_alpha_min_max=[t["alpha"]["min"], t["alpha"]["max"]],
                                 transform_alpha_p05_p95=[t["alpha"]["p05"], t["alpha"]["p95"]],
                                 transform_clipped=t["alpha_frac_clipped"])
    # Areal extremes beyond the record (Sect. 3.7 / Supplement S8), from
    # scripts/exp_areal_evt.py on the adopted projects. The ensemble size plays
    # no part, so the numbers sit in the n=100 column only.
    evt = _load(ROOT / "projects/exp_areal_evt.json")
    if evt:
        for r in REGIONS:
            e = evt[tkey[r]]
            if e.get("project") != REGIONS[r]:
                raise SystemExit(f"exp_areal_evt.json[{tkey[r]}] is from {e.get('project')!r}, "
                                 f"not the adopted {REGIONS[r]!r}: re-run scripts/exp_areal_evt.py")
            rl = e["return_levels"]
            sw = e["threshold_sweep"]
            d = {}
            for T in ("100", "1000"):
                fs = e["field_synthesis"][T]
                sm = fs["summary"]
                pk = [t["peak_cell_vs_obs"] for t in fs["templates"]]
                d[f"evt_design{T}_rl"] = fs["target_areal"]
                d[f"evt_design{T}_distinct_eligible_fallback"] = [
                    sm["n_distinct_sources"], sm["n_eligible"], int(sm["fallback_largest"])]
                d[f"evt_design{T}_factor_min_max"] = [sm["scale_factor"]["min"], sm["scale_factor"]["max"]]
                d[f"evt_design{T}_peak_cell_vs_obs_min_max"] = [min(pk), max(pk)]
                d[f"evt_design{T}_centroid_sd_deg"] = [sm["centroid_sd"]["y"], sm["centroid_sd"]["x"]]
                d[f"evt_design{T}_n_shifted"] = sm["n_shifted"]
                d[f"evt_design{T}_n_repeats"] = sm.get("n_repeats")
                d[f"evt_design{T}_pattern_corr_max"] = sm.get("pattern_corr_max")
                au = sm.get("augmentation") or {}
                d[f"evt_design{T}_symmetry_counts"] = au.get("symmetry_counts")
                d[f"evt_design{T}_warp_median_cells"] = au.get("warp_amplitude_median_cells")
                km = [t.get("shift_km", 0.0) for t in fs["templates"]]
                d[f"evt_design{T}_shift_km_median"] = float(sorted(km)[len(km) // 2]) if km else None
            res[100][r].update(
                evt_project=e["project"], evt_u=e["u"], evt_n_exceed=e["n_exceed"],
                evt_xi=e["gpd_xi"], evt_record=e["obs_record_areal"],
                evt_rl1000=rl["1000"]["pot"], evt_rl1000_ci=rl["1000"]["ci90"],
                evt_rl100=rl["100"]["pot"], evt_rl100_ci=rl["100"]["ci90"],
                evt_gumbel1000=rl["1000"]["obs_gumbel"],
                evt_xi_sweep_min_max=[min(x["xi"] for x in sw), max(x["xi"] for x in sw)],
                evt_rl1000_sweep_min_max=[min(x["rl1000"] for x in sw), max(x["rl1000"] for x in sw)],
                evt_pool_exceed_declustered_runh=[e["tail_pool"]["n_exceedances"],
                                                  e["tail_pool"]["pool_size"],
                                                  e["tail_pool"]["decluster_hours"]],
                **d)
    # Upper-tail rule validation (scripts/exp_tail_diversity.py): diversity of
    # the sources behind the large synthetic storms, per mode.
    td = _load(ROOT / "projects/exp_tail_diversity.json")
    if td:
        for r in REGIONS:
            t = td[tkey[r]]
            if t.get("project") != REGIONS[r]:
                raise SystemExit(f"exp_tail_diversity.json[{tkey[r]}] is from {t.get('project')!r}")
            for mode in ("baseline", "tail", "all"):
                m = t[mode]
                st = m.get("sources_large") or m.get("sources_tail") or {}
                sh = (m.get("shift") or {}).get("all") or {}
                sc = m.get("scores") or {}
                res[100][r].update({
                    f"tail_{mode}_large_tokens": st.get("n_tokens"),
                    f"tail_{mode}_distinct_neff": [st.get("n_distinct_selected"), st.get("n_eff_selected")],
                    f"tail_{mode}_self_match_pct": (None if st.get("self_match_frac") is None
                                                    else 100 * st["self_match_frac"]),
                    f"tail_{mode}_moved_pct": (None if sh.get("frac_moved") is None
                                               else 100 * sh["frac_moved"]),
                    f"tail_{mode}_areal_ratio_24h": m.get("areal_ratio_24h"),
                    f"tail_{mode}_wetfrac_pbias": sc.get("wet_fraction_pbias_pct"),
                    f"tail_{mode}_intensity_ks": sc.get("hourly_intensity_ks"),
                    f"tail_{mode}_diurnal_rmse": sc.get("diurnal_occurrence_rmse"),
                    f"tail_{mode}_centroid_ks": sc.get("centroid_displacement_ks"),
                    f"tail_{mode}_variogram_rmse": sc.get("variogram_rmse"),
                    f"tail_{mode}_shift_km_median": (sh.get("shift_km") or {}).get("median"),
                    f"tail_{mode}_reach_km_median": (sh.get("reach_km") or {}).get("median"),
                    f"tail_{mode}_fabricated_median": (sh.get("fabricated") or {}).get("median"),
                    f"tail_{mode}_symmetry_counts": (m.get("augmentation") or {}).get("symmetry_counts"),
                    f"tail_{mode}_warp_median_cells": ((m.get("augmentation") or {}).get("warp_amplitude_cells") or {}).get("median"),
                })
    if args.tex:
        print(tex_rows(res))
        return
    keys = sorted({k for n in res for r in res[n] for k in res[n][r]})

    def fmt(v):
        if v is None: return "-"
        if isinstance(v, list): return "[" + ", ".join(fmt(x) for x in v) + "]"
        if isinstance(v, float): return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
        return str(v)
    for r in REGIONS:
        print(f"\n=== {r} ===")
        print(f"{'quantity':42s}{'n=100':>24s}{'n=24':>24s}")
        for k in keys:
            print(f"{k:42s}{fmt(res[100][r].get(k)):>24s}{fmt(res[24][r].get(k)):>24s}")
    if args.json:
        args.json.write_text(json.dumps({str(n): v for n, v in res.items()}, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
