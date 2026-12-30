"""Final numbers ledger for the v6 manuscript revision.

Every final value is read here from a saved result file and field (no number is
typed in by hand); each row records that file and field, the v5 value and the
v5 text, and every place in the v5 LaTeX where that text occurs (file:line).
The ledger lists the numbers the v6 text, captions and Supplement prose need;
table cells are regenerated from results_x7/source_data (see the revision
plan) and are covered cell by cell by results_x7/numbers_ledger.csv.

Outputs (audit/revision/v6_plan/): v6_numbers_ledger.csv and .json.
Run: python audit/revision/scripts/v6_ledger.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "audit/revision"
X7 = R / "results_x7"
SD = X7 / "source_data"
V5 = ROOT / "paper/v5"
OUT = R / "v6_plan"
REG = {"amazon": "Amazon", "saudi": "Saudi Arabia", "europe": "Europe"}
PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}

TEX = [V5 / "main.tex"] + sorted((V5 / "sections").glob("*.tex")) + sorted((V5 / "tables").glob("*.tex"))
TEXT = {p: p.read_text().splitlines() for p in TEX}


def where(pattern: str | None) -> str:
    """file:line of every v5 LaTeX line that contains ``pattern`` (literal)."""
    if not pattern:
        return ""
    hits = []
    for p, lines in TEXT.items():
        for i, ln in enumerate(lines, 1):
            if pattern in ln:
                hits.append(f"{p.relative_to(ROOT)}:{i}")
    return "; ".join(hits)


def csvrow(path: Path, **eq) -> pd.Series:
    df = pd.read_csv(path)
    for k, v in eq.items():
        df = df[df[k] == v]
    assert len(df) == 1, (path, eq, len(df))
    return df.iloc[0]


def jload(p: Path):
    return json.loads(p.read_text())


ROWS: list[dict] = []


def add(id, quantity, region, final, unit, definition, sample, setting, interval, source, field,
        v5=None, v5_text=None, target="", action="replace", note="", display=None):
    ROWS.append(dict(
        id=id, quantity=quantity, region=region,
        v5_value=v5, final_value=(None if final is None else (round(float(final), 6) if isinstance(final, (float, np.floating)) else final)),
        final_display=display if display is not None else "", unit=unit, definition=definition,
        sample=sample, model_setting=setting, interval_type=interval,
        source_file=str(source.relative_to(ROOT)) if isinstance(source, Path) else source, source_field=field,
        v5_text=v5_text or "", v5_locations=where(v5_text), v6_target=target, action=action, note=note))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    B = SD / "baselines.csv"
    A = SD / "ablation.csv"
    IDF = X7 / "idf_summary.csv"
    EQ = X7 / "equal_length_insample_summary.csv"
    CVB = X7 / "cv_bands_summary.csv"
    CVS = SD / "cross_validation.csv"
    DOM = SD / "domain_extent.csv"
    SENS = SD / "parameter_sensitivity.csv"
    NOV = X7 / "novelty.csv"
    TN = X7 / "tail_native.csv"
    TS = SD / "tail_sensitivity.csv"
    D1 = X7 / "d1_summary.csv"
    DEP = X7 / "dependence.csv"
    DEPD = X7 / "dependence_diff.csv"
    ARF = X7 / "arf.csv"
    R7 = R / "results_r7/r7_metrics.csv"
    R7P = R / "results_r7/r7_phase_restored_summary.csv"
    DES = X7 / "design_depth_R3.json"
    EVT = ROOT / "projects/exp_areal_evt.json"
    X6 = R / "x6/sens_idf_summary_R3.csv"
    v5num = jload(V5 / "audit/paper_numbers.json")["100"]

    def rf(region, field):
        return csvrow(B, region=REG[region], variant="Full model")[field]

    def nv(region, field):
        return csvrow(B, region=REG[region], variant="Naive resampling")[field]

    # ── Abstract / Results 3.1: fidelity and comparison ───────────────────
    for r in REG:
        add(f"wet_bias_{r}", "wet-fraction bias, default model", REG[r], rf(r, "wet_fraction_pbias_pct"), "%",
            "100 (mean member wet fraction - observed)/observed; wet cell-hour, tau = 0.1 mm/h", "in-sample (24 yr)",
            "R3 (default v1.0)", "none (ensemble mean)", B, "wet_fraction_pbias_pct [variant=Full model]",
            v5={"amazon": -3.7, "saudi": 6.3, "europe": -2.6}[r],
            v5_text={"amazon": "$-3.7$\\%", "saudi": "$+6.3$\\%", "europe": "$-2.6$\\%"}[r],
            target="Results 3.1; Table S4; Table S5; Table S10")
        add(f"events_{r}", "re-extracted events per year, default model", REG[r], rf(r, "event_count_sim_per_yr"),
            "events/yr", "events re-extracted from the synthetic field with the same event definition", "in-sample",
            "R3", "none", B, "event_count_sim_per_yr [Full model]", v5={"amazon": 81, "saudi": 45, "europe": 83}[r],
            v5_text="81, 45, and 83" if r == "amazon" else None, target="Results 3.1", display=f"{rf(r, 'event_count_sim_per_yr'):.0f}")
        add(f"events_obs_{r}", "observed events per year", REG[r], rf(r, "event_count_obs_per_yr"), "events/yr",
            "observed catalogue, same definition", "observed", "-", "none", B, "event_count_obs_per_yr",
            v5={"amazon": 93, "saudi": 49, "europe": 94}[r], v5_text="93, 49, and 94" if r == "amazon" else None,
            target="Results 3.1", action="keep", display=f"{rf(r, 'event_count_obs_per_yr'):.0f}")
        add(f"intensity_ks_{r}", "wet-hour intensity KS, default model", REG[r], rf(r, "hourly_intensity_ks"), "-",
            "KS distance of pooled wet-hour intensities", "in-sample", "R3", "none", B, "hourly_intensity_ks",
            v5_text="0.018 to 0.060" if r == "amazon" else None, target="Results 3.1",
            note="range over regions replaces '0.018 to 0.060'")
        for who, f in (("rf", rf), ("naive", nv)):
            add(f"diurnal_rmse_{who}_{r}", f"diurnal occurrence RMSE, {'default model' if who == 'rf' else 'naive resampling'}",
                REG[r], f(r, "diurnal_rmse"), "wet-cell fraction", "mean over members of the RMSE of the 24 hourly wet-cell fractions",
                "in-sample", "R3" if who == "rf" else "naive resampling (dry-hour gaps)", "none", B,
                f"diurnal_rmse [{'Full model' if who == 'rf' else 'Naive resampling'}]",
                v5={("rf", "amazon"): 0.026, ("naive", "amazon"): 0.150, ("rf", "europe"): 0.022,
                    ("naive", "europe"): 0.033}.get((who, r)),
                v5_text={("rf", "amazon"): "0.026", ("naive", "amazon"): "0.150", ("rf", "europe"): "0.022",
                         ("naive", "europe"): "0.033 and 0.022"}.get((who, r)),
                target="Abstract; Results 3.1; Conclusions", display=f"{f(r, 'diurnal_rmse'):.3f}")
    red = 100 * (1 - rf("amazon", "diurnal_rmse") / nv("amazon", "diurnal_rmse"))
    add("diurnal_reduction_amazon_insample", "Amazon diurnal RMSE reduction vs naive (single-member RMSE)", "Amazon", red, "%",
        "100 (1 - RMSE_full/RMSE_naive), unrounded scores", "in-sample", "R3 vs naive", "none", B, "diurnal_rmse",
        v5=82.43, v5_text="approximately 82\\%", target="Conclusions; Abstract (optional)", display=f"{red:.1f}")
    d1df = pd.read_csv(D1)
    for r in REG:
        for setting in sorted(d1df.setting.unique()):
            row = d1df[(d1df.region == r) & (d1df.setting == setting) & (d1df.scheme == "full")]
            if len(row) == 1:
                row = row.iloc[0]
                add(f"diurnal_rmse_reduction_{setting}_{r}", f"diurnal single-member RMSE reduction vs naive ({setting})", REG[r],
                    row["rmse_reduction_vs_naive_pct"], "%", "D1 decomposition, single-member RMSE", setting, "R3 vs naive",
                    "none", D1, f"rmse_reduction_vs_naive_pct [setting={setting}, scheme=full]",
                    target="Results 3.2; Supplement D1 section", action="new")
                add(f"d1_member_var_ratio_{setting}_{r}", f"member variance / observed interannual variance of the diurnal curve ({setting})",
                    REG[r], row["member_var"] / row["obs_interannual_var"], "-",
                    "between-member variance of the diurnal occurrence curve divided by the observed year-to-year variance",
                    setting, "R3", "none", D1, f"member_var / obs_interannual_var [setting={setting}, scheme=full]",
                    target="Results 3.2 or Discussion (interannual variance); Supplement D1", action="new")
    # 15-score counts
    add("score_counts_vs_naive", "count of 15 scores matched or improved vs naive", "all", None, "count",
        "v5 count", "in-sample", "-", "-", "results_x7 (not used)", "-", v5="9, 8, 7",
        v5_text="9, 8, and 7 of the 15 scores", target="Results 3.1", action="delete",
        note="author decision: no win/loss counts in the body; discuss diurnal (better), event duration/summed rainfall KS (worse)")
    for r in REG:
        for m in ("event_duration_ks", "event_volume_ks"):
            add(f"{m}_rf_{r}", f"{m}, default model", REG[r], rf(r, m), "-", "KS distance, re-extracted events", "in-sample",
                "R3", "none", B, m, target="Results 3.1 (weakness vs naive)", action="new")
            add(f"{m}_naive_{r}", f"{m}, naive resampling", REG[r], nv(r, m), "-", "KS distance, re-extracted events",
                "in-sample", "naive", "none", B, m, target="Results 3.1 (weakness vs naive)", action="new")
    # benchmarks
    for model in ("Markov", "NSRP"):
        vals = [csvrow(B, region=REG[r], variant=model)["wet_fraction_pbias_pct"] for r in REG]
        add(f"wet_bias_range_{model}", f"{model} wet-fraction bias range", "all", None, "%", "range over regions", "in-sample",
            model, "none", B, f"wet_fraction_pbias_pct [variant={model}]",
            v5_text={"Markov": "$-14$ to $-38$", "NSRP": "$-36$ to $-87$"}[model], target="Results 3.1",
            action="keep (values unchanged)", display=f"{min(vals):.0f} to {max(vals):.0f}")
    # monthly coverage, two definitions
    eq = pd.read_csv(EQ)
    for r in REG:
        row = eq[(eq.region == r) & (eq.run == "R3")].iloc[0]
        add(f"monthly_cover_single_{r}", "observed monthly means inside the single-year member interval", REG[r],
            int(row.monthly_in_member), "of 12", "24-yr observed monthly mean vs 5-95% of 100 one-year members",
            "in-sample", "R3", "single-year member distribution", EQ, "monthly_in_member [run=R3]",
            v5=12, v5_text="All 12 observed monthly means fell within the synthetic interval", target="Results 3.1; Fig. S2 caption",
            action="replace by equal-length; keep single-year in Supplement")
        add(f"monthly_cover_eq_{r}", "observed monthly means inside the 24-yr equal-length interval", REG[r],
            int(row.monthly_in_eq), "of 12", "5-95% of 2000 synthetic 24-yr records (24 members drawn with replacement), seed 12345",
            "in-sample", "R3", "equal-length 24-yr record", EQ, "monthly_in_eq [run=R3]", target="Results 3.1; Fig. S2",
            action="new")
        add(f"diurnal_cover_eq_{r}", "observed diurnal hours inside the 24-yr equal-length interval", REG[r],
            int(row.diurnal_in_eq), "of 24", "as above", "in-sample", "R3", "equal-length 24-yr record", EQ,
            "diurnal_in_eq [run=R3]", target="Results 3.1 / Supplement", action="new")
        add(f"wet_cover_eq_{r}", "observed wet fraction inside the 24-yr equal-length interval", REG[r],
            int(row.wet_fraction_in_eq), "0/1", "as above", "in-sample", "R3", "equal-length 24-yr record", EQ,
            "wet_fraction_in_eq [run=R3]", target="Results 3.1 / Supplement", action="new")
    # ── Results 3.2: ablations ────────────────────────────────────────────
    for r in REG:
        full = csvrow(A, region=REG[r], variant="Full model")
        nom = csvrow(A, region=REG[r], variant="No seasonal cond.")
        add(f"abl_monthly_full_{r}", "relative monthly RMSE, full model", REG[r], full.monthly_rmse_rel, "-",
            "RMSE of 12 monthly means / observed annual-mean hourly rainfall", "in-sample", "R3", "none", A,
            "monthly_rmse_rel [Full model]", v5={"amazon": 0.058, "saudi": 0.312, "europe": 0.065}[r],
            v5_text={"amazon": "0.058 to 0.401", "saudi": "0.312 to 0.861", "europe": "0.065 to 0.257"}[r],
            target="Results 3.2", display=f"{full.monthly_rmse_rel:.3f}")
        add(f"abl_monthly_nomonth_{r}", "relative monthly RMSE, no monthly conditioning", REG[r], nom.monthly_rmse_rel, "-",
            "as above", "in-sample", "R3 without monthly conditioning", "none", A, "monthly_rmse_rel [No seasonal cond.]",
            v5={"amazon": 0.401, "saudi": 0.861, "europe": 0.257}[r], target="Results 3.2", display=f"{nom.monthly_rmse_rel:.3f}")
        for var in ("No diurnal cond.", "No attribute coupling"):
            row = csvrow(A, region=REG[r], variant=var)
            add(f"abl_{'nosnap' if 'diurnal' in var else 'nocouple'}_diurnal_{r}", f"diurnal RMSE, {var}", REG[r],
                row.diurnal_rmse, "-", "as diurnal_rmse", "in-sample", f"R3, {var}", "none", A, f"diurnal_rmse [{var}]",
                v5={("No diurnal cond.", "amazon"): 0.143, ("No attribute coupling", "amazon"): 0.104}.get((var, r)),
                v5_text={("No diurnal cond.", "amazon"): "0.143", ("No attribute coupling", "amazon"): "0.104"}.get((var, r)),
                target="Results 3.2", display=f"{row.diurnal_rmse:.3f}")
            add(f"abl_{'nosnap' if 'diurnal' in var else 'nocouple'}_events_{r}", f"events per year, {var}", REG[r],
                row.event_count_sim_per_yr, "events/yr", "re-extracted", "in-sample", f"R3, {var}", "none", A,
                f"event_count_sim_per_yr [{var}]", target="Results 3.2 / Discussion (merging trade-off)", action="new")
    # ── CV (two interval definitions) ─────────────────────────────────────
    cvb = pd.read_csv(CVB)
    for scheme in ("full", "notrans", "naive"):
        for stat, n in (("monthly", 144), ("diurnal", 288), ("wet_fraction", 12)):
            sub = cvb[(cvb.scheme == scheme) & (cvb.stat == stat)]
            add(f"cv_{stat}_cover_eq_{scheme}", f"CV {stat} coverage, equal-length 6-yr interval ({scheme})", "all",
                int(sub.in_eq.sum()), f"of {n}", "6-yr withheld observed mean vs 5-95% of 2000 synthetic 6-yr records (6 members with replacement)",
                "out-of-sample (4 folds x 3 regions)", {"full": "R3", "notrans": "R3 without type transitions", "naive": "naive (fold library)"}[scheme],
                "equal-length 6-yr record", CVB, f"in_eq summed [scheme={scheme}, stat={stat}]",
                v5=144 if (scheme, stat) == ("full", "monthly") else None,
                v5_text="all 144 region--fold--month means" if (scheme, stat) == ("full", "monthly") else None,
                target="Results 3.2; Fig. 5; Table S6", action="new" if (scheme, stat) != ("full", "monthly") else "replace")
            add(f"cv_{stat}_cover_single_{scheme}", f"CV {stat} coverage, single-year member interval ({scheme})", "all",
                int(sub.in_member.sum()), f"of {n}", "6-yr withheld observed mean vs 5-95% of 100 one-year members",
                "out-of-sample", scheme, "single-year member distribution", CVB, f"in_member summed [scheme={scheme}, stat={stat}]",
                target="Supplement (comparison of interval definitions)", action="new")
    cvs = pd.read_csv(CVS)
    for r in ("amazon", "europe"):
        s = cvs[(cvs.region == REG[r]) & (cvs.scheme == "Full")].diurnal_rmse
        add(f"cv_diurnal_range_{r}", "CV diurnal RMSE range over folds (Full)", REG[r], None, "-", "min-max over 4 folds",
            "out-of-sample", "R3", "none", CVS, "diurnal_rmse [scheme=Full]",
            v5_text={"amazon": "0.035--0.047", "europe": "0.026--0.033"}[r], target="Results 3.2",
            display=f"{s.min():.3f}--{s.max():.3f}")
    for r in REG:
        s = cvs[(cvs.region == REG[r]) & (cvs.scheme == "Full")]
        add(f"cv_wet_bias_folds_{r}", "CV wet-fraction bias per fold (Full)", REG[r], None, "%", "folds 2001-06, 2007-12, 2013-18, 2019-24",
            "out-of-sample", "R3", "none", CVS, "wet_fraction_pbias_pct [scheme=Full]", target="Results 3.2; Table S6",
            display=" / ".join(f"{v:+.1f}" for v in s.wet_fraction_pbias_pct), action="replace")
        add(f"cv_monthly_rmse_mean_{r}", "CV relative monthly RMSE, fold mean (Full)", REG[r], s.monthly_rmse_rel.mean(), "-",
            "mean over 4 folds", "out-of-sample", "R3", "none", CVS, "monthly_rmse_rel [scheme=Full] mean",
            target="Results 3.2 (Saudi in- vs out-of-sample)", action="new", display=f"{s.monthly_rmse_rel.mean():.3f}")
    # ── sensitivity and domain ───────────────────────────────────────────
    for r, var in (("saudi", "$\\phi=0.05$"), ("amazon", "$\\phi=0.05$")):
        row = csvrow(SENS, region=REG[r], variant=var)
        add(f"phi005_wet_{r}", "wet-fraction bias at phi = 0.05", REG[r], row.wet_fraction_pbias_pct, "%", "one-factor sensitivity",
            "in-sample", "R3, phi = 0.05", "none", SENS, f"wet_fraction_pbias_pct [variant={var}]",
            v5={"saudi": -0.5, "amazon": 3.9}[r], v5_text="reduced wet-fraction bias to $-0.5$\\%" if r == "saudi" else None,
            target="Results 3.3", action="rewrite sentence", display=f"{row.wet_fraction_pbias_pct:+.1f}")
        add(f"phi005_duration_ks_{r}", "event-duration KS at phi = 0.05", REG[r], row.event_duration_ks, "-", "", "in-sample",
            "R3, phi = 0.05", "none", SENS, f"event_duration_ks [variant={var}]", target="Results 3.3", action="new")
    for r in REG:
        for var in ("$k=5$", "$k=12$"):
            row = csvrow(SENS, region=REG[r], variant=var)
            add(f"sens_{var.strip('$').replace('=', '')}_wet_{r}", f"wet-fraction bias, {var}", REG[r], row.wet_fraction_pbias_pct, "%",
                "", "in-sample", f"R3, {var}", "none", SENS, f"wet_fraction_pbias_pct [variant={var}]", target="Results 3.3; Table S5")
    dom = pd.read_csv(DOM)
    for r in REG:
        for side in (3, 6, 9):
            row = dom[(dom.region == REG[r]) & (dom.side_deg == side)].iloc[0]
            for f, u in (("wet_fraction_pbias_pct", "%"), ("dry_spell_ks", "-"), ("diurnal_rmse", "-"), ("idf_coverage", "%"), ("idf_error", "%")):
                add(f"dom{side}_{f}_{r}", f"{f}, {side} deg domain", REG[r], row[f], u, "nested-domain run", "in-sample",
                    f"R3, {side} deg, phi = {row.phi}", "none / equal-length 24-yr (IDF)", DOM, f"{f} [side_deg={side}]",
                    v5_text={("amazon", 9, "wet_fraction_pbias_pct"): "$-12.7$\\%", ("amazon", 9, "dry_spell_ks"): "0.044 to 0.277"}.get((r, side, f)),
                    target="Results 3.3; Table S10")
    # ── extremes ──────────────────────────────────────────────────────────
    idf = pd.read_csv(IDF)
    for r in REG:
        for run in ("R3", "naive"):
            row = idf[(idf.region == r) & (idf.run == run)].iloc[0]
            add(f"idf_cover_{run}_{r}", f"IDF combinations inside the equal-length interval ({run})", REG[r],
                int(round(30 * row.in_band_frac_24yr)), "of 30", "6 durations x 5 return periods; pooled GEV; 200 synthetic 24-yr records",
                "in-sample", run, "equal-length 24-yr record", IDF, f"in_band_frac_24yr [run={run}]",
                v5={"amazon": 29, "saudi": 30, "europe": 30}[r] if run == "R3" else None,
                v5_text="29 of 30 combinations" if (run, r) == ("R3", "amazon") else None, target="Abstract; Results 3.4; Conclusions")
            add(f"idf_abs_err_{run}_{r}", f"IDF median absolute difference ({run})", REG[r], row.median_abs_err_pct_24yr, "%",
                "median over 30 combinations of |synthetic mean - observed| / observed", "in-sample", run, "equal-length 24-yr record",
                IDF, f"median_abs_err_pct_24yr [run={run}]",
                v5={"amazon": 0.6, "saudi": 10.3, "europe": 2.1}[r] if run == "R3" else None,
                v5_text="0.6\\%, 10.3\\%, and 2.1\\%" if (run, r) == ("R3", "amazon") else None, target="Results 3.4",
                display=f"{row.median_abs_err_pct_24yr:.1f}")
            add(f"idf_signed_err_{run}_{r}", f"IDF median signed difference ({run})", REG[r], row.median_signed_err_pct_24yr, "%",
                "median signed", "in-sample", run, "equal-length 24-yr record", IDF, f"median_signed_err_pct_24yr [run={run}]",
                v5_text="The Saudi synthetic levels were systematically higher" if (run, r) == ("R3", "saudi") else None,
                target="Results 3.4", action="replace / delete Saudi sentence", display=f"{row.median_signed_err_pct_24yr:+.1f}")
        for f in ("areal_max24_ratio", "areal_max_in_band"):
            add(f"{f}_{r}", f, REG[r], rf(r, f), "-" if f.endswith("ratio") else "fraction of 5 durations",
                "synthetic mean annual maximum of domain-mean accumulation / observed mean; in-band = inside the observed interannual 5-95% range",
                "in-sample", "R3", "observed interannual range", B, f,
                v5_text="1.04, 1.04, and 1.06" if (f, r) == ("areal_max24_ratio", "amazon") else None, target="Results 3.4; Fig. 7",
                display=f"{rf(r, f):.2f}")
    des = jload(DES)
    for r in REG:
        g = des[r]
        add(f"design_gumbel_agree_{r}", "annual design-depth agreement (Gumbel, T <= 10 yr)", REG[r], g["agree_pct_median_gumbel"], "%",
            "median |sim - obs| / obs over T = 2, 5, 10 yr", "in-sample", "R3", "year bootstrap 95%", DES,
            f"{r}.agree_pct_median_gumbel", target="Table S7", action="replace")
        add(f"design_ci_ratio_{r}", "observed / synthetic 95% interval width (Gumbel, median over T)", REG[r], g["ci_shrink_median_gumbel"],
            "-", "", "in-sample", "R3 (100 members) vs 24 observed years", "year bootstrap 95%", DES, f"{r}.ci_shrink_median_gumbel",
            target="Results 3.4 ('narrower intervals'); Table S7", action="replace")
    evt = jload(EVT)
    for r in REG:
        for T in ("100", "1000"):
            z = evt[r]["return_levels"][T]; s = evt[r]["field_synthesis"][T]["summary"]
            add(f"pot_{T}_{r}", f"nominal {T}-yr POT areal depth", REG[r], z["pot"], "mm", "GPD on event peaks M above u; all exceedances",
                "observed", "external magnitude model (independent of sequencing)", "year bootstrap 5-95% (600)", EVT,
                f"{r}.return_levels.{T}.pot", target="Results 3.5; Table S8", action="keep",
                display=f"{z['pot']:.1f} [{z['ci90'][0]:.0f}, {z['ci90'][1]:.0f}]")
            add(f"design_sources_{T}_{r}", f"distinct source storms in {T}-yr template set", REG[r], s["n_distinct_sources"], "count", "",
                "-", "design-storm mode", "-", EVT, f"{r}.field_synthesis.{T}.summary.n_distinct_sources", target="Results 3.5; Table S8", action="keep")
            add(f"design_peaks_{T}_{r}", f"templates with a cell above the observed hourly maximum ({T} yr)", REG[r],
                s["n_peak_cell_over_record"], "of 20", "", "-", "design-storm mode", "-", EVT,
                f"{r}.field_synthesis.{T}.summary.n_peak_cell_over_record", target="Results 3.5; Table S8", action="keep")
    # ── sequence similarity ──────────────────────────────────────────────
    nov = pd.read_csv(NOV)
    for r in REG:
        for run in ("R3", "naive"):
            for win in ("wet-window", "full"):
                row = nov[(nov.region == r) & (nov.run == run) & (nov.window == win)].iloc[0]
                add(f"novelty_{win}_{run}_{r}", f"flagged 30-day windows ({win}, {run})", REG[r], row.flagged_pct, "%",
                    "share of synthetic non-overlapping 30-day windows closer to an observed window than the 1st percentile of observed nearest-other distances",
                    "in-sample", run, "-", NOV, f"flagged_pct [run={run}, window={win}]",
                    v5={("R3", "wet-window", "amazon"): 1.9, ("R3", "wet-window", "saudi"): 0.9, ("R3", "wet-window", "europe"): 1.4}.get((run, win, r)),
                    v5_text="1.9\\%, 0.9\\%, and 1.4\\%" if (run, win, r) == ("R3", "wet-window", "amazon") else None,
                    target="Results 3.5; Fig. S1", display=f"{row.flagged_pct:.1f}")
    # ── upper-tail mode (native final, daily/hourly sensitivity) ─────────
    tn = pd.read_csv(TN)
    for r in REG:
        for mapping in ("baseline", "native", "daily", "hourly"):
            row = tn[(tn.region == REG[r]) & (tn.mapping == mapping)].iloc[0]
            fields = ["idf_in_band", "idf_median_signed_pct", "share_48eq2x24_pct", "variogram_rmse", "wet_fraction_pbias_pct",
                      "monthly_rmse_rel", "diurnal_rmse", "intensity_q999_ratio", "areal_max24_ratio", "self_match_pct", "moved_pct",
                      "repeated_hour_pct", "repeated_day_pct"]
            if mapping == "native":
                fields += ["overlap_next_pct", "lost_hours_pct", "interleaved_pct", "drop_pct", "drop_h_median_if_dropped",
                           "realized_ne_token_pct", "covered_hours_change_pct", "length_ratio_median"]
            for f in fields:
                add(f"tail_{mapping}_{f}_{r}", f"upper-tail comparison: {f} ({mapping})", REG[r], row[f], "",
                    "see x7_tail_native.py docstring", "in-sample", {"baseline": "R3 (no tail rule)", "native": "tail rule, native (final optional setting)",
                                                                   "daily": "tail rule, token_daily (sensitivity)", "hourly": "tail rule, token (sensitivity)"}[mapping],
                    "equal-length 24-yr (IDF); none otherwise", TN, f"{f} [mapping={mapping}]",
                    v5_text={("baseline", "variogram_rmse", "amazon"): "0.135 to 0.209", ("daily", "wet_fraction_pbias_pct", "saudi"): "$+6.3$ to $+12.0$\\%"}.get((mapping, f, r)),
                    target="Results 3.5; Supplement upper-tail section", action="new" if mapping in ("native", "hourly") else "replace")
        d = jload(R / f"runs_x7/{r}_tailmode_native/ensemble_metrics.json")
        sh = d["instantiation"]["shift"]["tail"]
        add(f"tail_native_shift_km_{r}", "median displacement of moved tail storms (native)", REG[r], sh["shift_km"]["median"], "km", "",
            "in-sample", "tail rule, native", "-", R / f"runs_x7/{r}_tailmode_native/ensemble_metrics.json",
            "instantiation.shift.tail.shift_km.median", v5_text="22--25\\,km" if r == "amazon" else None, target="Results 3.5")
        add(f"tail_pool_{r}", "declustered tail pool size", REG[r], d["instantiator"]["tail_rule"]["pool_size"], "storms", "",
            "-", "tail rule", "-", R / f"runs_x7/{r}_tailmode_native/ensemble_metrics.json", "instantiator.tail_rule.pool_size",
            v5_text="91, 60, and 108" if r == "amazon" else None, target="Supplement S1.3", action="keep if equal")
        tok = pd.read_parquet(R / f"runs_x7/{r}_tailmode_native/members/tokens.parquet")
        big = tok["inst_tail"].fillna(False).astype(bool)
        add(f"tail_token_share_{r}", "tail tokens as share of tokens (native)", REG[r], 100 * big.mean(), "%", "", "in-sample",
            "tail rule, native", "-", R / f"runs_x7/{r}_tailmode_native/members/tokens.parquet", "inst_tail mean",
            v5_text="about 5--6\\% of tokens" if r == "amazon" else None, target="Supplement upper-tail section")
        add(f"tail_hour_share_{r}", "tail tokens' share of written event hours (native)", REG[r],
            100 * tok.hours_written[big].sum() / tok.hours_written.sum(), "%", "", "in-sample", "tail rule, native", "-",
            R / f"runs_x7/{r}_tailmode_native/members/tokens.parquet", "hours_written share of inst_tail tokens",
            v5_text="12--31\\% of simulated hours" if r == "amazon" else None, target="Supplement upper-tail section")
    ts = pd.read_csv(TS)
    for r in REG:
        for var, f, txt in (("No transposition", "variogram_rmse", "Amazon variogram RMSE is 0.214"),
                            ("No transposition", "wet_fraction_pbias_pct", "$+11.8$\\%"),
                            ("No magnitude term", "alpha_clipped_pct", "from 9\\% to 22\\%"),
                            ("Bound $3/2$, no magnitude term", "alpha_clipped_pct", "raises clipping to 45\\%"),
                            ("Bound $3/2$, no magnitude term", "areal_max24_ratio", "areal-maximum ratio to 0.87"),
                            ("Hourly resampling", "diurnal_rmse", "diurnal RMSE to 0.040")):
            row = csvrow(TS, region=REG[r], variant=var)
            add(f"tailsens_{var[:12].replace(' ', '_')}_{f}_{r}", f"upper-tail sensitivity (day mapping): {var}, {f}", REG[r], row[f], "",
                "one setting changed against the tail rule with token_daily mapping", "in-sample", "tail rule, token_daily (+ variant)",
                "none", TS, f"{f} [variant={var}]", v5_text=txt if r == ("amazon" if "Amazon" in txt or "diurnal" in txt else "saudi") else None,
                target="Supplement upper-tail section", note="label as whole-day (token_daily) mapping; not to be generalized to native")
    # ── dependence (type transitions) ────────────────────────────────────
    dep = pd.read_csv(DEP); depd = pd.read_csv(DEPD)
    for r in REG:
        for stat in ("rain_spearman", "duration_spearman", "heavy_after_heavy"):
            for setting in ("in_sample", "out_of_sample"):
                sub = dep[(dep.region == r) & (dep.setting == setting) & (dep.level == "event") & (dep.stat == stat)]
                if sub.empty:
                    continue
                for run in sub.run.unique():
                    row = sub[sub.run == run].iloc[0]
                    add(f"dep_{setting}_{stat}_{run}_{r}", f"{stat} ({setting}, {run})", REG[r], row.value, "-",
                        "Spearman correlation of consecutive re-extracted events / P(heavy | previous heavy), heavy = top 10% event rainfall",
                        setting, run, "equal-length band for synthetic (members = observed years)", DEP,
                        f"value [setting={setting}, level=event, stat={stat}, run={run}]", target="Results 3.2; Supplement dependence", action="new")
                dd = depd[(depd.region == r) & (depd.setting == setting) & (depd.level == "event") & (depd.stat == stat)]
                for _, row in dd.iterrows():
                    add(f"depdiff_{setting}_{stat}_{row.comparison}_{r}", f"difference {row.comparison} in {stat} ({setting})", REG[r],
                        row["diff"], "-", "independent bootstraps (members / year blocks), 90% interval", setting, row.comparison,
                        "90% bootstrap interval of the difference", DEPD, f"diff, ci_lo, ci_hi [comparison={row.comparison}]",
                        target="Results 3.2; Supplement dependence", action="new",
                        display=f"{row['diff']:+.3f} [{row.ci_lo:+.3f}, {row.ci_hi:+.3f}]")
    # ── ARF ───────────────────────────────────────────────────────────────
    arf = pd.read_csv(ARF)
    inb = (arf.arf_syn >= arf.obs_year_p05 - 1e-12) & (arf.arf_syn <= arf.obs_year_p95 + 1e-12)
    add("arf_total", "ARF duration-area combinations", "all", len(arf), "count", "9 region-domains, durations 1, 6, 24, 72 h", "in-sample",
        "R3", "observed interannual 5-95%", ARF, "rows", target="Supplement domain/ARF", action="new")
    add("arf_nontrivial", "non-trivial ARF combinations (side > 1 cell)", "all", int((arf.side_cells > 1).sum()), "count", "", "in-sample",
        "R3", "observed interannual 5-95%", ARF, "side_cells > 1", target="Supplement domain/ARF", action="new")
    add("arf_nontrivial_inband", "non-trivial ARF combinations inside the observed interannual range", "all",
        int(inb[arf.side_cells > 1].sum()), "count", "", "in-sample", "R3", "observed interannual 5-95%", ARF,
        "arf_syn within [obs_year_p05, obs_year_p95]", target="Supplement domain/ARF", action="new")
    add("arf_max_absdiff", "largest |ARF_syn - ARF_obs|", "all", float((arf.arf_syn - arf.arf_obs).abs().max()), "-", "", "in-sample", "R3",
        "-", ARF, "max |arf_syn - arf_obs|", target="Supplement domain/ARF", action="new")
    # ── R3 vs R7 (timing trade-off) ──────────────────────────────────────
    r7 = pd.read_csv(R7)
    for r in REG:
        for run in ("R3", "R7"):
            for metric in ("events_per_yr", "merges_per_yr", "event_gap_KS", "diurnal_rmse"):
                sub = r7[(r7.region == r) & (r7.run == run) & (r7.metric == metric)]
                if len(sub):
                    row = sub.iloc[0]
                    add(f"r7_{metric}_{run}_{r}", f"{metric} ({'onset alignment, default' if run == 'R3' else 'phase-conditioned timing'})", REG[r],
                        row.value, "", "", "in-sample", run, "-", R7, f"value [run={run}, metric={metric}]",
                        target="Results/Discussion (timing trade-off paragraph); Supplement timing section", action="new")
    r7p = pd.read_csv(R7P)
    for r in REG:
        for curve in ("observed", "R3 actual", "R7 actual", "R7 phase-restored"):
            sub = r7p[(r7p.region == r) & (r7p.curve == curve)]
            if len(sub):
                add(f"r7p_amp_{curve.replace(' ', '_')}_{r}", f"diurnal max-min amplitude ({curve})", REG[r], sub.iloc[0].amp_maxmin, "wet fraction",
                    "max - min of the ensemble-mean diurnal occurrence curve", "in-sample", curve, "-", R7P, f"amp_maxmin [curve={curve}]",
                    target="Supplement timing section", action="new")
    # ── X6 ────────────────────────────────────────────────────────────────
    x6 = pd.read_csv(X6)
    for _, row in x6.iterrows():
        add(f"x6_idf_{row.obs_version}", f"Saudi IDF vs {row.obs_version} IMERG", "Saudi Arabia", row.median_signed_pct, "%",
            "median signed IDF difference; in-band count", "in-sample", "R3", "equal-length 24-yr", X6,
            f"median_signed_pct, in_band [obs_version={row.obs_version}]", target="Supplement IMERG sensitivity", action="new",
            display=f"{row.median_signed_pct:+.2f}% ({int(row.in_band)}/30)")
    # ── instantiation facts for Methods / S1 ─────────────────────────────
    for r in REG:
        d = jload(R / f"runs/{r}_R3/ensemble_metrics.json")
        t = d["instantiation"]["transform"]; s = d["instantiation"]["sources"]["all"]
        for f, v in (("duration_frac_unity", t["duration_frac_unity"]), ("alpha_frac_within_1pct", t["alpha_frac_within_1pct"]),
                     ("alpha_frac_clipped", t["alpha_frac_clipped"]), ("self_match_frac", s["self_match_frac"])):
            add(f"inst_{f}_{r}", f"default instantiation: {f}", REG[r], 100 * v, "%", "", "in-sample", "R3", "-",
                R / f"runs/{r}_R3/ensemble_metrics.json", f"instantiation.{'transform' if f != 'self_match_frac' else 'sources.all'}.{f}",
                v5_text={("duration_frac_unity", "amazon"): "97--100\\% of duration ratios", ("alpha_frac_within_1pct", "amazon"): "96--100\\% of intensity factors",
                         ("self_match_frac", "amazon"): "usually retrieve their own source event"}.get((f, r)),
                target="Methods 2.1.4; Supplement S1.2")

    # ── Fig. S2 intensity quantiles, 24-yr equal-length (pooled wet-hour samples) ──
    IQ = X7 / "intensity_quantiles_eq.csv"
    iq = pd.read_csv(IQ)
    for _, row in iq.iterrows():
        q = f"q{row['quantile']:g}".replace(".", "")
        add(f"iq_eq_{q}_{row.region}", f"wet-hour intensity {row['quantile']:g}th percentile inside the 24-yr equal-length interval",
            REG[row.region], bool(row.in_eq), "bool",
            "observed pooled 24-yr quantile vs 5-95% of 2000 synthetic 24-yr records; each record pools the wet-hour samples of 24 members (not an average of annual quantiles)",
            "in-sample", "R3", "equal-length 24-yr record (pooled)", IQ, f"in_eq, obs, eq_lo, eq_hi [region={row.region}, quantile={row['quantile']:g}]",
            target="Fig. S2 d-f and caption", action="new",
            display=f"obs {row.obs:.3f}; [{row.eq_lo:.3f}, {row.eq_hi:.3f}] mm/h")
    add("iq_cover_eq_total", "observed high quantiles inside the 24-yr equal-length interval", "all", int(iq.in_eq.sum()), "of 9",
        "q90, q99, q99.9 x 3 regions", "in-sample", "R3", "equal-length 24-yr record (pooled)", IQ, "in_eq summed",
        v5_text="All displayed observed monthly means and quantiles lie within the synthetic intervals",
        target="Fig. S2 caption", action="rewrite", note="Amazon q90 outside (synthetic about 1.9% high); monthly: 11/12, 12/12, 12/12")
    # ── design depth: GEV-ML diagnostic ──────────────────────────────────
    GD = X7 / "design_depth_R3_gevml_diag.json"
    gd = jload(GD)
    for r in REG:
        for who in ("obs", "sim_R3"):
            g = gd[r][who]
            add(f"design_gevml_{who}_xi_{r}", f"GEV-ML point shape, annual design depth ({who})", REG[r], g["xi_point"], "-",
                "maximum likelihood, positive = heavy tail", "observed" if who == "obs" else "in-sample", "R3" if who != "obs" else "-",
                "-", GD, f"{r}.{who}.xi_point", target="Table S10 (old S7) footnote", action="new",
                note="irregular ML fit (xi < -1): mark with section sign" if g["irregular_point_fit_xi_lt_minus1"] else "")
            add(f"design_gevml_{who}_unstable_{r}", f"share of bootstrap resamples with GEV-ML shape > 1 ({who})", REG[r],
                g["share_xi_gt_1_pct"], "%", "500 year-bootstrap resamples, same seeds as diag_design_gev.py", "observed" if who == "obs" else "in-sample",
                "R3" if who != "obs" else "-", "year bootstrap", GD, f"{r}.{who}.share_xi_gt_1_pct", target="Table S10 footnote (dagger)", action="new")
    # ── IMERG quality control: design templates (Saudi only) ─────────────
    XT = R / "x6/sens_design_templates.csv"
    xt = pd.read_csv(XT)
    for _, row in xt.iterrows():
        tag = f"{row.version}_{int(row.T_yr)}"
        add(f"x6_templates_eligible_{tag}", f"Saudi {int(row.T_yr)}-yr templates: eligible sources ({row.version}, ceiling {row.ceiling_mm_per_h:.2f} mm/h)",
            "Saudi Arabia", int(row.n_eligible_sources), "count", "sources passing the initial eligibility at this intensity ceiling", "observed",
            "design-storm mode", "-", XT, f"n_eligible_sources [version={row.version}, T_yr={int(row.T_yr)}]", target="Supplement S10, S13", action="new")
        add(f"x6_templates_exceeding_{tag}", f"Saudi {int(row.T_yr)}-yr templates exceeding the ceiling ({row.version}, ceiling {row.ceiling_mm_per_h:.2f} mm/h)",
            "Saudi Arabia", int(row.templates_exceeding_ceiling), "of 20", "regenerated under this ceiling", "observed", "design-storm mode", "-", XT,
            f"templates_exceeding_ceiling [version={row.version}, T_yr={int(row.T_yr)}]", target="Supplement S10, S13", action="new",
            note="state the ceiling; 6 (100 mm/h) and 7 (45.11 mm/h) are not a like-for-like change")
    # ── not computed (do not fill) ───────────────────────────────────────
    add("idf_no_transition", "IDF of the no-transition run", "all", None, "-", "R4 runs saved no per-cell annual maxima", "in-sample", "R4",
        "-", "not computed", "-", target="Table S4 (No type transitions row)", action="leave blank (—); do not fill")
    add("def_diurnal_occurrence", "definition of the diurnal occurrence metric", "all", None, "-",
        "fraction of hours, for each hour of day (UTC), in which the domain-mean rainfall exceeds 0.1 mm/h",
        "-", "-", "-", R.parent.parent / "packages/core/rainforge_core/evaluation/scores.py", "_diurnal_occurrence (lines 251-259)",
        v5_text="Diurnal occurrence is the mean wet-cell fraction for each hour of day", target="Supplement S2; Methods (first use)",
        action="rewrite", display="domain-mean occurrence frequency by hour of day")

    df = pd.DataFrame(ROWS)
    assert df.id.is_unique, df.id[df.id.duplicated()].tolist()
    df.to_csv(OUT / "v6_numbers_ledger.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    (OUT / "v6_numbers_ledger.json").write_text(json.dumps(ROWS, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print(f"{len(df)} rows; with v5 location: {int((df.v5_locations != '').sum())}; v5_text without a hit: "
          f"{df[(df.v5_text != '') & (df.v5_locations == '')].id.tolist()}")


if __name__ == "__main__":
    main()
