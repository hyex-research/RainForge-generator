#!/usr/bin/env python
"""D1 (X7): three-term decomposition of the diurnal-occurrence error, final configuration.

mean_k mean_h (S_k - O)^2 = ebar^2 + mean_h (e - ebar)^2 + mean_k mean_h (S_k - Sbar)^2
(bias^2 + centred shape MSE + between-member variance; d1_three_terms.py, unrounded data).
S_k: member k's curve of P(domain-mean > 0.1 mm/h) by UTC hour (one synthetic year); O: the
observed curve (24 years in sample; the withheld years out of sample). Reference: the observed
interannual variance of single-year curves.

Runs: in sample Full = R3, No type transitions = R4 (official runs), Naive = runs_x7/<r>_naive;
out of sample cv<k>_full, cv<k>_notrans, cv<k>_naive (runs_x7), each against its withheld years.
Observed series: audit/rainforge_v1/replay/obs_<region>.npz (domain mean of the 24-year record).
Writes audit/revision/results_x7/d1_three_terms.csv and d1_summary.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REP = ROOT / "audit/rainforge_v1/replay"
OFFICIAL = ROOT / "audit/revision/runs"
RUNS = ROOT / "audit/revision/runs_x7"
OUT = ROOT / "audit/revision/results_x7"
TAU = 0.1
FOLDS = {1: (2001, 2006), 2: (2007, 2012), 3: (2013, 2018), 4: (2019, 2024)}
SIM_HOURS = np.arange(8784) % 24
REGIONS = ("amazon", "saudi", "europe")
SCHEMES = {"full": ("R3", "full"), "notrans": ("R4", "notrans"), "naive": ("naive", "naive")}


def curve(dm, hours):
    wet = dm > TAU
    return np.array([wet[hours == h].mean() for h in range(24)])


def terms(member, O):
    Sbar = member.mean(axis=0)
    e = Sbar - O
    return (float(e.mean() ** 2), float(((e - e.mean()) ** 2).mean()),
            float(((member - Sbar) ** 2).mean()), float(((member - O) ** 2).mean()))


def sim_dm(region, scheme, fold):
    run, tag = SCHEMES[scheme]
    if fold is None:
        base = OFFICIAL if run in ("R3", "R4") else RUNS
        p = base / f"{region}_{run}" / "members" / "hourly.npz"
    else:
        p = RUNS / f"{region}_cv{fold}_{tag}" / "members" / "hourly.npz"
    return np.load(p)["dm"] if p.exists() else None


def main():
    rows = []
    for region in REGIONS:
        o = np.load(REP / f"obs_{region}.npz")
        t = o["time"].astype("datetime64[h]")
        oh = (t.astype("int64") % 24).astype(int)
        oy = t.astype("datetime64[Y]").astype(int) + 1970
        years = np.unique(oy)
        yearly = np.array([curve(o["dm"][oy == y], oh[oy == y]) for y in years])
        refs = {None: (curve(o["dm"], oh), yearly)}
        for f, (y1, y2) in FOLDS.items():
            s = (oy >= y1) & (oy <= y2)
            refs[f] = (curve(o["dm"][s], oh[s]), yearly[(years >= y1) & (years <= y2)])
        for scheme in SCHEMES:
            for fold in [None, *FOLDS]:
                dm = sim_dm(region, scheme, fold)
                if dm is None:
                    print(f"[d1] missing {region} {scheme} fold {fold}")
                    continue
                member = np.array([curve(d, SIM_HOURS) for d in dm])
                O, Oy = refs[fold]
                b2, sh, var, mse = terms(member, O)
                obs_var = float(((Oy - Oy.mean(axis=0)) ** 2).mean())
                rows.append(dict(region=region, scheme=scheme,
                                 fold="in-sample" if fold is None else f"cv{fold}",
                                 n_members=len(member), n_obs_years=len(Oy), bias2=b2, shape=sh,
                                 member_var=var, sum_of_terms=b2 + sh + var, mean_member_mse=mse,
                                 identity_abs_err=abs(b2 + sh + var - mse), obs_interannual_var=obs_var,
                                 member_var_over_obs_var=var / obs_var,
                                 mean_member_rmse=float(np.sqrt(((member - O) ** 2).mean(axis=1)).mean()),
                                 ensemble_mean_rmse=float(np.sqrt(((member.mean(axis=0) - O) ** 2).mean())),
                                 amp_sim=float(np.ptp(member.mean(axis=0))), amp_obs=float(np.ptp(O))))
    df = pd.DataFrame(rows)
    assert df.identity_abs_err.max() < 1e-12, df.identity_abs_err.max()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "d1_three_terms.csv", index=False)
    # summary: in sample, and the four-fold mean out of sample; reductions against Naive
    summ = []
    for region in REGIONS:
        for setting, sel in (("in-sample", df.fold == "in-sample"), ("cv-mean", df.fold.str.startswith("cv"))):
            g = df[(df.region == region) & sel].groupby("scheme")[
                ["bias2", "shape", "member_var", "mean_member_mse", "obs_interannual_var",
                 "mean_member_rmse", "ensemble_mean_rmse", "amp_sim", "amp_obs"]].mean()
            if "naive" not in g.index:
                continue
            for scheme in g.index:
                r = g.loc[scheme]
                n = g.loc["naive"]
                summ.append(dict(region=region, setting=setting, scheme=scheme, **r.to_dict(),
                                 mse_reduction_vs_naive_pct=100 * (1 - r.mean_member_mse / n.mean_member_mse),
                                 rmse_reduction_vs_naive_pct=100 * (1 - r.mean_member_rmse / n.mean_member_rmse),
                                 shape_reduction_vs_naive_pct=100 * (1 - r["shape"] / n["shape"])))
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "d1_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(5).to_string(index=False))
    print("max |sum of terms - mean member MSE| =", df.identity_abs_err.max())


if __name__ == "__main__":
    main()
