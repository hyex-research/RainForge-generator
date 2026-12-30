"""X7 post: annual design-depth fits (v5 Table S7) with the R3 ensemble.

The design depth is one value per year: the spatial mean of the grid-cell
annual 24-hour maxima (app_designstorm_regions._pointwise_annual_maxima). v5
generated its synthetic sample inside app_designstorm_regions.py with the v5
(R0) sequencing. The same values are the spatial means of the saved per-cell
24-hour annual maxima of the members (checked: the R0 members in
audit/revision/runs_x1/<region>_R0 reproduce v5's design_pointwise.json sim_am
to < 1e-7). Here the synthetic sample is the R3 members
(audit/revision/runs_x1/<region>_R3, 100 members); the observed sample (24
years) is the stored one. The fits are diag_design_gev.analyse (Gumbel, GEV by
maximum likelihood, GEV by L-moments; 500 year bootstraps, seeds 1 / 2),
unchanged, and the summary fields follow diag_design_gev.main.

Check: analyse(v5 sim_am) reproduces the stored design_gev_sensitivity.json.

GEV-ML diagnostic: for the observed (24) and synthetic (100) samples, the ML
point shape and, over the same 500 bootstrap resamples, the share with shape
xi > 1 and with a 100-yr level above ten times the point estimate (the source
of the unstable bootstrap upper bounds marked with a dagger in v5).

Outputs: audit/revision/results_x7/design_depth_R3.json (structure of
design_gev_sensitivity.json, per region), design_depth_R3.csv (rows of
paper/v5/source_data/design_distributions.csv) and design_depth_R3_gevml_diag.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import diag_design_gev as DG  # noqa: E402

OUT = ROOT / "audit/revision/results_x7"
REGIONS = {"amazon": ("Amazon", "amazon_gap12"), "saudi": ("Saudi Arabia", "saudi_v3"),
           "europe": ("Europe", "europe_v3")}


def summarise(obs_am, sim_am) -> dict:
    res = {"n_obs": len(obs_am), "n_sim": len(sim_am), "n_boot": DG.N_BOOT,
           "obs": DG.analyse(obs_am, 1), "sim": DG.analyse(sim_am, 2)}
    check = [str(T) for T in DG.RPS if T <= res["n_obs"]]
    for name in DG.FITS:
        o, s = res["obs"][name]["levels"], res["sim"][name]["levels"]
        res[f"agree_pct_median_{name}"] = float(np.median([abs(s[t][0] - o[t][0]) / o[t][0] * 100 for t in check]))
        res[f"ci_shrink_median_{name}"] = float(np.median(
            [(o[t][2] - o[t][1]) / (s[t][2] - s[t][1]) for t in map(str, DG.RPS)]))
    return res


def gevml_diag(m, seed) -> dict:
    m = np.asarray(m, float)
    fit = DG.FITS["gev_ml"]
    xi0, rl0 = fit(m)
    k100 = list(DG.RPS).index(100)
    rng = np.random.default_rng(seed)
    xs, r100 = [], []
    for _ in range(DG.N_BOOT):
        try:
            x, rr = fit(rng.choice(m, size=m.size, replace=True))
        except Exception:
            continue
        if np.isfinite(rr).all():
            xs.append(x); r100.append(rr[k100])
    xs, r100 = np.asarray(xs), np.asarray(r100)
    return {"n": int(m.size), "xi_point": float(xi0), "rl100_point": float(rl0[k100]),
            "rl10_point": float(rl0[list(DG.RPS).index(10)]), "n_boot_ok": int(xs.size),
            "share_xi_gt_1_pct": float(100 * np.mean(xs > 1)),
            "share_rl100_gt_10x_point_pct": float(100 * np.mean(r100 > 10 * rl0[k100])),
            "rl100_boot_p975": float(np.percentile(r100, 97.5)),
            "irregular_point_fit_xi_lt_minus1": bool(xi0 < -1)}


def main() -> None:
    out, rows, diag = {}, [], {}
    for key, (region, proj) in REGIONS.items():
        src = json.loads((ROOT / f"projects/{proj}/designstorm/design_pointwise.json").read_text())
        stored = json.loads((ROOT / f"projects/{proj}/designstorm/design_gev_sensitivity.json").read_text())
        chk = DG.analyse(src["sim_am"], 2)
        same = all(np.allclose(chk[f]["levels"][t], stored["sim"][f]["levels"][t], rtol=1e-12, atol=1e-9)
                   for f in DG.FITS for t in chk[f]["levels"])
        print(f"[check] {key}: analyse(v5 sim_am) reproduces stored fits: {same}")
        z = np.load(ROOT / f"audit/revision/runs_x1/{key}_R3/members/annual_maxima.npz")
        sim_am = z["sim_24"].astype(float).mean(axis=1)
        res = summarise(src["obs_am"], sim_am)
        res["sim_source"] = f"audit/revision/runs_x1/{key}_R3/members/annual_maxima.npz (sim_24, mean over cells)"
        diag[key] = {"obs": gevml_diag(src["obs_am"], 1), "sim_R3": gevml_diag(sim_am, 2)}
        out[key] = res
        for fit in DG.FITS:
            o, s = res["obs"][fit], res["sim"][fit]
            for T, lv in o["levels"].items():
                rows.append(dict(region=region, fit=fit, return_period_yr=T, obs=lv[0], obs_lo=lv[1], obs_hi=lv[2],
                                 sim=s["levels"][T][0], sim_lo=s["levels"][T][1], sim_hi=s["levels"][T][2],
                                 obs_shape=o["shape_xi"], obs_shape_lo=o["shape_xi_ci"][0],
                                 obs_shape_hi=o["shape_xi_ci"][1],
                                 agree_pct_median=res[f"agree_pct_median_{fit}"],
                                 ci_ratio_median=res[f"ci_shrink_median_{fit}"]))
    (OUT / "design_depth_R3.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "design_depth_R3_gevml_diag.json").write_text(json.dumps(diag, indent=2) + "\n")
    print(json.dumps(diag, indent=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "design_depth_R3.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df[df.return_period_yr == "100"].round(2).to_string(index=False))
        print(df.groupby(["region", "fit"])[["agree_pct_median", "ci_ratio_median"]].first().round(2))


if __name__ == "__main__":
    main()
