#!/usr/bin/env python
"""D1: split the diurnal-occurrence error into a mean-occurrence bias and a
centred diurnal-shape error, on the v5 baseline (old sampler, replayed members).

Occurrence is the v5 definition: for each UTC hour h, the share of hours whose
domain-mean rain exceeds 0.1 mm/h (rainforge_core.evaluation.scores._diurnal_occurrence).
With e(h) = S(h) - O(h) over the 24 hours, equally weighted,

    MSE = mean_h e(h)^2 = ebar^2 + mean_h (e(h) - ebar)^2      (bias2 + shape)

computed at three levels:
  ensemble   S = mean of the 100 member curves
  member     S = one member curve (one synthetic year); bias2 and shape are averaged
             over members at the MSE level. member MSE = ensemble MSE + spread, where
             spread = mean_k mean_h (S_k(h) - Sbar(h))^2, reported separately.
  six_year   S = curve of a six-member composite (the 1000 draws of the Fig. 5
             preview, diagnostics/cv_bootstrap_indices.npy); averaged at the MSE level.
The reference O is the 24-year record for the in-sample runs and the withheld
six-year block for each fold. Naive exists only in-sample (no same-fold Naive, X4).

Writes audit/revision/d1/d1_decomposition.csv and d1_curves.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REP = ROOT / "audit/rainforge_v1/replay"
OUT = ROOT / "audit/revision/d1"
OUT.mkdir(parents=True, exist_ok=True)
TAU = 0.1
FOLDS = {"cv1": (2001, 2006), "cv2": (2007, 2012), "cv3": (2013, 2018), "cv4": (2019, 2024)}
SIM_HOURS = np.arange(8784) % 24                      # members start 2020-01-01T00 UTC
IDX6 = np.load(ROOT / "audit/rainforge_v1/diagnostics/cv_bootstrap_indices.npy")


def curve(dm: np.ndarray, hours: np.ndarray) -> np.ndarray:
    wet = dm > TAU
    return np.array([wet[hours == h].mean() for h in range(24)])


def split(e: np.ndarray) -> tuple[float, float]:
    eb = float(e.mean())
    return eb * eb, float(np.mean((e - eb) ** 2))


rows, crv = [], []
for region in ("amazon", "saudi", "europe"):
    o = np.load(REP / f"obs_{region}.npz")
    t = o["time"].astype("datetime64[h]")
    oh = (t.astype("int64") % 24).astype(int)
    oy = t.astype("datetime64[Y]").astype(int) + 1970
    ref = {"in-sample": curve(o["dm"], oh)}
    for f, (y1, y2) in FOLDS.items():
        s = (oy >= y1) & (oy <= y2)
        ref[f] = curve(o["dm"][s], oh[s])

    runs = [("full", "in-sample"), ("naive", "in-sample")] + [(f, f) for f in FOLDS]
    for run, refkey in runs:
        dm = np.load(REP / f"{region}_{run}/hourly.npz")["dm"]          # (100, 8784)
        member = np.array([curve(d, SIM_HOURS) for d in dm])            # (100, 24)
        O = ref[refkey]
        Sbar = member.mean(axis=0)
        ens_b, ens_s = split(Sbar - O)
        mem = np.array([split(c - O) for c in member])
        spread = float(np.mean((member - Sbar) ** 2))
        six = np.array([split(member[ix].mean(axis=0) - O) for ix in IDX6])
        rmse_members = float(np.mean(np.round(np.sqrt(np.mean((member - O) ** 2, axis=1)), 4)))
        rows.append(dict(
            region=region, run=run if run in ("full", "naive") else "full",
            reference="24-yr record" if refkey == "in-sample" else f"withheld {FOLDS[refkey][0]}-{FOLDS[refkey][1]}",
            fold=refkey,
            obs_mean_occurrence=float(O.mean()), sim_mean_occurrence=float(Sbar.mean()),
            ensemble_bias2=ens_b, ensemble_shape=ens_s, ensemble_mse=ens_b + ens_s,
            ensemble_bias_share=ens_b / (ens_b + ens_s),
            member_bias2=float(mem[:, 0].mean()), member_shape=float(mem[:, 1].mean()),
            member_mse=float(mem.sum(axis=1).mean()), member_spread=spread,
            member_bias_share=float(mem[:, 0].mean() / mem.sum(axis=1).mean()),
            six_year_bias2=float(six[:, 0].mean()), six_year_shape=float(six[:, 1].mean()),
            six_year_mse=float(six.sum(axis=1).mean()),
            v5_rmse_mean_of_members=rmse_members,
            ensemble_rmse=float(np.sqrt(ens_b + ens_s)),
        ))
        for h in range(24):
            crv.append(dict(region=region, run=run, fold=refkey, utc_hour=h, obs=O[h],
                            sim_ensemble_mean=Sbar[h], sim_p05=np.percentile(member[:, h], 5),
                            sim_p95=np.percentile(member[:, h], 95)))

df = pd.DataFrame(rows)
# Full-vs-Naive improvement, in-sample, for each component and level.
imp = []
for region in ("amazon", "saudi", "europe"):
    a = df[(df.region == region) & (df.fold == "in-sample")].set_index("run")
    for col in ("ensemble_bias2", "ensemble_shape", "ensemble_mse", "member_bias2", "member_shape",
                "member_mse", "six_year_mse", "v5_rmse_mean_of_members"):
        imp.append(dict(region=region, quantity=col, full=a.loc["full", col], naive=a.loc["naive", col],
                        reduction_pct=100 * (1 - a.loc["full", col] / a.loc["naive", col])))
df.to_csv(OUT / "d1_decomposition.csv", index=False)
pd.DataFrame(crv).to_csv(OUT / "d1_curves.csv", index=False)
pd.DataFrame(imp).to_csv(OUT / "d1_full_vs_naive.csv", index=False)
pd.set_option("display.width", 250)
print(df[["region", "run", "fold", "obs_mean_occurrence", "sim_mean_occurrence", "ensemble_bias2",
          "ensemble_shape", "ensemble_bias_share", "member_bias2", "member_shape", "member_spread",
          "six_year_mse", "v5_rmse_mean_of_members"]].round(5).to_string(index=False))
print(pd.DataFrame(imp).round(4).to_string(index=False))
