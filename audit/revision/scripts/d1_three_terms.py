#!/usr/bin/env python
"""D1, three-term form: mean single-member MSE of the diurnal-occurrence curve
= (ensemble bias)^2 + ensemble centred shape MSE + between-member variance.

With S_k(h) the curve of member k (one synthetic year), Sbar = mean_k S_k,
O(h) the observed curve, e = Sbar - O and ebar its 24-hour mean:

    mean_k mean_h (S_k - O)^2 = ebar^2 + mean_h (e - ebar)^2 + mean_k mean_h (S_k - Sbar)^2

an exact identity (population variance over members), checked numerically
here on unrounded data. Reference: the interannual variance of the observed
single-year curves, mean_y mean_h (O_y - Obar)^2, the observed counterpart of
the between-member variance. v5 baseline (old sampler; audit replays).

Note: the v5 headline (82.43 %) is the change of the mean single-member RMSE
(rounded per member), not of any one of these MSE terms.

Writes audit/revision/d1/d1_three_terms.csv and d1_preview.png/.pdf.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REP = ROOT / "audit/rainforge_v1/replay"
OUT = ROOT / "audit/revision/d1"
TAU = 0.1
FOLDS = {"cv1": (2001, 2006), "cv2": (2007, 2012), "cv3": (2013, 2018), "cv4": (2019, 2024)}
SIM_HOURS = np.arange(8784) % 24
REGIONS = {"amazon": "Amazon", "saudi": "Saudi Arabia", "europe": "Central Europe"}
C_OBS, C_NAIVE, C_FULL = "#000000", "#f47230", "#257de0"
C_TERMS = ["#257de0", "#f47230", "#00b894"]          # bias^2, shape, member variance


def curve(dm, hours):
    wet = dm > TAU
    return np.array([wet[hours == h].mean() for h in range(24)])


def terms(member, O):
    Sbar = member.mean(axis=0)
    e = Sbar - O
    bias2 = float(e.mean() ** 2)
    shape = float(((e - e.mean()) ** 2).mean())
    var = float(((member - Sbar) ** 2).mean())
    mse = float(((member - O) ** 2).mean())
    return bias2, shape, var, mse


rows, curves = [], {}
for region in REGIONS:
    o = np.load(REP / f"obs_{region}.npz")
    t = o["time"].astype("datetime64[h]")
    oh = (t.astype("int64") % 24).astype(int)
    oy = t.astype("datetime64[Y]").astype(int) + 1970
    years = np.unique(oy)
    yearly = np.array([curve(o["dm"][oy == y], oh[oy == y]) for y in years])
    refs = {"in-sample": (curve(o["dm"], oh), yearly)}
    for f, (y1, y2) in FOLDS.items():
        s = (oy >= y1) & (oy <= y2)
        refs[f] = (curve(o["dm"][s], oh[s]), yearly[(years >= y1) & (years <= y2)])
    for run, fold in [("naive", "in-sample"), ("full", "in-sample")] + [(f, f) for f in FOLDS]:
        dm = np.load(REP / f"{region}_{run}/hourly.npz")["dm"]
        member = np.array([curve(d, SIM_HOURS) for d in dm])
        O, Oy = refs[fold]
        b2, sh, var, mse = terms(member, O)
        obs_var = float(((Oy - Oy.mean(axis=0)) ** 2).mean())
        rmse_mean = float(np.sqrt(((member - O) ** 2).mean(axis=1)).mean())
        rows.append(dict(region=region, run="naive" if run == "naive" else "full", fold=fold,
                         n_members=len(member), n_obs_years=len(Oy),
                         bias2=b2, shape=sh, member_var=var, sum_of_terms=b2 + sh + var,
                         mean_member_mse=mse, identity_abs_err=abs(b2 + sh + var - mse),
                         obs_interannual_var=obs_var, member_var_over_obs_var=var / obs_var,
                         mean_member_rmse_unrounded=rmse_mean))
        if fold == "in-sample":
            curves[(region, run)] = (member.mean(axis=0), np.percentile(member, 5, axis=0),
                                     np.percentile(member, 95, axis=0))
    curves[(region, "obs")] = refs["in-sample"][0]

df = pd.DataFrame(rows)
assert df.identity_abs_err.max() < 1e-12, df.identity_abs_err.max()
df.to_csv(OUT / "d1_three_terms.csv", index=False)
pd.set_option("display.width", 250)
print(df.drop(columns=["identity_abs_err"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print("max |sum of terms - mean member MSE| =", df.identity_abs_err.max())
for region in REGIONS:
    a = df[(df.region == region) & (df.fold == "in-sample")].set_index("run")
    print(region, "mean-member RMSE reduction (unrounded) %.2f%%; mean-member MSE reduction %.2f%%; "
          "ensemble shape MSE reduction %.2f%%" % (
              100 * (1 - a.loc["full", "mean_member_rmse_unrounded"] / a.loc["naive", "mean_member_rmse_unrounded"]),
              100 * (1 - a.loc["full", "mean_member_mse"] / a.loc["naive", "mean_member_mse"]),
              100 * (1 - a.loc["full", "shape"] / a.loc["naive", "shape"])))

# ── preview figure ──────────────────────────────────────────────────────────
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#222222"})
fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
hours = np.arange(24)
for j, (region, name) in enumerate(REGIONS.items()):
    ax = axes[0, j]
    ax.plot(hours, curves[(region, "obs")], color=C_OBS, lw=2, label="Observed (24 yr)")
    for run, col, ls, lab in (("naive", C_NAIVE, "--", "Naive"), ("full", C_FULL, "-", "Full")):
        m, lo, hi = curves[(region, run)]
        ax.fill_between(hours, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(hours, m, color=col, lw=2, ls=ls, label=f"{lab} (mean, 5–95 % of members)")
    ax.set_title(name, fontweight="bold", loc="left")
    ax.set_xlabel("Hour (UTC)")
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    if j == 0:
        ax.set_ylabel("Occurrence (domain mean > 0.1 mm h$^{-1}$)")
        ax.legend(frameon=False, fontsize=7)
    ax.text(-0.12, 1.04, "abc"[j], transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = axes[1, j]
    groups = [("Naive\n24 yr", df[(df.region == region) & (df.run == "naive")].iloc[0]),
              ("Full\n24 yr", df[(df.region == region) & (df.run == "full") & (df.fold == "in-sample")].iloc[0])]
    cv = df[(df.region == region) & (df.fold.str.startswith("cv"))]
    groups.append(("Full\nheld out\n(4-fold mean)", cv[["bias2", "shape", "member_var", "obs_interannual_var"]].mean()))
    x = np.arange(len(groups))
    w = 0.24
    for k, (col_name, lab, c) in enumerate(zip(["bias2", "shape", "member_var"],
                                                ["Ensemble bias²", "Ensemble shape MSE", "Between-member variance"],
                                                C_TERMS)):
        vals = [max(float(g[col_name]), 1e-9) for _, g in groups]
        ax.bar(x + (k - 1) * w, vals, w * 0.92, color=c, label=lab, edgecolor="white", linewidth=0.8)
    for i, (_, g) in enumerate(groups):
        ax.hlines(float(g["obs_interannual_var"]), i - 1.6 * w, i + 1.6 * w, colors=C_OBS, linestyles=":", lw=1.5,
                  label="Observed interannual variance" if i == 0 else None)
    ax.set_yscale("log")
    ax.set_xticks(x, [g[0] for g in groups])
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    if j == 0:
        ax.set_ylabel("MSE term (occurrence²)")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.text(-0.12, 1.04, "def"[j], transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.suptitle("D1 preview (v5 baseline, old sampler): diurnal occurrence and the three-term MSE split "
             "(terms add up to the mean single-member MSE)", fontsize=9, x=0.01, ha="left")
fig.savefig(OUT / "d1_preview.png", dpi=180)
fig.savefig(OUT / "d1_preview.pdf")
print("[figure]", OUT / "d1_preview.png")
