"""X7 supplement: upper-tail duration mapping, native vs whole-day vs hourly.

Runs compared (100 members each, seed m for member m):
  baseline  R3 (official, audit/revision/runs/<region>_R3), no tail rule
  daily     runs_x7/<region>_tailmode_tail      --tail-rule --transpose tail (token_daily)
  hourly    runs_x7/<region>_x8_hourly          ... --tail-duration token
  native    runs_x7/<region>_tailmode_native    ... --tail-duration native

1. Scores, with the definitions of x7_tables.py (cv_blocked._core, tail_block).
2. Point IDF (x7_idf.one, as x7_idf.py) for the native runs; the others are
   read from results_x7/idf_summary.csv and idf_cells.csv.
3. 48 h / 24 h annual-maximum ratio (x7_idf_ratio.stats).
4. Placement replay from members/tokens.parquet. stitch_events writes every
   instantiated field from its token's start for its own length and a later
   token overwrites an earlier one, so the owner of every hour is rebuilt in
   the same order. Per tail token: realized length vs token duration, leading
   frames dropped, overlap with the next token, hours of its own field that a
   later token overwrote (lost), whether its field reappears after a later
   token (interleaved), and the change in the hours covered by any token
   (sampled durations vs realized lengths), i.e. the dry time removed or
   added. Baseline, daily and hourly must show no overlap (check).
5. Repeated frames, from the saved domain-mean hourly series: share of wet
   hours (domain mean > 0.01 mm/h) whose value equals that of the previous
   hour exactly (a repeated hourly frame) or of the same hour one day earlier
   (a repeated day).

Outputs (audit/revision/results_x7/): tail_native.csv (one row per region x
mapping), tail_native_idf_cells.csv, tail_native_idf_by_duration.csv.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x7_idf as XI          # noqa: E402
import x7_idf_ratio as XR    # noqa: E402
import x7_tables as XT       # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "audit/revision/results_x7"
MAPS = [("baseline", "R3"), ("daily", "tailmode_tail"), ("hourly", "x8_hourly"), ("native", "tailmode_native")]
T_HOURS = 8784  # 2020


def members_dir(region: str, run: str) -> Path:
    return XT.run_dir(region, run) / "members"


def maxima_path(region: str, run: str) -> Path:
    """Annual maxima: the official R3 directory has none; x7_idf.py uses runs_x1."""
    if run == "R3":
        return ROOT / f"audit/revision/runs_x1/{region}_R3/members/annual_maxima.npz"
    return members_dir(region, run) / "annual_maxima.npz"


def placement(tok: pd.DataFrame) -> dict:
    """Replay stitch_events ownership per member; statistics over tail tokens."""
    tail_rows, cover_s, cover_r = [], 0, 0
    for _, g in tok.groupby("member", sort=False):
        s = g["start_idx"].to_numpy(int)
        L = g["inst_hours"].to_numpy(int)
        D = g["duration_hours"].to_numpy(int)
        tail = g["inst_tail"].fillna(False).to_numpy(bool) if "inst_tail" in g else np.zeros(len(g), bool)
        drop = (g["inst_drop_leading_hours"].fillna(0).to_numpy(int)
                if "inst_drop_leading_hours" in g else np.zeros(len(g), int))
        owner = np.full(T_HOURS, -1, int)
        cs, cr = np.zeros(T_HOURS, bool), np.zeros(T_HOURS, bool)
        for i in range(len(g)):
            a, b = max(s[i], 0), min(s[i] + L[i], T_HOURS)
            if b > a:
                owner[a:b] = i
                cr[a:b] = True
            a2, b2 = max(s[i], 0), min(s[i] + D[i], T_HOURS)
            if b2 > a2:
                cs[a2:b2] = True
        cover_s += int(cs.sum())
        cover_r += int(cr.sum())
        for i in np.flatnonzero(tail):
            a, b = max(s[i], 0), min(s[i] + L[i], T_HOURS)
            own = np.flatnonzero(owner[a:b] == i) if b > a else np.array([], int)
            kept = own.size
            nxt = s[i + 1] if i + 1 < len(g) else None
            interleaved = bool(own.size and (np.diff(own) > 1).any())
            tail_rows.append(dict(token_h=D[i], realized_h=L[i], drop_h=drop[i],
                                  overlap_next=bool(nxt is not None and s[i] + L[i] > nxt),
                                  overlap_h=max(0, (s[i] + L[i] - nxt)) if nxt is not None else 0,
                                  lost_h=(b - a) - kept, written_h=b - a, interleaved=interleaved,
                                  beyond_year_h=max(0, s[i] + L[i] - T_HOURS)))
    t = pd.DataFrame(tail_rows)
    n = len(t)
    if n == 0:
        return dict(n_tail_tokens=0, covered_hours_change_pct=100 * (cover_r - cover_s) / max(cover_s, 1))
    r = t.realized_h / t.token_h
    return dict(n_tail_tokens=n,
                realized_ne_token_pct=100 * float((t.realized_h != t.token_h).mean()),
                realized_longer_pct=100 * float((t.realized_h > t.token_h).mean()),
                realized_shorter_pct=100 * float((t.realized_h < t.token_h).mean()),
                length_ratio_median=float(r.median()), length_ratio_p05=float(r.quantile(.05)),
                length_ratio_p95=float(r.quantile(.95)),
                length_diff_h_median=float((t.realized_h - t.token_h).median()),
                drop_pct=100 * float((t.drop_h > 0).mean()), drop_h_median_if_dropped=(
                    float(t.drop_h[t.drop_h > 0].median()) if (t.drop_h > 0).any() else 0.0),
                overlap_next_pct=100 * float(t.overlap_next.mean()),
                overlap_h_median_if_overlap=(float(t.overlap_h[t.overlap_next].median())
                                             if t.overlap_next.any() else 0.0),
                lost_hours_pct=100 * float(t.lost_h.sum() / max(t.written_h.sum(), 1)),
                tokens_with_loss_pct=100 * float((t.lost_h > 0).mean()),
                interleaved_pct=100 * float(t.interleaved.mean()),
                beyond_year_pct=100 * float((t.beyond_year_h > 0).mean()),
                covered_hours_change_pct=100 * (cover_r - cover_s) / max(cover_s, 1))


def idf_native(region: str) -> tuple[dict, list[dict]]:
    p = members_dir(region, "tailmode_native") / "annual_maxima.npz"
    return XI.one((region, "tailmode_native", p, XI.PROJ[region]))


def main() -> None:
    cache = OUT / "tail_native_idf.pkl"
    if cache.exists():
        idf_new = pd.read_pickle(cache)
    else:
        with ProcessPoolExecutor(3) as ex:
            idf_new = dict(zip(XI.PROJ, ex.map(idf_native, list(XI.PROJ))))
        pd.to_pickle(idf_new, cache)
    S = pd.read_csv(OUT / "idf_summary.csv").set_index(["region", "run"])
    C = pd.read_csv(OUT / "idf_cells.csv")
    C = pd.concat([C, pd.DataFrame([c for _, (_, cells) in idf_new.items() for c in cells])],
                  ignore_index=True)
    C[C.run == "tailmode_native"].to_csv(OUT / "tail_native_idf_cells.csv", index=False)
    rows, bydur = [], []
    for region, (label, proj) in XT.REGIONS.items():
        for mapping, run in MAPS:
            d, m = XT.metrics(region, run)
            tb = XT.tail_block(d)
            if run == "tailmode_native":
                srow = idf_new[region][0]
            else:
                srow = S.loc[(region, run)].to_dict()
            z = np.load(maxima_path(region, run))
            rat = XR.stats(z["sim_48"], z["sim_24"])
            tok = pd.read_parquet(members_dir(region, run) / "tokens.parquet")
            pl = placement(tok)
            dm = np.load(members_dir(region, run) / "hourly.npz")["dm"]
            w1, w24 = dm[:, 1:] > 0.01, dm[:, 24:] > 0.01
            rep_1h = 100 * float(((dm[:, 1:] == dm[:, :-1]) & w1).sum() / w1.sum())
            rep_24h = 100 * float(((dm[:, 24:] == dm[:, :-24]) & w24).sum() / w24.sum())
            rows.append(dict(region=label, mapping=mapping, run=run,
                             idf_in_band=int(round(30 * srow["in_band_frac_24yr"])),
                             idf_median_signed_pct=srow["median_signed_err_pct_24yr"],
                             idf_median_abs_pct=srow["median_abs_err_pct_24yr"],
                             idf_max_signed_pct=srow["max_signed_err_pct"],
                             share_48eq2x24_pct=rat["share_exact2_pct"], share_48gt18x24_pct=rat["share_gt18_pct"],
                             areal_max24_ratio=m["areal_max24_ratio"], areal_max_in_band=m["areal_max_in_band"],
                             diurnal_rmse=m["diurnal_rmse"], diurnal_hours_in_band=m["diurnal_hours_in_band"],
                             wet_fraction_pbias_pct=m["wet_fraction_pbias_pct"],
                             monthly_rmse_rel=m["monthly_rmse_rel"],
                             event_count_sim_per_yr=m["event_count_sim_per_yr"],
                             event_count_obs_per_yr=m["event_count_obs_per_yr"],
                             event_duration_ks=m["event_duration_ks"], event_volume_ks=m["event_volume_ks"],
                             dry_spell_ks=m["dry_spell_ks"], wet_spell_ks=m["wet_spell_ks"],
                             variogram_rmse=tb["variogram_rmse"], intensity_q999_ratio=m["intensity_q999_ratio"],
                             hourly_intensity_ks=m["hourly_intensity_ks"],
                             self_match_pct=tb["self_match_pct"], moved_pct=tb["moved_pct"],
                             alpha_clipped_pct=tb["alpha_clipped_pct"],
                             repeated_hour_pct=rep_1h, repeated_day_pct=rep_24h, **pl))
            med = C[(C.region == region) & (C.run == run)].groupby("duration_h").signed_err_pct.median()
            bydur.append(dict(region=label, mapping=mapping, **{f"{k}h": v for k, v in med.items()}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tail_native.csv", index=False)
    pd.DataFrame(bydur).to_csv(OUT / "tail_native_idf_by_duration.csv", index=False)
    ctrl = df[df.mapping != "native"]
    ok = bool((ctrl.get("overlap_next_pct", pd.Series([0])).fillna(0) == 0).all()
              and (ctrl.get("lost_hours_pct", pd.Series([0])).fillna(0) == 0).all())
    print("[check] baseline/daily/hourly have no overlap or lost hours:", ok)
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        print(df.round(3).T.to_string())
        print(pd.DataFrame(bydur).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
