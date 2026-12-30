"""X7 post: wet-window similarity (novelty) diagnostic for R3, as in
scripts/diag_novelty_compare.py.

diag_novelty_compare.py generates its own RainForge ensemble with a reduced
model (month conditioning and attribute coupling only: no onset alignment and
none of the other R3 sequencing settings), so its RainForge numbers are not
those of the evaluated R3 ensemble. This script applies the script's own
statistic (`diag_novelty_compare._novelty`, unchanged) to the saved
domain-mean hourly series of the official R3 members (audit/revision/runs_x1,
100 members, member m = seed m) and of the X7 Naive members
(runs_x7/<region>_naive, scripts/baselines.py --method resample, the same
generator as the script's `resample` baseline). Each saved series is wrapped
as a (time, 1, 1) cube, so `DN._daily` reduces it exactly as it reduces a
full cube.

The v5 `resample` numbers in projects/<project>/novelty/novelty_compare.json
used the legacy gap convention (`baselines._gap_pool(catalog)`); the X7 Naive
uses the dry-hours convention of the X2 baseline, so the two differ by design.
Check (always run): member 0 of each region is regenerated with
`baselines.gen_resample_member` and the dry-hours gap pool, and its daily
series must equal the saved Naive series of member 0.

Outputs: audit/revision/results_x7/novelty.csv and
projects/<project>/novelty/novelty_compare_R3.json (the v5 file is kept).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import diag_novelty as DN            # noqa: E402
import diag_novelty_compare as DNC   # noqa: E402
import ensemble_eval as E            # noqa: E402
import baselines as B               # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
RUNS = {"R3": "audit/revision/runs_x1/{r}_R3", "naive": "audit/revision/runs_x7/{r}_naive"}
YEAR = 2020


def cubes(run_dir: Path) -> list[xr.DataArray]:
    z = np.load(run_dir / "members/hourly.npz")
    dm = z["dm"]
    t = pd.date_range(f"{YEAR}-01-01", periods=dm.shape[1], freq="h")
    return [xr.DataArray(dm[i][:, None, None].astype(np.float64), dims=("time", "y", "x"),
                         coords={"time": t, "y": [0], "x": [0]}) for i in range(dm.shape[0])]


def main() -> None:
    rows = []
    for region, proj in PROJ.items():
        project = ROOT / "projects" / proj
        obs = E._load_obs(project)
        obs_daily = DN._daily(obs)
        mu, sd = obs_daily.mean(), obs_daily.std() + 1e-9
        wet_thr = float(np.median(DNC._win_totals(obs_daily, DNC.WIN)))
        out = {"project": proj, "wet_thr": wet_thr, "source": __doc__.splitlines()[0]}
        catalog = E._find_typed_catalog(project)
        cube0, _ = B.gen_resample_member(catalog, E._build_event_paths(project),
                                         B._gap_pool(catalog, "dry_hours", None),
                                         f"{YEAR}-01-01", f"{YEAR}-12-31T23:00", seed=0)
        d0 = float(np.max(np.abs(DN._daily(cube0)
                                 - DN._daily(cubes(ROOT / RUNS["naive"].format(r=region))[0]))))
        print(f"[check] {region}: regenerated Naive member 0 vs saved, max |daily diff| = {d0:.2e}"
              f" -> {'OK' if d0 < 1e-5 else 'MISMATCH'}")
        out["check_naive_member0_max_daily_diff"] = d0
        for run, pat in RUNS.items():
            c = cubes(ROOT / pat.format(r=region))
            full, wet, obs_wf, sim_wf = DNC._novelty(c, obs_daily, mu, sd, wet_thr)
            out[run] = {"members": len(c), "full": full, "wet": wet, "sim_wet_fraction": sim_wf}
            out["obs_wet_fraction"] = obs_wf
            for blk in (full, wet):
                rows.append(dict(region=region, run=run, members=len(c), window=blk["label"],
                                 flagged_pct=100 * blk["memorization_rate"], ratio=blk["ratio"],
                                 sim_nn_median=blk["sim_nn_median"], obs_nn_median=blk["obs_nn_median"],
                                 n_windows=blk["n_windows"]))
        old = json.loads((project / "novelty/novelty_compare.json").read_text())
        for blk in ("full", "wet"):
            rows.append(dict(region=region, run="v5_rainforge", members=old["members"],
                             window="full" if blk == "full" else "wet-window",
                             flagged_pct=100 * old["rainforge"][blk]["memorization_rate"],
                             ratio=old["rainforge"][blk]["ratio"],
                             n_windows=old["rainforge"][blk]["n_windows"]))
            rows.append(dict(region=region, run="v5_resample", members=old["members"],
                             window="full" if blk == "full" else "wet-window",
                             flagged_pct=100 * old["resample"][blk]["memorization_rate"],
                             ratio=old["resample"][blk]["ratio"],
                             n_windows=old["resample"][blk]["n_windows"]))
        (project / "novelty/novelty_compare_R3.json").write_text(json.dumps(out, indent=2) + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "audit/revision/results_x7/novelty.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
