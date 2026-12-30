#!/usr/bin/env python
"""Experiment A: how large can the generation domain be?

The macro layer is a single domain-wide event clock: the whole domain is either
inside an event or dry. When the domain is much larger than a storm, independent
storms in different parts of it share that clock, which can break the agreement
between point-scale and regional-scale rainfall (H. Beck). This experiment keeps
the method exactly as published (no change to the macro layer, tail rule off,
no transposition) and runs it on nested domains with the same centre as each
paper region (--region saudi | europe | amazon):

    3 deg  <region>    (30 x 30)   = the paper's adopted project (paper_regions.ADOPTED)
    6 deg  <region>6   (60 x 60)   -> projects/expA_<region>6
    9 deg  <region>9   (90 x 90)   -> projects/expA_<region>9

Saudi was run first (2026-10-12); Europe and the Amazon were added 2026-12-02
(cubes cropped by scripts/crop_global_imerg.py, boxes in imerg_download/config.py).

phi is chosen on each domain by the rule of Sect. 2.1.6 (smallest candidate whose
event count is at least 75 % of the maximum over the candidates); every other
parameter is the adopted one (tau 0.1 mm/h, g_max 12 h, k 8, month conditioning,
attribute coupling, diurnal snapping, nearest rule, 100 members, seed = member).

Metrics, observed against synthetic, identical procedures on both sides:
  * the standard ensemble scores (scripts/ensemble_eval.py) and the like-for-like
    per-cell IDF (scripts/diag_idf.py);
  * correlation of daily and 3-day accumulations between cells against distance;
  * areal reduction factors ARF(L, D): mean annual maximum of the D-hour areal
    mean over L x L-cell squares (tiling the domain) divided by the mean annual
    maximum at a point, for several square sizes and durations.

Sub-commands (run in order, each with --region):
    phi       phi curves and the chosen phi per domain       -> projects/expA/<region>/phi.json
    build     bootstrap the 6- and 9-degree projects          -> projects/expA_<region>{6,9}
    run       100-member ensembles + per-cell IDF (background-friendly)
    metrics   correlation-distance and ARF, obs vs synthetic  -> projects/expA/<region>/metrics_<d>.json
    report    summary table + figure                          -> projects/expA/<region>/summary.md, fig_expA_domain.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_regions import ADOPTED, DISPLAY, PHI  # noqa: E402

PY = sys.executable
OUT_ROOT = ROOT / "projects/expA"
PROC = ROOT / "data/processed"
PHIS = [0.02, 0.03, 0.05, 0.10, 0.15]
TAU, MAX_GAP, K = 0.1, 12, 8
TOLERANCE = 0.75                     # Sect. 2.1.6: count >= 75 % of the maximum
DOMAINS: dict = {}                   # name: (raw cube stem, project, side in degrees); set by _setup
OUT = OUT_ROOT
REGION = ""


def _setup(region: str, out: str | None = None) -> None:
    """Point DOMAINS and OUT at one region's nested domains (OUT: --out if given)."""
    global DOMAINS, OUT, REGION
    REGION = region
    DOMAINS = {
        "3deg": (region, ADOPTED[region], 3),
        "6deg": (f"{region}6", f"expA_{region}6", 6),
        "9deg": (f"{region}9", f"expA_{region}9", 9),
    }
    OUT = Path(out).resolve() if out else OUT_ROOT / region
MEMBERS = 100
YEAR = 2020


def _log(name: str) -> Path:
    tag = "" if REGION == "saudi" else f"{REGION}_"
    return ROOT / f"logs/expA_{tag}{name}.log"


def _env():
    e = dict(os.environ)
    e.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
             BLOSC_NTHREADS="1")
    return e


# ── phi ──────────────────────────────────────────────────────────────────
def cmd_phi(args):
    import xarray as xr
    from cv_blocked import _floor_and_count
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"phis": PHIS, "tolerance": TOLERANCE, "domains": {}}
    for d, (stem, proj, side) in DOMAINS.items():
        da = xr.open_dataset(PROC / f"{stem}_hourly.nc")["precipitation"]
        vals = da.values
        n_cells = vals.shape[1] * vals.shape[2]
        n_wet = np.nan_to_num((vals > TAU).sum(axis=(1, 2))).astype(np.int64)
        sea = None
        del vals
        rows = _floor_and_count(n_wet, n_cells, PHIS, MAX_GAP)
        counts = np.array([r["n_events"] for r in rows])
        ok = [r["phi"] for r in rows if r["n_events"] >= TOLERANCE * counts.max()]
        chosen = min(ok)
        at_edge = bool(int(np.argmax(counts)) == len(PHIS) - 1)
        out["domains"][d] = {"cube": stem, "project": proj, "side_deg": side,
                             "n_cells": int(n_cells), "rows": rows, "phi": chosen,
                             "count_max_at_largest_candidate": at_edge}
        print(f"{d}: " + "  ".join(f"phi {r['phi']}: {r['n_events']} ev, floor {r['floor_pct']:+.1f}%"
                                    for r in rows) + f"  -> phi = {chosen}"
              + ("  [WARNING: count maximum at the largest candidate]" if at_edge else ""), flush=True)
    (OUT / "phi.json").write_text(json.dumps(out, indent=1))
    # the 3-degree domain must reproduce the paper's choice
    assert out["domains"]["3deg"]["phi"] == PHI[REGION], \
        f"3-degree domain does not reproduce phi = {PHI[REGION]}"


# ── build ────────────────────────────────────────────────────────────────
def cmd_build(args):
    phi = json.loads((OUT / "phi.json").read_text())["domains"]
    procs = []
    for d, (stem, proj, side) in DOMAINS.items():
        if d == "3deg" or (ROOT / "projects" / proj).exists():
            continue
        cmd = [PY, "scripts/bootstrap_project.py", "--raw", str(PROC / f"{stem}_hourly.nc"),
               "--var", "precipitation", "--time", "time", "--y", "lat", "--x", "lon",
               "--unit", "mm/h", "--threshold", str(TAU), "--min-duration", "1",
               "--min-volume", "0.0", "--wet-fraction", str(phi[d]["phi"]),
               "--max-gap", str(MAX_GAP), "--n-clusters", str(K), "--project-id", proj]
        log = open(_log(f"build_{d}"), "w")
        print("[build]", " ".join(cmd[1:]), flush=True)
        procs.append((d, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          env=_env()), log))
    for d, p, log in procs:
        rc = p.wait(); log.close()
        print(f"[build] {d}: exit {rc}", flush=True)
        if rc:
            sys.exit(f"build {d} failed, see {_log(f'build_{d}')}")
    # tail features for the new catalogs, so the projects match the adopted ones
    for d, (stem, proj, side) in DOMAINS.items():
        if d != "3deg":
            subprocess.run([PY, "scripts/augment_catalogs.py", "--project", f"projects/{proj}"],
                           cwd=ROOT, check=True, env=_env())


# ── run ──────────────────────────────────────────────────────────────────
def cmd_run(args):
    procs = []
    for d, (stem, proj, side) in DOMAINS.items():
        if d == "3deg":
            continue                  # the adopted project's ensemble_n100 and idf/ are the paper's
        ev = ROOT / f"projects/{proj}/evaluation/ensemble_n100/ensemble_metrics.json"
        if not ev.exists():
            cmd = [PY, "scripts/ensemble_eval.py", "--project", f"projects/{proj}",
                   "--members", str(MEMBERS), "--condition-on", "month", "--couple",
                   "--out-name", "ensemble_n100", "--no-figures"]
            procs.append((f"{d} ensemble", cmd, _log(f"ens_{d}")))
        if not (ROOT / f"projects/{proj}/idf/idf_data.json").exists():
            cmd = [PY, "scripts/diag_idf.py", "--project", f"projects/{proj}",
                   "--members", str(MEMBERS)]
            procs.append((f"{d} idf", cmd, _log(f"idf_{d}")))
    running = []
    for name, cmd, logp in procs:
        print("[run]", name, flush=True)
        log = open(logp, "w")
        running.append((name, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                               env=_env()), log))
    for name, p, log in running:
        rc = p.wait(); log.close()
        print(f"[run] {name}: exit {rc}", flush=True)


# ── metrics ──────────────────────────────────────────────────────────────
def _block_sum(x: np.ndarray, n: int) -> np.ndarray:
    """Sum non-overlapping blocks of n steps along axis 0 (drop the remainder)."""
    t = (x.shape[0] // n) * n
    return x[:t].reshape(t // n, n, *x.shape[1:]).sum(axis=1)


def _corr_vs_distance(series: np.ndarray, lat, lon, bins):
    """series (T, ncell) -> mean Pearson r per distance bin over all cell pairs."""
    from rainforge_core.evaluation.helpers import _haversine
    s = series - series.mean(axis=0)
    sd = s.std(axis=0)
    ok = sd > 0
    s = s[:, ok] / sd[ok]
    la, lo = lat[ok], lon[ok]
    c = (s.T @ s) / s.shape[0]
    dist = _haversine(la[:, None], lo[:, None], la[None, :], lo[None, :])
    iu = np.triu_indices(len(la), k=1)
    dd, cc = dist[iu], c[iu]
    out = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (dd >= a) & (dd < b)
        out.append(float(cc[m].mean()) if m.any() else None)
    return out


def _annual_max_rolling(x: np.ndarray, d: int) -> np.ndarray:
    """x (T, ...) -> max over time of the d-step rolling sum, per remaining index."""
    if d <= 1:
        return x.max(axis=0)
    cs = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x], axis=0), axis=0)
    return (cs[d:] - cs[:-d]).max(axis=0)


def _arf_year(cube: np.ndarray, sides, durations) -> dict:
    """One year's annual maxima: point (mean over cells) and areal (mean over L x L tiles)."""
    ny, nx = cube.shape[1:]
    res = {}
    for d in durations:
        pt = float(_annual_max_rolling(cube, d).mean())
        row = {"point": pt}
        for L in sides:
            if L > ny or L > nx:
                continue
            my, mx = (ny // L) * L, (nx // L) * L
            blk = cube[:, :my, :mx].reshape(cube.shape[0], my // L, L, mx // L, L).mean(axis=(2, 4))
            row[str(L)] = float(_annual_max_rolling(blk, d).mean())
        res[str(d)] = row
    return res


def cmd_metrics(args):
    import xarray as xr
    import ensemble_eval as E
    from rainforge_core.evaluation.helpers import pair_cell_subset
    from rainforge_core.models import ModelConfig, fit_semi_markov
    from rainforge_core.retrieval import RetrievalConfig, build_retrieval_index
    OUT.mkdir(parents=True, exist_ok=True)
    durations = [1, 6, 24, 72]
    checks = dict(c.split("=", 1) for c in (args.check_members or []))
    for d in (args.domains or list(DOMAINS)):
        stem, proj, side = DOMAINS[d]
        ref_dm = None
        if d in checks:             # an ensemble run's member store: the members must be the same
            ref = Path(checks[d]).resolve()
            z = np.load(ref / "members" / "hourly.npz")
            ref_dm = dict(zip(z["members"].tolist(), z["dm"]))
            if len(ref_dm) < args.members:
                sys.exit(f"[check] {ref} holds {len(ref_dm)} members, need {args.members}")
        project = ROOT / "projects" / proj
        obs = E._load_obs(project)
        v = np.nan_to_num(obs.values.astype("float32"), nan=0.0)
        years = obs["time"].dt.year.values
        ny, nx = v.shape[1:]
        y, x = obs["y"].values.astype(float), obs["x"].values.astype(float)
        yy, xx = np.meshgrid(y, x, indexing="ij")
        keep = pair_cell_subset(ny, nx)
        idx = np.arange(ny * nx) if keep is None else keep
        lat, lon = yy.ravel()[idx], xx.ravel()[idx]
        dmax = float(np.hypot((y.max() - y.min()) * 111.32,
                              (x.max() - x.min()) * 111.32 * np.cos(np.deg2rad(y.mean()))))
        bins = np.arange(0, dmax + 25, 25.0)
        sides = [s for s in (1, 3, 5, 10, 15, 30, 45, 60, 90) if s <= min(ny, nx)]

        def series(cube, n):        # n-hour totals, flattened cells, subset
            return _block_sum(cube, n).reshape(-1, ny * nx)[:, idx]

        # observed: all 24 years together for correlation; per year for ARF
        obs_corr = {str(n): _corr_vs_distance(series(v, n), lat, lon, bins) for n in (24, 72)}
        obs_arf = [_arf_year(v[years == yr], sides, durations) for yr in np.unique(years)]
        del v
        # synthetic: the same 100 members as the ensemble (member m uses seed m)
        cat = E._find_typed_catalog(project); paths = E._build_event_paths(project)
        model = fit_semi_markov(cat, ModelConfig(condition_on="month", couple_event_attrs=True))
        index = build_retrieval_index(cat, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
        syn24, syn72, syn_arf = [], [], []
        for m in range(args.members):
            cube, _ = E._generate_member(model, index, cat, paths, f"{YEAR}-01-01",
                                         f"{YEAR}-12-31T23:00", seed=m, top_k=15)
            if ref_dm is not None:
                dm = cube.values.astype(np.float64).mean(axis=(1, 2))
                if not np.array_equal(dm, ref_dm[m]):
                    sys.exit(f"[check] {d} member {m} differs from {checks[d]}")
            c = np.nan_to_num(cube.values.astype("float32"), nan=0.0)
            syn24.append(series(c, 24)); syn72.append(series(c, 72))
            syn_arf.append(_arf_year(c, sides, durations))
            if (m + 1) % 10 == 0:
                print(f"  [{d}] member {m + 1}/{args.members}", flush=True)
        syn_corr = {"24": _corr_vs_distance(np.concatenate(syn24), lat, lon, bins),
                    "72": _corr_vs_distance(np.concatenate(syn72), lat, lon, bins)}

        def arf_summary(rows):
            out = {}
            for dd in map(str, durations):
                pt = np.array([r[dd]["point"] for r in rows])
                out[dd] = {}
                for L in map(str, sides):
                    ar = np.array([r[dd][L] for r in rows])
                    out[dd][L] = {"arf": float(ar.mean() / pt.mean()),
                                  "area_mean": float(ar.mean()), "point_mean": float(pt.mean()),
                                  "year_ratio_p05_p95": [float(np.percentile(ar / pt, 5)),
                                                         float(np.percentile(ar / pt, 95))]}
            return out

        res = {"domain": d, "project": proj, "side_deg": side, "grid": [ny, nx],
               "n_pair_cells": int(len(idx)), "members": args.members,
               "distance_km": [float(b) + 12.5 for b in bins[:-1]],
               "corr": {"obs": obs_corr, "syn": syn_corr},
               "square_sides_cells": sides,
               "arf": {"obs": arf_summary(obs_arf), "syn": arf_summary(syn_arf)},
               "durations_h": durations,
               "members_checked_against": (str(Path(checks[d]).resolve())
                                           if ref_dm is not None else None)}
        (OUT / f"metrics_{d}.json").write_text(json.dumps(res, indent=1))
        print(f"[metrics] {d} written", flush=True)


# ── report ───────────────────────────────────────────────────────────────
def _bold_name() -> str:
    return DISPLAY[REGION].replace(" ", r"\ ")


def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.0, "axes.titlesize": 8.5, "axes.labelsize": 8.0,
                         "legend.fontsize": 7.0, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0})
    phi = json.loads((OUT / "phi.json").read_text())["domains"]
    rows = []
    for d, (stem, proj, side) in DOMAINS.items():
        em = json.loads((ROOT / f"projects/{proj}/evaluation/ensemble_n100/ensemble_metrics.json").read_text())
        sc = {k: (v["mean"] if isinstance(v, dict) else v) for k, v in em["scores"].items()}
        idf = json.loads((ROOT / f"projects/{proj}/idf/idf_data.json").read_text())
        dm = em["extremes"]["duration_maxima"]
        pj = json.loads((ROOT / f"projects/{proj}/project.json").read_text())
        fl = [r for r in phi[d]["rows"] if r["phi"] == phi[d]["phi"]][0]
        rows.append({"domain": d, "side_deg": side, "phi": phi[d]["phi"], "n_events": pj["n_events"],
                     "floor_pct": fl["floor_pct"], "wet_bias": sc["wet_fraction_pbias_pct"],
                     "intensity_ks": sc["hourly_intensity_ks"], "event_duration_ks": sc["event_duration_ks"],
                     "dry_spell_ks": sc["dry_spell_ks"], "diurnal": sc["diurnal_occurrence_rmse"],
                     "acf": sc["acf_occurrence_rmse"],
                     "idf_in_band": idf.get("in_band_frac_24yr"), "idf_err": idf.get("median_abs_err_pct_24yr"),
                     "areal24": dm["sim_band"]["mean"][-1] / dm["obs_year_band"]["mean"][-1]})
    md = ["| Domain | phi | events | floor % | wet bias % | intensity KS | duration KS | dry-spell KS | diurnal | occ. ACF | IDF in band | IDF err % | areal 24 h ratio |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['domain']} | {r['phi']} | {r['n_events']} | {r['floor_pct']:+.1f} | {r['wet_bias']:+.1f} | "
                  f"{r['intensity_ks']:.3f} | {r['event_duration_ks']:.3f} | {r['dry_spell_ks']:.3f} | "
                  f"{r['diurnal']:.3f} | {r['acf']:.3f} | {100 * (r['idf_in_band'] or 0):.0f}% | "
                  f"{(r['idf_err'] or float('nan')):.1f} | {r['areal24']:.2f} |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.4))
    for j, d in enumerate(DOMAINS):
        m = json.loads((OUT / f"metrics_{d}.json").read_text())
        ax = axes[0, j]
        dist = m["distance_km"]
        for n, ls in (("24", "-"), ("72", "--")):
            o = [np.nan if c is None else c for c in m["corr"]["obs"][n]]
            s = [np.nan if c is None else c for c in m["corr"]["syn"][n]]
            ax.plot(dist, o, ls, color="tab:blue", label=f"observed, {int(n) // 24}-day")
            ax.plot(dist, s, ls, color="tab:orange", label=f"synthetic, {int(n) // 24}-day")
        ax.set_title(rf"$\bf{{{'abc'[j]}}}$  $\bf{{{_bold_name()}}}$ {DOMAINS[d][2]}$^\circ$: correlation", loc="left")
        ax.set_xlabel("Distance (km)"); ax.set_ylim(0, 1); ax.grid(ls=":", alpha=0.4)
        if j == 0:
            ax.set_ylabel("Correlation of accumulations"); ax.legend(frameon=False)
        ax = axes[1, j]
        km = [L * 11.1 for L in m["square_sides_cells"]]
        for dd, col in (("1", "0.6"), ("24", "k"), ("72", "tab:green")):
            o = [m["arf"]["obs"][dd][str(L)]["arf"] for L in m["square_sides_cells"]]
            s = [m["arf"]["syn"][dd][str(L)]["arf"] for L in m["square_sides_cells"]]
            ax.plot(km, o, "o-", color=col, ms=3, label=f"observed, {dd} h")
            ax.plot(km, s, "s--", color=col, ms=3, mfc="none", label=f"synthetic, {dd} h")
        ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.grid(ls=":", alpha=0.4)
        ax.set_title(rf"$\bf{{{'def'[j]}}}$  $\bf{{{_bold_name()}}}$ {DOMAINS[d][2]}$^\circ$: areal reduction", loc="left")
        ax.set_xlabel("Square side (km)")
        if j == 0:
            ax.set_ylabel("ARF"); ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_expA_domain.{ext}", dpi=250, bbox_inches="tight")
    print(f"[fig] {OUT}/fig_expA_domain.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["phi", "build", "run", "metrics", "report"])
    ap.add_argument("--region", required=True, choices=list(ADOPTED))
    ap.add_argument("--members", type=int, default=MEMBERS)
    ap.add_argument("--domains", nargs="*", default=None, choices=["3deg", "6deg", "9deg"])
    ap.add_argument("--out", default=None,
                    help="output directory (default projects/expA/<region>, the paper's)")
    ap.add_argument("--check-members", nargs="*", default=None, metavar="DOMAIN=RUN_DIR",
                    help="metrics: require each regenerated member's domain-mean hourly series "
                         "to equal RUN_DIR/members/hourly.npz (an ensemble_eval --save-members run)")
    a = ap.parse_args()
    _setup(a.region, a.out)
    {"phi": cmd_phi, "build": cmd_build, "run": cmd_run, "metrics": cmd_metrics,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
