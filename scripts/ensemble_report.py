"""Render a human-readable report (Markdown + figures) from an ensemble-metrics
dict produced by ``rainforge_core.evaluation.compute_ensemble_metrics``.

- ``write_markdown`` — a self-contained ``report.md`` with scalar verdicts and a
  skill-score table.
- ``write_figures``  — one PNG per diagnostic plus an ``overview.png`` grid,
  each showing the observed curve, the synthetic ensemble band, and (where
  available) the observed interannual band. Skipped gracefully if matplotlib is
  unavailable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _arr(seq):
    return np.array([np.nan if v is None else v for v in seq], dtype=float)


def _in_band(value, band) -> bool | None:
    if value is None or not band or band.get("lo") is None or band.get("hi") is None:
        return None
    return bool(band["lo"] <= value <= band["hi"])


def _fmt_band(b) -> str:
    if not b or b.get("mean") is None:
        return "n/a"
    return f"{b['mean']:.4g} [{b['lo']:.4g}, {b['hi']:.4g}]"


# Curve specs: (group, key, x-field, title, xlabel, logy)
_CURVES = [
    ("distribution", "hourly_intensity", "bin_centers", "Hourly wet-intensity PDF", "intensity", True),
    ("distribution", "dry_spell", "bin_centers", "Dry-spell length PDF", "hours", False),
    ("distribution", "wet_spell", "bin_centers", "Wet-spell length PDF", "hours", False),
    ("distribution", "monthly_climatology", "months", "Monthly climatology", "month", False),
    ("distribution", "acf_intensity", "lags", "ACF — intensity", "lag (h)", False),
    ("distribution", "acf_occurrence", "lags", "ACF — occurrence", "lag (h)", False),
    ("distribution", "diurnal_occurrence", "hours", "Diurnal occurrence cycle", "hour of day", False),
    ("spatial", "power_spectrum", "wavenumber", "Radial power spectrum", "wavenumber", True),
    ("spatial", "variogram", "distance_km", "Variogram", "distance (km)", False),
    ("spatial", "wet_patch_size", "bin_centers", "Wet-patch size PDF", "cells", False),
    ("continuity", "centroid_displacement", "bin_centers", "Centroid displacement PDF", "deg / step", False),
    ("continuity", "temporal_increment", "bin_centers", "Temporal increment |ΔR| PDF", "mm/h", False),
    ("extremes", "intensity_quantiles", "quantiles", "Intensity quantiles", "percentile", False),
    ("extremes", "duration_maxima", "durations", "Duration-maxima (D-h accum.)", "duration (h)", False),
]


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def write_markdown(report: dict, path: Path) -> Path:
    L: list[str] = []
    n = report.get("n_members")
    lo, hi = report.get("band_percentiles", [5, 95])
    L += [
        "# RainForge — Ensemble Evaluation Report",
        "",
        f"- Ensemble members: **{n}**",
        f"- Wet/dry threshold: {report.get('threshold')}",
        f"- Band: {lo}–{hi}th percentile of the synthetic ensemble",
        "",
        "Reading: each statistic shows the observed climatology (full record), the "
        "observed interannual range where applicable, and the synthetic ensemble "
        "band. A generator is consistent when the observed value falls inside the "
        "synthetic band.",
        "",
        "## Headline scalars",
        "",
        "| Statistic | Observed | Obs interannual | Sim ensemble | Obs in band? |",
        "|---|---|---|---|---|",
    ]

    d = report.get("distribution", {})
    wf = d.get("wet_fraction")
    if wf:
        L.append(f"| Wet fraction | {wf['obs']:.4f} | {_fmt_band(wf.get('obs_year_band'))} "
                 f"| {_fmt_band(wf['sim_band'])} | {_in_band(wf['obs'], wf['sim_band'])} |")

    ec = report.get("event", {}).get("event_count")
    if ec:
        obs_rate = (ec["obs_total"] / ec["obs_n_years"]) if ec.get("obs_n_years") else None
        L.append(f"| Events / year | {obs_rate:.1f} | {_fmt_band(ec['obs_per_year_band'])} "
                 f"| {_fmt_band(ec['sim_band'])} | {_in_band(obs_rate, ec['sim_band'])} |")

    dl = report.get("spatial", {}).get("decorrelation_length_km")
    if dl and dl.get("obs") is not None:
        L.append(f"| Decorrelation length (km) | {dl['obs']:.3g} | {_fmt_band(dl.get('obs_year_band'))} "
                 f"| {_fmt_band(dl['sim_band'])} | {_in_band(dl['obs'], dl['sim_band'])} |")

    # Extremes table
    ext = report.get("extremes", {})
    iq = ext.get("intensity_quantiles")
    if iq:
        L += ["", "## Intensity quantiles", "",
              "| Percentile | Observed | Sim ensemble |", "|---|---|---|"]
        sb = iq["sim_band"]
        for i, q in enumerate(iq["quantiles"]):
            simtxt = "n/a" if sb["mean"] is None else f"{sb['mean'][i]:.3g} [{sb['lo'][i]:.3g}, {sb['hi'][i]:.3g}]"
            L.append(f"| {q} | {iq['obs'][i]:.3g} | {simtxt} |")

    dm = ext.get("duration_maxima")
    if dm:
        L += ["", "## Duration maxima (max D-hour accumulation)", "",
              "| Duration (h) | Observed | Sim ensemble |", "|---|---|---|"]
        sb = dm["sim_band"]
        for i, dd in enumerate(dm["durations"]):
            simtxt = "n/a" if sb["mean"] is None else f"{sb['mean'][i]:.3g} [{sb['lo'][i]:.3g}, {sb['hi'][i]:.3g}]"
            L.append(f"| {dd} | {dm['obs'][i]:.3g} | {simtxt} |")

    # Skill scores
    scores = report.get("scores", {})
    if scores:
        L += ["", "## Quantitative skill scores", "",
              "Ensemble mean with [5–95th] member spread. KS/Wasserstein/RMSE: "
              "lower is better. PBIAS: closer to 0 is better.", "",
              "| Metric | Score (mean [band]) |", "|---|---|"]
        for k, v in scores.items():
            L.append(f"| {k} | {_fmt_band(v)} |")

    L += ["", "## Figures", "",
          "See `figures/overview.png` for the panel grid and `figures/<name>.png` "
          "for individual diagnostics.", ""]

    path.write_text("\n".join(L) + "\n")
    return path


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _plot_curve(ax, report, group, key, xfield, title, xlabel, logy) -> bool:
    node = report.get(group, {}).get(key)
    if not node:
        return False
    x = _arr(node[xfield])
    obs = _arr(node["obs"])
    sb = node.get("sim_band", {})
    # synthetic ensemble band
    if sb and sb.get("mean") is not None:
        lo = _arr(sb["lo"]); hi = _arr(sb["hi"]); mean = _arr(sb["mean"])
        ax.fill_between(x, lo, hi, alpha=0.25, color="tab:orange", label="sim band")
        ax.plot(x, mean, color="tab:orange", lw=1.5, label="sim mean")
    # observed interannual band (where present)
    oyb = node.get("obs_year_band")
    if oyb and oyb.get("mean") is not None and np.ndim(oyb["mean"]):
        ax.fill_between(x, _arr(oyb["lo"]), _arr(oyb["hi"]), alpha=0.15,
                        color="tab:blue", label="obs interannual")
    ax.plot(x, obs, color="tab:blue", lw=2, label="obs")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    if logy:
        ax.set_yscale("log")
    ax.tick_params(labelsize=7)
    return True


def write_figures(report: dict, fig_dir: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[figures] matplotlib unavailable ({exc}); skipping plots")
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Individual panels
    present = []
    for spec in _CURVES:
        group, key = spec[0], spec[1]
        if not report.get(group, {}).get(key):
            continue
        present.append(spec)
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        _plot_curve(ax, report, *spec)
        ax.legend(fontsize=6)
        fig.tight_layout()
        p = fig_dir / f"{key}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        written.append(p)

    # Overview grid
    if present:
        ncol = 3
        nrow = int(np.ceil(len(present) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow))
        axes = np.atleast_1d(axes).ravel()
        for ax, spec in zip(axes, present):
            _plot_curve(ax, report, *spec)
        for ax in axes[len(present):]:
            ax.axis("off")
        axes[0].legend(fontsize=6)
        fig.suptitle(f"RainForge ensemble evaluation (n={report.get('n_members')})", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        p = fig_dir / "overview.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        written.append(p)

    return written


def write_report(report: dict, out_dir: Path, figures: bool = True) -> dict:
    """Write report.md (+ figures/) into *out_dir*; return the written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = write_markdown(report, out_dir / "report.md")
    figs = write_figures(report, out_dir / "figures") if figures else []
    return {"markdown": str(md), "figures": [str(p) for p in figs]}
