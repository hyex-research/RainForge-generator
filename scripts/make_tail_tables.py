#!/usr/bin/env python
"""Write every upper-tail-rule number of the manuscript from the saved results.

Generated blocks (delimited in the LaTeX by ``% <<auto:NAME>>`` ... ``% <</auto:NAME>>``):

  results.tex        sec38      Sect. 3.8 paragraph
  supplementary.tex  s15tail    Supp. S1.5, resampling sentences
  supplementary.tex  s15mag     Supp. S1.5, factor-bound parenthesis
  supplementary.tex  s9         Supp. S9 text, Table S10 (modes) and Table S11 (one-factor sensitivity)

Sources (all under projects/, adopted projects from scripts/paper_regions.py):
  exp_tail_diversity.json                     modes baseline / tail / all (scripts/exp_tail_diversity.py)
  <p>/evaluation/tail_tail_n100/              the adopted rule (full metrics, incl. the augmentation block)
  <p>/evaluation/tailsens_<v>_n100/           one-factor variants (scripts/run_tail_sensitivity.sh)
  diag_tail_tokens.json                       token and event-hour shares (scripts/diag_tail_tokens.py)
  exp_areal_evt.json                          design-set source counts (scripts/exp_areal_evt.py)
  figures_review/fig_rule_comparison_regions_100yr.json   one 100-year run per region (optional)

    python scripts/make_tail_tables.py --write    # rewrite the blocks
    python scripts/make_tail_tables.py --check    # exit 1 if the LaTeX differs
    python scripts/make_tail_tables.py --print    # show the blocks (missing variants allowed)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_regions as PR  # noqa: E402

V3 = ROOT / "paper/v3"
R = list(PR.REGIONS)
ADOPTED = "tail_tail_n100"
VARIANTS = [
    (ADOPTED, "Adopted rule"),
    ("tailsens_independent_n100", "Independent draws"),
    ("tailsens_noshift_n100", "No transposition"),
    ("tailsens_kernel_n100", "Kernel placement, 50-km radius"),
    ("tailsens_climoff_n100", "No climatology multiplier"),
    ("tailsens_retained70_n100", "Retained $\\ge70$\\%, filled $\\le30$\\%"),
    ("tailsens_zerofill_n100", "Dry strip"),
    ("tailsens_novariants_n100", "No variants"),
    ("tailsens_nosymmetry_n100", "Deformation only"),
    ("tailsens_nowarp_n100", "Symmetry only"),
    ("tailsens_warpmax_n100", "Deformation at the bound"),
    ("tailsens_hourly_n100", "Hourly resampling"),
    ("tailsens_alpha2nomag_n100", "No magnitude term"),
    ("tailsens_alpha15_n100", "Bound $3/2$, no magnitude term"),
]
NA = "n/a"


def wrap(t: str) -> str:
    return "\n".join(textwrap.wrap(" ".join(t.split()), width=98, break_long_words=False,
                                   break_on_hyphens=False))


def load(strict: bool):
    D = json.loads((ROOT / "projects/exp_tail_diversity.json").read_text())
    T = json.loads((ROOT / "projects/diag_tail_tokens.json").read_text())
    A = json.loads((ROOT / "projects/exp_areal_evt.json").read_text())
    S = {}
    for r in R:
        for name, _ in VARIANTS:
            p = PR.project_dir(r) / "evaluation" / name / "ensemble_metrics.json"
            if p.exists():
                S[(r, name)] = json.loads(p.read_text())
            elif strict:
                sys.exit(f"missing {p}")
        assert D[r]["project"] == PR.ADOPTED[r] and T[r]["project"] == PR.ADOPTED[r] \
            and A[r]["project"] == PR.ADOPTED[r]
    run_file = ROOT / "projects" / "figures_review" / "fig_rule_comparison_regions_100yr.json"
    RUN = json.loads(run_file.read_text()) if run_file.exists() else None
    return D, T, A, S, RUN


def sc(m: dict, k: str) -> float:
    v = m["scores"][k]
    return v["mean"] if isinstance(v, dict) else v


def areal(m: dict) -> float:
    dm = m["extremes"]["duration_maxima"]
    return dm["sim_band"]["mean"][-1] / dm["obs_year_band"]["mean"][-1]


def clip(m: dict) -> float:
    return 100 * m["instantiation"]["tail"]["alpha_frac_clipped"]


def shift_km(m: dict):
    sh = (m["instantiation"].get("shift") or {}).get("tail") or {}
    return (sh.get("shift_km") or {}).get("median")


def lst(xs, fmt="{:.0f}"):
    return f"{fmt.format(xs[0])}, {fmt.format(xs[1])} and {fmt.format(xs[2])}"


def rng(xs, fmt="{:.0f}"):
    lo, hi = min(xs), max(xs)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)} to {fmt.format(hi)}"


def num(x, fmt="{:.0f}"):
    return NA if x is None else fmt.format(x)


def blocks(D, T, A, S, RUN) -> dict[str, str]:
    lg = lambda r, m: D[r][m]["sources_large"]
    sh = lambda r, m: (D[r][m]["shift"].get("tail") or {})
    tok = [100 * T[r]["frac_large_tokens"] for r in R]
    hrs = [100 * T[r]["frac_large_event_hours"] for r in R]
    des = [A[r]["field_synthesis"]["100"]["summary"] for r in R]
    have = lambda r, v: (r, v) in S
    s = lambda r, v, k: (sc(S[(r, v)], k) if have(r, v) else None)
    ad = {r: S[(r, ADOPTED)] for r in R}
    aug = {r: ad[r]["instantiation"].get("augmentation") or {} for r in R}
    # ── Sect. 3.8 ──
    bl_d = [lg(r, "baseline")["n_distinct_selected"] for r in R]
    bl_s = [100 * lg(r, "baseline")["self_match_frac"] for r in R]
    tl_d = [lg(r, "tail")["n_distinct_selected"] for r in R]
    tl_s = [100 * lg(r, "tail")["self_match_frac"] for r in R]
    tl_m = [100 * sh(r, "tail")["frac_moved"] for r in R]
    tl_km = [sh(r, "tail")["shift_km"]["median"] for r in R]
    tl_fab = [100 * sh(r, "tail")["fabricated"]["median"] for r in R]
    sym_pct = []
    for r in R:
        c = aug[r].get("symmetry_counts") or {}
        n = sum(c.values())
        sym_pct.append(100 * (n - c.get("identity", 0)) / n if n else 0.0)
    ar_b = [D[r]["baseline"]["areal_ratio_24h"] for r in R]
    ar_t = [D[r]["tail"]["areal_ratio_24h"] for r in R]
    di_b = [D[r]["baseline"]["scores"]["diurnal_occurrence_rmse"] for r in R]
    di_t = [D[r]["tail"]["scores"]["diurnal_occurrence_rmse"] for r in R]
    vg = (D["amazon"]["baseline"]["scores"]["variogram_rmse"], D["amazon"]["tail"]["scores"]["variogram_rmse"])
    wf = (D["saudi"]["baseline"]["scores"]["wet_fraction_pbias_pct"],
          D["saudi"]["tail"]["scores"]["wet_fraction_pbias_pct"])
    vg_nov = s("amazon", "tailsens_novariants_n100", "variogram_rmse")
    vg_nos = s("amazon", "tailsens_noshift_n100", "variogram_rmse")
    wf_nov = s("saudi", "tailsens_novariants_n100", "wet_fraction_pbias_pct")
    wf_nos = s("saudi", "tailsens_noshift_n100", "wet_fraction_pbias_pct")
    self_txt = ("none reuses its own" if max(tl_s) == 0 else
                f"at most {max(tl_s):.0f}\\% reuse their own")
    run_txt = ""
    if RUN:
        new = [RUN[f"{r}_new rule"]["n_distinct"] for r in R]
        old = [RUN[f"{r}_earlier rule"]["n_distinct"] for r in R]
        pool = [RUN[f"{r}_new rule"]["pool"] for r in R]
        run_txt = (rf" Within one 100-year run the large storms draw on {lst(new)} of the {lst(pool)} pool "
                   rf"storms, against {lst(old)} with independent draws (Supplement Fig.~S5).")
    sec38 = wrap(rf"""The upper-tail rule of Sect.~\ref{{sec:retrieval}} is judged on the 100-member ensembles with
the tail tokens transposed and with every token transposed (Fig.~\ref{{fig:gen-tail}}; Supplement
Sect.~S9). The macro layer already draws the attributes of the large tokens ({rng(tok)}\% of all
tokens) from {lst(bl_d)} observed storms in the Amazon, Saudi Arabia and Europe, but {lst(bl_s)}\%
of them are instantiated from their own source. Under the rule the number of sources stays similar
({lst(tl_d)}), {self_txt}, {rng(tl_m)}\% are moved, by a median of {lst(tl_km)}\,km with
{rng(tl_fab)}\% of the field filled, and {rng(sym_pct)}\% are mirrored or rotated.{run_txt} The
magnitudes stay (areal 24-hour maximum ratio {lst(ar_t, '{:.2f}')} against {lst(ar_b, '{:.2f}')};
diurnal error {lst(di_t, '{:.3f}')} against {lst(di_b, '{:.3f}')}). The trade-off is a loss of
fidelity in the spatial statistics where the large storms hold the most hours: the Amazon variogram
error rises from {vg[0]:.3f} to {vg[1]:.3f} and the Saudi wet-fraction bias from {wf[0]:+.1f} to
{wf[1]:+.1f}\%. It comes from the substitution, not from the shift or the variants: without them
the two are {num(vg_nos, '{:.3f}')} and {num(wf_nos, '{:+.1f}')}\% (Table~S11). Transposing every
token changes none of this. Reusing one observed field for every large storm limits the diversity
of the generated extremes, the larger defect for extreme-value and design-storm applications, so we
recommend the rule with tail-only transposition for those and report the climatology of
Sects.~\ref{{sec:res-benchmarks}} to \ref{{sec:res-novelty}} without it.""")
    # ── S1.5 sentences ──
    ama, sa = "amazon", "saudi"
    ratio = T[ama]["duration_ratio"]
    cyc = T[ama]["hourly_cycle_hours_p05_p95"]
    s15 = wrap(rf"""Hourly resampling of a 300-hour storm by a factor 0.7 would turn its
24-hour cycle into a 17-hour one; for the Amazon tail analogs the 5th to 95th percentile of the
duration ratio, {ratio['p05']:.2f} to {ratio['p95']:.2f}, would give cycles of {cyc[0]:.0f} to
{cyc[1]:.0f} hours. With hourly resampling the Amazon diurnal error is
{num(s(ama, 'tailsens_hourly_n100', 'diurnal_occurrence_rmse'), '{:.3f}')} against
{D[ama]['baseline']['scores']['diurnal_occurrence_rmse']:.3f} without the rule; the day-wise mapping
gives {sc(ad[ama], 'diurnal_occurrence_rmse'):.3f}.""")
    c_nomag = clip(S[(sa, 'tailsens_alpha2nomag_n100')]) if have(sa, 'tailsens_alpha2nomag_n100') else None
    c_15 = clip(S[(sa, 'tailsens_alpha15_n100')]) if have(sa, 'tailsens_alpha15_n100') else None
    s15mag = wrap(rf"""(without it, {num(c_nomag)}\% of the arid domain's tail
tokens hit the factor bound of 2, and {num(c_15)}\% a bound of
$3/2$; with it, {clip(ad[sa]):.0f}\%)""") + "%"
    # ── S9 text ──
    wf_ad = [sc(ad[r], "wet_fraction_pbias_pct") for r in R]
    wf_zero = [s(r, "tailsens_zerofill_n100", "wet_fraction_pbias_pct") for r in R]
    wf_base = [D[r]["baseline"]["scores"]["wet_fraction_pbias_pct"] for r in R]
    km_ad = [shift_km(ad[r]) for r in R]
    km_ker = [shift_km(S[(r, "tailsens_kernel_n100")]) if have(r, "tailsens_kernel_n100") else None for r in R]
    km_70 = [shift_km(S[(r, "tailsens_retained70_n100")]) if have(r, "tailsens_retained70_n100") else None for r in R]
    wf_70 = [s(r, "tailsens_retained70_n100", "wet_fraction_pbias_pct") for r in R]
    vg_ad = [sc(ad[r], "variogram_rmse") for r in R]
    vg_nov3 = [s(r, "tailsens_novariants_n100", "variogram_rmse") for r in R]
    vg_max = [s(r, "tailsens_warpmax_n100", "variogram_rmse") for r in R]
    vg_ind = [s(r, "tailsens_independent_n100", "variogram_rmse") for r in R]
    wf_ind = [s(r, "tailsens_independent_n100", "wet_fraction_pbias_pct") for r in R]
    ar15 = areal(S[(sa, "tailsens_alpha15_n100")]) if have(sa, "tailsens_alpha15_n100") else None
    clip_ad = [clip(ad[r]) for r in R]
    ar_ad = [areal(ad[r]) for r in R]
    warp_med = [((aug[r].get("warp_amplitude_cells") or {}).get("median")) for r in R]
    fl = lambda xs, fmt: NA if any(x is None for x in xs) else lst(xs, fmt)
    reach = [sh(r, "tail")["reach_km"]["median"] for r in R]
    s9 = wrap(rf"""Table~\ref{{tab:s-tail}} gives, for the 100-member ensembles of each region, the diversity and
the fidelity of the large tokens (peak 24-hour areal accumulation above the threshold $u$ of the
peaks-over-threshold fit; {rng(tok)}\% of all tokens and {rng(hrs)}\% of the event hours) under the
nearest rule of the main text, under the upper-tail rule with the tail tokens transposed, and under
the rule with every token transposed (ordinary tokens under the same placement rule, without
variants). Diversity is measured on the same set of large tokens in every mode: the number of
distinct observed storms they are instantiated from, its effective number $\exp(H)$ with $H$ the
entropy of the source frequencies, the share instantiated from the very storm their attributes came
from, the share moved by the transposition, the median shift (the median longest admissible shift is
{rng(reach, '{:.0f}')}\,km) and the median share of the field that the fill of the vacated strip
supplies.
The least-used draw acts within a run; in the 100 one-year members every member starts afresh, so
the ensemble measures the rule's fidelity, and Fig.~\ref{{fig:s-rule-run}} its diversity within one
100-year run. Fidelity is the subset of the scores of Sect.~\ref{{sec:s-metrics}} that the rule can
touch.""") + "\n\n" + wrap(rf"""Table~\ref{{tab:s-tailsens}} changes one setting of the adopted rule at a time.
Independent draws instead of least-used first leave the one-year members where they are (variogram
error {fl(vg_ind, '{:.3f}')} against {lst(vg_ad, '{:.3f}')}). The earlier placement, a Gaussian
kernel inside a 50-km radius, moves the large storms by a median of {fl(km_ker, '{:.0f}')}\,km
against {lst(km_ad, '{:.0f}')}\,km under the uniform rule; loosening the retained share to 70\%
(30\% of the field filled) gives {fl(km_70, '{:.0f}')}\,km and wet-fraction biases of
{fl(wf_70, '{:+.1f}')}\% against {lst(wf_ad, '{:+.1f}')}\%. Leaving the strip a shift vacates dry
gives {fl(wf_zero, '{:+.1f}')}\%, so the wetter arid record under the rule ({wf_ad[1]:+.1f}\%
against {wf_base[1]:+.1f}\% without it) is not a fill effect but the substitution itself: the few
large arid storms fill the domain, and the rescaled analogs that stand in for them wet more cells.
Without the variants the variogram errors are {fl(vg_nov3, '{:.3f}')} against
{lst(vg_ad, '{:.3f}')} with them (median deformation {fl(warp_med, '{:.1f}')} cells), and with the
deformation always at its bound {fl(vg_max, '{:.3f}')}, so the symmetries and the bounded
deformation leave the spatial statistics where the substitution put them. Hourly resampling of the
tail analogs raises the Amazon diurnal error to
{num(s(ama, 'tailsens_hourly_n100', 'diurnal_occurrence_rmse'), '{:.3f}')}, against
{sc(ad[ama], 'diurnal_occurrence_rmse'):.3f} with the day-wise mapping. Without the magnitude term
{num(c_nomag)}\% of the arid domain's tail tokens hit the factor bound, and with a bound of $3/2$
{num(c_15)}\%, which lowers its areal 24-hour maximum ratio to {num(ar15, '{:.2f}')}; with the term
and the bound of 2, {rng(clip_ad)}\% are clipped and the ratio is {rng(ar_ad, '{:.2f}')}. The
100-year design sets use {lst([d['n_distinct_sources'] for d in des])} distinct storms, all that are
eligible in Saudi Arabia and Europe, with the repeats as variants (Sect.~\ref{{sec:s-evt}}).""")
    # Table S10 (modes)
    M = [("baseline", "Nearest rule"), ("tail", "Tail rule, tail moved"), ("all", "Tail rule, all moved")]
    rows = []
    for r in R:
        for i, (m, mn) in enumerate(M):
            g = lg(r, m); h = sh(r, m); q = D[r][m]["scores"]
            skm = (h.get("shift_km") or {}).get("median")
            fb = (h.get("fabricated") or {}).get("median")
            rows.append("    " + " & ".join([
                PR.DISPLAY[r] if i == 0 else "", mn, f"{g['n_distinct_selected']}",
                f"{g['n_eff_selected']:.0f}", f"{100 * g['self_match_frac']:.0f}",
                f"{100 * h.get('frac_moved', 0):.0f}",
                "--" if skm is None else f"{skm:.0f}",
                "--" if fb is None else f"{100 * fb:.0f}",
                f"{D[r][m]['areal_ratio_24h']:.2f}",
                f"${q['wet_fraction_pbias_pct']:+.1f}$", f"{q['hourly_intensity_ks']:.3f}",
                f"{q['event_volume_ks']:.3f}", f"{q['variogram_rmse']:.3f}",
                f"{q['centroid_displacement_ks']:.3f}", f"{q['diurnal_occurrence_rmse']:.3f}"]) + " \\\\")
        rows.append("    \\addlinespace")
    t10 = r"""\begin{table}[h]
  \centering
  \caption{Validation of the upper-tail rule on the 100-member ensembles. Dist.: observed storms
  behind the large tokens; $N_{\mathrm{eff}}$: their effective number; self: share of large tokens
  instantiated from their own source (\%); moved: share of large storms transposed (\%); shift:
  median shift of the large storms (km); filled: median share of the field supplied by the fill of
  the vacated strip (\%); areal: ratio of the synthetic
  to the observed areal 24-hour annual maximum; the remaining columns are the scores of Table~S2
  (wet-fraction bias in \%, Kolmogorov distances and RMSEs).}
  \label{tab:s-tail}
  \scriptsize
  \setlength{\tabcolsep}{2.5pt}
  \begin{tabular}{llrrrrrrrrrrrrr}
    \toprule
    Region & Mode & Dist. & $N_{\mathrm{eff}}$ & Self & Moved & Shift & Filled & Areal & Wet & Int. & Vol. & Vario. & Centr. & Diurn. \\
    \midrule
""" + "\n".join(rows[:-1]) + r"""
    \bottomrule
  \end{tabular}
\end{table}"""
    # Table S11 (one-factor sensitivity)
    rows = []
    for r in R:
        for i, (v, vn) in enumerate(VARIANTS):
            if not have(r, v):
                rows.append("    " + " & ".join([PR.DISPLAY[r] if i == 0 else "", vn] + [NA] * 8) + " \\\\")
                continue
            m = S[(r, v)]; q = m["scores"]; km = shift_km(m)
            rows.append("    " + " & ".join([
                PR.DISPLAY[r] if i == 0 else "", vn, "--" if km is None else f"{km:.0f}",
                f"${q['wet_fraction_pbias_pct']['mean']:+.1f}$",
                f"{q['hourly_intensity_ks']['mean']:.3f}", f"{q['variogram_rmse']['mean']:.3f}",
                f"{q['centroid_displacement_ks']['mean']:.3f}", f"{q['diurnal_occurrence_rmse']['mean']:.3f}",
                f"{areal(m):.2f}", f"{clip(m):.0f}"]) + " \\\\")
        rows.append("    \\addlinespace")
    t11 = r"""\begin{table}[h]
  \centering
  \caption{One-factor sensitivity of the upper-tail rule (tail tokens transposed, 100 members): each
  row changes one setting of the adopted rule (least-used draw; uniform shift among the admissible
  ones with at least 85\% of the storm retained and at most 15\% of the field filled; climatology
  multiplier; mirrored fill; admissible symmetry and deformation with the amplitude drawn uniformly
  below the bound; day-wise resampling; magnitude term and factor bound 2). Shift: median shift of
  the large storms (km); clip: share of tail tokens whose coherent factor hits the bound (\%); the
  other columns as in Table~\ref{tab:s-tail}.}
  \label{tab:s-tailsens}
  \footnotesize
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{llrrrrrrrr}
    \toprule
    Region & Variant & Shift & Wet & Int. & Vario. & Centr. & Diurn. & Areal & Clip \\
    \midrule
""" + "\n".join(rows[:-1]) + r"""
    \bottomrule
  \end{tabular}
\end{table}"""
    return {"sec38": sec38, "s15tail": s15, "s15mag": s15mag, "s9": s9 + "\n\n" + t10 + "\n\n" + t11}


TARGET = {"sec38": V3 / "sections/results.tex", "s15tail": V3 / "supplementary.tex",
          "s15mag": V3 / "supplementary.tex", "s9": V3 / "supplementary.tex"}
SRC = ("generated by scripts/make_tail_tables.py from projects/exp_tail_diversity.json, "
       "projects/diag_tail_tokens.json, projects/exp_areal_evt.json and "
       "projects/<adopted>/evaluation/tailsens_*_n100; edit the script, not this block")


def block_re(name):
    return re.compile(rf"% <<auto:{name}>>[^\n]*\n(.*?)% <</auto:{name}>>", re.S)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true"); g.add_argument("--check", action="store_true")
    g.add_argument("--print", action="store_true", dest="show")
    a = ap.parse_args()
    B = blocks(*load(strict=not a.show))
    if a.show:
        for name, text in B.items():
            print(f"===== {name} =====\n{text}\n")
        return
    bad = 0
    for name, text in B.items():
        p = TARGET[name]; s = p.read_text()
        m = block_re(name).search(s)
        if not m:
            print(f"[{name}] no block markers in {p.name}"); bad += 1; continue
        cur = m.group(1).rstrip("\n")
        if a.check:
            if cur != text:
                bad += 1; print(f"[{name}] DIFFERS from the results")
            else:
                print(f"[{name}] matches")
        else:
            new = s[:m.start(1)] + text + "\n" + s[m.end(1):]
            if new != s:
                p.write_text(new); print(f"[{name}] written to {p.name}")
            else:
                print(f"[{name}] unchanged")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
