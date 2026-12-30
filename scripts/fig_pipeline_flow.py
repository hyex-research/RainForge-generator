#!/usr/bin/env python
"""The RainForge method figure (main-text Fig. 1, paper v4).

A flowchart drawn with real data, in the style of the group's concept
flowcharts: a dashed frame with a title around each stage, a header box with the
step's name for every step, and a small panel of Europe data under each header.
Arrows join the header boxes and take the colour of their stage. Precipitation is
drawn as space-time cubes: a deck of hourly maps with the wettest hour in front
and the following hours behind it, so that the record, every stored event and
every token read as (t, y, x) blocks rather than single maps. Fitting runs left
to right along the top and generation right to left along the bottom, so the
observed and the synthetic record sit one above the other, as do event extraction
and instantiation. Step and stage names follow Sect. 2.1 of the paper; the
caption carries the explanations.

The panels follow one storm through the method: event 1809, 1 to 4 August 2020
(M = 20.2 mm), and member 6 of the Europe tail ensemble of Sect. 3.8 (year 2020,
seed 6), in which the upper-tail rule instantiated token 53 from that storm. The
file behind every panel is written to the provenance json.

  card                 panel
  Observed record      deck of IMERG hourly fields: the storm's wettest hour and the next three
  Event extraction     wet-area fraction of August 2020 with the threshold phi; the events below, by type
  Event typing         duration and M of all 2248 events, coloured by type; threshold u
  Semi-Markov model    transition matrices of July, August and September (September in front)
  Event library        eight stored events as decks (wettest hour and the next three), by M; the tail pool
  Sequence sampling    tokens of member 6, September 2020, on the row of their type
  Retrieval            upper tail: storm 1809 -> token 53; analog: analog event -> token (decks)
  Instantiation        wet-area fraction of member 6, September 2020; the tokens below
  Synthetic record     deck of member 6 hourly fields: token 53's wettest hour and the next three

Usage:
  python scripts/fig_pipeline_flow.py --prepare   # recompute the panel data (a few minutes)
  python scripts/fig_pipeline_flow.py             # draw from the cached data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
PROJECT = ROOT / "projects/europe_v3"
CACHE = ROOT / "projects/fig_pipeline_flow"
OUT = ROOT / "paper/v4/figures"
STORM, MEMBER, TOKEN = 1809, 6, 53
YEAR = 2020
EXTENT = (11.5, 14.5, 49.0, 52.0)            # Europe box (W, E, S, N)
N_STORE = 8                                  # hours kept per cube; the drawing uses the last few


# ════════════════════════════════════════════════════════════════════════════
# data
# ════════════════════════════════════════════════════════════════════════════
def _layers(a: np.ndarray, n: int = N_STORE) -> tuple[np.ndarray, int]:
    """n consecutive hourly fields of a cube starting at its wettest hour (largest
    domain mean), and the index of the first one."""
    a = np.nan_to_num(np.asarray(a, float))
    assert a.shape[0] >= n, a.shape
    p = int(np.argmax(a.mean(axis=(1, 2))))
    s = min(p, a.shape[0] - n)
    return a[s:s + n], s


def _find(d, key):
    """First value of `key` anywhere in a nested dict."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


def prepare() -> None:
    import pandas as pd
    import xarray as xr
    import ensemble_eval as E
    from rainforge_core.models import ModelConfig, fit_semi_markov
    from rainforge_core.retrieval import RetrievalConfig, build_retrieval_index

    pj = json.loads((PROJECT / "project.json").read_text())
    tau, phi = float(_find(pj, "threshold")), float(_find(pj, "wet_fraction_threshold"))
    assert (tau, phi) == (0.1, 0.02), (tau, phi)               # the values in Sect. 2.1

    obs = E._load_obs(PROJECT)
    catalog = E._find_typed_catalog(PROJECT)
    paths = E._build_event_paths(PROJECT)
    model = fit_semi_markov(catalog, ModelConfig(condition_on="month", couple_event_attrs=True))
    index = build_retrieval_index(catalog, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--strategy", default="nearest")
    E.add_instantiation_args(ap)
    args = ap.parse_args(["--tail-rule", "--transpose", "tail"])     # the Sect. 3.8 configuration
    inst = E.build_instantiator(catalog, index, paths, args, mask_record=obs)
    tail = inst.summary()["tail_rule"]
    u = float(tail["threshold"])

    def load(eid):
        z = xr.open_zarr(paths[eid], consolidated=False)
        return z[list(z.data_vars)[0]]

    def wet_fraction(v):
        """Share of all cells above tau, hour by hour (missing cells count as dry)."""
        v = np.asarray(v, float)
        return (np.where(np.isnan(v), -1.0, v) > tau).sum(axis=(1, 2)) / (v.shape[1] * v.shape[2])

    # types ranked by median M (small to large): the colour order of the figure
    med = catalog.groupby("event_type")["peak24_areal"].median().sort_values()
    rank = {int(t): r for r, t in enumerate(med.index)}
    Mser = catalog.set_index("event_id")["peak24_areal"].astype(float)

    # the storm: stored slice and the observed record over the same hours
    ev = load(STORM)
    storm = np.nan_to_num(ev.values.astype(float))
    st_times = pd.to_datetime(ev["time"].values)
    src_layers, s0_ = _layers(storm)
    cube_idx = list(range(s0_, s0_ + N_STORE))                    # consecutive hours from the wettest
    obs_cube = obs.sel(time=st_times[cube_idx]).values.astype(float)
    assert np.allclose(np.nan_to_num(obs_cube), src_layers), "slice differs from the record"

    # observed wet-area fraction of August 2020: the quantity events are cut on
    a0 = pd.Timestamp(YEAR, 8, 1)
    obs_aug = obs.sel(time=slice(a0, a0 + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1)))
    obs_wet = wet_fraction(obs_aug.values)
    assert len(obs_wet) == 31 * 24

    # member 6 of the tail ensemble: full generation, with the per-token records
    start, end = f"{YEAR}-01-01", f"{YEAR}-12-31T23:00"
    seq = E.sample_event_sequence(model, start, end, seed=MEMBER)
    inst.reset_member(MEMBER)
    recs: list = []
    cube, _ = E._generate_member(model, index, catalog, paths, start, end, seed=MEMBER,
                                 top_k=15, instantiator=inst, records=recs)
    by_tok = {int(r["token_index"]): r for r in recs}
    rec = by_tok[TOKEN]
    assert rec["tail"] and int(rec["event_id"]) == STORM, rec
    seq_i = seq.set_index("event_id")
    ctimes = pd.to_datetime(cube["time"].values)

    def token_fields(tok):
        t0 = pd.Timestamp(seq_i.loc[tok, "start_time"])
        sel = (ctimes >= t0) & (ctimes < t0 + pd.Timedelta(hours=int(by_tok[tok]["realized_duration"])))
        return np.nan_to_num(cube.values[sel].astype(float)), ctimes[sel]

    tok_fields, tok_times = token_fields(TOKEN)
    syn_cube, q0 = _layers(tok_fields)
    syn_idx = list(range(q0, q0 + N_STORE))

    s0 = pd.Timestamp(YEAR, 9, 1)
    s1 = s0 + pd.offsets.MonthBegin(1)
    syn_wet = wet_fraction(cube.values[(ctimes >= s0) & (ctimes < s1)])
    assert len(syn_wet) == 30 * 24

    # an ordinary token of the same month for the analog lane: the largest one with M <= u
    sep = seq[(pd.to_datetime(seq["start_time"]) >= s0) & (pd.to_datetime(seq["start_time"]) < s1)]
    ordinary = [(float(r["peak24_areal"]), int(r["event_id"])) for _, r in sep.iterrows()
                if not by_tok[int(r["event_id"])]["tail"]]
    _, ana_tok = max(ordinary)
    ana_rec = by_tok[ana_tok]
    ana_src = int(ana_rec["event_id"])
    ana_src_layers, _ = _layers(load(ana_src).values)
    ana_tok_layers, _ = _layers(token_fields(ana_tok)[0])

    # a sample of the event library in order of M: five events below u, three storms of the pool
    pool_ids = [int(e) for e in inst.pool.members["event_id"]]
    assert STORM in pool_ids
    pool_M = Mser.loc[pool_ids].sort_values()
    tail_pick = [STORM] + [int(pool_M.index[int(f * (len(pool_M) - 1))]) for f in (0.6, 0.95)]
    below = Mser[Mser <= u].sort_values()
    ord_pick = [int(below.index[int(f * (len(below) - 1))]) for f in (0.6, 0.75, 0.85, 0.93, 0.98)]
    lib_ids = ord_pick + sorted(set(tail_pick), key=lambda e: Mser[e])
    assert len(lib_ids) == 8
    lib = np.stack([_layers(load(e).values)[0] for e in lib_ids])          # (event, hour, y, x)

    # typed events of August 2020 and tokens of September 2020, as day intervals
    def month_rows(df, a):
        b = a + pd.offsets.MonthBegin(1)
        s, e = pd.to_datetime(df["start_time"]), pd.to_datetime(df["end_time"])
        out = []
        for _, r in df[(e > a) & (s < b)].iterrows():
            out.append([(max(pd.Timestamp(r["start_time"]), a) - a) / pd.Timedelta(days=1),
                        (min(pd.Timestamp(r["end_time"]), b) - a) / pd.Timedelta(days=1),
                        rank[int(r["event_type"])], float(r["peak24_areal"]), int(r["event_id"])])
        return np.array(out, float)

    obs_month = month_rows(catalog, a0)
    syn_month = month_rows(seq, s0)

    # transition matrices of July, August, September as the model uses them
    order = [int(t) for t in med.index]
    states = list(model.states)
    ix = [states.index(t) for t in order]
    pooled = np.asarray(model.transition_matrices["all"], float)
    trans, n_empty = [], {}
    for m in (7, 8, 9):
        T = np.asarray(model.transition_matrices[str(m)], float)
        empty = T.sum(1) == 0
        T[empty] = pooled[empty]
        n_empty[m] = int(empty.sum())
        trans.append(T[np.ix_(ix, ix)])

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE / "flow_data.npz",
        obs_cube=obs_cube, syn_cube=syn_cube,
        ret=np.stack([src_layers, syn_cube, ana_src_layers, ana_tok_layers]), lib=lib,
        lib_M=Mser.loc[lib_ids].to_numpy(float), lib_ids=np.array(lib_ids),
        dur=catalog["duration_hours"].to_numpy(float), M=catalog["peak24_areal"].to_numpy(float),
        trank=np.array([rank[int(t)] for t in catalog["event_type"]]),
        obs_wet=obs_wet, syn_wet=syn_wet, obs_month=obs_month, syn_month=syn_month,
        trans=np.stack(trans))
    st = catalog.set_index("event_id").loc[STORM]
    meta = {
        "region": "europe", "project": "projects/europe_v3", "tau": tau, "phi": phi,
        "n_events": int(len(catalog)), "k": int(catalog["event_type"].nunique()),
        "u_mm": u, "tail_pool_size": int(tail["pool_size"]), "type_order_by_median_M": order,
        "storm": {"event_id": STORM, "start": str(st["start_time"]), "end": str(st["end_time"]),
                  "duration_h": float(st["duration_hours"]), "M_mm": float(st["peak24_areal"]),
                  "store": str(Path(paths[STORM]).relative_to(ROOT))},
        "obs_cube_times": [str(t) for t in st_times[cube_idx]],
        "cubes": f"every cube holds {N_STORE} consecutive hourly fields starting at the wettest hour; "
                 "ret = [storm 1809, token 53, analog event, analog token]",
        "wet_area": f"share of the 30 x 30 cells above tau = {tau} mm/h, hourly; observed "
                    f"August {YEAR}, synthetic September {YEAR} (member {MEMBER})",
        "library_sample": {"event_ids": lib_ids, "M_mm": [float(Mser[e]) for e in lib_ids],
                           "rule": "events below u at M quantiles 0.6/0.75/0.85/0.93/0.98; pool "
                                   "storms: 1809 and the pool's 0.6 and 0.95 M quantiles",
                           "layers": f"{N_STORE} consecutive hours of each event, starting at its "
                                     "wettest hour (largest domain mean)"},
        "member": {"ensemble": "projects/europe_v3/evaluation/tail_tail_n100 (Sect. 3.8)",
                   "seed": MEMBER, "year": YEAR, "token": TOKEN,
                   "token_start": str(seq_i.loc[TOKEN, "start_time"]),
                   "token_M_mm": float(seq_i.loc[TOKEN, "peak24_areal"]),
                   "token_source_event": int(seq_i.loc[TOKEN, "source_event_id"]),
                   "instantiated_from": int(rec["event_id"]), "symmetry": rec.get("symmetry"),
                   "shift_cells": [rec.get("shift_dy"), rec.get("shift_dx")],
                   "warp_fraction": rec.get("warp_fraction"), "alpha": rec.get("alpha"),
                   "syn_cube_times": [str(t) for t in tok_times[syn_idx]]},
        "analog_lane": {"token": ana_tok, "token_start": str(seq_i.loc[ana_tok, "start_time"]),
                        "token_M_mm": float(seq_i.loc[ana_tok, "peak24_areal"]),
                        "analog_event": ana_src, "alpha": ana_rec.get("alpha"),
                        "rule": "largest token of September with M <= u"},
        "transition_matrices": f"months 7, 8, 9; rows without data fall back to the pooled "
                               f"matrix ({n_empty})",
        "sources": {"record": "data/processed/europe_hourly.nc via projects/europe_v3/normalized",
                    "catalog": "projects/europe_v3/states/catalogs/event_catalog_with_types_v001.parquet"},
    }
    (CACHE / "flow_data.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta, indent=1, default=str))


# ════════════════════════════════════════════════════════════════════════════
# drawing
# ════════════════════════════════════════════════════════════════════════════
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colorbar import ColorbarBase  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"],     # DejaVu supplies glyphs Liberation lacks (⁻)
    "pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 5.4,
    "axes.linewidth": 0.45, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
    "xtick.major.size": 1.6, "ytick.major.size": 1.6, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "xtick.labelsize": 5.0, "ytick.labelsize": 5.0, "xtick.major.pad": 1.0, "ytick.major.pad": 1.0,
    "axes.labelsize": 5.2, "axes.labelpad": 1.0, "mathtext.default": "it",
    "text.color": "#1d2129", "axes.labelcolor": "#1d2129",
    "xtick.color": "#1d2129", "ytick.color": "#1d2129",
})

# Board: 1600 units across 6.85 in (17.4 cm, the full page width of the journal),
# so one point is about 3.2 units. Every size below is set against the printed
# size, with a 5 pt floor for any glyph.
W, H = 1600, 706
FW = 6.85
PT = W / (FW * 72)
TITLE_FS, FRAME_FS, LABEL_FS = 6.4, 6.8, 5.2
FIT_C, GEN_C = "#27468f", "#13857a"     # the two stages: box accents and arrows
INK, EDGE, SPINE, DASH = "#1d2129", "#8a909c", "#6b7280", "#a3a9b3"
STORM_C = "#c0392b"                     # the storm followed through the figure
MAPBG = "#eef0f3"
SERIES_F, SERIES_L = "#c3cfdc", "#5a6f84"
RAIN = plt.get_cmap("YlGnBu").copy()
RAIN.set_under((1, 1, 1, 0))            # dry cells transparent over the light background
TYPE_C = [plt.get_cmap("YlOrBr")(v) for v in np.linspace(0.34, 0.97, 8)]
HOURLY = LogNorm(0.1, 10)
STEP = 0.09                             # offset between the maps of a deck, as a share of their size

# Grid: four equal columns; two dashed stage frames; a header box on every step
# with its data panel underneath.
X0, COLW, COLG = 26, 357, 41
COLS = [(X0 + i * (COLW + COLG), X0 + i * (COLW + COLG) + COLW) for i in range(4)]
HB = 30                                  # header box height
FIT_F, GEN_F = (18, 420), (448, 696)     # stage frames, top and bottom
HDR1, HDRL, HDR2 = 38, 252, 466          # header rows: fitting, event library, generation
P1 = (HDR1 + HB + 8, 228)                # panel bands under the header rows
PL = (HDRL + HB + 8, 410)
P2 = (HDR2 + HB + 8, 688)


class Board:
    def __init__(self):
        self.fig = plt.figure(figsize=(FW, FW * H / W))
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
        self.ax = ax
        self.boxes = []

    def inset(self, x0, y0, w, h, **kw):
        """A small axes at board coordinates (top-left corner and size)."""
        return self.fig.add_axes([x0 / W, 1 - (y0 + h) / H, w / W, h / H], **kw)

    def extent(self, *objs, pad=0.0):
        """Board-coordinate extent (x0, x1, y0, y1) of rendered axes or texts."""
        r = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        xs, ys = [], []
        for o in objs:
            bb = o.get_tightbbox(r) if hasattr(o, "get_tightbbox") and not hasattr(o, "get_text") \
                else o.get_window_extent(renderer=r)
            (a, c), (b_, d_) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            xs += [a, b_]; ys += [c, d_]
        return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad

    def frame(self, y, title):
        """A dashed frame around one stage, broken at the top for its title."""
        (y0, y1), x0, x1 = y, 10, W - 10
        t = self.ax.text(x0 + 26, y0, title, ha="left", va="center", fontsize=FRAME_FS,
                         fontweight="bold", color=INK, zorder=2)
        tx0, tx1, _, _ = self.extent(t)
        self.ax.plot([tx1 + 6, x1, x1, x0, x0, tx0 - 6], [y0, y0, y1, y1, y0, y0], color=DASH,
                     lw=0.8, ls=(0, (4, 3)), solid_joinstyle="miter", zorder=1)

    def header(self, x, y0, title, color):
        """A step's name in a white box with an accent bar in the stage colour."""
        x0, x1 = x
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, HB,
                                         boxstyle="round,pad=0,rounding_size=4",
                                         fc="white", ec=EDGE, lw=0.7, zorder=3))
        self.ax.add_patch(Rectangle((x0 + 4, y0 + 5), 3.4, HB - 10, fc=color, ec="none", zorder=4))
        t = self.ax.text((x0 + x1) / 2, y0 + HB / 2, title, ha="center", va="center",
                         fontsize=TITLE_FS, fontweight="bold", color=INK, zorder=4)
        e = dict(l=x0, r=x1, t=y0, b=y0 + HB, cx=(x0 + x1) / 2, cy=y0 + HB / 2)
        self.boxes.append((e, t))
        return e

    def link(self, a, b, color, lw=1.5):
        self.ax.annotate("", xy=b, xytext=a, zorder=2,
                         arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.5",
                                         lw=lw, color=color, shrinkA=0, shrinkB=0))

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", LABEL_FS)
        kw.setdefault("color", INK)
        kw.setdefault("zorder", 6)
        return self.ax.text(x, y, s, **kw)

    def check_text(self):
        """Report any header title that runs past its box (QA, printed)."""
        bad = []
        for e, t in self.boxes:
            x0, x1, y0, y1 = self.extent(t)
            if x0 < e["l"] + 10 or x1 > e["r"] - 4:
                bad.append(t.get_text())
        for s in bad:
            print("[overflow]", s)
        return bad


def _frame(ax, color="#8a909c", lw=0.45):
    ax.xaxis.set_major_locator(NullLocator()); ax.yaxis.set_major_locator(NullLocator())
    for s in ax.spines.values():
        s.set_linewidth(lw); s.set_edgecolor(color)


def _borders():
    """Country borders inside the Europe box, from the cached Natural Earth file."""
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.geometry import box as sbox
        clip = sbox(EXTENT[0], EXTENT[2], EXTENT[1], EXTENT[3])
        f = shpreader.natural_earth("50m", "cultural", "admin_0_boundary_lines_land")
        out = []
        for g in shpreader.Reader(f).geometries():
            gi = g.intersection(clip)
            for part in ([] if gi.is_empty else getattr(gi, "geoms", [gi])):
                out.append(np.asarray(part.coords))
        return out
    except Exception as exc:               # no borders rather than no figure
        print("[borders] skipped:", exc)
        return []


BORDERS: list = []


def fieldmap(ax, a, edge="#9aa0aa", lw=0.45):
    ax.set_facecolor(MAPBG)
    ax.imshow(a, origin="lower", cmap=RAIN, norm=HOURLY, extent=EXTENT, interpolation="nearest",
              aspect="auto", zorder=1)
    for c in BORDERS:
        ax.plot(c[:, 0], c[:, 1], color="#4b5563", lw=0.3, zorder=2)
    ax.set_xlim(EXTENT[0], EXTENT[1]); ax.set_ylim(EXTENT[2], EXTENT[3])
    _frame(ax, color=edge, lw=lw)


def deck(b, cx, cy, frames, size, n=4, mark=None):
    """A space-time cube as a deck of hourly maps: the first (wettest) hour in
    front, each later hour behind it, up and to the left. Placed by the centre of
    its bounding box; returns the front axes and the geometry."""
    d = STEP * size
    foot = size + (n - 1) * d
    xf, yf = cx - foot / 2 + (n - 1) * d, cy - foot / 2 + (n - 1) * d
    for k in range(n - 1, -1, -1):                       # back to front
        ax = b.inset(xf - k * d, yf - k * d, size, size)
        front = k == 0
        fieldmap(ax, frames[k], edge=mark if (front and mark) else "#9aa0aa",
                 lw=0.8 if (front and mark) else 0.45)
    return ax, dict(l=cx - foot / 2, r=cx + foot / 2, t=cy - foot / 2, b=cy + foot / 2,
                    xf=xf, yf=yf, d=d, size=size, n=n)


def time_arrow(b, g):
    """A short t arrow beside a deck, pointing from the front map to the back."""
    off, ext = 7, 12
    x0, y0 = g["xf"] - off * 0.707, g["yf"] + g["size"] + off * 0.707   # below-left of the corners
    run = (g["n"] - 1) * g["d"] + ext
    x1, y1 = x0 - run, y0 - run
    b.ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=6,
                  arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.35", lw=0.6,
                                  color=INK, shrinkA=0, shrinkB=0))
    b.text(x1 - 3, y1 + 1, "$t$", ha="right", va="center")


def wet_series(ax, wet, ndays):
    """Hourly wet-area fraction on a square-root axis, with the threshold phi."""
    t = (np.arange(len(wet)) + 0.5) / 24
    ax.fill_between(t, 0, wet, color=SERIES_F, lw=0, zorder=1)
    ax.plot(t, wet, color=SERIES_L, lw=0.35, zorder=2)
    ax.axhline(0.02, color=INK, lw=0.5, ls=(0, (2.5, 1.5)), zorder=3)
    ax.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), np.square))
    ax.set_xlim(0, ndays); ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(FixedLocator([0.02, 1]))
    ax.set_yticklabels(["$\\phi$", "1"])
    ax.xaxis.set_major_locator(NullLocator())
    ax.set_ylabel("wet area")
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.set_facecolor("none")


def barcode(ax, rows, ndays, month, highlight=None, large_u=None):
    """Events (or tokens) of one month as bars in their type colour."""
    ax.set_xlim(0, ndays); ax.set_ylim(0, 1)
    for x0, x1, r, m, eid in sorted(rows, key=lambda r: r[4] == highlight):
        ec = (STORM_C if eid == highlight else
              INK if (large_u is not None and m > large_u) else None)
        ax.add_patch(Rectangle((x0, 0.06), max(x1 - x0, 0.12), 0.88, fc=TYPE_C[int(r)],
                               ec=ec or "none", lw=0.8 if ec else 0, zorder=3 if ec else 2))
    ax.xaxis.set_major_locator(FixedLocator([0, 7, 14, 21, 28]))
    ax.set_xticklabels([f"1 {month}", "8", "15", "22", "29"])
    ax.yaxis.set_major_locator(NullLocator())
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(SPINE)
    ax.set_facecolor("none")


def gantt(ax, rows, ndays, month, large_u):
    """Tokens of one month as bars on the row of their type."""
    ax.set_xlim(0, ndays); ax.set_ylim(7.7, -0.7)
    for r in range(8):
        ax.axhline(r, color="#e6e8ec", lw=0.4, zorder=0)
    for x0, x1, r, m, eid in rows:
        big = m > large_u
        ax.add_patch(Rectangle((x0, r - 0.38), max(x1 - x0, 0.15), 0.76, fc=TYPE_C[int(r)],
                               ec=INK if big else "none", lw=0.7 if big else 0,
                               zorder=3 if big else 2))
    ax.yaxis.set_major_locator(NullLocator())
    ax.xaxis.set_major_locator(FixedLocator([0, 7, 14, 21, 28]))
    ax.set_xticklabels([f"1 {month}", "8", "15", "22", "29"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(SPINE)
    ax.set_facecolor("none")


def draw() -> Path:
    global BORDERS
    BORDERS = _borders()
    d = np.load(CACHE / "flow_data.npz")
    meta = json.loads((CACHE / "flow_data.json").read_text())
    u = meta["u_mm"]
    st = meta["storm"]
    b = Board()
    panels: dict[str, object] = {}
    geo: dict[str, dict] = {}

    b.frame(FIT_F, "Fitting · once, on the observed record")
    b.frame(GEN_F, "Generation · once per realization")

    # ── header boxes and the arrows between them ───────────────────────────
    obs = b.header(COLS[0], HDR1, "Observed record", FIT_C)
    ext = b.header(COLS[1], HDR1, "Event extraction", FIT_C)
    typ = b.header(COLS[2], HDR1, "Event typing", FIT_C)
    smm = b.header(COLS[3], HDR1, "Semi-Markov model", FIT_C)
    lib = b.header(COLS[1], HDRL, "Event library", FIT_C)
    seq = b.header(COLS[3], HDR2, "Sequence sampling", GEN_C)
    ret = b.header(COLS[2], HDR2, "Retrieval", GEN_C)
    ins = b.header(COLS[1], HDR2, "Instantiation", GEN_C)
    syn = b.header(COLS[0], HDR2, "Synthetic record", GEN_C)
    for a, c in ((obs, ext), (ext, typ), (typ, smm)):
        b.link((a["r"], a["cy"]), (c["l"], c["cy"]), FIT_C)
    for a, c in ((seq, ret), (ret, ins), (ins, syn)):
        b.link((a["l"], a["cy"]), (c["r"], c["cy"]), GEN_C)

    # ── observed and synthetic record: a deck of hourly maps ───────────────
    rs = 118
    for key, card, cube, mark, band in (("obs", obs, d["obs_cube"], STORM_C, P1),
                                        ("syn", syn, d["syn_cube"], INK, (P2[0], P2[0] + P1[1] - P1[0]))):
        ax, g = deck(b, card["cx"] + 14, (band[0] + band[1]) / 2, cube, rs, mark=mark)
        time_arrow(b, g)
        panels[f"{key}_front"], geo[key] = ax, g

    # ── event extraction and instantiation: wet-area fraction, events below ─
    def series_pair(card, wet, rows, ndays, month, key, top, **kw):
        x0, x1 = card["l"] + 40, card["r"] - 6
        ax = b.inset(x0, top, x1 - x0, 100)
        wet_series(ax, wet, ndays)
        bx = b.inset(x0, top + 106, x1 - x0, 24)
        barcode(bx, rows, ndays, month, **kw)
        panels[f"{key}_series"], panels[f"{key}_code"] = ax, bx

    series_pair(ext, d["obs_wet"], d["obs_month"], 31, "Aug", "ext", P1[0] + 4, highlight=st["event_id"])
    series_pair(ins, d["syn_wet"], d["syn_month"], 30, "Sep", "ins", P2[0] + 4, large_u=u)

    # ── event typing: all events in two of the features, coloured by type ──
    x0, top = typ["l"] + 56, P1[0] + 6
    ax = b.inset(x0, top, typ["r"] - 8 - x0, 118)
    order = np.argsort(d["trank"], kind="stable")
    ax.scatter(d["dur"][order], d["M"][order], s=1.1, lw=0,
               c=[TYPE_C[r] for r in d["trank"][order]], rasterized=True)
    for c_, lw_ in (("white", 2.2), (STORM_C, 0.9)):        # ring with a white halo
        ax.scatter([st["duration_h"]], [st["M_mm"]], s=30, facecolors="none", edgecolors=c_,
                   lw=lw_, zorder=4)
    ax.axhline(u, color=INK, lw=0.5, ls=(0, (2.5, 1.5)))
    ax.text(2600, u * 1.25, "$u$", ha="right", va="bottom", fontsize=LABEL_FS)
    assert (d["dur"] > 0).all() and (d["M"] > 0).all()     # log axes: no point may drop out
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.8, 3000); ax.set_ylim(0.002, 150)
    assert d["dur"].max() < 3000 and d["M"].min() > 0.002 and d["M"].max() < 150
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.yaxis.set_major_locator(FixedLocator([0.01, 1, 100]))
    ax.set_yticklabels(["0.01", "1", "100"])
    ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("duration (h)"); ax.set_ylabel("$M$ (mm)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(SPINE)

    # ── semi-Markov model: one transition matrix per calendar month ────────
    # a deck like the precipitation cubes: September in front, July and August behind
    ms = 112
    md = STEP * ms * 1.3
    mats = d["trans"]
    nm = len(mats)
    foot = ms + (nm - 1) * md
    fx = smm["cx"] - foot / 2 + (nm - 1) * md - 6
    fy = (P1[0] + P1[1]) / 2 - foot / 2 + (nm - 1) * md - 6
    for k in range(nm - 1, -1, -1):
        ax = b.inset(fx - k * md, fy - k * md, ms, ms)
        ax.imshow(mats[nm - 1 - k], cmap="Purples", vmin=0, vmax=0.6, interpolation="nearest")
        _frame(ax, color="#9aa0aa")
    for r in range(8):                           # type colours: from (rows, right), to (columns, below)
        ax.add_patch(Rectangle((7.8, r - 0.5), 1.0, 1, fc=TYPE_C[r], ec="none", clip_on=False))
        ax.add_patch(Rectangle((r - 0.5, 7.8), 1, 1.0, fc=TYPE_C[r], ec="none", clip_on=False))
    b.text(fx - (nm - 1) * md - 4, fy - (nm - 1) * md + 2, "×12", ha="right", va="top")
    m_bottom = fy + ms + 14

    # ── event library: stored events as decks, in order of M; the tail pool ─
    n, ls_ = len(d["lib"]), 74
    lfoot = ls_ * (1 + 3 * STEP)
    lg = 13
    span = n * lfoot + (n - 1) * lg
    lx0 = lib["l"]
    lib_axes = []
    for i, (a, e) in enumerate(zip(d["lib"], d["lib_ids"])):
        is_storm = int(e) == st["event_id"]
        ax, g = deck(b, lx0 + i * (lfoot + lg) + lfoot / 2, PL[0] + lfoot / 2, a, ls_,
                     mark=STORM_C if is_storm else None)
        lib_axes.append(ax)
        geo[f"lib{i + 1}"] = g
    tail = np.flatnonzero(d["lib_M"] > u)
    assert len(tail) == 3 and tail[0] == n - 3
    yb = PL[0] + lfoot + 9
    tx0 = lx0 + tail[0] * (lfoot + lg)
    b.ax.annotate("", xy=(lx0 + span + 14, yb), xytext=(lx0, yb), zorder=5,
                  arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.35", lw=0.6,
                                  color="#8a909c", shrinkA=0, shrinkB=0))
    b.ax.plot([tx0, lx0 + span], [yb, yb], color=INK, lw=1.8, solid_capstyle="butt", zorder=6)
    b.text(lx0 + span + 18, yb, "$M$", ha="left", va="center")
    b.text((tx0 + lx0 + span) / 2, yb + 12, "tail pool", ha="center", va="center")

    # ── arrows between the stages and into the library ─────────────────────
    # from the events' time axis, between the day labels 15 and 22
    cx0, cx1, _, _ = b.extent(panels["ext_code"].spines["bottom"])
    xa = cx0 + (cx1 - cx0) * 17.5 / 31
    ya = b.extent(panels["ext_code"].spines["bottom"])[3] + 1
    b.link((xa, ya), (xa, lib["t"]), FIT_C)
    b.link((smm["cx"], m_bottom), (smm["cx"], seq["t"]), FIT_C)
    b.link((ret["cx"], yb + 22), (ret["cx"], ret["t"]), FIT_C)

    # ── retrieval: the upper-tail rule and the analog, library -> token ────
    rsz = 72
    rfoot = rsz * (1 + 3 * STEP)
    mg = 46
    rx0 = ret["cx"] - (2 * rfoot + mg) / 2 + 24
    lane = (P2[1] - P2[0] - 2 * rfoot) / 3
    R = d["ret"]
    ret_axes = []
    for j, (src, tok, lab, se, te) in enumerate([(R[0], R[1], "$M>u$", STORM_C, INK),
                                                 (R[2], R[3], "$M\\leq u$", None, None)]):
        cy = P2[0] + lane + j * (rfoot + lane) + rfoot / 2
        a1, g1 = deck(b, rx0 + rfoot / 2, cy, src, rsz, mark=se)
        a2, g2 = deck(b, rx0 + rfoot + mg + rfoot / 2, cy, tok, rsz, mark=te)
        yc = g1["yf"] + rsz / 2                                   # middle of the front maps
        b.ax.annotate("", xy=(g2["l"] - 6, yc), xytext=(g1["r"] + 6, yc), zorder=6,
                      arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.35", lw=0.8,
                                      color=INK, shrinkA=0, shrinkB=0))
        b.text(g1["l"] - 8, yc, lab, ha="right", va="center")
        ret_axes += [a1, a2]

    # ── sequence sampling: tokens of one month on the row of their type ────
    gx0 = seq["l"] + 22
    ax = b.inset(gx0, P2[0] + 8, seq["r"] - 8 - gx0, 150)
    gantt(ax, d["syn_month"], 30, "Sep", u)

    # ── colour keys, left of the library ───────────────────────────────────
    kx, ky = COLS[0][0] + 20, PL[0] - 14
    b.text(kx, ky, "hourly rate (mm h⁻¹)", ha="left", va="center")
    cax = b.inset(kx, ky + 9, 160, 10)
    cb = ColorbarBase(cax, cmap=RAIN, norm=HOURLY, orientation="horizontal")
    cb.set_ticks([0.1, 1, 10]); cb.set_ticklabels(["0.1", "1", "10"])
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.4, width=0.4, pad=0.8)
    ky2 = ky + 58
    b.text(kx, ky2, "event type, by median $M$", ha="left", va="center")
    for r in range(8):
        b.ax.add_patch(Rectangle((kx + r * 20, ky2 + 9), 18, 10, fc=TYPE_C[r], ec="none", zorder=5))
    b.text(kx, ky2 + 29, "small", ha="left", va="center")
    b.text(kx + 158, ky2 + 29, "large", ha="right", va="center")

    b.fig.canvas.draw()
    b.check_text()
    tol = 0.5 * PT
    assert abs(geo["obs"]["l"] - geo["syn"]["l"]) < tol
    assert len({round(geo[f"lib{i + 1}"]["b"], 3) for i in range(n)}) == 1
    assert geo[f"lib{n}"]["r"] + 40 < smm["cx"], "library runs into the model arrow"

    # Render-time alignment gate (nature-figure): the library row, the 2 x 2
    # retrieval grid, and the panels that mirror each other across the stages.
    sys.path.insert(0, str(Path.home() / ".claude/skills/nature-figure/scripts"))
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError:
        print("[alignment] gate not available")
    else:
        lib_ids = [f"lib{i + 1}" for i in range(len(lib_axes))]
        ret_ids = ["tail_src", "tail_tok", "ana_src", "ana_tok"]
        mirror = ["ext_series", "ins_series", "ext_code", "ins_code", "obs_front", "syn_front"]
        rep = require_matplotlib_panel_alignment(
            b.fig, axes=lib_axes + ret_axes + [panels[k] for k in mirror],
            panel_ids=lib_ids + ret_ids + mirror,
            row_groups=[lib_ids, ret_ids[:2], ret_ids[2:]],
            column_groups=[["tail_src", "ana_src"], ["tail_tok", "ana_tok"],
                           ["ext_series", "ins_series"], ["ext_code", "ins_code"],
                           ["obs_front", "syn_front"]],
            json_out=CACHE / "fig_pipeline_flow.alignment.json", tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, strict=True)
        print("[alignment]", rep.get("verdict", rep.get("status")))
    OUT.mkdir(parents=True, exist_ok=True)
    b.fig.savefig(OUT / "fig_pipeline_flow.pdf", dpi=600, facecolor="white")
    b.fig.savefig(OUT / "fig_pipeline_flow.png", dpi=600, facecolor="white")
    b.fig.savefig(CACHE / "fig_pipeline_flow.svg", dpi=600, facecolor="white")
    print(OUT / "fig_pipeline_flow.pdf")
    return OUT / "fig_pipeline_flow.pdf"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true", help="recompute the panel data first")
    a = ap.parse_args()
    if a.prepare or not (CACHE / "flow_data.npz").exists():
        prepare()
    draw()
