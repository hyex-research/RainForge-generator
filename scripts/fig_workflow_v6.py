"""RainForge Figure 1. Adapt the v5 drawing in fig_pipeline_flow.py to v6 data.

The drawing uses a 1600-unit board with y increasing downwards. Each stacked map
represents consecutive hours of a specific observed or reconstructed storm.
"""
from pathlib import Path
import string

import matplotlib as mpl
from matplotlib.colors import LogNorm
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_v6_data import MODELS, ROOT, sha

WIDTH, HEIGHT = 1600, 804
COLS = [26, 424, 822, 1220]
CW, HH = 354, 36
ARROW = "#494949"
INK, EDGE, DASH, RED = "#1d2129", "#858e9c", "#9aa4b2", "#bf3927"
RAIN = plt.get_cmap("YlGnBu").copy()
RAIN.set_under("#eef0f3")
RAIN.set_bad("#eef0f3")
RATES = LogNorm(.1, 10)
TYPES = [plt.get_cmap("YlOrBr")(v) for v in np.linspace(.34, .97, 8)]
EXTENT = (11.5, 14.5, 49., 52.)
STYLE = {
    "font.size": 6.1, "axes.labelsize": 6.1, "axes.labelpad": 1.1,
    "axes.linewidth": .45, "axes.edgecolor": EDGE, "lines.linewidth": .6,
    "axes.spines.right": False, "axes.spines.top": False,
    "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
    "xtick.major.pad": 1.4, "ytick.major.pad": 1.4,
    "xtick.major.size": 1.7, "ytick.major.size": 1.7,
    "xtick.major.width": .45, "ytick.major.width": .45,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
}


def boundaries(src):
    """Read the same Natural Earth country outlines as the original artwork."""
    import cartopy
    from cartopy.io.shapereader import Reader
    from shapely.geometry import box

    folder = Path(cartopy.config["data_dir"])/"shapefiles/natural_earth/cultural"
    path = folder/"ne_50m_admin_0_boundary_lines_land.shp"
    for p in sorted(folder.glob(path.stem+".*")):
        src.map_hashes[p.name] = sha(p)
    west, east, south, north = EXTENT
    region = box(west, south, east, north)
    lines = []
    for geometry in Reader(path).geometries():
        if geometry.intersects(region):
            clipped = geometry.intersection(region)
            for line in getattr(clipped, "geoms", [clipped]):
                lines.append(np.asarray(line.coords))
    return lines


def inputs(src, catalog, obs):
    from rainforge_core.models import ModelConfig, fit_semi_markov

    region, member, token = "europe", 0, 34
    meta = src.read(src.project(region)/"project.json")
    run = src.metrics(region, MODELS["R3"])
    directory = src.run(region, MODELS["R3"])/"members"
    tokens = pd.read_parquet(src.path(directory/"tokens.parquet")).query("member==@member")
    t = tokens.loc[tokens.event_id == token].iloc[0]
    by_id = catalog.set_index("event_id")
    eid = int(t.inst_event_id)
    event = by_id.loc[eid]
    assert t.inst_self_match and not t.inst_tail and t.duration_hours == event.duration_hours
    assert t.start_time.month == event.start_time.month == int(t.trace_tentative_period) == 6
    assert np.allclose(obs.lat, np.arange(49.05, 52., .1))
    assert np.allclose(obs.lon, np.arange(11.55, 14.5, .1))
    tau = meta["extraction"]["threshold"]
    phi = meta["extraction"]["wet_fraction_threshold"]
    assert len(catalog) == meta["n_events"] and meta["grid"] == [30, 30]
    assert run["instantiator"]["tail_rule"] is None
    assert (tau, phi) == (.1, .02)

    # Display types by median peak depth. Apply the identical permutation to
    # both matrix axes, the event colours and the sampled sequence.
    order = catalog.groupby("event_type").peak24_areal.median().sort_values().index
    rank = {int(label): i for i, label in enumerate(order)}
    model = fit_semi_markov(catalog, ModelConfig(**run["model_config"]))
    indexes = [model.states.index(int(label)) for label in order]
    matrices = [model.transition_matrices[str(m)][np.ix_(indexes, indexes)] for m in (4, 5, 6)]
    assert np.allclose(np.sum(matrices, axis=2), 1)
    src.path(ROOT/"packages/core/rainforge_core/models/fit.py")
    src.path(ROOT/"packages/core/rainforge_core/models/config.py")

    def fields(row):
        a = obs.sel(time=slice(row.start_time, row.end_time)).values
        assert len(a) == int(row.duration_hours)
        return a

    # Use the same four consecutive hours in the example, the event library
    # and the output. Check the reconstructed fields against the saved member.
    a = fields(event)
    first = int(np.argmax(a.mean(axis=(1,2))))
    assert first + 4 <= len(a)
    scaled = a * t.inst_alpha
    window = slice(int(t.start_idx), int(t.start_idx)+len(a))
    year = pd.Timestamp(t.start_time.year, 1, 1)
    june = pd.Timestamp(t.start_time.year, 6, 1)
    day0 = int((june-year)/pd.Timedelta(hours=1))
    with np.load(src.path(directory/"hourly.npz")) as hourly:
        assert np.allclose(scaled.mean(axis=(1,2)),hourly["dm"][member,window],atol=1e-5)
        assert np.array_equal((scaled>tau).sum(axis=(1,2)),hourly["n_wet"][member,window])
        wet_syn = hourly["n_wet"][member,day0:day0+720]/900.
    obs_june = obs.sel(time=event.start_time.strftime("%Y-%m")).values
    wet_obs = (obs_june>tau).mean(axis=(1,2))
    assert len(wet_obs) == len(wet_syn) == 720

    def bars(records, start):
        # Both observed and synthetic bars use onset + duration, with clipping
        # at the month boundaries. Stored end_time conventions differ.
        rows = []
        for rec in records.itertuples():
            left = float((rec.start_time-start)/pd.Timedelta(days=1))
            right = left+rec.duration_hours/24.
            if right>0 and left<30:
                rows.append((max(left,0),min(right,30),rank[rec.event_type],rec.event_id))
        return rows

    # Choose representative events across the depth range. The red outline
    # identifies the actual selected source among the examples.
    examples = sorted([955, 474, 792, 1748, eid, 2111, 802, int(by_id.peak24_areal.idxmax())],
                      key=lambda k: by_id.loc[k,"peak24_areal"])
    assert len(set(examples)) == 8
    library = []
    details = []
    for k in examples:
        row = by_id.loc[k]
        values = fields(row)
        start = min(int(np.argmax(values.mean(axis=(1,2)))),len(values)-4)
        assert start>=0
        library.append(values[start:start+4])
        details.append(dict(event_id=k, peak_mm=float(row.peak24_areal),
                            front_hour=str(row.start_time+pd.Timedelta(hours=start))))
    src.workflow_details = dict(region=region, member=member, token=token, source_event=eid,
        observed_onset=str(event.start_time), simulated_onset=str(t.start_time),
        first_displayed_hour_index=first, frames=4, intensity_factor=float(t.inst_alpha),
        transition_months=[4,5,6], type_order=list(map(int,order)), library=details)
    return dict(source=a[first:first+4], output=scaled[first:first+4],
                observed=wet_obs, synthetic=wet_syn, phi=phi,
                obs_rows=bars(catalog,pd.Timestamp(event.start_time.year,6,1)),
                syn_rows=bars(tokens,june), ranks=catalog.event_type.map(rank).to_numpy(),
                matrices=matrices, event=event, eid=eid, token=token,
                examples=examples, library=library)


class Board:
    def __init__(self, width, lines):
        self.fig = plt.figure(figsize=(width, width*HEIGHT/WIDTH))
        self.ax = self.fig.add_axes([0,0,1,1])
        self.ax.set(xlim=(0,WIDTH),ylim=(HEIGHT,0))
        self.ax.axis("off")
        self.lines = lines
        self.headers = []
        self.header_y = [42,277,512]
        top,mid,bot = self.header_y
        self.grid = self.fig.add_gridspec(5,4, left=COLS[0]/WIDTH, right=(COLS[-1]+CW)/WIDTH,
            top=1-top/HEIGHT, bottom=1-(bot+HH)/HEIGHT, hspace=0, wspace=(COLS[1]-COLS[0]-CW)/CW,
            height_ratios=[HH, mid-top-HH, HH, bot-mid-HH, HH])

    def inset(self, x, y, w, h):
        return self.fig.add_axes([x/WIDTH,1-(y+h)/HEIGHT,w/WIDTH,h/HEIGHT])

    def text(self, x, y, label, size=6.1, ha="center", **kw):
        return self.ax.text(x,y,label,ha=ha,va="center",fontsize=size,**kw)

    def frame(self, top, bottom, label):
        title = self.text(33,top,label,7.6,ha="left")
        renderer = self.fig.canvas.get_renderer()
        stop = self.ax.transData.inverted().transform(title.get_window_extent(renderer).p1)[0]
        self.ax.plot([stop+10,1590,1590,10,10,23],[top,top,bottom,bottom,top,top],
                     color=DASH,ls=(0,(4,3)),lw=.8,zorder=0)

    def header(self, col, y, i, label):
        x = COLS[col]
        self.ax.add_patch(FancyBboxPatch((x,y),CW,HH,boxstyle="round,pad=0,rounding_size=4",
                                         ec=EDGE,fc="white",lw=.7))
        a = self.fig.add_subplot(self.grid[2*self.header_y.index(y),col])
        a.axis("off")
        # Centre the complete heading. The gap stays fixed for short and long titles.
        tag = TextArea(f"({string.ascii_lowercase[i]})", textprops={"weight":"bold", "size":7.1})
        caption = TextArea(label, textprops={"weight":"normal", "size":7.1})
        pair = HPacker(children=[tag,caption], align="baseline", pad=0, sep=2.5)
        heading = AnchoredOffsetbox(loc="center", child=pair, pad=0, borderpad=0, frameon=False)
        a.add_artist(heading)
        bounds = heading.get_window_extent(self.fig.canvas.get_renderer())
        assert bounds.x0 > a.bbox.x0 + 0.04*a.bbox.width and bounds.x1 < a.bbox.x1, label
        self.headers.append(a)

    def arrow(self, start, end, *, small=False, dashed=False):
        self.ax.annotate("",xy=end,xytext=start,zorder=3,
            arrowprops=dict(arrowstyle="-|>",mutation_scale=6 if small else 8.2,
                            color=ARROW,lw=.85 if small else 1.5,
                            linestyle=(0,(3,2)) if dashed else "-",shrinkA=0,shrinkB=0))

    def deck(self, cx, cy, side, fields, outline=None, time=False):
        shift = side*.09
        x = cx - (side-3*shift)/2
        y = cy - (side-3*shift)/2
        for k in reversed(range(4)):
            ax = self.inset(x-k*shift,y-k*shift,side,side)
            ax.imshow(fields[k],origin="lower",extent=EXTENT,cmap=RAIN,norm=RATES,
                      interpolation="nearest",aspect="auto")
            for line in self.lines:
                ax.plot(line[:,0],line[:,1],color="#495463",lw=.29)
            ax.set(xticks=[],yticks=[],xlim=EXTENT[:2],ylim=EXTENT[2:])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(outline if k==0 and outline else "#929eaa")
                spine.set_linewidth(.85 if k==0 and outline else .4)
        if time:
            run = 3*shift+14
            self.arrow((x-5,y+side+5),(x-5-run,y+side+5-run),small=True)
            self.text(x-18-run,y+side+5-run,"$t$",6.5)


def dates(ax):
    ax.set_xlim(0,30)
    ax.set_xticks([0,7,14,21,28],["1 Jun","8","15","22","29"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def timeline(board, col, top, wet, rows, selected, highlight, phi):
    x = COLS[col]+54
    width = CW-62
    ax = board.inset(x,top,width,101)
    t = (np.arange(len(wet))+.5)/24
    ax.fill_between(t,0,wet,color="#c3cfdc",lw=0)
    ax.plot(t,wet,color="#536b83",lw=.45)
    ax.axhline(phi,color=INK,ls=(0,(2.5,1.5)),lw=.5)
    ax.set_yscale("function",functions=(lambda v:np.sqrt(np.clip(v,0,None)),np.square))
    ax.set(xlim=(0,30),ylim=(0,1),xticks=[],ylabel="Wet fraction")
    ax.set_yticks([phi,1],["$\\phi$","1"])
    ax.spines["bottom"].set_visible(False)
    ax = board.inset(x,top+108,width,24)
    for left,right,rank,key in rows:
        ax.add_patch(Rectangle((left,.06),right-left,.88,fc=TYPES[rank],
                              ec=highlight if key==selected else "none",lw=.85,clip_on=False))
    dates(ax)


def transition(board, matrices):
    # Increasing depth rank runs top to bottom and left to right.
    side, step = 127, 14
    x,y = 1347,116
    for k in reversed(range(3)):
        ax = board.inset(x-step*k,y-step*k,side,side)
        ax.imshow(matrices[-1-k],cmap="Purples",vmin=0,vmax=1,interpolation="nearest")
        ax.set(xticks=[],yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(True)
        for i in range(8):
            if k==0:
                ax.add_patch(Rectangle((7.77,i-.5),.84,1,fc=TYPES[i],ec="none",clip_on=False))
                ax.add_patch(Rectangle((i-.5,7.77),1,.84,fc=TYPES[i],ec="none",clip_on=False))
    board.text(x-42,y-17,"×12",6.2,ha="right")
    bar = board.inset(1526,116,11,127)
    scale = board.fig.colorbar(ax.images[0],cax=bar,ticks=[0,.5,1])
    scale.ax.set_yticklabels(["0","0.5","1"])
    scale.outline.set_linewidth(.35)


def keys(board):
    x = 52
    board.text(x,301,"Hourly rate (mm/h)",ha="left")
    ax = board.inset(x,316,222,13)
    bar = board.fig.colorbar(mpl.cm.ScalarMappable(norm=RATES,cmap=RAIN),cax=ax,
                             orientation="horizontal",ticks=[.1,1,10],extend="max")
    bar.ax.set_xticklabels(["0.1","1","10"])
    bar.ax.minorticks_off()
    bar.outline.set_linewidth(.4)
    board.text(x,382,"Event type by median $M$",ha="left")
    for i,color in enumerate(TYPES):
        board.ax.add_patch(Rectangle((x+28*i,397),26,13,fc=color,ec="none"))
    board.text(x,426,"Low",5.8,ha="left")
    board.text(x+222,426,"High",5.8,ha="right")


def workflow(src, catalog, obs, width):
    data = inputs(src,catalog,obs)
    with mpl.rc_context(STYLE):
        b = Board(width,boundaries(src))
        b.frame(18,453,"Fitting · once on the observed record")
        b.frame(487,793,"Generation · once per realization")
        top, middle, bottom = b.header_y
        for col,label in enumerate(["Observed record","Event extraction","Event typing","Semi-Markov model"]):
            b.header(col,top,col,label)
        b.header(1,middle,4,"Event library")
        for i,label in enumerate(["Sequence sampling","Source retrieval","Field placement","Synthetic record"]):
            b.header(3-i,bottom,i+5,label)
        for l,r in zip(COLS,COLS[1:]):
            b.arrow((l+CW+2,top+HH/2),(r-3,top+HH/2))
            b.arrow((r-2,bottom+HH/2),(l+CW+3,bottom+HH/2))
        b.arrow((648,226),(648,middle-3))
        b.arrow((1397,270),(1397,bottom-3))
        b.arrow((999,444),(999,bottom-3))
        b.deck(216,173,128,data["source"],RED,time=True)
        b.deck(216,651,128,data["output"],INK,time=True)
        b.text(203,760,"June 2020")
        b.text(203,272,"June 2016")
        timeline(b,1,94,data["observed"],data["obs_rows"],data["eid"],RED,data["phi"])
        timeline(b,1,581,data["synthetic"],data["syn_rows"],data["token"],INK,data["phi"])

        ax = b.inset(COLS[2]+74,97,CW-84,115)
        rank = data["ranks"]
        idx = np.argsort(rank,kind="stable")
        assert (catalog.duration_hours>0).all() and (catalog.peak24_areal>0).all()
        ax.scatter(catalog.duration_hours.iloc[idx],catalog.peak24_areal.iloc[idx],s=1.75,
                   c=[TYPES[k] for k in rank[idx]],lw=0)
        e = data["event"]
        for edge,thickness in (("white",2.5),(RED,1)):
            ax.scatter(e.duration_hours,e.peak24_areal,s=29,fc="none",ec=edge,lw=thickness)
        ax.set(xscale="log",yscale="log",xlim=(.8,3000),ylim=(.002,150),
               xlabel="Duration (h)",ylabel="$M$ (mm)")
        ax.set_xticks([1,10,100,1000],["1","10","100","1000"])
        ax.set_yticks([.01,1,100],["0.01","1","100"])
        ax.minorticks_off()
        transition(b,data["matrices"])
        keys(b)
        for j,(key,fields) in enumerate(zip(data["examples"],data["library"])):
            b.deck(472+j*110,375,75,fields,RED if key==data["eid"] else None)
        b.arrow((424,437),(1296,437),small=True)
        b.text(1316,437,"$M$",6.2)

        ax = b.inset(1243,571,318,155)
        for i in range(8):
            ax.axhline(i,color="#dfe4ea",lw=.45,zorder=0)
        for left,right,r,key in data["syn_rows"]:
            ax.add_patch(Rectangle((left,r-.39),right-left,.78,fc=TYPES[r],
                                   ec=INK if key==data["token"] else "none",lw=.85))
        ax.set_ylim(7.6,-.6)
        for i in range(8):
            ax.add_patch(Rectangle((-1.05,i-.39),.60,.78,fc=TYPES[i],ec="none",clip_on=False))
        dates(ax)

        b.deck(1083,624,85,data["source"],RED)
        b.deck(915,624,85,data["output"],INK)
        b.arrow((1020,631),(977,631))
        b.text(1083,698,"Source")
        b.text(915,698,"Scaled")
        b.arrow((999,645),(999,734),small=True,dashed=True)
        b.ax.add_patch(FancyBboxPatch((844,738),310,38,boxstyle="round,pad=0,rounding_size=5",
                                       lw=.7,ls=(0,(3,2)),ec=ARROW,fc="white"))
        b.text(999,757,"Optional upper-tail mode",6.35)
        b.fig.canvas.draw()
        return b.fig,np.array(b.headers)

