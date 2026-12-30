"""Mechanism check for the R7 diurnal loss: within-event wet-hour fraction by clock hour,
for R7 tokens grouped by the offset between the attribute row's start hour and the actual onset,
and for R3 tokens (offset 0 by alignment). Hours of a token = [start_idx, start_idx + hours_written).
Area-mean wet = domain-mean rainfall > 0.1 mm/h (v5 occurrence definition)."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; TAU = 0.1; H = np.arange(8784) % 24
rows = []
for reg in ["amazon", "saudi", "europe"]:
    for run, base in [("R3", "runs_x1"), ("R7", "runs_r7")]:
        d = ROOT / f"audit/revision/{base}/{reg}_{run}/members"
        z = np.load(d / "hourly.npz"); mem = list(z["members"]); wet = z["dm"] > TAU
        tok = pd.read_parquet(d / "tokens.parquet")
        tok = tok[tok.event_id > 0]
        off = pd.to_numeric(tok.get("trace_phase_row_offset_h", pd.Series(0, index=tok.index)), errors="coerce").fillna(0).abs()
        cls = np.select([off == 0, off <= 2, off <= 6], ["0 h", "1-2 h", "3-6 h"], ">6 h")
        for c in np.unique(cls):
            num = np.zeros(24); den = np.zeros(24)
            for t in tok[cls == c].itertuples():
                k = mem.index(t.member); a, b = int(t.start_idx), int(t.start_idx + t.hours_written)
                hh = H[a:b]; ww = wet[k, a:b]
                np.add.at(num, hh, ww); np.add.at(den, hh, 1)
            p = num / den
            rows.append(dict(region=reg, run=run, offset=c, n_tokens=int((cls == c).sum()),
                             within_event_wet_max=p.max(), within_event_wet_min=p.min(), amplitude=p.max() - p.min(),
                             peak_hour=int(p.argmax())))
df = pd.DataFrame(rows); print(df.round(3).to_string(index=False))
df.to_csv(ROOT / "audit/revision/results_r7/r7_offset_diurnal.csv", index=False)
