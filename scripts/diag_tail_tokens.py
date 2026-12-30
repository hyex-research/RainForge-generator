#!/usr/bin/env python
"""How large the large tokens are: share of tokens, share of event hours, and the
duration mismatch that hourly resampling of their analogs would have to absorb.

Replays the 100-member ensembles exactly as ensemble_eval.py does (member m uses
seed m, the adopted tail rule) and records, per token, whether it is large
(peak 24-h areal accumulation above the pool threshold), its duration, and for
tail tokens the ratio of the token's duration to the selected analog's native
duration. The 24-hour cycle of an analog resampled hour by hour to the token's
duration becomes a cycle of 24 * ratio hours, which is what the day-wise mapping
avoids. Writes projects/diag_tail_tokens.json (read by paper_numbers.py).

    python scripts/diag_tail_tokens.py --members 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as E  # noqa: E402
import paper_regions as PR  # noqa: E402
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence  # noqa: E402
from rainforge_core.retrieval import RetrievalConfig, build_retrieval_index  # noqa: E402


def run(region: str, members: int, year: int) -> dict:
    project = PR.require_adopted(PR.project_dir(region), region)
    cat = E._find_typed_catalog(project); paths = E._build_event_paths(project)
    model = fit_semi_markov(cat, ModelConfig(condition_on="month", couple_event_attrs=True))
    index = build_retrieval_index(cat, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    ap = argparse.ArgumentParser(); E.add_instantiation_args(ap)
    args = ap.parse_args([]); args.tail_rule = True; args.transpose = "off"
    args.top_k = 15; args.strategy = "nearest"
    inst = E.build_instantiator(cat, index, paths, args, None)   # selection only; no shift needed here
    durs = cat.set_index("event_id")["duration_hours"]
    n_tok = n_large = 0; h_all = h_large = 0.0; ratios = []
    for m in range(members):
        seq = sample_event_sequence(model, f"{year}-01-01", f"{year}-12-31T23:00", seed=m)
        for _, row in seq.iterrows():
            tok = E._token(row, cat)
            d = max(1, int(round(float(row["duration_hours"]))))
            n_tok += 1; h_all += d
            from rainforge_core.retrieval import is_tail, select_tail_analog
            if is_tail(tok, inst.pool):
                n_large += 1; h_large += d
                sel, _ = select_tail_analog(tok, inst.pool,
                                            np.random.default_rng([m, int(row["event_id"]), 7919]),
                                            exclude_event_id=int(tok["source_event_id"]))
                if sel is not None:
                    ratios.append(d / float(durs.loc[int(sel["event_id"])]))
    r = np.asarray(ratios)
    return {"project": project.name, "members": members, "n_tokens": n_tok, "n_large": n_large,
            "frac_large_tokens": n_large / n_tok, "frac_large_event_hours": h_large / h_all,
            "duration_ratio": {"n": int(r.size), "p05": float(np.percentile(r, 5)),
                               "p95": float(np.percentile(r, 95)), "median": float(np.median(r)),
                               "frac_off_by_more_than_25pct": float(np.mean(np.abs(r - 1) > 0.25))},
            "hourly_cycle_hours_p05_p95": [24 * float(np.percentile(r, 5)), 24 * float(np.percentile(r, 95))]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--members", type=int, default=100)
    ap.add_argument("--year", type=int, default=2020)
    a = ap.parse_args()
    out = {r: run(r, a.members, a.year) for r in PR.REGIONS}
    (ROOT / "projects/diag_tail_tokens.json").write_text(json.dumps(out, indent=1))
    for r, v in out.items():
        print(r, json.dumps({k: v[k] for k in ("frac_large_tokens", "frac_large_event_hours", "duration_ratio", "hourly_cycle_hours_p05_p95")}))


if __name__ == "__main__":
    main()
