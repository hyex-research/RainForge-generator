"""Regression test: the current scoring code reproduces an archived evaluation exactly.

The archive (tests/fixtures/archived_eval_b693684.json) was computed at commit b693684,
before the observed-side cache, the pre-sorted wet-hour sample and the scoring scope.
Full scoring must reproduce every value; core scoring must reproduce every value it
keeps and omit only the spatial-structure and continuity diagnostics.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent / "fixtures"
_spec = importlib.util.spec_from_file_location("archived_eval", DATA / "archived_eval.py")
archived_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(archived_eval)

SPATIAL_SCORES = ("power_spectrum_rmse", "variogram_rmse", "wet_patch_size_ks",
                  "decorrelation_length_pbias_pct", "centroid_displacement_ks",
                  "temporal_increment_ks", "temporal_increment_wasserstein")


def _flat(x, p=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_flat(v, f"{p}/{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(_flat(v, f"{p}[{i}]"))
        return out
    return {p: x}


def _same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def _roundtrip(rep):
    return json.loads(json.dumps(rep, default=str))


def _archive():
    return _flat(json.loads(archived_eval.ARCHIVE.read_text()))


def test_full_scoring_reproduces_archive():
    ref, new = _archive(), _flat(_roundtrip(archived_eval.compute()))
    assert set(new) == set(ref)
    bad = [k for k in ref if not _same(ref[k], new[k])]
    assert not bad, bad[:10]


def test_core_scoring_reproduces_archive_on_kept_values():
    ref, new = _archive(), _flat(_roundtrip(archived_eval.compute(spatial=False)))
    assert set(new) <= set(ref)
    bad = [k for k in new if not _same(ref[k], new[k])]
    assert not bad, bad[:10]
    missing = set(ref) - set(new)
    assert missing
    for k in missing:
        assert k.startswith(("/spatial/", "/continuity/")) or \
            any(k.startswith(f"/scores/{s}/") for s in SPATIAL_SCORES), k
